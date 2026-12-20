package main

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

type fixtureSession struct {
	tasks  *[]string
	closed *int
	fail   string
}

func (s fixtureSession) Evaluate(_ context.Context, task string) error {
	*s.tasks = append(*s.tasks, task)
	if task == s.fail {
		return errors.New("task failed")
	}
	return nil
}

func (s fixtureSession) Close() error {
	*s.closed++
	return nil
}

func TestEvaluateCommandIsolatesModelsAndReportsTaskFailure(t *testing.T) {
	compiled, err := compileManifest(manifest{
		Repository: "repo", Catalog: "catalog.json", CodeCommit: "commit", Device: 0,
		Models: []modelRequest{
			{Path: "first.gguf", Suites: []string{"a.json"}},
			{Path: "second.gguf", Suites: []string{"b.json"}},
			{Path: "first.gguf", Suites: []string{"fail.json", "unreached.json"}},
		},
	})
	testcheck.NoError(t, err)
	var launched []int
	err = runParent(t.Context(), compiled, func(_ context.Context, index int) error {
		launched = append(launched, index)
		if index == 1 {
			return errors.New("worker failed")
		}
		return nil
	})
	if err == nil || !reflect.DeepEqual(launched, []int{0, 1}) || len(compiled.Models) != 2 {
		t.Fatalf("parent launch = %v models=%d err=%v", launched, len(compiled.Models), err)
	}

	var tasks []string
	openCount, closeCount := 0, 0
	err = executeModel(t.Context(), compiled, compiled.Models[0], func(
		context.Context, manifest, modelRequest,
	) (evaluationSession, error) {
		openCount++
		return fixtureSession{tasks: &tasks, closed: &closeCount, fail: "fail.json"}, nil
	})
	if err == nil || openCount != 1 || closeCount != 1 ||
		!reflect.DeepEqual(tasks, []string{"a.json", "fail.json"}) {
		t.Fatalf("worker opens/closes/tasks = %d/%d/%v err=%v", openCount, closeCount, tasks, err)
	}
}

// derivedFixtureSession is a session that campaigns derived suites, recording each family it is given.
type derivedFixtureSession struct {
	fixtureSession
	families *[]string
}

func (s derivedFixtureSession) EvaluateDerived(_ context.Context, family string) error {
	*s.families = append(*s.families, family)
	return nil
}

// TestAModelRequestCampaignsItsDerivedFamily holds a manifest's derived family to its model's session: a request
// naming only a family compiles and campaigns it after any suites, through the session's derived evaluation; a
// session that campaigns no derived suites is refused for it, closed all the same; a request naming neither suites
// nor a family, or a family on a model's later request, is refused.
func TestAModelRequestCampaignsItsDerivedFamily(t *testing.T) {
	t.Parallel()
	compiled := testcheck.Must(compileManifest(manifest{
		Repository: "repo", Catalog: "catalog.json", CodeCommit: "commit",
		Models: []modelRequest{{Path: "model.gguf", Suites: []string{"a.json"}, Family: "bbh"}},
	}))(t)
	var tasks, families []string
	closed := 0
	testcheck.NoError(t, executeModel(t.Context(), compiled, compiled.Models[0], func(context.Context, manifest, modelRequest) (evaluationSession, error) {
		return derivedFixtureSession{fixtureSession: fixtureSession{tasks: &tasks, closed: &closed}, families: &families}, nil
	}))
	if !reflect.DeepEqual(tasks, []string{"a.json"}) || !reflect.DeepEqual(families, []string{"bbh"}) || closed != 1 {
		t.Fatalf("the worker evaluated %v and the families %v, closing %d times; want the suite, then the family, closed once", tasks, families, closed)
	}
	familyOnly := testcheck.Must(compileManifest(manifest{
		Repository: "repo", Catalog: "catalog.json", CodeCommit: "commit", Models: []modelRequest{{Path: "model.gguf", Family: "bbh"}},
	}))(t)
	if err := executeModel(t.Context(), familyOnly, familyOnly.Models[0], func(context.Context, manifest, modelRequest) (evaluationSession, error) {
		return fixtureSession{tasks: &tasks, closed: &closed}, nil
	}); err == nil || closed != 2 {
		t.Fatalf("a session campaigning no derived suites was given a family: %v, closed %d times", err, closed)
	}
	for _, models := range [][]modelRequest{
		{{Path: "model.gguf"}},
		{{Path: "model.gguf", Suites: []string{"a.json"}}, {Path: "model.gguf", Family: "bbh"}},
	} {
		if _, err := compileManifest(manifest{Repository: "repo", Catalog: "catalog.json", CodeCommit: "commit", Models: models}); err == nil {
			t.Errorf("the manifest %+v compiled", models)
		}
	}
}

// sweepGateEnvironment names the manifest the child of TestCaptionLoadsWaitForAPassingSweep evaluates.
const sweepGateEnvironment = "OVERGO_TEST_SWEEP_GATE_MANIFEST"

// TestCaptionLoadsWaitForAPassingSweep holds evaluate -manifest to loading no model before the re-test passed at the
// newest commit that landed code: with none on record, none run there, or one that failed, yielded, was cut short, still
// runs or passed at an earlier commit, the command ends on that and reads no more of the manifest. Past a passing one it
// goes on, as often as it is asked, until a later landing makes another due. Each case is the command in a process of
// its own, in a trunk of its own that is no git repository, so past the gate it ends as it asks which build it is.
func TestCaptionLoadsWaitForAPassingSweep(t *testing.T) {
	if manifest := os.Getenv(sweepGateEnvironment); manifest != "" {
		os.Args = []string{"evaluate", "-manifest", manifest}
		testcheck.NoError(t, run())
		return
	}
	t.Parallel()
	const due, earlier = "d0e5a1ab1e00d0e5a1ab1e00", "ea511e2c0de0ea511e2c0de0"
	ended := time.Unix(1_800_000_000, 0)
	const past = "inspect verifying worktree"
	for name, tc := range map[string]struct {
		due  string
		run  *landing.LanesRun
		says string
	}{
		"no re-test on record":         {"", nil, "no re-test is on record"},
		"none run at the commit due":   {due, nil, "has no run on record"},
		"a failed one":                 {due, &landing.LanesRun{Commit: due, Ended: ended, How: landing.RetestFailed + "a lane"}, "is no pass"},
		"one that yielded":             {due, &landing.LanesRun{Commit: due, Ended: ended, How: landing.RetestYielded + "a later commit"}, "is no pass"},
		"one cut short":                {due, &landing.LanesRun{Commit: due, Ended: ended, How: landing.RetestWithoutVerdict + ": terminated"}, "is no pass"},
		"one that runs or died unsaid": {due, &landing.LanesRun{Commit: due}, "has no end on record"},
		"a pass at an earlier landing": {due, &landing.LanesRun{Commit: earlier, Ended: ended, How: landing.RetestPassed}, "is due at d0e5a1ab1e00"},
		"a pass at the newest landing": {due, &landing.LanesRun{Commit: due, Ended: ended, How: landing.RetestPassed}, past},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			roots, _ := overgodbtest.DataRoot(t)
			root := t.TempDir()
			trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
			if tc.due != "" {
				testcheck.NoError(t, landing.NameLanesDue(trunk, tc.due))
			}
			if tc.run != nil {
				testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), tc.run, 0o600))
			}
			manifest := filepath.Join(root, "manifest.json")
			testcheck.NoError(t, os.WriteFile(manifest, []byte(`{"repository": "store", "catalog": "catalog.json", "code_commit": "notthisbuild", "device": 0, "models": [{"path": "model", "suites": ["suite.json"]}]}`), 0o600))
			for range 2 {
				child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestCaptionLoadsWaitForAPassingSweep$")
				child.Dir, child.Env = root, append(dataroot.EnvWith(os.Environ(), filepath.Dir(roots.Store)), sweepGateEnvironment+"="+manifest)
				printed, err := child.CombinedOutput()
				if err == nil || !strings.Contains(string(printed), tc.says) {
					t.Fatalf("evaluate -manifest ended (%v):\n%s\nwant %q", err, printed, tc.says)
				}
			}
		})
	}
}
