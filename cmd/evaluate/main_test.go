package main

import (
	"context"
	"errors"
	"flag"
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
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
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
	root := t.TempDir()
	t.Chdir(root)
	git := func(args ...string) string {
		t.Helper()
		return evaluationGit(t, root, args...)
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/evaluate/main.go", `package main
import ("os";"fmt")
func main(){b,err:=os.ReadFile(os.Args[1]);if err!=nil{panic(err)};fmt.Print("worker A: ",string(b))}
`)
	file := "fixtures/suite.json"
	testcheck.WriteTextFile(t, root, file, "original")
	git("add", "-A")
	git("commit", "-qm", "first")
	compiled.CodeCommit = git("rev-parse", "HEAD")
	compiled.Models[0].Suites = []string{filepath.Join(root, file)}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var tree, executable string
	err = withEvaluationWorkers(ctx, compiled.CodeCommit, func(cmd processcontrol.Command) error {
		tree, executable = cmd.Dir, cmd.Path
		frozen := compiled
		path := testcheck.Must(workerManifest(&frozen, tree))(t)
		for i := range 2 {
			request := testcheck.Must(readManifest(path))(t)
			cmd.Args = request.Models[0].Suites
			if got := string(testcheck.Must(processcontrol.Output(ctx, cmd))(t)); got != "worker A: original" || evaluationGit(t, tree, "rev-parse", "HEAD") != compiled.CodeCommit {
				t.Fatalf("worker %d saw %q at the wrong revision", i, got)
			}
			if i == 0 {
				testcheck.WriteTextFile(t, root, file, "edited")
				testcheck.WriteTextFile(t, root, "docs/sqa_findings.json", "concurrent")
				if err := evaluateManifest(ctx, compiled, true, 0); err == nil || !strings.Contains(err.Error(), "dirty") {
					t.Fatalf("direct manifest worker admitted changed fixtures: %v", err)
				}
				if err := runAllWorkerPass(ctx, "store", 0, "", "model", ""); err == nil || !strings.Contains(err.Error(), "dirty") {
					t.Fatalf("direct -all worker admitted changed fixtures: %v", err)
				}
				git("add", "-A")
				git("commit", "-qm", "next")
				testcheck.WriteTextFile(t, root, "cmd/evaluate/main.go", "package main\n")
			}
		}
		cancel()
		return ctx.Err()
	})
	if !errors.Is(err, context.Canceled) || strings.Count(git("worktree", "list", "--porcelain"), "worktree ") != 1 {
		t.Fatalf("interrupted workers left a checkout: %v", err)
	}
	for _, path := range []string{tree, executable} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("worker path %s remained: %v", path, err)
		}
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
	for _, family := range []string{"generated-tools", "generated-text"} {
		name, n, m, err := generatedDraws(family + "/2/1")
		if err != nil || name != family || n != 2 || m != 1 {
			t.Fatalf("generated family %q: %q %d %d %v", family, name, n, m, err)
		}
		for _, suffix := range []string{"", "/0", "/1/-1", "/1/1/1"} {
			if err := (&nativeSession{}).EvaluateDerived(t.Context(), family+suffix); err == nil {
				t.Fatalf("accepted %q", family+suffix)
			}
		}
	}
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

// evaluationGit runs a command against a temporary evaluation checkout.
func evaluationGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	out, err := exec.CommandContext(t.Context(), "git", append([]string{"-C", dir, "-c", "user.name=fixture", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"}, args...)...).CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v: %s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

// TestEvaluationFlagErrorsShowAllModes checks the usage a user gets on a
// malformed value, even for requests that need only the speech flags.
func TestEvaluationFlagErrorsShowAllModes(t *testing.T) {
	saved, args := flag.CommandLine, os.Args
	defer func() { flag.CommandLine, os.Args = saved, args }()
	usage := func(arguments ...string) string {
		var output strings.Builder
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(&output)
		os.Args = append([]string{"evaluate"}, arguments...)
		if err := run(); err == nil {
			t.Fatal("invalid invocation succeeded")
		}
		return output.String()
	}
	help := usage("-help")
	if !strings.Contains(help, "-build-panel") || !strings.HasSuffix(usage("-device", "invalid"), help) {
		t.Fatal("a malformed value must print the same full option list as -help")
	}
}

// sweepGateEnvironment names the manifest the child of TestCaptionLoadsWaitForAPassingSweep evaluates.
const sweepGateEnvironment = "OVERGO_TEST_SWEEP_GATE_MANIFEST"

// TestCaptionLoadsWaitForAPassingSweep checks both parent commands in a linked checkout.
// A deliberately wrong producer stops the manifest immediately past admission.
func TestCaptionLoadsWaitForAPassingSweep(t *testing.T) {
	if manifest := os.Getenv(sweepGateEnvironment); manifest != "" {
		os.Args = []string{"evaluate", "-manifest", manifest}
		if manifest == "-all" {
			os.Args = []string{"evaluate", "-all"}
		}
		testcheck.NoError(t, run())
		return
	}
	t.Parallel()
	linked, trunk, due, manifest, check := evaluationCheckout(t)
	git := func(dir string, args ...string) string { t.Helper(); return evaluationGit(t, dir, args...) }
	check("no re-test is on record", manifest, "-all")
	testcheck.NoError(t, landing.NameLanesDue(trunk, due))
	check("has no run on record", manifest)
	ended := time.Unix(1_800_000_000, 0)
	for _, tc := range []struct {
		commit, how string
		end         time.Time
		says        string
	}{
		{due, landing.RetestFailed + "a lane", ended, "is no pass"},
		{due, landing.RetestYielded + "a later commit", ended, "is no pass"},
		{due, landing.RetestWithoutVerdict, ended, "is no pass"},
		{due, "", time.Time{}, "has no end on record"},
		{"earlier", landing.RetestPassed, ended, "is due at " + due[:12]},
		{due, landing.RetestPassed, ended, "models-host"},
	} {
		testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), landing.LanesRun{Commit: tc.commit, Ended: tc.end, How: tc.how}, 0o600))
		check(tc.says, manifest)
	}
	data := filepath.Join(t.TempDir(), "weights")
	testcheck.NoError(t, os.WriteFile(data, []byte("weights"), 0o600))
	key := plan.PassedTest("overgo/internal/tiny", "TestTiny")
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: due, Lane: "models-host", Ended: ended, Reads: map[string]string{data: plan.DataReadDigest(data)}}}))
	reach := func(machine string) {
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: due, Machine: machine}}))
	}
	reach("another driver")
	check("models-host", manifest, "-all")
	reach(plan.MachineIdentity())
	testcheck.WriteTextFile(t, linked, "docs/sqa_findings.json", "independent review")
	check("the manifest names commit", manifest)
	testcheck.NoError(t, os.Remove(filepath.Join(linked, "docs/sqa_findings.json")))
	testcheck.WriteTextFile(t, linked, plan.Path, "{}")
	check("dirty", manifest, "-all")
	git(linked, "add", plan.Path)
	git(linked, "commit", "-qm", "plan only")
	check("the manifest names commit", manifest)
	testcheck.NoError(t, os.WriteFile(data, []byte("changed weights"), 0o600))
	check("models-host", manifest, "-all")
	testcheck.NoError(t, os.WriteFile(data, []byte("weights"), 0o600))
	testcheck.WriteTextFile(t, linked, "internal/tiny/new.go", "package tiny\n")
	git(linked, "add", ".")
	git(linked, "commit", "-qm", "unlanded")
	check("unlanded", manifest, "-all")
}

// evaluationCheckout invokes both parent commands in a linked checkout with
// an isolated store. The manifest's producer is deliberately wrong.
func evaluationCheckout(t *testing.T) (linked string, trunk processlock.Trunk, due, manifest string, check func(string, ...string)) {
	t.Helper()
	roots, _ := overgodbtest.DataRoot(t)
	root := t.TempDir()
	git := func(dir string, args ...string) string { t.Helper(); return evaluationGit(t, dir, args...) }
	git(root, "init", "-q", "-b", "master")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/tiny/tiny_test.go", "//go:build modeltest\n\npackage tiny\nimport \"testing\"\nfunc TestTiny(t *testing.T) {}\n")
	git(root, "add", ".")
	git(root, "commit", "-qm", "code")
	due = git(root, "rev-parse", "HEAD")
	linked = filepath.Join(t.TempDir(), "linked")
	git(root, "worktree", "add", "-q", "--detach", linked, due)
	trunk = testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	manifest = filepath.Join(t.TempDir(), "manifest.json")
	testcheck.NoError(t, os.WriteFile(manifest, []byte(`{"repository": "store", "catalog": "catalog.json", "code_commit": "notthisbuild", "device": 0, "models": [{"path": "model", "suites": ["suite.json"]}]}`), 0o600))
	check = func(says string, modes ...string) {
		t.Helper()
		for _, mode := range modes {
			child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestCaptionLoadsWaitForAPassingSweep$")
			child.Dir, child.Env = linked, append(dataroot.EnvWith(os.Environ(), filepath.Dir(roots.Store)), sweepGateEnvironment+"="+mode)
			if printed, err := child.CombinedOutput(); err == nil || !strings.Contains(string(printed), says) {
				t.Fatalf("evaluate %s ended (%v):\n%s\nwant %q", mode, err, printed, says)
			}
		}
	}
	return linked, trunk, due, manifest, check
}

// TestEvaluationRequiresCurrentEvidence follows a yield across a code
// landing. A new test in a different package must block both parents.
func TestEvaluationRequiresCurrentEvidence(t *testing.T) {
	t.Parallel()
	linked, trunk, base, manifest, check := evaluationCheckout(t)
	testcheck.WriteTextFile(t, linked, "other/other.go", "package other\n")
	evaluationGit(t, linked, "add", ".")
	evaluationGit(t, linked, "commit", "-qm", "unrelated")
	head := evaluationGit(t, linked, "rev-parse", "HEAD")
	testcheck.NoError(t, landing.NameLanesDue(trunk, head))
	ended := time.Now()
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), landing.LanesRun{Commit: base, Ended: ended, How: landing.RetestYielded + "new landing"}, 0o600))
	key := plan.PassedTest("overgo/internal/tiny", "TestTiny")
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: base, Lane: "models-host", Ended: ended, Reads: map[string]string{}}}))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: base, Machine: plan.MachineIdentity()}}))
	check("the manifest names commit", manifest)
	testcheck.WriteTextFile(t, linked, "internal/other/other_test.go", "//go:build modeltest\n\npackage other\nimport \"testing\"\nfunc TestNew(t *testing.T) {}\n")
	evaluationGit(t, linked, "add", ".")
	evaluationGit(t, linked, "commit", "-qm", "new model check")
	testcheck.NoError(t, landing.NameLanesDue(trunk, evaluationGit(t, linked, "rev-parse", "HEAD")))
	check("models-host", manifest, "-all")
}
