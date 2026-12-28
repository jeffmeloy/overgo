package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestOneApprovedAttemptCannotBeStartedTwice: a declared training target's row approves one attempt. Nothing is
// recorded or launched for a row that approves none (absent, awaiting another, reading no target's gap, or holding
// another run than the target declares), on another system, into a directory that exists, on no model directory, for
// an objective the store binds elsewhere, behind a holder of the card, or before the latest landed code is covered by a
// passing re-test (landing.RequirePassingSweep), whose one pass stands for the evaluations after the attempt as before it. The first start is recorded with what it
// bound before its run is launched, once, with the target's exact arguments. A second start launches nothing, whether
// the first failed, returned with no verdict, still runs or died with its launcher, and says how the first stands; an
// attempt found over is closed once, at that reading, and read as spent. No training runs here: the run is a stub.
func TestOneApprovedAttemptCannotBeStartedTwice(t *testing.T) {
	t.Parallel()
	target := attemptTarget(t)
	const reference = "train/attempt"
	approval := "- " + target.Command("<its directory>", "<a new directory>") + "\n\nNote: Approved once at this exact budget."
	check := "go run ./cmd/validate -scorecard -gap " + target.GapKey()
	type fixture struct {
		world  trainAttempt
		commit string
		// store opens the store as it stands now: a store read as it was opened holds nothing written since.
		store    func(t *testing.T) *overgodb.Store
		model    string
		out      string
		launched [][]string
		ran      error
		holder   string
		bound    artifact.ID
		alive    map[int]bool
		clock    time.Time
		output   bytes.Buffer
	}
	rows := func(t *testing.T, path string, step plan.Step, others ...plan.Step) {
		t.Helper()
		testcheck.NoError(t, plan.Save(path, plan.Plan{Campaign: "intake", Lane: "master-lead", Items: []plan.Item{{
			ID: "train", Title: "a training target of the fixture", Steps: append([]plan.Step{step}, others...),
		}}}))
	}
	approving := plan.Step{ID: "attempt", Title: "judge one approved candidate", Verify: check, Rationale: approval}
	begin := func(t *testing.T) *fixture {
		t.Helper()
		roots, _ := overgodbtest.DataRoot(t)
		store := func(t *testing.T) *overgodb.Store {
			t.Helper()
			opened := testcheck.Must(overgodb.Open(roots.Store))(t)
			t.Cleanup(func() { testcheck.NoError(t, opened.Close()) })
			return opened
		}
		root := t.TempDir()
		gitFixture(t, root, "init", "-q", "-b", "master")
		testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
		gitFixture(t, root, "add", ".")
		gitFixture(t, root, "commit", "-qm", "code")
		swept, commit := trunkAt(t, root), gitFixture(t, root, "rev-parse", "HEAD")
		testcheck.NoError(t, landing.NameLanesDue(swept, commit))
		testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(swept), landing.LanesRun{Commit: commit, Ended: time.Unix(1, 0), How: landing.RetestPassed}, clioptions.PrivateFileMode))
		made := &fixture{commit: commit, store: store, model: t.TempDir(), out: filepath.Join(t.TempDir(), "run"), bound: target.Objective, alive: map[int]bool{}, clock: time.Unix(1_800_000_000, 0)}
		made.world = trainAttempt{
			plan: filepath.Join(t.TempDir(), "plan.json"), store: roots.Store, targets: []scorecard.TrainingTarget{target},
			system: trainingSystem, root: root, process: 41, processStart: 7,
			held:    func() string { return made.holder },
			running: func(process int, _ int64) bool { return made.alive[process] },
			now: func() time.Time {
				made.clock = made.clock.Add(time.Second)
				return made.clock
			},
			objective: func(context.Context, *overgodb.Store, string) (artifact.ID, error) { return made.bound, nil },
			launch: func(_ context.Context, key string, arguments []string) error {
				if key != target.GapKey() {
					t.Errorf("launched target %q, want %q", key, target.GapKey())
				}
				// The start is in the store before the run is launched.
				if _, started, err := runrecord.ResolveTrainingAttempt(t.Context(), store(t), target.GapKey()); err != nil || !started {
					t.Errorf("the run is launched with no start recorded (%v)", err)
				}
				made.launched = append(made.launched, arguments)
				return made.ran
			},
			output: &made.output,
		}
		rows(t, made.world.plan, approving)
		return made
	}
	recorded := func(t *testing.T, made *fixture) (runrecord.TrainingAttempt, bool) {
		t.Helper()
		attempt, started, err := runrecord.ResolveTrainingAttempt(t.Context(), made.store(t), target.GapKey())
		testcheck.NoError(t, err)
		return attempt, started
	}

	t.Run("nothing starts unapproved or unready", func(t *testing.T) {
		t.Parallel()
		made := begin(t)
		taken := filepath.Join(t.TempDir(), "taken")
		testcheck.NoError(t, os.Mkdir(taken, 0o755))
		file := filepath.Join(t.TempDir(), "weights.gguf")
		testcheck.NoError(t, os.WriteFile(file, []byte("weights"), 0o600))
		other := testutil.ArtifactID(t, artifact.KindEvidence, "another objective")
		reshaped := target
		reshaped.Steps = 256
		for name, refused := range map[string]struct {
			arrange func(world *trainAttempt, model, out *string)
			says    string
		}{
			"no such row": {func(world *trainAttempt, _, _ *string) {
				rows(t, world.plan, plan.Step{ID: "another", Title: "another", Verify: check, Rationale: approval})
			}, "holds no open row"},
			"a row awaiting another": {func(world *trainAttempt, _, _ *string) {
				awaiting := approving
				awaiting.DependsOn = []string{"train/enforce"}
				rows(t, world.plan, awaiting, plan.Step{ID: "enforce", Title: "enforce the one attempt", Verify: "go version"})
			}, "approves no attempt until they close"},
			"a check that reads no target's gap": {func(world *trainAttempt, _, _ *string) {
				rows(t, world.plan, plan.Step{ID: "attempt", Title: "judge", Verify: "go version", Rationale: approval})
			}, "reads no declared training target's gap"},
			"a row that holds another run": {func(world *trainAttempt, _, _ *string) {
				rows(t, world.plan, plan.Step{ID: "attempt", Title: "judge", Verify: check, Rationale: "- " + reshaped.Command("<its directory>", "<a new directory>")})
			}, "does not hold the run its target declares"},
			"another system":          {func(world *trainAttempt, _, _ *string) { world.system = "windows" }, "runs on linux, and this is windows"},
			"a directory not whole":   {func(_ *trainAttempt, _, out *string) { *out = "run" }, "by its whole path"},
			"a directory that exists": {func(_ *trainAttempt, _, out *string) { *out = taken }, "is there already"},
			"no model directory":      {func(_ *trainAttempt, model, _ *string) { *model = file }, "is not one"},
			"an objective bound elsewhere": {func(world *trainAttempt, _, _ *string) {
				world.objective = func(context.Context, *overgodb.Store, string) (artifact.ID, error) { return other, nil }
			}, "the target declares"},
			"no registered suite objective": {func(world *trainAttempt, _, _ *string) {
				world.objective = evaluation.CheckTrainingTarget
			}, "is absent"},
			"an objective that cannot be read": {func(world *trainAttempt, _, _ *string) {
				world.objective = func(context.Context, *overgodb.Store, string) (artifact.ID, error) {
					return target.Objective, errors.New("the alias cannot be read")
				}
			}, "the alias cannot be read"},
			"no re-test on record": {func(world *trainAttempt, _, _ *string) {
				world.root = t.TempDir()
			}, "no re-test is on record"},
			"a held card": {func(world *trainAttempt, _, _ *string) { world.held = func() string { return "the measurement run" } }, "the measurement run holds the graphics card"},
		} {
			world, model, out := made.world, made.model, made.out
			world.plan = filepath.Join(t.TempDir(), "plan.json")
			rows(t, world.plan, approving)
			refused.arrange(&world, &model, &out)
			if err := world.start(t.Context(), reference, model, out); err == nil || !strings.Contains(err.Error(), refused.says) {
				t.Errorf("%s: the start answers %v, want a refusal saying %q", name, err, refused.says)
			}
			if _, started := recorded(t, made); started || len(made.launched) != 0 {
				t.Errorf("%s: a refused start recorded an attempt (%t) or launched %q", name, started, made.launched)
			}
		}
	})

	t.Run("a stale pass spends nothing", func(t *testing.T) {
		t.Parallel()
		made := begin(t)
		root := made.world.root
		trunk := trunkAt(t, root)
		testcheck.WriteTextFile(t, root, "internal/tiny/tiny_test.go", "//go:build modeltest\n\npackage tiny\nimport \"testing\"\nfunc TestTiny(t *testing.T) {}\n")
		refused := func(reason string) {
			t.Helper()
			err := made.world.start(t.Context(), reference, made.model, made.out)
			if _, started := recorded(t, made); err == nil || !strings.Contains(err.Error(), reason) || started || len(made.launched) != 0 {
				t.Fatalf("wanted %q before recording or launching: %v, recorded %t, launches %d", reason, err, started, len(made.launched))
			}
		}
		refused("dirty")
		gitFixture(t, root, "add", ".")
		gitFixture(t, root, "commit", "-qm", "tiny model")
		refused("unlanded")
		commit := gitFixture(t, root, "rev-parse", "HEAD")
		testcheck.NoError(t, landing.NameLanesDue(trunk, commit))
		testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), landing.LanesRun{Commit: commit, Ended: time.Unix(1, 0), How: landing.RetestPassed}, clioptions.PrivateFileMode))
		data := filepath.Join(made.model, "weights")
		testcheck.NoError(t, os.WriteFile(data, []byte("weights"), 0o600))
		key := plan.PassedTest("overgo/internal/tiny", "TestTiny")
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: commit, Lane: "models-host", Ended: made.clock, Reads: map[string]string{data: plan.DataReadDigest(data)}}}))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: commit, Machine: "another driver"}}))
		refused("models-host")
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: commit, Machine: plan.MachineIdentity()}}))
		// The pass predates a real landing in an unrelated package. It still
		// covers the tiny test, even across a later plan-only edit.
		testcheck.WriteTextFile(t, root, "internal/other/other.go", "package other\n")
		gitFixture(t, root, "add", "internal/other")
		gitFixture(t, root, "commit", "-qm", "unrelated landing")
		testcheck.NoError(t, landing.NameLanesDue(trunk, gitFixture(t, root, "rev-parse", "HEAD")))
		testcheck.WriteTextFile(t, root, plan.Path, "{}")
		gitFixture(t, root, "add", plan.Path)
		gitFixture(t, root, "commit", "-qm", "plan")
		head := gitFixture(t, root, "rev-parse", "HEAD")
		if got := testcheck.Must(landing.RequirePassingSweep(t.Context(), root))(t); got != head {
			t.Fatalf("approved %s instead of the caller %s", got, head)
		}
		// The runner checks out the due commit. Only an actual launch here
		// must see and refuse the new test in the caller's working tree.
		writeTest := func() {
			testcheck.WriteTextFile(t, root, "internal/tiny/local_test.go", "//go:build modeltest\n\npackage tiny\nimport \"testing\"\nfunc TestLocal(t *testing.T) {}\n")
		}
		writeTest()
		refused("dirty")
		refresh := func(want int) {
			t.Helper()
			var starts, runs int
			testcheck.NoError(t, reviveLanes(t.Context(), trunk, io.Discard, func() error { starts++; return nil }))
			testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, func(string) error { runs++; return nil }))
			if starts != want || runs != want {
				t.Fatalf("re-test started %d and ran %d, want %d of each", starts, runs, want)
			}
		}
		refresh(0)
		testcheck.NoError(t, os.WriteFile(data, []byte("replacement weights"), 0o600))
		refresh(1)
		testcheck.NoError(t, os.Remove(filepath.Join(root, "internal/tiny/local_test.go")))
		refused("models-host")
		testcheck.NoError(t, os.WriteFile(data, []byte("weights"), 0o600))
		writeTest()
		gitFixture(t, root, "add", "internal/tiny/local_test.go")
		gitFixture(t, root, "commit", "-qm", "new test")
		testcheck.NoError(t, landing.NameLanesDue(trunk, gitFixture(t, root, "rev-parse", "HEAD")))
		refused("models-host")
		refresh(1)
	})

	t.Run("a failed run is the one attempt", func(t *testing.T) {
		t.Parallel()
		made := begin(t)
		made.ran = errors.New("exit status 1")
		// The launcher lives as its run returns: the return, not its own end, closes the attempt.
		made.alive[41] = true
		if err := made.world.start(t.Context(), reference, made.model, made.out); !errors.Is(err, made.ran) {
			t.Fatalf("the start of a run that fails answers %v, want the run's failure", err)
		}
		testcheck.Must(landing.RequirePassingSweep(t.Context(), made.world.root))(t)
		attempt, started := recorded(t, made)
		want := append(target.Arguments(made.model, made.out), "-measure=false")
		if !started || len(made.launched) != 1 || !slices.Equal(made.launched[0], want) {
			t.Fatalf("the first start recorded %t and launched %q, want one run ending at the verdict with %q", started, made.launched, want)
		}
		if attempt.Target != target.GapKey() || attempt.Approval != reference || attempt.Model != target.Model || attempt.Objective != target.Objective ||
			!slices.Equal(attempt.Arguments, made.launched[0]) || attempt.Output != made.out || attempt.OS != trainingSystem || attempt.CodeCommit != made.commit ||
			attempt.Process != 41 || attempt.ProcessStart != 7 || attempt.StartedUnixNS == 0 || attempt.EndedUnixNS <= attempt.StartedUnixNS {
			t.Errorf("the attempt binds %+v, want its approval, target, run, directory, system, commit, process, start and close", attempt)
		}
		retire := "go run ./cmd/plan -retire -reason 'the one approved attempt " + attempt.ID.String() + " is failed' -into none " + reference
		if said := made.output.String(); !strings.Contains(said, retire) || !strings.Contains(said, "stays unmet") {
			t.Errorf("a failed attempt is reported as\n%s\nwant its row's retirement with the receipt:\n%s", said, retire)
		}
		// A second start, from another process, a new directory and after any time, launches nothing.
		again := made.world
		again.process, again.processStart = 42, 9
		made.output.Reset()
		err := again.start(t.Context(), reference, made.model, filepath.Join(t.TempDir(), "second"))
		if !errors.Is(err, runrecord.ErrTrainingAttemptStarted) || len(made.launched) != 1 {
			t.Errorf("a second start answers %v and launched %d runs, want the refusal and the one run", err, len(made.launched))
		}
		if after, _ := recorded(t, made); after.ID != attempt.ID || !strings.Contains(made.output.String(), retire) {
			t.Errorf("the second start left attempt %s and said\n%s\nwant the first, %s, and its retirement", after.ID, made.output.String(), attempt.ID)
		}
		reading, found, err := scorecard.ReadTrainingAttempt(t.Context(), made.store(t), target, func(int, int64) bool { return true })
		if err != nil || !found || reading.Outcome != scorecard.AttemptFailed || !reading.Spent() {
			t.Errorf("the closed attempt reads %+v (%t, %v), want a failure whatever process bears its number", reading, found, err)
		}
	})

	t.Run("a run that returns with no verdict is spent", func(t *testing.T) {
		t.Parallel()
		made := begin(t)
		testcheck.NoError(t, made.world.start(t.Context(), reference, made.model, made.out))
		if attempt, started := recorded(t, made); !started || attempt.EndedUnixNS == 0 || len(made.launched) != 1 || !strings.Contains(made.output.String(), "is failed") {
			t.Errorf("a run with no verdict left %+v after %d runs, saying\n%s\nwant it closed and failed", attempt, len(made.launched), made.output.String())
		}
		// The run's own directory, there now, is no other refusal's: the attempt is what forbids the start.
		testcheck.NoError(t, os.Mkdir(made.out, 0o755))
		if err := made.world.start(t.Context(), reference, made.model, made.out); !errors.Is(err, runrecord.ErrTrainingAttemptStarted) || len(made.launched) != 1 {
			t.Errorf("a second start answers %v after %d runs", err, len(made.launched))
		}
	})

	t.Run("a start whose launcher died is reconciled from the store", func(t *testing.T) {
		t.Parallel()
		made := begin(t)
		// The launcher recorded the start and was killed before its run ended: nothing closed the attempt.
		crashed := testcheck.Must(runrecord.BeginTrainingAttempt(t.Context(), made.store(t), runrecord.TrainingAttempt{
			Target: target.GapKey(), Approval: reference, Model: target.Model, Objective: target.Objective, Arguments: target.Arguments(made.model, made.out), Output: made.out,
			OS: trainingSystem, CodeCommit: made.commit, Process: 41, ProcessStart: 7, StartedUnixNS: made.clock.UnixNano(),
		}))(t)
		later := made.world
		later.process, later.processStart = 42, 9
		made.alive[41] = true
		if err := later.start(t.Context(), reference, made.model, filepath.Join(t.TempDir(), "second")); !errors.Is(err, runrecord.ErrTrainingAttemptStarted) {
			t.Fatalf("a start beside a running attempt answers %v", err)
		}
		if attempt, _ := recorded(t, made); attempt.ID != crashed.ID || attempt.EndedUnixNS != 0 || !strings.Contains(made.output.String(), "still runs in process 41") {
			t.Errorf("an attempt whose process lives is left %+v, said as\n%s\nwant it open and running", attempt, made.output.String())
		}
		if _, err := runrecord.EndTrainingAttempt(t.Context(), made.store(t), target.GapKey(), crashed.StartedUnixNS-1); err == nil {
			t.Error("an attempt is closed before it began")
		}
		made.alive[41] = false
		made.output.Reset()
		if err := later.start(t.Context(), reference, made.model, filepath.Join(t.TempDir(), "third")); !errors.Is(err, runrecord.ErrTrainingAttemptStarted) {
			t.Fatalf("a start after a crashed attempt answers %v", err)
		}
		closed, _ := recorded(t, made)
		if closed.EndedUnixNS != made.clock.UnixNano() || closed.StartedUnixNS != crashed.StartedUnixNS || !strings.Contains(made.output.String(), closed.ID.String()+" is failed") {
			t.Errorf("an attempt whose process is gone is left %+v, said as\n%s\nwant it closed at this reading and failed", closed, made.output.String())
		}
		if err := later.start(t.Context(), reference, made.model, filepath.Join(t.TempDir(), "fourth")); !errors.Is(err, runrecord.ErrTrainingAttemptStarted) {
			t.Fatalf("a start after a closed attempt answers %v", err)
		}
		if again, _ := recorded(t, made); again.ID != closed.ID || len(made.launched) != 0 {
			t.Errorf("a later reading moved the close to %+v or launched %q", again, made.launched)
		}
		// The store keeps one start for a target whoever asks, and takes none already closed.
		ended := crashed
		ended.Target, ended.EndedUnixNS = "another-target", crashed.StartedUnixNS+1
		if _, err := runrecord.BeginTrainingAttempt(t.Context(), made.store(t), ended); err == nil {
			t.Error("an attempt begins closed")
		}
		if _, err := runrecord.BeginTrainingAttempt(t.Context(), made.store(t), runrecord.TrainingAttempt{
			Target: target.GapKey(), Approval: reference, Model: target.Model, Objective: target.Objective, Arguments: []string{"-steps", "1"}, Output: made.out,
			OS: trainingSystem, CodeCommit: made.commit, Process: 43, StartedUnixNS: made.clock.UnixNano(),
		}); !errors.Is(err, runrecord.ErrTrainingAttemptStarted) {
			t.Errorf("a second start in the store answers %v", err)
		}
	})

	// A spent target's gap is left unfiled: its row, retired with the receipt, does not come back asking for a run.
	spent := scorecard.Gap{Key: target.GapKey(), Kind: metric.Training, Title: "Train small", Spent: "the one approved attempt is failed"}
	training := plan.Plan{CampaignGaps: []metric.GapKind{metric.Training}}
	if why := leftBecause(training, spent); !strings.Contains(why, spent.Spent) {
		t.Errorf("a spent target's gap is filed again (%q)", why)
	}
	spent.Spent = ""
	if why := leftBecause(training, spent); why != "" {
		t.Errorf("an unspent target's gap is left unfiled: %s", why)
	}
}

func attemptTarget(t *testing.T) scorecard.TrainingTarget {
	t.Helper()
	return scorecard.TrainingTarget{
		Model: testutil.ArtifactID(t, artifact.KindModel, "trained"), Name: "small", Alias: "objective.registered.text",
		Objective: testutil.ArtifactID(t, artifact.KindEvidence, "objective"), Steps: 128, Sequence: 512, Order: 25, MaxWall: "10m", Gain: 0.01,
	}
}

// TestTrainAttemptRequiresCurrentEvidence keeps the one-shot training
// record empty even when the last re-test yielded with a failed test.
func TestTrainAttemptRequiresCurrentEvidence(t *testing.T) {
	t.Parallel()
	roots, _ := overgodbtest.DataRoot(t)
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/tiny/tiny_test.go", "//go:build modeltest\n\npackage tiny\nimport \"testing\"\nfunc TestTiny(t *testing.T) {}\n")
	gitFixture(t, root, "add", ".")
	gitFixture(t, root, "commit", "-qm", "tiny")
	base := gitFixture(t, root, "rev-parse", "HEAD")
	testcheck.WriteTextFile(t, root, "other/other.go", "package other\n")
	gitFixture(t, root, "add", ".")
	gitFixture(t, root, "commit", "-qm", "unrelated")
	trunk := trunkAt(t, root)
	testcheck.NoError(t, landing.NameLanesDue(trunk, gitFixture(t, root, "rev-parse", "HEAD")))
	ended := time.Now()
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), landing.LanesRun{Commit: base, Ended: ended, How: landing.RetestYielded + "new landing"}, clioptions.PrivateFileMode))
	key := plan.PassedTest("overgo/internal/tiny", "TestTiny")
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: base, Machine: plan.MachineIdentity()}}))
	world := trainAttempt{root: root, store: roots.Store}
	target := attemptTarget(t)
	for _, tc := range []struct {
		failed bool
		want   string
	}{{true, "models-host"}, {false, "whole path"}} {
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: base, Lane: "models-host", Ended: ended, Failed: tc.failed, Reads: map[string]string{}}}))
		// A relative path deliberately stops the attempt immediately after admission.
		err := world.record(t.Context(), target, "train/attempt", root, "relative", nil)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("failed %t: got %v, want %q", tc.failed, err, tc.want)
		}
	}
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	defer store.Close()
	if _, started, err := runrecord.ResolveTrainingAttempt(t.Context(), store, target.GapKey()); err != nil || started {
		t.Fatalf("training attempt recorded %t, error %v", started, err)
	}
}
