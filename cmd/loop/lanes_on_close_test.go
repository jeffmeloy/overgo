package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/lanerunner"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// closingFixture creates a repository and a function that commits changed
// inputs alongside a plan with one step for each named row.
func closingFixture(t *testing.T, _ string) (string, func(rows ...string) string) {
	t.Helper()
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	return root, func(rows ...string) string {
		document := plan.Plan{Campaign: "lanes", Lane: "master-lead"}
		for _, row := range rows {
			document.Items = append(document.Items, plan.Item{ID: row, Title: "Row " + row, Steps: []plan.Step{{ID: "do", Title: "Do " + row, Verify: "go test ./" + row}}})
		}
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o755))
		testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), document))
		const input = "fixture-input.txt"
		testcheck.WriteTextFile(t, root, input, strings.Join(rows, "\n"))
		gitFixture(t, root, "add", plan.Path, input)
		gitFixture(t, root, "commit", "-q", "-m", "plan of "+strings.Join(rows, ", "))
		return gitFixture(t, root, "rev-parse", "HEAD")
	}
}

// TestAPauseKeepsTheLatestRetestDue holds the re-test to starting when it is asked for, and never under a pause
// (verification/pause-and-batch). It had started after every landing, at each session, prompt and test run by hand, and
// after each measurement, and no pause held it. Two landings under a pause start none and leave the later commit due; an
// ask, a runner's own start and a runner already started are each refused. Resumed, one ask starts one runner, which
// runs the later commit once in the lanes checkout; beside it a second runner runs nothing and an ask starts none. The
// run's own failure is said, and a commit landed while it runs waits for the first ask after the next resume.
func TestAPauseKeepsTheLatestRetestDue(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "closing", "later")
	first, second, third := commitPlan("kept", "later"), commitPlan("kept"), commitPlan("kept", "third")
	trunk := trunkAt(t, root)
	starts := 0
	start := func() error { starts++; return nil }
	ask := func() error { return reviveLanes(t.Context(), trunk, io.Discard, start) }
	land := func(commit string) {
		t.Helper()
		if outcome, err := landNamingDue(trunk, &fakeRowWorld{commit: commit}, "kept/do", ""); err != nil || outcome.Outcome != outcomeReady || !strings.Contains(outcome.Lanes, commit[:12]) {
			t.Fatalf("a landing ended %+v (%v); want it landed and its commit named due", outcome, err)
		}
		if due, _, err := lanesRecords(trunk); err != nil || due.Commit != commit {
			t.Fatalf("after a landing %+v is due (%v), want %.12s", due, err, commit)
		}
	}
	var decision artifact.ID
	decide := func(kind, code, detail string) {
		t.Helper()
		decision = testcheck.Must(plan.RecordStop(t.Context(), plan.ControlEvent{
			Kind: kind, Lane: "master-lead", Worker: "fixture", Worktree: filepath.ToSlash(root), Mode: plan.ExecutionAll,
			ReasonCode: code, Detail: detail, CodeCommit: first, Previous: decision,
		}))(t).ID
	}
	pause := func() { t.Helper(); decide(plan.ControlStop, plan.StopRequested, "the owner pauses the fixture") }
	resume := func() { t.Helper(); decide(plan.ControlResume, plan.ResumeCode, "continue") }
	checkout := testcheck.Must(filepath.Abs(processlock.Lanes.Path(trunk)))(t)
	var ran []string
	runs := func(during func() error) func(string) error {
		return func(at string) error {
			if at != checkout {
				t.Errorf("the lanes ran in %s; want the lanes checkout %s", at, checkout)
			}
			ran = append(ran, gitFixture(t, at, "rev-parse", "HEAD"))
			return during()
		}
	}

	pause()
	land(first)
	land(second)
	askErr, startErr := ask(), startLanesRunner(t.Context(), trunk)
	began := runLanesDue(t.Context(), trunk, io.Discard, runs(func() error { return nil }))
	made := testcheck.Must(filepath.Glob(processlock.LanesRunner.Path(trunk, "*")))(t)
	for name, err := range map[string]error{"an ask": askErr, "a runner's start": startErr, "a started runner": began} {
		if err == nil || !strings.Contains(err.Error(), "the owner pauses the fixture") {
			t.Errorf("under a pause %s answers %v, want the pause", name, err)
		}
	}
	if starts != 0 || len(ran) != 0 || len(made) != 0 {
		t.Fatalf("under a pause %d runners started, the lanes ran at %q and %q were made; want none", starts, ran, made)
	}

	resume()
	testcheck.NoError(t, ask())
	var output bytes.Buffer
	testcheck.NoError(t, runLanesDue(t.Context(), trunk, &output, runs(func() error {
		testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, func(string) error { return errors.New("a second runner ran the lanes") }))
		testcheck.NoError(t, ask())
		land(third)
		pause()
		return errors.New("the cuda lane did not pass")
	})))
	if starts != 1 || !slices.Equal(ran, []string{second}) {
		t.Fatalf("after the resume %d runners started and the lanes ran at %q; want one, at %s alone, the later landing left due", starts, ran, second)
	}
	if said := output.String(); !strings.Contains(said, "did not pass: the cuda lane did not pass") {
		t.Fatalf("the runner said:\n%s\nwant its run's failure", said)
	}

	resume()
	testcheck.NoError(t, ask())
	testcheck.NoError(t, runLanesDue(t.Context(), trunk, &output, runs(func() error { return nil })))
	testcheck.NoError(t, ask())
	if starts != 2 || !slices.Equal(ran, []string{second, third}) {
		t.Fatalf("after the second resume %d runners started in all and the lanes ran at %q; want the one ask's, at %s, and none once it passed", starts, ran, third)
	}
}

// TestLanesYieldToAnExclusiveRestorationTurn checks that cancellation at
// the machine gate leaves the original commit due for exactly one run.
func TestLanesYieldToAnExclusiveRestorationTurn(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("lanes-restore"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	root, commit := closingFixture(t, "")
	commit("kept", "closing")
	trunk := trunkAt(t, root)
	testcheck.Must(lanesAfterLanding(trunk, "closing/do", commit("kept")))(t)
	release := testcheck.Must(processcontrol.HoldResource(quietmachine.ExclusiveGate(quietmachine.Current())))(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	wait := &pushSaid{needle: "the lanes checkout: waiting", act: cancel}
	runs := 0
	run := func(string) error { runs++; return nil }
	err := runLanesDue(ctx, trunk, wait, run)
	testcheck.NoError(t, release())
	if !errors.Is(err, context.Canceled) || runs != 0 {
		t.Fatalf("while restoring, ran %d times: %v, %s", runs, err, wait.said.String())
	}
	testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, run))
	testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, run))
	if runs != 1 {
		t.Fatalf("ran %d times after release, want once", runs)
	}
}

// TestAnInterruptedLanesRunRemainsDue holds runLanesDue to SQA-551: a runner that aborts before reaching a verdict
// leaves the commit due so the next runner executes it again, whereas once a run reaches a verdict it is not rerun.
func TestAnInterruptedLanesRunRemainsDue(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, `{"models": "C:/fixture/models"}`)
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "closing/do", closed))(t)

	// Simulate a runner killed mid-run before returning a verdict.
	var panicked any
	func() {
		defer func() { panicked = recover() }()
		_ = runLanesDue(t.Context(), trunkAt(t, root), io.Discard, func(string) error {
			panic("simulated scope teardown")
		})
	}()
	if panicked == nil {
		t.Fatal("simulated abort did not interrupt runLanesDue")
	}

	// Because the interrupted run reached no verdict, the next runner must run the commit again.
	runs := 0
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), io.Discard, func(string) error {
		runs++
		return nil
	}))
	if runs != 1 {
		t.Fatalf("next runner ran %d times after interrupted run; want 1", runs)
	}

	// Once a verdict is recorded, a subsequent runner does nothing for the same commit.
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), io.Discard, func(string) error {
		runs++
		return nil
	}))
	if runs != 1 {
		t.Fatalf("runner reran commit %d times after verdict; want 1 total", runs)
	}
}

// Two waiters see the same release while the first start has yet to
// create its runner directory. Only that start can hand off the work.
func TestDueLanesResumeOnceOnRelease(t *testing.T) {
	t.Parallel()
	if err := run([]string{"-after-release"}); err == nil || !strings.Contains(err.Error(), "-lanes-revive") {
		t.Fatalf("release without an explicit revive returned %v", err)
	}
	root, commit := closingFixture(t, "")
	trunk := trunkAt(t, root)
	first, latest := commit("first"), commit("latest")
	testcheck.Must(lanesAfterLanding(trunk, "first/do", first))(t)
	var starts, runs int
	duplicate := func() error { starts++; return nil }
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := reviveLanes(ctx, trunk, io.Discard, duplicate); !errors.Is(err, context.Canceled) {
		t.Errorf("interrupted request returned %v", err)
	}
	testcheck.Must(lanesAfterLanding(trunk, "latest/do", latest))(t)
	var output bytes.Buffer
	testcheck.NoError(t, reviveLanes(t.Context(), trunk, &output, func() error {
		starts++
		testcheck.NoError(t, reviveLanes(t.Context(), trunk, io.Discard, duplicate))
		// The reservation leaves the lanes available to foreground work.
		testcheck.NoError(t, holdingTheLanes(t.Context(), trunk, io.Discard, func() error { return nil }))
		return runLanesDue(t.Context(), trunk, io.Discard, func(at string) error {
			runs++
			if got := gitFixture(t, at, "rev-parse", "HEAD"); got != latest {
				t.Fatalf("ran %s, want %s", got, latest)
			}
			return nil
		})
	}))
	testcheck.NoError(t, reviveLanes(t.Context(), trunk, io.Discard, duplicate))
	if starts != 1 || runs != 1 || !strings.Contains(output.String(), latest[:12]) {
		t.Fatalf("got %d starts, %d runs, %q, want just the latest once", starts, runs, output.String())
	}
}

// TestADeadLanesRunIsRevivedOnce holds reviveLanes to SQA-926: a runner ended before its verdict, by the machine's stop
// or a kill, leaves its commit due until the re-test is asked for again. Asked while the commit
// is due with no runner left, reviveLanes starts one a call. It starts none while a process holds the lanes;
// none while a runner is being started, which holds its own directory's lock from the
// directory's making; and none once the commit has its verdict.
func TestADeadLanesRunIsRevivedOnce(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, `{"models": "C:/fixture/models"}`)
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	trunk := trunkAt(t, root)
	revived := func() (starts int) {
		t.Helper()
		testcheck.NoError(t, reviveLanes(t.Context(), trunk, io.Discard, func() error { starts++; return nil }))
		return starts
	}
	if starts := revived(); starts != 0 {
		t.Fatalf("a runner was started %d times where no commit is due; want none", starts)
	}
	testcheck.Must(lanesAfterLanding(trunk, "closing/do", closed))(t)
	var panicked any
	func() {
		defer func() { panicked = recover() }()
		_ = runLanesDue(t.Context(), trunk, io.Discard, func(string) error { panic("the runner is killed") })
	}()
	if panicked == nil {
		t.Fatal("the fixture's runner was not ended before its verdict")
	}
	lanes := testcheck.Must(processlock.Acquire(processlock.LanesLock.Path(trunk), clioptions.PrivateFileMode))(t)
	if starts := revived(); starts != 0 {
		t.Fatalf("a runner was started %d times while a process holds the lanes; want none", starts)
	}
	testcheck.NoError(t, lanes.Close())
	starting := testcheck.Must(processlock.LanesRunner.Place(trunk, "starting"))(t)
	testcheck.NoError(t, os.MkdirAll(starting, 0o755))
	begun := testcheck.Must(processlock.AcquireFresh(filepath.Join(starting, runnerLock), clioptions.PrivateFileMode))(t)
	if starts := revived(); starts != 0 {
		t.Fatalf("a runner was started %d times while another is being started; want none", starts)
	}
	testcheck.NoError(t, begun.Close())
	if starts := revived(); starts != 1 {
		t.Fatalf("the commit a killed runner left due was given %d runners; want one", starts)
	}
	runs := 0
	testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, func(string) error { runs++; return nil }))
	if starts := revived(); runs != 1 || starts != 0 {
		t.Fatalf("the commit ran %d times, and with its verdict a runner was started %d times; want one run and no start", runs, starts)
	}
}

// handoffRunner is the program a fixture trunk's runner is built from: started, it waits while the test holds its
// gate, then says whether its own program still stands and what git rev-parse HEAD says in its checkout, as the
// lanes runner's first command asks git through processcontrol, which stats
// the running program before each command.
const handoffRunner = `package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

func main() {
	self, err := os.Executable()
	if err != nil {
		panic(err)
	}
	gate, err := os.OpenFile(filepath.Join(".overgo-runtime", "fixture-gate.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		panic(err)
	}
	if err := syscall.Flock(int(gate.Fd()), syscall.LOCK_SH); err != nil {
		panic(err)
	}
	said := "runs"
	if _, err := os.Stat(self); err != nil {
		said = "lost its program: " + err.Error()
	}
	head, err := exec.Command("git", "rev-parse", "HEAD").Output()
	if err != nil {
		said += "; git rev-parse failed: " + err.Error()
	}
	said += "; git rev-parse says " + string(head)
	if err := os.WriteFile(filepath.Join(".overgo-runtime", "said-"+filepath.Base(filepath.Dir(self))), []byte(said), 0o600); err != nil {
		panic(err)
	}
}
`

// TestTheLanesRunnerSurvivesItsOwnHandoff holds each lanes runner's directory to the runner while it runs
// (retest-progress/affected): a start had removed every runner's directory, the running runner's own among them, and its
// successor's build failed at git rev-parse, processcontrol finding the program it ran gone. Two starts of a fixture
// trunk's runner, the second while the first runs, as two asks overlap, each
// leave the other's runner its program: each runner holds its directory from its start, though the start that made it
// let it go, and each runs and asks git once the test lets them. A start whose context ended starts no runner. The
// directory of a runner that ended, of the canceled start and of each ended runner are removed by the next start; one
// whose lock another process holds, and one with no lock, a runner built before runners held their directories, stay.
func TestTheLanesRunnerSurvivesItsOwnHandoff(t *testing.T) {
	// Serial: a runner's start reads the data root, where it keeps its temporary folder, from this process's environment.
	t.Setenv(dataroot.Env, t.TempDir())
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/loop/main.go", handoffRunner)
	gitFixture(t, root, "init", "-q", "-b", "master")
	gitFixture(t, root, "add", ".")
	gitFixture(t, root, "commit", "-q", "-m", "a runner")
	head := gitFixture(t, root, "rev-parse", "HEAD")
	trunk := trunkAt(t, root)
	state := filepath.Join(root, processlock.StateDirectory)
	testcheck.NoError(t, os.MkdirAll(state, 0o700))
	// lock is the file a runner's directory is held by (runnerLock), spelled out so the test reads the trunk's code too.
	lock := func(directory string) string { return filepath.Join(directory, "runner.lock") }
	held := func(directory string) bool {
		taken, err := processlock.Acquire(lock(directory), 0o600)
		if err == nil {
			testcheck.NoError(t, taken.Close())
		}
		return errors.Is(err, processlock.ErrBusy)
	}
	stands := func(directory string) bool {
		_, err := os.Stat(directory)
		return err == nil
	}
	ended, unlocked, busy := filepath.Join(state, processlock.LanesRunner.Name("ended")), filepath.Join(state, processlock.LanesRunner.Name("unlocked")), filepath.Join(state, processlock.LanesRunner.Name("busy"))
	for _, directory := range []string{ended, unlocked, busy} {
		testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	}
	testcheck.WriteTextFile(t, ended, "runner.lock", "")
	holder := testcheck.Must(processlock.Acquire(lock(busy), 0o600))(t)
	defer func() { testcheck.NoError(t, holder.Close()) }()
	gate := testcheck.Must(processlock.Acquire(filepath.Join(state, "fixture-gate.lock"), 0o600))(t)
	known := []string{ended, unlocked, busy}
	started := func(ctx context.Context) (string, error) {
		err := startLanesRunner(ctx, trunk)
		made := testcheck.Must(filepath.Glob(filepath.Join(state, processlock.LanesRunner.Name("*"))))(t)
		made = slices.DeleteFunc(made, func(directory string) bool { return slices.Contains(known, directory) })
		if len(made) != 1 {
			listed, _ := os.ReadDir(state)
			for _, entry := range listed {
				t.Logf("state holds %s", entry.Name())
			}
			log, _ := os.ReadFile(processlock.LanesLog.Path(trunk))
			t.Fatalf("a start made the runners' directories %v; want one (%v)\n%s", made, err, log)
		}
		known = append(known, made[0])
		return made[0], err
	}
	waited := func(directory string) string {
		ran := testcheck.Must(processlock.AcquireContext(t.Context(), lock(directory), 0o600))(t)
		testcheck.NoError(t, ran.Close())
		said, err := os.ReadFile(filepath.Join(state, "said-"+filepath.Base(directory)))
		if err != nil {
			return err.Error()
		}
		return string(said)
	}

	first := testcheck.Must(started(t.Context()))(t)
	if !held(first) {
		t.Errorf("the runner started in %s does not hold its directory once its start let it go", first)
	}
	second := testcheck.Must(started(t.Context()))(t)
	if !stands(first) || !held(first) || !held(second) {
		t.Errorf("a start beside a running runner left its directory standing %t, held %t, and holds its own runner's %t; want both held", stands(first), held(first), held(second))
	}
	canceled, stop := context.WithCancel(t.Context())
	stop()
	abandoned, err := started(canceled)
	if err == nil || stands(filepath.Join(abandoned, "loop")) || held(abandoned) {
		t.Errorf("a start whose context ended returned %v and left %s holding a runner; want why, and no runner", err, abandoned)
	}
	if stands(ended) || !stands(unlocked) || !stands(busy) {
		t.Errorf("the starts left the ended runner's directory %t, the unlocked one %t and the busy one %t; want the ended one removed, the others kept", stands(ended), stands(unlocked), stands(busy))
	}

	testcheck.NoError(t, gate.Close())
	for _, directory := range []string{first, second} {
		if said := waited(directory); said != "runs; git rev-parse says "+head+"\n" {
			t.Errorf("the runner in %s said %q once let go; want its program standing and git answering %s", directory, said, head)
		}
	}
	last := testcheck.Must(started(t.Context()))(t)
	if stands(first) || stands(second) || stands(abandoned) || !stands(unlocked) || !stands(busy) {
		t.Errorf("a start after the runners ended left their directories %t, %t and the canceled start's %t; want them removed, the unlocked and busy ones kept", stands(first), stands(second), stands(abandoned))
	}
	if said := waited(last); !strings.HasPrefix(said, "runs;") {
		t.Errorf("the runner started after the others ended said %q", said)
	}
}

// TestStartLanesRunnerAndToolBuildsWait holds the builds the loop starts to the machine's shared side (SQA-830): with
// the machine's turn asked for alone, as a timed measurement asks for it, a lanes runner's start (buildChecker, which
// builds the gate too) and a run's validate (lanerunner.Builds) wait for the ask before any go runs, saying so on standard
// error, and build once it is let go. A runner's successor and its validate built beside Wan's rerun 363e5eb0 as a
// models lane yielded, whose first two trials ran beside their link and go.
func TestStartLanesRunnerAndToolBuildsWait(t *testing.T) {
	// The builds report their waits on this process's standard error.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("lanes-quiet"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	t.Setenv(dataroot.Env, t.TempDir())
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "cmd/loop/main.go", "package main\n\nfunc main() {}\n")
	gitFixture(t, root, "init", "-q", "-b", "master")
	gitFixture(t, root, "add", ".")
	gitFixture(t, root, "commit", "-q", "-m", "a runner")
	trunk := trunkAt(t, root)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))

	read, write, err := os.Pipe()
	testcheck.NoError(t, err)
	stderr := os.Stderr
	os.Stderr = write
	var mu sync.Mutex
	var said strings.Builder
	var asked func() error
	var released error
	copied := make(chan struct{})
	go func() {
		defer close(copied)
		lines := bufio.NewScanner(read)
		for lines.Scan() {
			mu.Lock()
			said.WriteString(lines.Text() + "\n")
			if strings.Contains(lines.Text(), "waiting for a timed measurement") && asked != nil {
				released, asked = asked(), nil
			}
			mu.Unlock()
		}
	}()
	var restored sync.Once
	restore := func() {
		restored.Do(func() {
			os.Stderr = stderr
			testcheck.NoError(t, write.Close())
			<-copied
			testcheck.NoError(t, read.Close())
		})
	}
	t.Cleanup(restore)
	// built asks for the machine alone, as a timed measurement does (its turn gate, named as quietmachine names it), runs
	// build, and answers what build answered and whether the ask was let go while build waited, saying so.
	built := func(build func() error) (error, bool) {
		hold := testcheck.Must(processcontrol.HoldResource(quietmachine.ExclusiveGate(quietmachine.Current())))(t)
		mu.Lock()
		asked, released = hold, nil
		mu.Unlock()
		err := build()
		mu.Lock()
		defer mu.Unlock()
		waited := asked == nil
		if !waited {
			released, asked = asked(), nil
		}
		testcheck.NoError(t, released)
		return err, waited
	}

	if err, waited := built(func() error { return startLanesRunner(t.Context(), trunk) }); err != nil || !waited {
		restore()
		t.Errorf("a lanes runner's start beside a timed measurement's ask = %v, having waited for it %t; want it to wait, saying so, then start the runner:\n%s", err, waited, said.String())
	}
	builds := &lanerunner.Builds{}
	err, waited := built(func() error {
		_, err := builds.Binary(t.Context(), root, os.Environ())
		return err
	})
	testcheck.NoError(t, builds.Remove())
	// The fixture holds none of the inference surface, so the identities the build links refuse once the build runs.
	if !waited || err == nil || !strings.Contains(err.Error(), "inference surface") {
		restore()
		t.Errorf("validate's build beside a timed measurement's ask = %v, having waited for it %t; want it to wait, saying so, then count the checkout's identities:\n%s", err, waited, said.String())
	}
}
