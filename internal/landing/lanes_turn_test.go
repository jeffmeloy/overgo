package landing

import (
	"bufio"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestTheLanesGiveTheirTurnToAReadyCommit holds a run of the cycle's lanes to taking turns with a commit (lanes-turns):
// a commit's tests that come to the test turn while a lane's package runs take it as the package ends, before the
// lane's next package, and the models lane runs its packages one by one, each alone with the lane's flags and tags.
// Beside the models lane as one run, a commit was refused for memory and its lanes waited the lane's hours.
func TestTheLanesGiveTheirTurnToAReadyCommit(t *testing.T) {
	// Serial: it names the test turn the lanes and the commits take.
	turn := testTurn
	testTurn = func() string { return "overgo-test-lanes-turns" }
	t.Cleanup(func() { testTurn = turn })
	commit := exec.Command(os.Args[0], "-test.run=^TestLaneTurnHolder$")
	commit.Env = append(os.Environ(), laneTurnHolderEnvironment+"="+testTurn())
	input := testcheck.Must(commit.StdinPipe())(t)
	output := testcheck.Must(commit.StdoutPipe())(t)
	var tookIt atomic.Bool
	ended := make(chan error, 1)
	steps := []func() error{
		func() error {
			// The commit comes to the turn while the lane's first package holds it.
			if err := commit.Start(); err != nil {
				return err
			}
			go func() {
				lines := bufio.NewScanner(output)
				for lines.Scan() {
					if lines.Text() == "taken" {
						tookIt.Store(true)
						_ = input.Close()
					}
				}
				ended <- commit.Wait()
			}()
			for {
				waited, err := processcontrol.TurnWaited()
				if err != nil || waited {
					return err
				}
				select {
				case err := <-ended:
					return errors.Join(errors.New("the commit ended before it waited for the turn"), err)
				default:
					runtime.Gosched()
				}
			}
		},
		func() error {
			if !tookIt.Load() {
				return errors.New("the lane's next package took the turn before the commit waiting for it")
			}
			return nil
		},
	}
	testcheck.NoError(t, holdTurnEach(testTurn(), "a fixture lane", func(work func() error) error { return work() }, steps))
	testcheck.NoError(t, <-ended)

	fixture := t.TempDir()
	for _, rel := range []string{"internal/alpha/alpha_model_test.go", "internal/beta/beta_model_test.go"} {
		full := filepath.Join(fixture, filepath.FromSlash(rel))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
		testcheck.NoError(t, os.WriteFile(full, []byte("//go:build modeltest\n\npackage fixture\n\nimport \"testing\"\n\nfunc TestModel(t *testing.T) {}\n"), 0o644))
	}
	modelPackagesRunAlone(t, testcheck.Must(RetestLanes(fixture, fixture))(t), testcheck.Must(modelsLanePackages(fixture))(t))
}

// TestALanesPackageWaitingForTheCardHoldsNoTestTurn holds a lanes package on the card to taking the card's turn before
// the test turn (lanes-card-order): while it waits for the card, a commit coming to the test turn takes it at once,
// and the package runs once it holds both. A package that took the test turn first and then waited 20 min 47 s for the
// card held a commit's tests, which do not use the card, the whole of it.
func TestALanesPackageWaitingForTheCardHoldsNoTestTurn(t *testing.T) {
	// Serial: it names the test turn the lanes and the commits take.
	turn := testTurn
	testTurn = func() string { return "overgo-test-lanes-card-order" }
	t.Cleanup(func() { testTurn = turn })
	waitingForTheCard := func(work func() error) error {
		commit := exec.Command(os.Args[0], "-test.run=^TestLaneTurnHolder$")
		// A commit's tests are no process of the lanes', so they hold none of the turns the lanes hold (TurnEnvironment).
		commit.Env = append(slices.DeleteFunc(os.Environ(), func(setting string) bool {
			return strings.HasPrefix(setting, processcontrol.TurnEnvironment+"=")
		}), laneTurnHolderEnvironment+"="+testTurn())
		input := testcheck.Must(commit.StdinPipe())(t)
		output := testcheck.Must(commit.StdoutPipe())(t)
		testcheck.NoError(t, commit.Start())
		said := bufio.NewScanner(output)
		taken := said.Scan() && said.Text() == "taken"
		if !taken {
			t.Errorf("a commit coming to the test turn while a lanes package waited for the card said %q; want the turn taken at once", said.Text())
			testcheck.NoError(t, commit.Process.Kill())
		}
		closed, ended := input.Close(), commit.Wait()
		if taken {
			testcheck.NoError(t, errors.Join(closed, ended))
		}
		return work()
	}
	ran := false
	testcheck.NoError(t, holdTurnEach(testTurn(), "a fixture lane", waitingForTheCard, []func() error{func() error { ran = true; return nil }}))
	if !ran {
		t.Error("the package did not run once it held the card and the test turn")
	}
}

type funcWriter func([]byte) (int, error)

func (f funcWriter) Write(p []byte) (int, error) { return f(p) }

// TestTestInTurnRecordsWaitInSpentTurn verifies that testInTurn attributes time
// spent waiting on overgo-test-turn to spent.Turn (SQA-586).
func TestTestInTurnRecordsWaitInSpentTurn(t *testing.T) {
	// Serial: it names the test turn testInTurn takes.
	turn := testTurn
	testTurn = func() string { return "overgo-test-in-turn-wait" }
	t.Cleanup(func() { testTurn = turn })

	holder := exec.Command(os.Args[0], "-test.run=^TestLaneTurnHolder$")
	holder.Env = append(slices.DeleteFunc(os.Environ(), func(setting string) bool {
		return strings.HasPrefix(setting, processcontrol.TurnEnvironment+"=")
	}), laneTurnHolderEnvironment+"="+testTurn())
	input := testcheck.Must(holder.StdinPipe())(t)
	output := testcheck.Must(holder.StdoutPipe())(t)
	testcheck.NoError(t, holder.Start())
	said := bufio.NewScanner(output)
	if !said.Scan() || said.Text() != "taken" {
		_ = holder.Process.Kill()
		t.Fatalf("holder said %q, want taken", said.Text())
	}

	var released atomic.Bool
	releaseCh := make(chan error, 1)
	logWriter := funcWriter(func(p []byte) (int, error) {
		if strings.Contains(string(p), "waits for the turn") && released.CompareAndSwap(false, true) {
			go func() {
				// Spawn a no-op test binary to let measurable wait time elapse without a fixed timer.
				_ = exec.Command(os.Args[0], "-test.run=^$").Run()
				_ = input.Close()
				releaseCh <- holder.Wait()
			}()
		}
		return len(p), nil
	})

	l := &landing{Options: Options{Repo: t.TempDir(), Ref: "row/do", Log: logWriter}}
	_ = l.testInTurn(t.Context())
	if !released.Load() {
		_ = input.Close()
		_ = holder.Wait()
		t.Fatal("testInTurn did not wait on the held test turn")
	}
	testcheck.NoError(t, <-releaseCh)
	if l.spent.Turn <= 0 {
		t.Fatalf("testInTurn recorded spent.Turn=%s after waiting on held turn; want > 0", l.spent.Turn)
	}
}

// modelPackagesRunAlone holds the re-test's model lanes, on the card and on the host, to running every package with a
// test file behind CycleTags, each alone, with the lanes' flags and tags.
func modelPackagesRunAlone(t *testing.T, cycle []CycleLane, packages []string) {
	t.Helper()
	ran := map[string][]string{}
	for _, lane := range cycle {
		if lane.Name != "models" && lane.Name != "models-host" {
			continue
		}
		for _, pkg := range lane.Packages {
			ran[pkg] = lane.Run(pkg, "")
		}
	}
	if len(packages) == 0 || len(ran) != len(packages) {
		t.Fatalf("the model lanes run %d packages one by one; want the %d with tagged tests", len(ran), len(packages))
	}
	for _, pkg := range packages {
		arguments := ran[pkg]
		if len(arguments) == 0 || arguments[0] != "test" || !slices.Contains(arguments, CycleTags) || !slices.Contains(arguments, "-count=1") ||
			slices.ContainsFunc(packages, func(other string) bool { return other != pkg && slices.Contains(arguments, other) }) {
			t.Errorf("the model lanes run %s as %q; want it alone with the lanes' flags and tags", pkg, arguments)
		}
	}
}
