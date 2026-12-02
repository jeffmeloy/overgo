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

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/loop"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

const limitTestSleepEnv = "OVERGO_UNATTENDED_LIMIT_TEST_SLEEP"

// measurePhases runs measurePhasesLimited with no phase limit for tests that
// exercise phase resume/credit logic without configuring a duration flag.
func measurePhases(statePath, key string, report io.Writer, published func() error, run *runRecorder, validate func(environment []string, arguments ...string) error) error {
	return measurePhasesLimited(statePath, key, report, published, run, loopWorktree, 0, func(_ context.Context, environment []string, arguments ...string) error {
		return validate(environment, arguments...)
	})
}

// TestAnUnattendedStepEndsAtItsFlagsLimit verifies that an unattended step,
// lane, or cycle phase imposes no clock by default (zero), ends promptly at
// its driver flag's limit when set, records each ended attempt as an external
// refusal with its stage, and that the Colab launcher scripts set the limits.
func TestAnUnattendedStepEndsAtItsFlagsLimit(t *testing.T) {
	if os.Getenv(limitTestSleepEnv) == "1" {
		select {}
	}

	// 1. Default zero imposes no deadline and records no refusal.
	t.Run("zero-default-has-no-limit", func(t *testing.T) {
		ctx, cancel := limitContext(t.Context(), 0, "step", "step")
		defer cancel()
		if _, hasDeadline := ctx.Deadline(); hasDeadline {
			t.Fatalf("limitContext with 0 set a deadline; want no clock by default")
		}
		root := t.TempDir()
		testcheck.NoError(t, runLimited(t.Context(), root, "row/do", "step", "step", 0, func(ctx context.Context) error {
			if _, hasDeadline := ctx.Deadline(); hasDeadline {
				t.Errorf("runLimited with 0 set a deadline")
			}
			return nil
		}))
		refusals := testcheck.Must(landing.ReadRefusals(root))(t)
		if len(refusals) != 0 {
			t.Fatalf("refusals with 0 limit = %+v; want none", refusals)
		}
	})

	// 2. Negative flags are refused; lanesRunnerArgs forwards -lane-limit.
	t.Run("flags-and-runner-args", func(t *testing.T) {
		for _, flagName := range []string{"-step-limit", "-lane-limit", "-phase-limit"} {
			err := run([]string{flagName, "-1s"})
			if err == nil || !strings.Contains(err.Error(), "must not be negative") {
				t.Fatalf("run(%s -1s) = %v; want negative-limit refusal", flagName, err)
			}
		}
		if got := lanesRunnerArgs(0); !slices.Equal(got, []string{"-lanes-due"}) {
			t.Fatalf("lanesRunnerArgs(0) = %v; want [-lanes-due]", got)
		}
		if got := lanesRunnerArgs(45 * time.Minute); !slices.Equal(got, []string{"-lanes-due", "-lane-limit", "45m0s"}) {
			t.Fatalf("lanesRunnerArgs(45m) = %v; want [-lanes-due -lane-limit 45m0s]", got)
		}
	})

	// 3. A hung unattended worker step ends at -step-limit and records an external refusal with stage "step".
	t.Run("step-limit-ends-hung-worker", func(t *testing.T) {
		root := t.TempDir()
		self := testcheck.Must(os.Executable())(t)
		t.Setenv(limitTestSleepEnv, "1")
		world := &execWorld{
			root:   root,
			limits: unattendedLimits{Step: 200 * time.Millisecond},
			config: config{
				Name:   "test-worker",
				Worker: []string{self, "-test.run=^TestAnUnattendedStepEndsAtItsFlagsLimit$"},
			},
		}
		started := time.Now()
		_, err := world.RunWorker(loop.Step{Item: "demo", ID: "do"}, "prompt", "")
		elapsed := time.Since(started)
		if err != nil {
			t.Fatalf("RunWorker returned error on step limit: %v; want clean exit so driver handles attempt", err)
		}
		if elapsed > 10*time.Second {
			t.Fatalf("RunWorker took %s with 200ms limit; hung worker was not ended", elapsed)
		}
		refusals := testcheck.Must(landing.ReadRefusals(root))(t)
		if len(refusals) != 1 {
			t.Fatalf("refusals = %+v; want 1 external step-limit refusal", refusals)
		}
		if refusals[0].Reference != "demo/do" || refusals[0].Class != "step" || refusals[0].External == "" || !slices.Equal(refusals[0].By, []string{"step"}) {
			t.Fatalf("step limit refusal = %+v; want reference demo/do, class step, external non-empty", refusals[0])
		}
	})

	// 4. A hung lane ends at -lane-limit, records an external refusal with stage "lanes", and leaves the commit due.
	t.Run("lane-limit-ends-hung-lane-and-keeps-due", func(t *testing.T) {
		root, commitPlan := closingFixture(t, `{"models": "/tmp/fixture"}`)
		commitPlan("kept", "closing")
		closed := commitPlan("kept")
		testcheck.Must(lanesOnClose(root, "closing/do", closed, func() error { return nil }))(t)

		var out bytes.Buffer
		testcheck.NoError(t, runLanesDue(root, &out, func(string) error {
			return runLimited(t.Context(), root, "lanes-due", "lane", "lanes", 150*time.Millisecond, func(ctx context.Context) error {
				<-ctx.Done()
				return ctx.Err()
			})
		}, func() error { return nil }))

		refusals := testcheck.Must(landing.ReadRefusals(root))(t)
		if len(refusals) != 1 || refusals[0].Class != "lanes" || refusals[0].External == "" {
			t.Fatalf("lane limit refusals = %+v; want 1 external lanes refusal", refusals)
		}
		due, completed, err := lanesRecords(filepath.Join(root, processlock.StateDirectory))
		if err != nil || due.Commit != closed || completed.Commit == closed {
			t.Fatalf("lanesRecords after limit = due:%s completed:%s err:%v; want commit still due", due.Commit, completed.Commit, err)
		}
	})

	// 5. A hung cycle phase ends at -phase-limit, records an external refusal with its phase stage, and is not credited.
	t.Run("phase-limit-ends-hung-phase", func(t *testing.T) {
		root := t.TempDir()
		statePath := filepath.Join(root, cycleStateFile)
		err := measurePhasesLimited(statePath, "commit|store|obligations", io.Discard, nil, nil, root, 150*time.Millisecond, func(ctx context.Context, _ []string, args ...string) error {
			if slices.Contains(args, "-lanes") {
				<-ctx.Done()
				return ctx.Err()
			}
			return nil
		})
		if err == nil || !errors.Is(err, errLimitReached) {
			t.Fatalf("measurePhasesLimited = %v; want errLimitReached", err)
		}
		refusals := testcheck.Must(landing.ReadRefusals(root))(t)
		if len(refusals) != 1 || refusals[0].Reference != "cycle/lanes" || refusals[0].Class != "lanes" || refusals[0].External == "" {
			t.Fatalf("phase limit refusals = %+v; want 1 external refusal for cycle/lanes", refusals)
		}
		var state cycleState
		if decodeErr := jsonfile.DecodeStrict(statePath, &state); decodeErr == nil && state.Lanes {
			t.Fatalf("limit-ended lanes phase was credited in cycle_state.json")
		}
	})

	// 6. Colab notebook states the unattended limit flags once and runs -init;
	// bootstrap.sh and README clone the remote default branch without duplicating limits (SQA-568, SQA-575).
	t.Run("colab-launcher-sets-limits", func(t *testing.T) {
		repoRoot := filepath.Join("..", "..")
		notebook := string(testcheck.Must(os.ReadFile(filepath.Join(repoRoot, "colab", "overgo_colab.ipynb")))(t))
		for _, want := range []string{"-step-limit", "-lane-limit", "-phase-limit", "overgo-loop", "-init", "user.name", "user.email"} {
			if !strings.Contains(notebook, want) {
				t.Errorf("colab/overgo_colab.ipynb missing %q for unattended Colab runs", want)
			}
		}
		for _, stale := range []string{"linux-colab", "REPO_BRANCH"} {
			if strings.Contains(notebook, stale) {
				t.Errorf("colab/overgo_colab.ipynb still references %q; want default-branch clone", stale)
			}
		}
		bootstrap := string(testcheck.Must(os.ReadFile(filepath.Join(repoRoot, "colab", "bootstrap.sh")))(t))
		for _, unwanted := range []string{"OVERGO_COLAB_STEP_LIMIT", "-step-limit", "linux-colab", "REPO_BRANCH"} {
			if strings.Contains(bootstrap, unwanted) {
				t.Errorf("colab/bootstrap.sh still contains %q; limits live once in the notebook and clone uses remote default branch", unwanted)
			}
		}
		readme := string(testcheck.Must(os.ReadFile(filepath.Join(repoRoot, "colab", "README.md")))(t))
		if strings.Contains(readme, "linux-colab") {
			t.Errorf("colab/README.md still references linux-colab; want remote default branch")
		}
	})
}
