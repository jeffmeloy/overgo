//go:build modeltest

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// TestTrainingCommandRunsAWorkbenchRewardRun holds a reward run a workbench
// starts to running in the training command, a second process, through the
// command's own flags. The child is this test binary run as the command, its
// device trainer a stand-in that steps on no gradient; the store is one this
// process holds open, as a server does.
//
// The run's step comes back to the starter's observer when the child has
// ended, the checkpoint it published loads, the child's output reaches the
// starter's progress, and the store, read afresh, holds a succeeded training
// session under the recipe that this process did not record. A second run
// that names both the model and the checkpoint to resume continues from that
// checkpoint for the steps it asked for, and with no observer its steps are
// in the result.
//
// A run under a recipe the store does not hold comes back with the command's
// status and the command's own refusal, and not with the rest of what the
// child printed. A child that prints a line and ends with a status, writing
// no error of its own, comes back with that status and that line. A child
// that ends well and hands back no steps comes back as a training command of
// another build, and one that hands back steps and publishes no checkpoint as
// the checkpoint that is not there. A command that finds the store's writer
// lock held by another process waits for it and then runs, where one that
// opened the store without waiting would have ended at once. A run whose
// context ends while the child runs comes back as the context's error, so it
// is recorded cancelled. And no run leaves its scratch directory behind.
func TestTrainingCommandRunsAWorkbenchRewardRun(t *testing.T) {
	ctx := t.Context()
	// The starter's scratch, and each child's temporary directory with it, is
	// the folder this test's temporary directories are made in, so that what a
	// run leaves there can be seen by its name, and the data roots the fixtures
	// below make there, which each child is handed as its live root, lie under
	// the child's temporary directory, where dataroot's guard takes them for the
	// fixtures they are (dataroot.reach): a root made beside the scratch, not
	// under it, read as the live root, and the child's store was withheld.
	scratch := filepath.Dir(t.TempDir())
	for _, variable := range []string{"TMP", "TMPDIR"} {
		t.Setenv(variable, scratch)
	}
	fixture := newRewardCommandFixture(t)
	t.Setenv(commandChildEnvironment, childStandIn)
	if before := fixture.sessions(t); len(before) != 0 {
		t.Fatalf("the fixture's store holds %d training sessions before any run", len(before))
	}

	var observed []trainingprogram.GRPOObservation
	var printed bytes.Buffer
	first := fixture.request("first")
	first.ObserveGRPO = func(step trainingprogram.GRPOObservation) { observed = append(observed, step) }
	first.Progress = &printed
	result := testcheck.Must(trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, first))(t)
	if len(observed) != 1 || observed[0].Step != 1 || observed[0].Loss != standInLoss || !observed[0].Valid() || len(result.GRPO) != 0 {
		t.Fatalf("the run handed its observer %+v and returned %+v; want the one step the child took, handed to the observer alone", observed, result.GRPO)
	}
	if loaded, err := trainingprogram.LoadCheckpoint(first.OutputDirectory); err != nil || loaded.ID() != result.Checkpoint.ID() || result.Checkpoint.Optimizer.Step != 1 {
		t.Fatalf("the run returned checkpoint %s at step %d and %s holds %s (%v); want the checkpoint the child published after one step",
			result.Checkpoint.ID(), result.Checkpoint.Optimizer.Step, first.OutputDirectory, loaded.ID(), err)
	}
	if published, base := modelWeights(t, first.OutputDirectory), modelWeights(t, fixture.model); len(published) == 0 || len(published) != len(base) {
		t.Fatalf("the model the run published holds %d tensors and the one it began at %d; want a model of the same tensors", len(published), len(base))
	}
	if !strings.Contains(printed.String(), "checkpoint="+result.Checkpoint.ID().String()) {
		t.Fatalf("the starter's progress received %q; want what the child printed, its checkpoint among it", printed.String())
	}
	if sessions := fixture.sessions(t); len(sessions) != 1 || sessions[0].Outcome != runrecord.OutcomeSucceeded {
		t.Fatalf("after the run the store holds the training sessions %+v; want the one succeeded session the child recorded", sessions)
	}

	// Two steps, where the dataset's one group would make one step of a run
	// that named no count.
	second := fixture.request("second")
	second.ResumeDirectory, second.Steps = first.OutputDirectory, 2
	resumed, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, second)
	if err != nil || len(resumed.GRPO) != 2 || resumed.GRPO[0].Step != 2 || resumed.Checkpoint.Optimizer.Step != 3 {
		t.Fatalf("a run of two steps naming the model and the checkpoint to resume = steps %+v, checkpoint step %d (%v); want it to continue with steps 2 and 3",
			resumed.GRPO, resumed.Checkpoint.Optimizer.Step, err)
	}

	unpublished := fixture.request("unpublished")
	unpublished.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "a recipe the store does not hold")
	if _, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, unpublished); err == nil ||
		!strings.Contains(err.Error(), "ended with status 1") || !strings.Contains(err.Error(), "not a published training recipe") || strings.Contains(err.Error(), childStartedLine) {
		t.Fatalf("a run under a recipe the store does not hold = %v; want the command's status and its own refusal, without the rest of what it printed", err)
	}

	t.Setenv(commandChildEnvironment, childFails)
	want := fmt.Sprintf("training workflow: the training command ended with status %d: %s", childFailureStatus, childFailureLine)
	if _, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, fixture.request("failed")); err == nil || !strings.HasPrefix(err.Error(), want) {
		t.Fatalf("a child that printed a line and ended with a status = %v; want %q, and after it whatever else the child printed", err, want)
	}

	t.Setenv(commandChildEnvironment, childOfAnotherBuild)
	if _, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, fixture.request("silent")); err == nil || !strings.Contains(err.Error(), "training command of another build") {
		t.Fatalf("a child that ended well and handed back no steps = %v; want it named a training command of another build", err)
	}

	t.Setenv(commandChildEnvironment, childStepsOnly)
	if _, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, fixture.request("old-handoff")); err == nil || !strings.Contains(err.Error(), "training command of another build") {
		t.Fatalf("a child that returned the old steps array without its reward trace = %v", err)
	}

	t.Setenv(commandChildEnvironment, childLeavesNoCheckpoint)
	if _, err := trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, fixture.request("unpublished-output")); !errors.Is(err, os.ErrNotExist) || strings.Contains(err.Error(), "another build") {
		t.Fatalf("a child that handed back steps and published no checkpoint = %v; want the checkpoint that is not there", err)
	}

	// The store's writer lock is held, as by a process in the middle of a
	// commit, until the child says it is waiting for it.
	t.Setenv(commandChildEnvironment, childAnnouncesStoreWait)
	held := testcheck.Must(processlock.AcquireContext(ctx, fixture.storePath+".lock", clioptions.PrivateFileMode))(t)
	waiting := processcontrol.WatchLine(nil, storeWaitLine)
	ended, released := make(chan struct{}), make(chan error, 1)
	go func() {
		select {
		case <-waiting.Line():
		case <-ended:
		}
		released <- held.Close()
	}()
	waited := fixture.request("waited")
	waited.Progress = waiting
	_, err = trainingworkflow.ExecuteInCommand(ctx, os.Args[0], fixture.storePath, waited)
	close(ended)
	if releaseErr := <-released; err != nil || releaseErr != nil {
		t.Fatalf("a command started while another process held the store's writer lock = %v (releasing the lock: %v); want it to wait for the lock and then run", err, releaseErr)
	}

	// The cancelled run has a store of its own: a child stopped in the
	// middle of a commit is no part of what the runs above left.
	t.Setenv(commandChildEnvironment, childStandIn)
	interrupted := newRewardCommandFixture(t)
	cancelled, cancel := context.WithCancel(ctx)
	defer cancel()
	stopped := interrupted.request("cancelled")
	stopped.Progress = writeFunc(func(data []byte) (int, error) {
		cancel()
		return len(data), nil
	})
	if _, err := trainingworkflow.ExecuteInCommand(cancelled, os.Args[0], interrupted.storePath, stopped); !errors.Is(err, context.Canceled) {
		t.Fatalf("a run cancelled at the child's first output = %v; want the context's error, so that the run is recorded cancelled", err)
	}

	if left, err := filepath.Glob(filepath.Join(scratch, "overgo-reward-run-*")); err != nil || len(left) != 0 {
		t.Fatalf("the runs left the scratch directories %v behind (%v); want each removed when its run returned", left, err)
	}
}
