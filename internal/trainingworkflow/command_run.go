package trainingworkflow

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/trainingprogram"
)

// rewardStepsEnvironment names the file a training command leaves a reward
// run's steps in for the process that started it. A run by hand leaves it
// unset and writes none.
const rewardStepsEnvironment = "OVERGO_TRAIN_REWARD_STEPS"

type rewardHandoff struct {
	Steps []trainingprogram.GRPOObservation
	Trace RewardTrace
}

// handRewardSteps writes a finished run's reward steps to the file its
// starter named (handoffValue). The file must be new: one already there is another run's.
func handRewardSteps(ctx context.Context, steps rewardHandoff) error {
	path := handoffValue(ctx, rewardStepsEnvironment)
	if path == "" {
		return nil
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, clioptions.PrivateFileMode)
	if err == nil {
		err = errors.Join(clioptions.WriteJSON(file, steps), file.Close())
	}
	if err != nil {
		return fmt.Errorf("training workflow: reward steps handoff: %w", err)
	}
	return nil
}

// ExecuteInCommand runs a reward request in the training command at the path
// command, and returns when the command has ended. The command is a child
// process under the process supervisor: it is stopped when ctx ends, and it
// does not outlive the caller's process. It trains on the device and holds
// the trainer alone, so the device memory its session records is the run's
// and not the caller's. store must name the store the request's Repository
// and Observations are (the overgodb-store under a data root): the command
// resolves it through OVERGO_DATA_ROOT. A request the command's
// flags cannot carry is refused before anything starts. Of the result only
// Checkpoint, stream position and the reward report are set, and GRPO when the request observes no steps itself;
// either way the steps arrive when the run has ended, not as it takes them.
// The child's output goes to the request's Progress.
func ExecuteInCommand(ctx context.Context, command, store string, request Request) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if request.Audio != nil || request.ReferenceDirectory != "" || request.MaximumSequence != 0 || request.ObjectiveScale != 0 ||
		request.Host || request.Device != nil || request.FreezeLexical || request.Rewards != nil ||
		request.PreferenceMode != "" || request.PreferenceMargin != 0 || request.ObserveDPO != nil ||
		request.MaxProjectedWall != 0 || request.Observations == nil || request.Proof {
		return Result{}, errors.New("training workflow: the training command takes a recipe, a model or a checkpoint to resume, a dataset, an output and a count of steps, and trains off the host with its session recorded; this request asks for something else")
	}
	scratch, err := os.MkdirTemp("", "overgo-reward-run-")
	if err != nil {
		return Result{}, err
	}
	// Removed on return, and a removal that fails is let be: what the run
	// trained and recorded stands whatever becomes of two scratch files.
	defer os.RemoveAll(scratch)
	steps, refusal := filepath.Join(scratch, "steps.json"), filepath.Join(scratch, "error.txt")
	arguments := []string{"-recipe", request.Recipe.String(), "-dataset", request.DatasetPath, "-out", request.OutputDirectory, "-steps", strconv.Itoa(request.Steps)}
	if request.ModelDirectory != "" {
		arguments = append(arguments, "-model", request.ModelDirectory)
	}
	if request.ResumeDirectory != "" {
		arguments = append(arguments, "-resume", request.ResumeDirectory)
	}
	// Both of the child's streams go to one writer: the tail a failure is
	// reported with and, when the request has one, its progress.
	tail := new(processcontrol.TailWriter)
	output := io.Writer(tail)
	if request.Progress != nil {
		output = io.MultiWriter(tail, request.Progress)
	}
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: command, Args: arguments, Stdout: output, Stderr: output,
		Env: append(dataroot.EnvWith(os.Environ(), filepath.Dir(store)), rewardStepsEnvironment+"="+steps, clioptions.ErrorFileEnvironment+"="+refusal),
	})
	// The run's error before its status: it carries the context's, so a
	// cancelled run is recorded as cancelled, where its status would say only
	// that the command ended with one.
	if err != nil {
		return Result{}, err
	}
	if receipt.ExitCode != 0 {
		return Result{}, fmt.Errorf("training workflow: the training command ended with status %d: %s", receipt.ExitCode, clioptions.CommandCause(refusal, tail.Tail()))
	}
	var observed rewardHandoff
	if err := jsonfile.DecodeStrict(steps, &observed); err != nil {
		return Result{}, fmt.Errorf("training workflow: the training command ended without handing back its steps, as a training command of another build does: %w", err)
	}
	checkpoint, err := trainingprogram.LoadCheckpoint(request.OutputDirectory)
	if err != nil {
		return Result{}, err
	}
	if len(observed.Steps) != observed.Trace.Updated || observed.Trace.Sampled != len(observed.Trace.Groups) || observed.Trace.Sampled != observed.Trace.Skipped+observed.Trace.Updated {
		return Result{}, errors.New("training workflow: reward report disagrees with the steps returned by the training command")
	}
	result := Result{Checkpoint: checkpoint, Rewards: observed.Trace, Skipped: uint64(observed.Trace.Skipped), StreamPosition: checkpoint.Stream.Position}
	for _, step := range observed.Steps {
		if request.ObserveGRPO != nil {
			request.ObserveGRPO(step)
		} else {
			result.GRPO = append(result.GRPO, step)
		}
	}
	return result, nil
}
