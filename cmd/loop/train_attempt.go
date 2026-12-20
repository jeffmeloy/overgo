package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
)

// trainingSystem is the system a declared target's one approved attempt runs on.
const trainingSystem = "linux"

// trainAttempt starts the one approved run at a declared training target (loop -train-attempt), and says how the
// attempt stands where one was started. The target's row approves one attempt: the start is recorded in the store
// before the run is launched (runrecord.BeginTrainingAttempt), so a second start is refused whether the first ended,
// crashed or still runs, and the attempt is closed when its run is found over (runrecord.EndTrainingAttempt), so no
// run made after it is read as its verdict. Nothing here retries, activates or publishes.
type trainAttempt struct {
	plan  string
	store string
	// targets are the declared targets a row may approve an attempt at (scorecard.DeclaredTrainingTargets).
	targets []scorecard.TrainingTarget
	// system is the system this machine's records name (runrecord.ThisMachine), and commit the commit its checkout holds.
	system, commit string
	// process and processStart name this process, whose life says a recorded attempt with no verdict still runs.
	process      int
	processStart int64
	// held names who holds the graphics card now, or no one: a run started behind a holder would spend the attempt
	// waiting or refused.
	held func() string
	// swept answers why no passing re-test stands at the newest code landed (landing.RequirePassingSweep).
	swept   func() error
	running func(process int, start int64) bool
	now     func() time.Time
	// objective resolves the alias the run names to the objective the store binds it to.
	objective func(ctx context.Context, store *overgodb.Store, alias string) (artifact.ID, error)
	// launch runs cmd/train with the target's arguments and returns as it ends.
	launch func(ctx context.Context, arguments []string) error
	output io.Writer
}

// trainAttemptCommand starts the attempt the row at reference approves in this checkout, on this machine's store.
func trainAttemptCommand(ctx context.Context, trunk processlock.Trunk, reference, model, out string, output io.Writer) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	head, err := gitauthority.Query(ctx, loopWorktree, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	process := os.Getpid()
	processStart, _ := processcontrol.ProcessStart(process)
	world := trainAttempt{
		plan: plan.Path, store: roots.Store, targets: scorecard.DeclaredTrainingTargets(), system: machine.OS, commit: strings.TrimSpace(string(head)),
		process: process, processStart: processStart, held: func() string { return cardHeldBy(trunk) }, running: processcontrol.Running, now: time.Now,
		swept: func() error { return landing.RequirePassingSweep(trunk) },
		objective: func(ctx context.Context, store *overgodb.Store, alias string) (artifact.ID, error) {
			bound, _, err := store.ResolveAlias(ctx, alias)
			return bound, err
		},
		launch: func(ctx context.Context, arguments []string) error {
			return runToolEnv(ctx, loopEnvironment(), nil, os.Stdout, os.Stderr, append([]string{"go", "run", "./cmd/train"}, arguments...)...)
		},
		output: output,
	}
	return world.start(ctx, reference, model, out)
}

// cardHeldBy names the run that holds the graphics card now, as the trunk's records say: the measurement run while it
// measures, else the re-test's runner while it runs; no one where neither does. A record that cannot be read holds it.
func cardHeldBy(trunk processlock.Trunk) string {
	measurement, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return "a measurement run whose record cannot be read (" + err.Error() + ")"
	}
	if recorded && measurement.HoldsTheCard() {
		return "the measurement run"
	}
	retest, found, err := lastLanesRun(trunk)
	if err != nil {
		return "a re-test whose record cannot be read (" + err.Error() + ")"
	}
	if found && retest.Ended.IsZero() && processcontrol.Running(retest.Process, retest.Start) {
		return "the re-test's runner"
	}
	return ""
}

// approvedTarget is the declared target the plan row at reference approves an attempt at: an open row every row it
// awaits has closed, whose check reads the target's gap and whose words hold the target's run exactly, its objective,
// steps, sequence, seed and wall among them. A target redeclared since the approval is another run, and is refused.
func approvedTarget(document plan.Plan, reference string, targets []scorecard.TrainingTarget) (scorecard.TrainingTarget, error) {
	item, id, _ := strings.Cut(reference, "/")
	step, found := plan.ExactStep(document, item, id)
	if !found {
		return scorecard.TrainingTarget{}, fmt.Errorf("loop: the plan holds no open row %s to approve a training attempt", reference)
	}
	ready, err := plan.ReadyFrontier(document)
	if err != nil {
		return scorecard.TrainingTarget{}, err
	}
	if !slices.Contains(ready, plan.Ref{Item: item, Step: id}) {
		return scorecard.TrainingTarget{}, fmt.Errorf("loop: %s awaits %v, and approves no attempt until they close", reference, step.DependsOn)
	}
	for _, target := range targets {
		if !verifiesGap(step.Verify, target.GapKey()) {
			continue
		}
		if approved := target.Command("<its directory>", "<a new directory>"); !strings.Contains(step.Rationale, approved) {
			return scorecard.TrainingTarget{}, fmt.Errorf("loop: %s does not hold the run its target declares, so it approves no attempt at it: %s", reference, approved)
		}
		return target, nil
	}
	return scorecard.TrainingTarget{}, fmt.Errorf("loop: the check of %s reads no declared training target's gap", reference)
}

// start starts the attempt the row at reference approves, on the model directory and into the new directory given.
// Everything that can refuse does so before the start is recorded; from the record on the attempt is the target's one.
func (world trainAttempt) start(ctx context.Context, reference, model, out string) error {
	document, err := plan.Load(world.plan)
	if err != nil {
		return err
	}
	target, err := approvedTarget(document, reference, world.targets)
	if err != nil {
		return err
	}
	if world.system != trainingSystem {
		return fmt.Errorf("loop: the attempt %s approves runs on %s, and this is %s", reference, trainingSystem, world.system)
	}
	arguments := target.Arguments(model, out)
	if err := world.record(ctx, target, reference, model, out, arguments); err != nil {
		if errors.Is(err, runrecord.ErrTrainingAttemptStarted) {
			err = errors.Join(err, world.reconcile(ctx, target, reference, false))
		}
		return err
	}
	ran := world.launch(ctx, arguments)
	// A run a signal ended is closed and read as any other.
	return errors.Join(ran, world.reconcile(context.WithoutCancel(ctx), target, reference, true))
}

// record refuses a start the target's one attempt forbids or its run could not begin from, and else records it.
func (world trainAttempt) record(ctx context.Context, target scorecard.TrainingTarget, reference, model, out string, arguments []string) error {
	store, err := overgodb.Open(world.store)
	if err != nil {
		return err
	}
	defer store.Close()
	if _, started, err := runrecord.ResolveTrainingAttempt(ctx, store, target.GapKey()); err != nil {
		return err
	} else if started {
		return runrecord.ErrTrainingAttemptStarted
	}
	if err := world.swept(); err != nil {
		return err
	}
	if !filepath.IsAbs(out) {
		return fmt.Errorf("loop: -out names the new directory the run writes by its whole path, and %q is not one", out)
	}
	if _, err := os.Lstat(out); !errors.Is(err, os.ErrNotExist) {
		return errors.Join(fmt.Errorf("loop: the run writes a new directory, and %s is there already", out), err)
	}
	if entry, err := os.Stat(model); err != nil || !entry.IsDir() {
		return errors.Join(fmt.Errorf("loop: -model names the directory of the model to train, and %q is not one", model), err)
	}
	if bound, err := world.objective(ctx, store, target.Alias); err != nil || bound != target.Objective {
		return errors.Join(fmt.Errorf("loop: the store binds %s to %s, and the target declares %s", target.Alias, bound, target.Objective), err)
	}
	if holder := world.held(); holder != "" {
		return fmt.Errorf("loop: %s holds the graphics card; the one attempt starts with the card free", holder)
	}
	attempt, err := runrecord.BeginTrainingAttempt(ctx, store, runrecord.TrainingAttempt{
		Target: target.GapKey(), Approval: reference, Model: target.Model, Objective: target.Objective, Arguments: arguments, Output: out,
		OS: world.system, CodeCommit: world.commit, Process: world.process, ProcessStart: world.processStart, StartedUnixNS: world.now().UnixNano(),
	})
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(world.output, "loop: %s is recorded as the one attempt at %s, approved by %s; its run starts now\n", attempt.ID, target.GapKey(), reference)
	return err
}

// reconcile says how the target's recorded attempt stands, from what the store holds of it now, the run's own records
// among them (a store read as it was opened holds none written since): it closes, at this reading, an attempt whose run
// returned here (returned) or whose starting process is gone, and prints its outcome and, spent, the retirement of its
// row.
func (world trainAttempt) reconcile(ctx context.Context, target scorecard.TrainingTarget, reference string, returned bool) error {
	store, err := overgodb.Open(world.store)
	if err != nil {
		return err
	}
	defer store.Close()
	attempt, _, err := runrecord.ResolveTrainingAttempt(ctx, store, target.GapKey())
	if err != nil {
		return err
	}
	if returned || !world.running(attempt.Process, attempt.ProcessStart) {
		if _, err := runrecord.EndTrainingAttempt(ctx, store, target.GapKey(), world.now().UnixNano()); err != nil {
			return err
		}
	}
	reading, _, err := scorecard.ReadTrainingAttempt(ctx, store, target, world.running)
	if err != nil {
		return err
	}
	fmt.Fprintf(world.output, "loop: %s\n", reading.Receipt())
	switch {
	case reading.Spent():
		fmt.Fprintf(world.output, "loop: the attempt is spent and %s stays unmet; no run of it starts again. Retire its row with the receipt:\n"+
			"  go run ./cmd/plan -retire -reason '%s' -into none %s\n", target.GapKey(), reading.Receipt(), reference)
	case reading.Outcome == scorecard.AttemptMet:
		fmt.Fprintf(world.output, "loop: the attempt met its target; %s closes at the next published scorecard\n", reference)
	default:
		fmt.Fprintf(world.output, "loop: the attempt still runs in process %d; nothing is started beside it\n", attempt.Process)
	}
	return nil
}
