package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
)

// Landing a row is a fixed sequence around the one thing a worker authors:
// the small gate lands the row over the dirty tree, and the landing is
// believed only from git. The sequence is code so that no step can be
// skipped by memory, and every run ends in one typed outcome.

// Row sequence phases, in order.
const (
	phaseGate   = "gate"
	phaseLanded = "landed"
)

// Row sequence outcomes.
const (
	// outcomeRefused stops before or at the gate: nothing landed.
	outcomeRefused = "refused"
	// outcomeExternal stops at the gate for a cause outside the change:
	// nothing landed, and the refusal names the probe that re-checks it.
	outcomeExternal = "external-prerequisite"
	// outcomeReady landed, and git confirms it.
	outcomeReady = "ready"
)

// landOutcome is the typed result of one row sequence.
type landOutcome struct {
	Reference string `json:"reference"`
	Phase     string `json:"phase"`
	Outcome   string `json:"outcome"`
	Commit    string `json:"commit,omitzero"`
	Detail    string `json:"detail,omitzero"`
	// Refusal is a refusal's class as the trunk's record holds it.
	Refusal *landing.Refusal `json:"refusal,omitempty"`
	// Cleared says what a confirmed landing's clearing removed, or why it could not.
	Cleared string `json:"cleared,omitzero"`
	// Lanes says, of a confirmed landing that closed a row, where and when the cycle's lanes run at its commit
	// (lanesOnClose).
	Lanes string `json:"lanes,omitzero"`
	// After is what failed once the gate had moved the trunk (a working plan that could not follow the commit): the
	// commit stands landed, its lanes named due and its clearing run, and the command fails to say what is left.
	After string `json:"after,omitzero"`
}

// rowWorld is what the row sequence drives. A step that refuses returns its
// reason as text; an error is the step being unable to run at all. Cleared
// removes what nothing holds and says what it did: it has no failure to give.
type rowWorld interface {
	// Attempt reserves priority for a device check until the runner can proceed.
	Attempt(reference string) (func() error, error)
	// Gate answers a refusal, or what failed after the gate published its commit (landOutcome.After).
	Gate(reference, messageFile string) (failure, after string, err error)
	Landed(reference string) (commit string, err error)
	Cleared(reference string) string
}

// landRow runs the gate and confirms the landing through git.
func landRow(world rowWorld, reference, messageFile string) (landOutcome, error) {
	outcome := landOutcome{Reference: reference, Outcome: outcomeRefused, Phase: phaseGate}
	refusal, after, err := world.Gate(reference, messageFile)
	if err != nil || refusal != "" {
		outcome.Detail = refusal
		return outcome, err
	}
	outcome.Phase = phaseLanded
	commit, err := world.Landed(reference)
	if err != nil {
		return outcome, err
	}
	outcome.Commit, outcome.Outcome, outcome.After = commit, outcomeReady, after
	return outcome, nil
}

// execRowWorld runs the sequence against the repository's real owners. Its
// subprocesses keep the caller's execution mode. The message is the gate's
// standard input when the worker gave it on the landing's.
type execRowWorld struct {
	// ctx is the run's: its end asks each tool to end (runToolEnv) and ends each lock the landing waits for (SQA-736).
	ctx     context.Context
	message []byte
	// from is the ref whose change the gate lands in place of the checkout's (landing.Options.From), none for the
	// checkout's own.
	from string
	// trunk is the trunk's checkout, which keeps the checker, the configuration and the records (processlock.TrunkOf).
	trunk processlock.Trunk
	// configured is what the loop's configuration sets, read once, by the landing's first tool (tool).
	configured map[string]string
	read       bool
	// reported is the commit the gate said the row landed as.
	reported string
}

// tool runs one repository tool, echoing its standard output -- a tool's
// verdict -- to echo and its standard error -- its progress -- to said as it
// comes, and returns a failed run's refusal: the final error the tool wrote to
// its error file, or, when it wrote none, as a build that never ran it or a
// tree its bound ended, how it ended and the tail of its standard error
// (endedWithout).
func (w *execRowWorld) tool(echo, said io.Writer, arguments ...string) (string, error) {
	errorFile := filepath.Join(os.TempDir(), fmt.Sprintf("overgo-loop-%d.error", os.Getpid()))
	// One left by an ended process of this number would be read as this run's refusal.
	if err := os.RemoveAll(errorFile); err != nil {
		return err.Error(), err
	}
	// A failed run's file is read below and is then nobody's: it does not outlive the run.
	defer os.Remove(errorFile)
	progress := new(processcontrol.TailWriter)
	// The configuration is read once, at the first tool, the checker's build, before any check: one that cannot be read
	// refuses the landing there, where it was read as none at each tool and the landing went on without what it names
	// (SQA-380).
	if !w.read {
		configured, err := configuredEnvironment(w.trunk)
		if err != nil {
			return err.Error(), err
		}
		w.configured, w.read = configured, true
	}
	gateTemp, environment, err := toolEnvironment(os.Environ(), w.configured)
	if err != nil {
		return err.Error(), err
	}
	err = runToolEnv(w.ctx, append(environment, clioptions.ErrorFileEnvironment+"="+errorFile), bytes.NewReader(w.message), echo, io.MultiWriter(progress, said), arguments...)
	err = errors.Join(err, gateTemp.Release())
	if err == nil {
		return "", nil
	}
	// A tool that ended before it could say why wrote none.
	final, _ := os.ReadFile(errorFile)
	if refusal := strings.TrimSpace(string(final)); refusal != "" {
		return refusal, err
	}
	return endedWithout(filepath.Base(arguments[0]), err, progress.Tail()), err
}

// endedWithout is the refusal of a tool that ended without writing one (verdict-steady): its first line, the one a
// landing's record keeps (landing.Classify), says how the run ended, the bound that stopped its tree or the status it
// ended with, and the last line the tool wrote, and its last output follows. The commit attempt for
// lanes-package-pass/do at 09:31 on 2026-11-19 ended in its test stage with no error file, and its record kept the
// first line of its output alone, a note on files left outside the commit, the run's error dropped.
func endedWithout(tool string, err error, tail string) string {
	tail = strings.TrimSpace(tail)
	last := tail[strings.LastIndexByte(tail, '\n')+1:]
	return fmt.Sprintf("%s ended without its refusal (%s); it last wrote: %s\n%s",
		tool, strings.ReplaceAll(err.Error(), "\n", "; "), cmp.Or(strings.TrimSpace(last), "nothing"), tail)
}

// buildChecker builds command, the gate or the lanes runner (startLanesRunner), into output from the commit root holds
// alone, in a worktree of its own in the trunk's process state (processlock.Checker) moved there by git (moveTree),
// one build at a time, so a commit is checked by committed code: built in the checkout, the uncommitted files of the
// landing, the plan or process control changed how a commit was checked, and 3e7b49d0c was checked with uncommitted
// counts code (clean-checker/do). Building reads no
// data root, so none is copied in. A checker that cannot be set up refuses with what stopped it, as one that does not
// build refuses with the build's output: Gate took an empty refusal for a checker that ran, and its landing went on to
// confirm a commit that was never made (SQA-397). It waits for the build before it under ctx, which a signal that ends
// the run ends (SQA-736).
func buildChecker(ctx context.Context, trunk processlock.Trunk, root, output, command string, build func(arguments ...string) (string, error)) (refusal string, err error) {
	err = withChecker(ctx, trunk, root, command, func(tree, commit string) error {
		var built error
		refusal, built = build("go", "-C", tree, "build", "-ldflags=-X main.builtCommit="+commit, "-o", output, command)
		return built
	})
	if err != nil {
		refusal = cmp.Or(refusal, err.Error())
	}
	return refusal, err
}

// withChecker serializes builds from committed sources and keeps them out of measurements.
func withChecker(ctx context.Context, trunk processlock.Trunk, root, command string, build func(tree, commit string) error) error {
	locked, err := processlock.CheckerLock.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := processlock.AcquireContext(ctx, locked, clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	defer lock.Close()
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	tree, err := filepath.Abs(processlock.Checker.Path(trunk))
	if err != nil {
		return err
	}
	commit := strings.TrimSpace(string(head))
	// The build is told the commit it was built from (builtCommit): go stamps a build from the git root it finds above
	// its module, and takes only a directory named .git for one, so in this worktree, whose .git is a file, it stamped
	// the main checkout's HEAD and uncommitted changes, and the runner said "with its tree's changes" of a clean build
	// (runner-from-commit). The build shares the machine (quietmachine.Run), saying on standard error where it waits for
	// a timed measurement, and no measurement starts beside it: a runner's successor built beside Wan's rerun 363e5eb0,
	// whose first two trials ran beside its link and go (SQA-830).
	return quietmachine.Run(ctx, "the build of "+command, os.Stderr, func() error {
		if err := moveTree(ctx, root, tree, commit); err != nil {
			return err
		}
		return build(tree, commit)
	})
}

// Gate lands the row through the small gate, built from the tree it lands
// into a directory of its own: a fixed path collided with the previous
// landing's gate while Windows still released its executable, and the build
// refused the half-released file.
func (w *execRowWorld) Gate(reference, messageFile string) (string, string, error) {
	directory, err := os.MkdirTemp("", "overgo-gate-*")
	if err != nil {
		return "", "", err
	}
	defer os.RemoveAll(directory)
	gate := filepath.Join(directory, artifact.ExecutableName("gate"))
	refusal, err := buildChecker(w.ctx, w.trunk, loopWorktree, gate, "./cmd/gate", func(arguments ...string) (string, error) {
		return w.tool(io.Discard, io.Discard, arguments...)
	})
	if err != nil {
		// A checker that cannot be set up refuses with what stopped it.
		return cmp.Or(refusal, err.Error()), "", nil
	}
	arguments := []string{gate, "-plan", reference}
	if w.from != "" {
		arguments = append(arguments, "-from", w.from)
	}
	if messageFile != "" {
		arguments = append(arguments, "-message-file", messageFile)
	}
	refusal, after := w.runGate(os.Stderr, reference, arguments...)
	return refusal, after, nil
}

// runGate streams progress while retaining the gate's verdict. Only the named
// row's commit can advance to Git confirmation, even for a plan-only change.
func (w *execRowWorld) runGate(log io.Writer, reference string, arguments ...string) (refusal, after string) {
	w.reported = ""
	var said strings.Builder
	var progress processcontrol.TailWriter
	refusal, _ = w.tool(io.MultiWriter(log, &said), io.MultiWriter(log, &progress), arguments...)
	for line := range strings.Lines(said.String()) {
		if commit, found := strings.CutPrefix(strings.TrimSpace(line), "land: "+reference+" landed as "); found && gitauthority.ValidObjectID(commit) {
			// A failure after publication is reported beside the confirmed commit.
			w.reported = commit
			return "", refusal
		}
	}
	if refusal == "" {
		last := cmp.Or(strings.TrimSpace(said.String()), strings.TrimSpace(progress.Tail()), "no output")
		refusal = fmt.Sprintf("gate ended without a verdict for %s (exit status 0): %s", reference, last)
	}
	return refusal, ""
}

// Attempt reserves priority while building a gate for a known device check.
// The gate itself checks the integrated candidate, including steps from another ref.
func (w *execRowWorld) Attempt(reference string) (func() error, error) {
	if w.from == "" && !landing.IsPlanOnlyRef(reference) {
		document, err := plan.Load(filepath.Join(loopWorktree, plan.Path))
		if err != nil {
			return nil, err
		}
		for ref := range strings.SplitSeq(reference, ",") {
			item, step, _ := strings.Cut(strings.TrimSpace(ref), "/")
			if row, ok := plan.ExactStep(document, item, step); ok && plan.OnTheCard(row.Verify) {
				return landing.HoldAttemptTurn(loopWorktree, reference, os.Stderr)
			}
		}
	}
	return func() error { return nil }, nil
}

// Landed confirms from git that the commit the gate reported is the landing
// of reference and that HEAD holds it. It is
// HEAD itself for a commit just made; for one the trunk already held, which a
// worktree brought up to the trunk finds, it is a commit HEAD descends from.
func (w *execRowWorld) Landed(reference string) (string, error) {
	if !gitauthority.ValidObjectID(w.reported) {
		return "", fmt.Errorf("loop: the gate reported no commit for %s", reference)
	}
	message, err := gitauthority.Query(w.ctx, loopWorktree, "log", "-1", "--format=%H%n%B", w.reported)
	if err != nil {
		return "", err
	}
	commit, body, _ := strings.Cut(string(message), "\n")
	if !landing.IsPlanOnlyRef(reference) {
		for row := range strings.SplitSeq(reference, ",") {
			if !strings.Contains(body, "\n"+plan.LandedRowTrailer+": "+strings.TrimSpace(row)+"\n") {
				return "", fmt.Errorf("loop: the gate reported success but %.12s is not the landing of %s", commit, row)
			}
		}
	}
	if _, err := gitauthority.Query(w.ctx, loopWorktree, "merge-base", "--is-ancestor", commit, "HEAD"); err != nil {
		return "", fmt.Errorf("loop: the gate reported %.12s as the landing of %s, and HEAD does not hold it", commit, reference)
	}
	return commit, nil
}

// Cleared clears, on the real machine, the places a commit clears of what
// nothing holds (clearFinished). A machine that cannot be read clears nothing.
func (w *execRowWorld) Cleared(reference string) string {
	machine, err := realMachine(w.ctx, w.trunk)
	if err != nil {
		return "nothing was cleared: " + err.Error()
	}
	return clearFinished(machine, landedRows(reference))
}

// standardInput names the landing's own input as the message file.
const standardInput = "-"

// landCommand runs the row sequence and prints its typed outcome; anything
// short of a confirmed landing is a failure exit. A refusal is classed and
// recorded in the trunk's process state, so the outcome says whether the
// change or a cause outside it refused the landing, and how often that
// class of refusal recurred. With from, the gate lands the change that ref holds in place of the checkout's
// (landing.Options.From).
func landCommand(ctx context.Context, trunk processlock.Trunk, reference, from, messageFile string, input io.Reader, output io.Writer) error {
	if !landing.IsPlanOnlyRef(reference) && strings.Count(reference, "/") != strings.Count(reference, ",")+1 {
		return fmt.Errorf("usage: loop -land <item>/<step>[,<item>/<step>...]|%s [-from <ref, or clone directory[:branch]>] [-message-file <file, or - for standard input>]", landing.PlanOnlyRef)
	}
	if err := commitReady(loopWorktree, trunk); err != nil {
		return err
	}
	var message []byte
	if messageFile == standardInput {
		var err error
		if message, err = io.ReadAll(input); err != nil {
			return err
		}
	}
	started := time.Now()
	outcome, err := landNamingDue(trunk, &execRowWorld{ctx: ctx, message: message, from: from, trunk: trunk}, reference, messageFile, func() error { return startLanesRunner(ctx, trunk) })
	if outcome.Outcome == outcomeReady && outcome.Commit != "" {
		if refresh := prepareHooks(ctx, trunk, false); refresh != nil {
			err = errors.Join(err, fmt.Errorf("landed %.12s but hook refresh failed: %w", outcome.Commit, refresh))
		}
	}
	if outcome.Detail != "" {
		// The refusal is the record of how the landing ended, a signal among the causes, so it is kept after the signal
		// that ended the run: a second signal ends the process (processcontrol.SignalContext).
		refusal, recordErr := recordLoopRefusal(context.WithoutCancel(ctx), trunk, reference, outcome.Detail, false, started)
		outcome.Refusal, err = &refusal, errors.Join(err, recordErr)
		if refusal.External != "" {
			outcome.Outcome = outcomeExternal
		}
	}
	if encodeErr := json.NewEncoder(output).Encode(outcome); err == nil {
		err = encodeErr
	}
	if err == nil && outcome.Outcome != outcomeReady {
		err = fmt.Errorf("%s %s at %s", reference, outcome.Outcome, outcome.Phase)
	}
	if err == nil && outcome.After != "" {
		err = fmt.Errorf("%s landed as %.12s, and after: %s", reference, outcome.Commit, outcome.After)
	}
	return err
}

// landNamingDue confirms the gate's publication and starts the re-test
// before releasing any device priority and clearing finished work. The
// gate has already named its commit due under the publication turn.
func landNamingDue(trunk processlock.Trunk, world rowWorld, reference, messageFile string, start func() error) (outcome landOutcome, err error) {
	attempt, err := world.Attempt(reference)
	if err != nil {
		return landOutcome{Reference: reference, Outcome: outcomeRefused, Phase: phaseGate}, err
	}
	defer func() {
		err = errors.Join(err, attempt())
		if outcome.Outcome == outcomeReady {
			outcome.Cleared = world.Cleared(reference)
		}
	}()
	if outcome, err = landRow(world, reference, messageFile); err != nil || outcome.Outcome != outcomeReady {
		return outcome, err
	}
	if outcome.Lanes, err = lanesAfterLanding(trunk, reference, outcome.Commit, start); err != nil {
		outcome.Lanes = "the cycle's lanes did not start: " + err.Error()
	}
	return outcome, err
}

// commitReady refuses, before the checker is built, a commit from a checkout whose data is not there
// (clone-process/data-first): the store its tests read opens under the data folder its tools will run with, the
// session's, else the configuration's, else the checkout's own (openingDataRoot, as -init asks it). The clone's first
// commit attempt ran about twenty minutes, seven of them waiting for the machine's test turn, before its test stage
// said the store did not open (2026-11-25). A repository that holds no store package, a fixture, reads no store and
// is not asked.
func commitReady(root string, trunk processlock.Trunk) error {
	if !readsStore(root) {
		return nil
	}
	configured, err := configuredEnvironment(trunk)
	if err != nil {
		return err
	}
	if _, err := openingDataRoot(root, configured[dataroot.Env]); err != nil {
		return fmt.Errorf("loop: this checkout's commits cannot pass, their tests reading a store: %w; go run ./cmd/loop -init checks it and keeps the folder", err)
	}
	return nil
}

// recordLoopRefusal records a failed landing or preflight once in landing_refusals.json: the refusal the gate run that
// started after started recorded, or one read for it where its process ended without finishing, is returned as it
// stands; where there is none (the checker's build failing before landing.Run began) it is classified and recorded
// with started as its run's start. The refusal had been taken for the gate's where the record merely grew, and the
// loop's own kept no start: 15 rows of the record had none (2026-12-08). It waits for the record under ctx.
func recordLoopRefusal(ctx context.Context, trunk processlock.Trunk, reference, detail string, dryRun bool, started time.Time) (landing.Refusal, error) {
	refusals, err := landing.ReadRefusals(trunk)
	if err != nil {
		return landing.Refusal{}, err
	}
	for _, refusal := range slices.Backward(refusals) {
		if refusal.Reference == reference && refusal.DryRun == dryRun && !refusal.RunStarted.Before(started) {
			return refusal, nil
		}
	}
	classed := landing.Classify(reference, detail)
	classed.DryRun, classed.RunStarted = dryRun, started
	return landing.RecordRefusal(ctx, trunk, classed)
}

// withheldFromLandings are the settings a landing's tools never inherit from the session that starts them: each lane
// opts into the card (OVERGO_CUDA_TEST) itself, so a session that holds it would run every test of the gate under it.
var withheldFromLandings = []string{"OVERGO_CUDA_TEST"}

// configuredEnvironment is what the loop's configuration sets in its environment (config.Environment, the role and the
// data roots), none where the trunk's checkout keeps no configuration. One it cannot reach, read or decode is refused.
func configuredEnvironment(trunk processlock.Trunk) (map[string]string, error) {
	path, err := processlock.LoopConfig.Place(trunk)
	if err != nil {
		return nil, fmt.Errorf("loop: the configuration: %w", err)
	}
	var loaded config
	if err := jsonfile.DecodeStrict(path, &loaded); errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, fmt.Errorf("loop: the configuration %s: %w", path, err)
	}
	return loaded.Environment, nil
}

// toolEnvironment is the environment the gate a landing runs and the detached lanes runner are given: the landing's
// (landingEnvironment), with their temporary folders in the gate's, held until the caller releases it
// (landing.HoldGateTemp), since the runner outlives the session that starts it and a session's folder ends with the
// session (SQA-647).
func toolEnvironment(environ []string, configured map[string]string) (landing.GateTemp, []string, error) {
	base := landingEnvironment(environ, configured)
	gateTemp, err := landing.HoldGateTemp(base)
	if err != nil {
		return landing.GateTemp{}, nil, err
	}
	return gateTemp, gateTemp.Environment(base), nil
}

// landingEnvironment is the environment a landing's tools run in, from environ, the session's: each setting configured
// names that environ leaves unset or empty is set to its configured value, so a landing needs nothing typed before it
// (fail-early-runs/land-environment: guidance-ops/moss-presets, landed with no data root, was refused after its full
// lanes for want of cuDNN), and the settings withheldFromLandings names are dropped from both, the configuration's
// among them (SQA-380: a configuration naming one put it back into every check).
func landingEnvironment(environ []string, configured map[string]string) []string {
	withheld := func(name string) bool {
		return slices.ContainsFunc(withheldFromLandings, func(held string) bool { return strings.EqualFold(held, name) })
	}
	set := map[string]bool{}
	var kept []string
	for _, entry := range environ {
		name, value, _ := strings.Cut(entry, "=")
		if withheld(name) {
			continue
		}
		if value != "" {
			set[strings.ToUpper(name)] = true
		}
		kept = append(kept, entry)
	}
	for _, name := range slices.Sorted(maps.Keys(configured)) {
		if !set[strings.ToUpper(name)] && !withheld(name) {
			kept = append(kept, name+"="+configured[name])
		}
	}
	return kept
}
