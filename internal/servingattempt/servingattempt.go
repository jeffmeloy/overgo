// Package servingattempt records one serving attempt as the observation the
// user scorecard counts, and parks a failed one as a finding. The server,
// its generation workspace and the recipe command's run and measure verbs
// record through it, so a page's attempt and a command line's count alike.
// Recording is local: it writes only to the store the server or command was
// opened on, and a server without a store records nothing.
package servingattempt

import (
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/finding"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// OutputEnvironment names an invocation-owned file that recipe measure writes
// with the exact identities of every serving observation it published, also on
// failure, as a list in the order it published them, the measured request's
// first: an inference measurement's longer prompts and warm request follow it,
// so the run that asked sets them all aside when it was measured beside other
// work. A handoff of the first alone had left twelve contended readings live
// (SQA-739).
const OutputEnvironment = "OVERGO_SERVING_ATTEMPT_OUTPUT"

// ReadHandoff reads the serving attempts an invocation handed off in the file OutputEnvironment named to it, in the form
// its build wrote: the list every build writes since contended-siblings/do (0693992c4, SQA-739), the measured request's
// attempt first; or the one attempt ID, a JSON string, that builds from 65e40939c until then wrote, the measured
// request's alone, which a restoration control's historical arm built from such a commit writes still. Each form is read
// strictly, and the file is refused where it holds neither. The one ID loses nothing a control counts: a trial counts
// its arm's first attempt, and the trial's claim sets aside every further attempt such a build published, handed off or
// not (scorecard.CloseControlClaim). A validate -run cell and a restoration trial read every handoff here.
func ReadHandoff(path string) ([]artifact.ID, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strictjson.Kind(data) == strictjson.KindString {
		var attempt artifact.ID
		if err := strictjson.DecodeBytes(data, &attempt); err != nil {
			return nil, fmt.Errorf("the handoff %s names one attempt that cannot be read: %w", path, err)
		}
		return []artifact.ID{attempt}, nil
	}
	var attempts []artifact.ID
	if err := strictjson.DecodeBytes(data, &attempts); err != nil {
		return nil, fmt.Errorf("the handoff %s holds neither one attempt nor a list of them: %w", path, err)
	}
	return attempts, nil
}

// LoadDroppedEnvironment names the mark a harness sets for a measuring process whose load's files it dropped from the
// page cache itself, just before it started the process, recording the state the load starts from: the process then
// drops nothing and records no start (LoadDropped), so both arms of a restoration control, a historical build that
// drops nothing of its own and the current one, start their loads from one drop made by one code. An arm whose build
// predates the mark ignores it, as it drops nothing anyway.
const LoadDroppedEnvironment = "OVERGO_LOAD_DROPPED"

// LoadDropped says the process's harness dropped its load's files from the page cache (LoadDroppedEnvironment).
func LoadDropped() bool { return os.Getenv(LoadDroppedEnvironment) != "" }

// noLargerSuffix names the file beside OutputEnvironment's in which recipe measure says, in place of an attempt, why
// there is no larger request to measure at the size a person asks for: the model states no size of its own
// (user-size-inapplicable). The full measurement of 2026-11-24 refused three such cells, Un-0's picture, LiveEdit's
// clip and SimpleDiffusion's picture, for the attempt none of them wrote.
const noLargerSuffix = ".no-larger"

// NoLargerRequest writes, beside the handoff file at path, the one OutputEnvironment names to the invocation, why the
// invocation measured no request at the size a person asks for; with no handoff named it writes nothing.
func NoLargerRequest(path, reason string) error {
	if path == "" {
		return nil
	}
	return os.WriteFile(path+noLargerSuffix, []byte(reason), 0o600)
}

// NoLarger is the reason an invocation whose handoff file is path gave for measuring no request at the size a person
// asks for (NoLargerRequest), and whether it gave one.
func NoLarger(path string) (string, bool) {
	reason, err := os.ReadFile(path + noLargerSuffix)
	return string(reason), err == nil
}

// WholeOutput is one execution of a capability that returns its
// output whole: the model and recipe it ran, the run it recorded if any,
// when it started, how long its output took, how long of that its model
// took to load when the execution loaded one, the device memory it peaked
// at and the error it ended with. PeakMeasured says the peak was measured,
// so that a zero is an execution that held no device memory, on the host,
// rather than one nothing measured. An execution whose model decoded its
// output token by token, a text returned whole all the same, also has how
// long of the wall that decode took and the tokens it gave; any other has
// neither.
type WholeOutput struct {
	Model, Recipe, Run artifact.ID
	Task               recipe.Task
	Started            time.Time
	Wall, Load, Decode time.Duration
	OutputTokens       uint64
	PeakDeviceBytes    uint64
	PeakMeasured       bool
	// UserSize marks a request at the size a person asks for (ServingObservation.UserSize).
	UserSize bool
	// Preset is what a generation ran (ServingObservation.Preset).
	Preset media.Preset
	// Encoding is the program that wrote a clip's bytes (ServingObservation.Encoding).
	Encoding media.Encoding
	// Stages are the walls of the request's named parts and what none names (ServingObservation.Stages).
	Stages []processmeasure.Part
	// LoadCache is the page-cache state the request's load started from (ServingObservation.LoadCache).
	LoadCache runrecord.LoadCache
	// Lost names what the attempt's record lost (ServingObservation.Lost).
	Lost  []string
	Cause error
}

// failureCode is the code a failed attempt records.
const failureCode = "generation_failed"

// RecordWholeOutput publishes the attempt as the serving observation
// the scorecard counts, under the environment it ran in: a cancel as
// cancelled, any other error as a failure. The published observation is returned
// even when parking its failure as a finding fails.
func RecordWholeOutput(ctx context.Context, store artifact.Repository, attempt WholeOutput) (runrecord.ServingObservation, error) {
	observation := runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Model: attempt.Model, Recipe: attempt.Recipe,
		Run: attempt.Run, Task: attempt.Task, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: attempt.Started.UnixNano(),
		MeasuredNS: uint64(max(attempt.Wall, 0)), Resources: runrecord.ServingResources{PeakDeviceBytes: attempt.PeakDeviceBytes},
		Usage: runrecord.ServingUsage{OutputTokens: attempt.OutputTokens}, UserSize: attempt.UserSize, Preset: attempt.Preset, Encoding: attempt.Encoding, Stages: attempt.Stages, Lost: attempt.Lost,
		LoadCache: attempt.LoadCache,
	}
	if attempt.Load > 0 {
		observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(attempt.Load)}}
	}
	if attempt.Decode > 0 {
		observation.Phases = append(observation.Phases, runrecord.PhaseMetric{Phase: runrecord.PhaseDecode, DurationNS: uint64(attempt.Decode)})
	}
	if attempt.PeakMeasured && attempt.PeakDeviceBytes == 0 {
		// The resources' peak cannot tell a measured zero from an absent
		// one; a sample of the device at the finish, holding nothing, can.
		observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: observation.MeasuredNS}}
	}
	switch {
	case errors.Is(attempt.Cause, context.Canceled) || errors.Is(attempt.Cause, context.DeadlineExceeded):
		observation.Outcome = runrecord.OutcomeCancelled
	case attempt.Cause != nil:
		observation.Outcome, observation.Failure = runrecord.OutcomeFailed, failureCode
	}
	return Record(ctx, store, observation)
}

// Environment is the one home of the environment a serving attempt is recorded under where its run binds none: the
// recorder's own, under, or the process's (device process, backend go) where under is none, named as the attempt is
// recorded, once its work has run, with the device libraries the process has run on by then (runrecord.Environment.Ran),
// and published in store. The server, its workspaces and the recipe command's run and measure verbs record through
// it, so an attempt names the card libraries its work loaded wherever it was served. An identical environment from an
// earlier attempt or serving session is already the stored fact: a restart on the same machine records, it does not
// refuse the batch that changes nothing.
func Environment(ctx context.Context, store artifact.Repository, under runrecord.Environment) (runrecord.Environment, error) {
	environment := under
	var err error
	if under.ID.Valid() {
		err = under.ValidateIdentity()
	} else {
		environment, err = runrecord.CurrentEnvironment("process", "go")
	}
	if err != nil {
		return environment, err
	}
	if environment, err = environment.Ran(); err != nil {
		return environment, err
	}
	return environment, environment.Publish(ctx, store, "serving")
}

// Record publishes one serving observation, the attempt the scorecard's
// failure rate counts, and parks a failed one as an open finding that cites
// it and its recipe: a failure a user met becomes the loop's work beside the
// scorecard's gaps. It returns the published observation even when the
// finding could not be parked. An attempt whose run is bound to an
// environment is recorded under that one, where the work was done, and not
// the recorder's own, where it was only watched from; an attempt with no
// run, a run that cannot be read (named lost) or one that names none keeps the recorder's,
// and one that names no recorder's is recorded under the process's, named
// and published here (Environment).
func Record(ctx context.Context, store artifact.Repository, observation runrecord.ServingObservation) (runrecord.ServingObservation, error) {
	var run runrecord.Run
	if observation.Run.Valid() {
		var err error
		if run, err = runrecord.RequireRun(ctx, store, observation.Run); err != nil {
			observation.Lost = append(observation.Lost, "its run's environment, which the run did not give: "+err.Error())
		}
	}
	if run.Environment.Valid() {
		observation.Environment = run.Environment
	} else if !observation.Environment.Valid() {
		environment, err := Environment(ctx, store, runrecord.Environment{})
		if err != nil {
			return runrecord.ServingObservation{}, err
		}
		observation.Environment = environment.ID
	}
	// A store that cannot say leaves the attempt without a state, named lost: a record of what ran stands without one.
	if state, err := modelrecipe.ReadRecipeState(ctx, store, observation.Model, observation.Recipe); err != nil {
		observation.Lost = append(observation.Lost, "its recipe's state, which the store did not give: "+err.Error())
	} else {
		observation.Verification = string(state.Verification)
	}
	observation.CodeCommit = runrecord.RunningCommit()
	published, err := runrecord.PublishServingObservation(ctx, store, observation)
	if err != nil || published.Outcome != runrecord.OutcomeFailed {
		return published, err
	}
	_, batch, err := finding.NewTextBatch(
		fmt.Sprintf("A %s serving attempt failed: %s", published.Task, published.Failure),
		finding.SeverityHigh, []string{published.Recipe.String()}, []string{published.ID.String()},
		"fix what the failed attempt records; the recipe's failure-rate cell and the loop's failing-attempts row close with it",
		fmt.Sprintf("go run ./cmd/validate -scorecard shows a failed %s attempt under the recipe", published.Task),
	)
	if err == nil {
		_, err = artifact.Publish(ctx, store, batch)
	}
	return published, err
}
