package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/servingattempt"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// controlFixture is a store holding a frozen protocol for two keys that one control decides, a load and a whole
// output read from the same attempts, and the trials and attempts of a matched run of it, which a case changes before
// they are published.
type controlFixture struct {
	t                            *testing.T
	ctx                          context.Context
	store                        *overgodb.Store
	model, recipe, environment   artifact.ID
	protocol                     runrecord.RestorationProtocol
	historical, candidate, other string
	started                      int64
}

// newControlFixture opens a store with the cell's authorities and freezes the protocol, with change applied to it first.
func newControlFixture(t *testing.T, change func(*runrecord.RestorationProtocol)) *controlFixture {
	t.Helper()
	fixture := &controlFixture{t: t, ctx: t.Context(), store: overgodbtest.Open(t, t.TempDir()),
		model:       testutil.ArtifactID(t, artifact.KindModel, "restoration-model"),
		recipe:      testutil.ArtifactID(t, artifact.KindRecipe, "restoration-recipe"),
		environment: testutil.ArtifactID(t, artifact.KindEvidence, "restoration-environment"),
		historical:  strings.Repeat("a", 40), candidate: strings.Repeat("c", 40), other: strings.Repeat("d", 40), started: time.Now().UnixNano(),
	}
	if _, err := fixture.store.Commit(fixture.ctx, artifact.Batch{Key: "restoration/authorities",
		Artifacts: []artifact.Descriptor{{ID: fixture.model}, {ID: fixture.recipe}, {ID: fixture.environment}}}); err != nil {
		t.Fatal(err)
	}
	protocol := runrecord.RestorationProtocol{
		Version: artifact.InitialDocumentVersion,
		Comparisons: []runrecord.RestorationComparison{
			{Key: "scorecard-regressed-load", Reading: runrecord.ReadingLoad, Target: 0.25, Margin: 10},
			{Key: "scorecard-regressed-output", Reading: runrecord.ReadingWholeOutput, Target: 93, Margin: 20},
		},
		Model: fixture.model, Recipe: fixture.recipe, Task: recipe.TaskImageGen, Preset: media.Preset{Width: 8, Height: 8, Steps: 4, Sampler: "Kuramoto Euler"},
		Inputs: []runrecord.RestorationInput{{Path: "/models/un-0/weights.safetensors", Bytes: 1000}}, Machine: "host fixture\nlibrary libcuda.so.1 /usr/lib/libcuda.so.1 1 1",
		Control: fixture.historical, Package: "./cmd/recipe", Arguments: []string{"measure", "-task", "image-gen", "/models/un-0"},
		Start: runrecord.LoadStartDropped, Trials: scorecard.RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts,
		Stop: runrecord.RestorationEveryTrial, FrozenUnixNS: fixture.started,
	}
	protocol.Sources = map[string]string{}
	for _, field := range []string{"comparisons", "model", "recipe", "task", "user_size", "preset", "policy", "inputs", "machine", "control", "package", "arguments", "start",
		"trials", "order", "protected", "stop", "frozen_unix_ns"} {
		protocol.Sources[field] = "the fixture"
	}
	if change != nil {
		change(&protocol)
	}
	fixture.protocol = testcheck.Must(runrecord.PublishRestorationProtocol(fixture.ctx, fixture.store, protocol))(t)
	return fixture
}

// attempt publishes one attempt of the cell by code, after every attempt before it: a success whose load took load
// milliseconds of its whole output's whole, with change applied to it first.
func (fixture *controlFixture) attempt(code string, load, whole float64, change func(*runrecord.ServingObservation)) artifact.ID {
	fixture.t.Helper()
	fixture.started++
	observation := runrecord.ServingObservation{
		Model: fixture.model, Recipe: fixture.recipe, Environment: fixture.environment, Task: recipe.TaskImageGen, CodeCommit: code,
		Preset: fixture.protocol.Preset, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: fixture.started, MeasuredNS: uint64(whole * float64(time.Millisecond)),
		Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(load * float64(time.Millisecond))}}, Resources: runrecord.ServingResources{PeakDeviceBytes: 1 << 20},
	}
	if change != nil {
		change(&observation)
	}
	observation = testcheck.Must(runrecord.NewServingObservation(observation))(fixture.t)
	if _, err := fixture.store.Commit(fixture.ctx, testcheck.Must(observation.Batch("restoration/"+observation.ID.String()))(fixture.t)); err != nil {
		fixture.t.Fatal(err)
	}
	return observation.ID
}

// run publishes a matched run of the protocol for candidate: every trial in the frozen order, the control's loads at
// 100 ms of 200 and the candidate's at candidateLoad of 210, each from dropped files, with attempt and trial changing the
// i-th trial's attempt and the trial (from 0) before they are published, and record the record.
func (fixture *controlFixture) run(candidate string, candidateLoad float64, attempt func(int, *runrecord.ServingObservation), trial func(int, *runrecord.RestorationTrial),
	record func(*runrecord.RestorationRecord)) runrecord.RestorationRecord {
	fixture.t.Helper()
	published := runrecord.RestorationRecord{Version: artifact.InitialDocumentVersion, Protocol: fixture.protocol.ID, Candidate: candidate,
		Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: fixture.historical, SetupNS: 1}, {Arm: runrecord.ArmCandidate, Commit: candidate, SetupNS: 1}}}
	for index := range 2 * fixture.protocol.Trials {
		arm, code, load, whole := runrecord.ArmControl, fixture.historical, 100.0, 200.0
		if index%2 == 1 {
			arm, code, load, whole = runrecord.ArmCandidate, candidate, candidateLoad, 210
		}
		id := fixture.attempt(code, load, whole, func(observation *runrecord.ServingObservation) {
			if attempt != nil {
				attempt(index, observation)
			}
		})
		one := runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: 1000}, SetupNS: 1, Attempt: id,
			WallNS: uint64(time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: 1 << 30}
		if trial != nil {
			trial(index, &one)
		}
		published.Trials = append(published.Trials, one)
	}
	if record != nil {
		record(&published)
	}
	return testcheck.Must(runrecord.PublishRestorationRecord(fixture.ctx, fixture.store, published))(fixture.t)
}

// TestRestorationReusesOnlyExactEvidence holds a restoration plan to exact evidence: a record of the protocol frozen
// now for every key it decides, run for the commit judged, that measured a trial and is evidence of its protocol
// (scorecard.JudgeRestorationControl), whatever it found. One record decides both keys of a control whose load and
// whole output are read from the same attempts. A record short of its trials, or with a trial started from a partly
// resident or unrecorded cache, or missing its processor time or peak memory, stands as the inconclusive record it is
// (restoration-evidence/admission): a plan offers no run in its place, so no later run overrules it. One short only by
// a trial measured beside other work says nothing of its code and is history, its trial kept apart and never compared
// (SQA-831). Each other case is history, never reused, and says why: a record for another commit; one under a
// protocol frozen before the one that stands; one whose arm's build failed and measured nothing; and one rejected as no
// evidence: on changed inputs or machine, out of the frozen order, past its stop rule, by another commit than its arm's,
// before the freeze, or by a fallback. Attempts of the cell at the same values with no record are no evidence, and keys
// frozen under two protocols are decided by neither. A candidate that fails one trial its control passed is short of
// its trials, one failure being chance (failureNoise); one that fails two displaced its cost, which is evidence too.
func TestRestorationReusesOnlyExactEvidence(t *testing.T) {
	t.Parallel()
	t.Run("the verified request, fresh prompts and repeat share one build", func(t *testing.T) {
		t.Parallel()
		fixture := newControlFixture(t, func(p *runrecord.RestorationProtocol) {
			p.Task, p.Preset = recipe.TaskInference, media.Preset{}
		})
		var targets []scorecard.Restoration
		for _, request := range []struct {
			measure       string
			column        metric.Name
			input, output uint64
			value, margin float64
			unit          string
		}{
			{"peak device memory", metric.PeakMemory, 42, 16, 1 << 20, 0, "bytes"},
			{"peak device memory, a fresh prompt of 4096 tokens, its size read once before on the loaded model", metric.PeakMemory, 4096, 24, 1 << 20, 0, "bytes"},
			{"time to prefill, a fresh prompt of 4096 tokens, its size read once before on the loaded model", metric.FirstOutput, 4096, 24, 70, 2, "ms"},
			{"output tokens over decode time, a request again on a loaded model", metric.Throughput, 256, 128, 256, 5, "tok/s"},
		} {
			id := fixture.attempt(fixture.historical, 1, 800, func(a *runrecord.ServingObservation) {
				a.Task, a.SessionReused = recipe.TaskInference, request.input != 42
				a.Usage = runrecord.ServingUsage{InputTokens: request.input, OutputTokens: request.output}
				a.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: uint64(time.Second / 2)}}
				a.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(70 * time.Millisecond)}}
			})
			targets = append(targets, scorecard.Restoration{Key: request.measure, Measure: request.measure, Column: request.column,
				Target: scorecard.Target{Value: request.value}, Sources: []scorecard.RestorationSource{{Value: request.value, Allowed: request.margin, Unit: request.unit, Attempts: []artifact.ID{id}}}})
		}
		drafts, blocked, err := controlDrafts(t.Context(), fixture.store, targets, "")
		if err != nil || len(blocked) != 0 || len(drafts) != 1 || drafts[0].control != fixture.historical || len(drafts[0].comparisons) != len(targets) {
			t.Fatalf("want one exact control for four readings, got %d controls, blocked %v, error %v", len(drafts), blocked, err)
		}
		for i, target := range targets {
			if c := drafts[0].comparisons[i]; c.Target != target.Target.Value || target.Sources[0].Unit == "ms" && c.Margin != target.Sources[0].Allowed {
				t.Fatalf("%s lost its target or allowance: %+v", target.Key, c)
			}
		}
		for _, altered := range []func(*scorecard.Restoration){
			func(r *scorecard.Restoration) { r.Sources = slices.Clone(r.Sources); r.Sources[0].Unit = "ms" },
			func(r *scorecard.Restoration) { r.Measure = targets[1].Measure; r.Column = metric.PeakMemory },
			func(r *scorecard.Restoration) { r.Measure = "decode of an unknown request" },
		} {
			r := targets[3]
			altered(&r)
			if _, why, err := draftOf(t.Context(), fixture.store, r, ""); err != nil || why == "" {
				t.Errorf("an unrelated request or unit was admitted: %v %v", why, err)
			}
		}
	})
	keys := []string{"scorecard-regressed-load", "scorecard-regressed-output"}
	for _, test := range []struct {
		name      string
		protocol  func(*runrecord.RestorationProtocol)
		publish   func(*controlFixture)
		reused    scorecard.ControlOutcome
		history   scorecard.ControlOutcome
		says      string
		candidate string
	}{
		{name: "an exact restored record decides both keys of its control", reused: scorecard.ControlRestored,
			publish: func(fixture *controlFixture) { fixture.run(fixture.candidate, 105, nil, nil, nil) }},
		{name: "an exact regressed record is reused as the regression it measured", reused: scorecard.ControlRegressed,
			publish: func(fixture *controlFixture) { fixture.run(fixture.candidate, 140, nil, nil, nil) }},
		{name: "a candidate that fails one trial its control passed is short of its trials", reused: scorecard.ControlInconclusive, says: "4 of its candidate arm's trials",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 9 {
						trial.Failure = "exit 1: device lost"
					}
				}, nil)
			}},
		{name: "a candidate that fails two trials its control passed displaced its cost", reused: scorecard.ControlOutcome("cost displaced"),
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 7 || index == 9 {
						trial.Failure = "exit 1: device lost"
					}
				}, nil)
			}},
		{name: "a record for another commit is history", history: scorecard.ControlRestored,
			publish: func(fixture *controlFixture) { fixture.run(fixture.other, 105, nil, nil, nil) }},
		{name: "a record short of its trials stands, inconclusive", reused: scorecard.ControlInconclusive, says: "ran 9 of the 10 trials",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, func(record *runrecord.RestorationRecord) { record.Trials = record.Trials[:9] })
			}},
		{name: "a partly resident start is kept apart from the dropped ones", reused: scorecard.ControlInconclusive, says: "succeeded from a dropped start",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 0 {
						trial.Cache.ResidentBytes = 10
					}
				}, nil)
			}},
		{name: "an unrecorded start is kept apart", reused: scorecard.ControlInconclusive, says: "succeeded from a dropped start",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 3 {
						trial.Cache = runrecord.LoadCache{}
					}
				}, nil)
			}},
		{name: "a trial measured beside other work is kept apart", history: scorecard.ControlInconclusive, says: "measured beside go.exe",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 4 {
						trial.Competing = []string{"go.exe"}
					}
				}, nil)
			}},
		{name: "a trial missing its processor time is short", reused: scorecard.ControlInconclusive, says: "no wall, processor time or peak memory",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 2 {
						trial.UserNS, trial.SystemNS = 0, 0
					}
				}, nil)
			}},
		{name: "an arm whose build failed is short", history: scorecard.ControlInconclusive, says: "build failed",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, func(record *runrecord.RestorationRecord) {
					record.Builds[0].Failure, record.Trials = "go build: undefined", nil
				})
			}},
		{name: "an attempt of another preset is a changed input", history: scorecard.ControlRejected, says: "measured another preset",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, func(index int, observation *runrecord.ServingObservation) {
					if index == 5 {
						observation.Preset.Steps = 8
					}
				}, nil, nil)
			}},
		{name: "inputs of another size are changed inputs", history: scorecard.ControlRejected, says: "not the 1000 the protocol froze",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 6 {
						trial.Cache.FileBytes = 2000
					}
				}, nil)
			}},
		{name: "a changed machine is a changed input", history: scorecard.ControlRejected, says: "frozen inputs or machine changed",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 7 {
						*trial = runrecord.RestorationTrial{Sequence: trial.Sequence, Arm: trial.Arm, Changed: "the machine: its identity differs"}
					}
				}, nil)
			}},
		{name: "a fallback residency rejects the record", history: scorecard.ControlRejected, says: "fell back to the oom-streamed residency",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, func(index int, observation *runrecord.ServingObservation) {
					if index == 1 {
						observation.RealizedResidency = recipe.RealizedOOMStreamed
					}
				}, nil, nil)
			}},
		{name: "a trial out of the frozen order rejects the record", history: scorecard.ControlRejected, says: "out of the frozen order",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, func(record *runrecord.RestorationRecord) {
					record.Trials[0], record.Trials[1] = record.Trials[1], record.Trials[0]
					record.Trials[0].Sequence, record.Trials[1].Sequence = 1, 2
				})
			}},
		{name: "a trial past the stop rule rejects the record", history: scorecard.ControlRejected, says: "more than the 10 its stop rule",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, func(record *runrecord.RestorationRecord) {
					extra := record.Trials[0]
					extra.Sequence = len(record.Trials) + 1
					record.Trials = append(record.Trials, extra)
				})
			}},
		{name: "an attempt by another commit than its arm's rejects the record", history: scorecard.ControlRejected, says: "not its control arm's",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, func(index int, observation *runrecord.ServingObservation) {
					if index == 2 {
						observation.CodeCommit = fixture.other
					}
				}, nil, nil)
			}},
		{name: "a candidate attempt from before the freeze rejects the record", history: scorecard.ControlRejected, says: "before its protocol was frozen",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, func(index int, observation *runrecord.ServingObservation) {
					if index == 1 {
						observation.StartedUnixNS = fixture.protocol.FrozenUnixNS - 1
					}
				}, nil, nil)
			}},
		{name: "a record under the protocol frozen before is not the protocol that stands", says: "",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, nil)
				refrozen := fixture.protocol
				refrozen.Comparisons = []runrecord.RestorationComparison{fixture.protocol.Comparisons[0], fixture.protocol.Comparisons[1]}
				refrozen.Comparisons[0].Margin = 1
				testcheck.Must(runrecord.PublishRestorationProtocol(fixture.ctx, fixture.store, refrozen))(fixture.t)
			}},
		{name: "attempts of the cell at the same values with no record are no evidence",
			publish: func(fixture *controlFixture) {
				for range fixture.protocol.Trials {
					fixture.attempt(fixture.historical, 100, 200, nil)
					fixture.attempt(fixture.candidate, 105, 210, nil)
				}
			}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			fixture := newControlFixture(t, test.protocol)
			test.publish(fixture)
			standing := testcheck.Must(controlEvidence(fixture.ctx, fixture.store, keys, fixture.candidate))(t)
			switch {
			case test.reused != "" && (standing.reused == nil || standing.reused.Outcome != test.reused):
				t.Fatalf("the plan reuses %+v, want a record judged %s", standing.reused, test.reused)
			case test.reused == "" && standing.reused != nil:
				t.Fatalf("the plan reuses %s (%s), want no record reused: it is no exact evidence of the protocol for %.12s", standing.reused.Record, standing.reused.Outcome, fixture.candidate)
			case test.history != "" && (len(standing.history) != 1 || standing.history[0].Outcome != test.history):
				t.Fatalf("the plan keeps as history %+v, want one record judged %s", standing.history, test.history)
			case test.history == "" && test.reused == "" && len(standing.history) != 0:
				t.Fatalf("the plan keeps as history %+v, want none: the protocol that stands has no record", standing.history)
			}
			said := standing.reused
			if said == nil && len(standing.history) != 0 {
				said = &standing.history[0]
			}
			if test.says != "" && (said == nil || !strings.Contains(strings.Join(append(said.Rejected, said.Short...), "; "), test.says)) {
				t.Errorf("the record reads %+v, want it to say %q", said, test.says)
			}
			if test.reused.Complete() {
				comparisons := map[string]scorecard.ControlOutcome{}
				for _, comparison := range standing.reused.Comparisons {
					comparisons[comparison.Key] = comparison.Outcome
				}
				if len(comparisons) != len(keys) {
					t.Errorf("the reused record decides %v, want both keys %v", maps.Collect(maps.All(comparisons)), keys)
				}
			}
		})
	}

	t.Run("keys frozen under two protocols are decided by neither", func(t *testing.T) {
		t.Parallel()
		fixture := newControlFixture(t, nil)
		fixture.run(fixture.candidate, 105, nil, nil, nil)
		apart := fixture.protocol
		apart.Comparisons = apart.Comparisons[1:]
		apart.Comparisons[0].Margin = 1
		testcheck.Must(runrecord.PublishRestorationProtocol(fixture.ctx, fixture.store, apart))(t)
		standing, err := controlEvidence(fixture.ctx, fixture.store, keys, fixture.candidate)
		if err != nil || standing.split == "" || standing.reused != nil {
			t.Fatalf("keys frozen apart stand as %+v (%v), want them refused together and nothing reused", standing, err)
		}
	})
}

// TestARestorationControlSaysWhatItCouldNotRead holds a control's run and plan to saying what they read (SQA-821): a
// record whose trial's attempt cannot be read as a serving attempt makes publishControl return the error, where it had
// judged the record without that attempt and said nothing; and a plan of one control deciding two keys, a load and a
// whole output read from the same attempts, beside one key no control can be frozen for counts three keys, where it had
// counted one a control.
func TestARestorationControlSaysWhatItCouldNotRead(t *testing.T) {
	t.Parallel()
	fixture := newControlFixture(t, nil)
	root := filepath.Join(t.TempDir(), "store")
	store := testcheck.Must(overgodb.Create(root))(t)
	testcheck.Must(store.Commit(fixture.ctx, artifact.Batch{Key: "restoration/authorities",
		Artifacts: []artifact.Descriptor{{ID: fixture.model}, {ID: fixture.recipe}, {ID: fixture.environment}}}))(t)
	protocol := testcheck.Must(runrecord.PublishRestorationProtocol(fixture.ctx, store, fixture.protocol))(t)
	testcheck.NoError(t, store.Close())
	// The trial names the protocol as its attempt: the store holds it, and it is no serving attempt.
	record := runrecord.RestorationRecord{Version: artifact.InitialDocumentVersion, Protocol: protocol.ID, Candidate: fixture.candidate,
		Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: fixture.historical}, {Arm: runrecord.ArmCandidate, Commit: fixture.candidate}},
		Trials: []runrecord.RestorationTrial{{Sequence: 1, Arm: runrecord.ArmControl, Attempt: protocol.ID, Cache: runrecord.LoadCache{FileBytes: 1000}, SetupNS: 1,
			WallNS: 1, UserNS: 1, PeakHostBytes: 1}}}
	var said bytes.Buffer
	if err := publishControl(fixture.ctx, &said, root, protocol, record); err == nil || !strings.Contains(err.Error(), protocol.ID.String()) {
		t.Errorf("publishing a record whose attempt reads as no serving attempt ended %v:\n%s\nwant the read's error, naming the attempt", err, said.String())
	}

	said.Reset()
	draft := controlDraft{comparisons: fixture.protocol.Comparisons, model: fixture.model, recipe: fixture.recipe, task: recipe.TaskImageGen, control: fixture.historical,
		wall: time.Second}
	targets := map[string]scorecard.Target{}
	for _, comparison := range fixture.protocol.Comparisons {
		targets[comparison.Key] = scorecard.Target{Value: comparison.Target}
	}
	testcheck.NoError(t, planControls(fixture.ctx, &said, "", fixture.store, []controlDraft{draft}, map[string]string{"scorecard-regressed-unresolved": "no command names its files"},
		targets, restorationOptions{candidate: fixture.candidate}))
	if header, _, _ := strings.Cut(said.String(), "\n"); !strings.Contains(header, "1 controls for 3 keys, 1 keys no control can be frozen for") {
		t.Errorf("the plan of one control of two keys beside one unresolved key opens %q; want it to count 3 keys", header)
	}
}

// TestAPlanAsksForAFreezeOnThisMachine holds a plan to the run it names: a run refuses a protocol frozen on another
// machine (controlChanges), so a plan over one asks for its freeze, where after the driver moved on 2026-12-19 it printed
// the run of eleven controls that could not start. One frozen here is not asked for again, and a record that stands for
// the candidate is reused only on the same machine.
func TestAPlanAsksForAFreezeOnThisMachine(t *testing.T) {
	t.Parallel()
	const elsewhere = "frozen on another machine"
	for name, test := range map[string]struct {
		here, measured bool
		says, not      string
	}{
		"a protocol frozen elsewhere is frozen again": {says: elsewhere, not: "reuses"},
		"a protocol frozen here stands":               {here: true, not: elsewhere},
		"a record on this machine is reused":          {here: true, measured: true, says: "reuses", not: elsewhere},
		"a record on a previous machine is history":   {measured: true, says: elsewhere, not: "reuses"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			fixture := newControlFixture(t, func(protocol *runrecord.RestorationProtocol) {
				if test.here {
					protocol.Machine = testcheck.Must(controlMachine())(t)
				}
			})
			if test.measured {
				fixture.run(fixture.candidate, 105, nil, nil, nil)
			}
			targets := map[string]scorecard.Target{}
			for _, comparison := range fixture.protocol.Comparisons {
				targets[comparison.Key] = scorecard.Target{Value: comparison.Target}
			}
			var said bytes.Buffer
			testcheck.NoError(t, planControls(fixture.ctx, &said, "", fixture.store, []controlDraft{{comparisons: fixture.protocol.Comparisons, model: fixture.model,
				recipe: fixture.recipe, task: recipe.TaskImageGen, control: fixture.historical, wall: time.Second}}, nil, targets, restorationOptions{candidate: fixture.candidate}))
			if !strings.Contains(said.String(), test.says) || strings.Contains(said.String(), test.not) {
				t.Errorf("the plan says:\n%s\nwant it to say %q and not %q", said.String(), test.says, test.not)
			}
		})
	}
}

// TestAControlTrialReadsItsInputsBytesBeforeItsDrop holds a control's trial to the bytes the store records of its inputs
// (controlIdentities, controlChanges): each input is the file of one artifact among the protocol's model and its
// manifest's components, or the protocol's model itself where it is one file, and before a trial's cache preparation
// each is read whole and identified against that artifact. A file changed in place at its own size, which the size
// check alone passed, stops the trial, as a change of size does; an input the store locates no artifact of the model
// at has no identity to verify, and the control does not run.
func TestAControlTrialReadsItsInputsBytesBeforeItsDrop(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	weightsBytes, singleBytes := bytes.Repeat([]byte("w"), 1000), []byte("a model of one file")
	weightsPath, singlePath := filepath.Join(roots.Models, "weights.safetensors"), filepath.Join(roots.Models, "single.safetensors")
	testcheck.NoError(t, os.WriteFile(weightsPath, weightsBytes, 0o600))
	testcheck.NoError(t, os.WriteFile(singlePath, singleBytes, 0o600))
	weights, single := testutil.ArtifactBytesID(t, artifact.KindFile, weightsBytes), testutil.ArtifactBytesID(t, artifact.KindModel, singleBytes)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weights}}))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "restoration/inputs",
		Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len(weightsBytes))}, {ID: single, Size: uint64(len(singleBytes))}}, Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{
			{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: weights, Kind: artifact.LocationFile, Value: weightsPath}},
			{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: single, Kind: artifact.LocationFile, Value: singlePath}},
		}}))(t)
	machine := testcheck.Must(controlMachine())(t)
	composite := runrecord.RestorationProtocol{Model: manifest.ID, Inputs: []runrecord.RestorationInput{{Path: weightsPath, Bytes: 1000}}, Machine: machine}
	identities := testcheck.Must(controlIdentities(ctx, store, composite))(t)
	if identities[weightsPath] != weights {
		t.Fatalf("the weights' recorded identity reads %v, want %s, its manifest's component located there", identities, weights)
	}
	if changed := controlChanges(composite, identities); changed != "" {
		t.Errorf("unchanged inputs read as changed: %s", changed)
	}
	testcheck.NoError(t, os.WriteFile(weightsPath, bytes.Repeat([]byte("x"), 1000), 0o600))
	if changed := controlChanges(composite, identities); !strings.Contains(changed, weightsPath+" holds other bytes than the store records of it") {
		t.Errorf("weights changed in place at their own size read as %q, want the change named", changed)
	}
	testcheck.NoError(t, os.WriteFile(weightsPath, bytes.Repeat([]byte("w"), 999), 0o600))
	if changed := controlChanges(composite, identities); !strings.Contains(changed, "holds 999 bytes, not 1000") {
		t.Errorf("weights one byte shorter read as %q, want the size named", changed)
	}
	file := runrecord.RestorationProtocol{Model: single, Inputs: []runrecord.RestorationInput{{Path: singlePath, Bytes: uint64(len(singleBytes))}}, Machine: machine}
	if identities := testcheck.Must(controlIdentities(ctx, store, file))(t); identities[singlePath] != single || controlChanges(file, identities) != "" {
		t.Errorf("a model of one file reads its identity as %v and its changes as %q, want itself and none", identities, controlChanges(file, identities))
	}
	elsewhere := runrecord.RestorationProtocol{Model: manifest.ID, Inputs: []runrecord.RestorationInput{{Path: singlePath, Bytes: uint64(len(singleBytes))}}, Machine: machine}
	if _, err := controlIdentities(ctx, store, elsewhere); err == nil || !strings.Contains(err.Error(), "records no single identity of "+singlePath) {
		t.Errorf("an input no artifact of the model is located at resolved with %v, want it named, so the control does not run", err)
	}
	// A directory view's manifest identifies its logical image. Its
	// physical inputs are frozen in the protocol on disk.
	directory := filepath.Join(roots.Models, "view")
	testcheck.WriteTextFile(t, directory, "weights", "abc")
	view := runrecord.RestorationProtocol{Model: creditView(t, store, directory), Task: recipe.TaskInference, Machine: machine, Arguments: []string{"measure", directory}}
	inputs := []map[string]any{{"path": filepath.Join(directory, "weights"), "bytes": 3, "file": testutil.ArtifactID(t, artifact.KindFile, "abc")}}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(inputs))(t), &view.Inputs))
	viewIDs := testcheck.Must(controlIdentities(ctx, store, view))(t)
	if why := controlChanges(view, viewIDs); why != "" {
		t.Fatal(why)
	}
	testcheck.WriteTextFile(t, directory, "weights", "xyz")
	if controlChanges(view, viewIDs) == "" {
		t.Fatal("a same-size change kept the view's comparison")
	}
	testcheck.WriteTextFile(t, directory, "weights", "abc")
	testcheck.WriteTextFile(t, directory, "added", "new")
	if controlChanges(view, viewIDs) == "" {
		t.Fatal("an added file kept the view's comparison")
	}
}

// TestUnapprovedControlsStartNoWork holds -restoration-controls run to starting no control the plan has not approved
// on the trunk (restoration-evidence/admission, SQA-825), as its judgment would read it (scorecard.ApprovalOf): every
// key of the protocol it runs approved for exactly its pin, since the pinned plan revision, and for exactly that
// protocol. Eleven loads' controls are frozen, two of them as one protocol. Run without the pinned revision, which the
// checkout does not hold, nothing is approved. Then a control with no decision, one whose decision is still open, one
// whose approval names another pin, one frozen again since its approval so that its key's alias binds a protocol no one
// approved, one whose approval the trunk dropped, one approved only in the checkout, one approved only on a branch off
// the trunk, and a protocol of two keys of which only one is approved, are each refused, naming the key without an
// approval, before any worktree, build, trial or record: the scratch the run builds in is never made, git registers no
// worktree, the store holds no record of the protocol, and the check reads each key unmeasured, credited nothing. A
// control the trunk approves, and one it dropped and approves again, pass the approval, to be stopped here only by
// what their trials could not read, inputs the store records no identity of.
func TestUnapprovedControlsStartNoWork(t *testing.T) {
	t.Parallel()
	names := []string{"approved", "undecided", "open", "pin", "stale", "revoked", "local", "branch", "partial", "partner", "reapproved"}
	var loads []restorationLoad
	for _, name := range names {
		loads = append(loads, restorationLoad{name: name, column: metric.Load, commit: strings.Repeat("a", 40)})
	}
	fixture := newRestorationFixture(t, loads)
	trunk := runTestGit(t, fixture.repo, "symbolic-ref", "--short", "HEAD")
	runTestGit(t, fixture.repo, "config", "overgo.trunk", "refs/heads/"+trunk)
	for _, name := range names {
		if name != "partial" && name != "partner" {
			fixture.freeze(name)
		}
	}
	fixture.freeze("partial", "partner")
	reason := "its load start was never recorded"
	approve := func(name string) map[string]any {
		return fixture.replacement(name, "replace-"+name, fixture.targets[name], fixture.protocols[name].ID, reason)
	}
	approvals := []map[string]any{approve("approved"), fixture.replacement("pin", "replace-pin", fixture.targets["pin"]+1, fixture.protocols["pin"].ID, reason),
		approve("stale"), approve("revoked"), approve("partial"), approve("reapproved")}
	open := []map[string]any{openDecision(fixture, "open", reason)}
	fixture.commitPlan("the owner approves six replacements and asks of a seventh", planMembers(t, approvals, open))
	// The stale load is frozen again after its approval: its key's alias binds the newer protocol.
	fixture.frozen = fixture.frozen.Add(time.Minute)
	fixture.freeze("stale")
	kept := slices.DeleteFunc(slices.Clone(approvals), func(approval map[string]any) bool {
		return approval["decision"] == "replace-revoked" || approval["decision"] == "replace-reapproved"
	})
	fixture.commitPlan("the owner withdraws two approvals", planMembers(t, kept, open))
	kept = append(kept, approve("reapproved"))
	committed := planMembers(t, kept, open)
	fixture.commitPlan("the owner approves one of them again", committed)

	scratch := filepath.Join(fixture.roots.Scratch(), "restoration")
	run := func(name string, pinned ...string) error {
		var said bytes.Buffer
		return runArgsIn(fixture.ctx, fixture.roots, append([]string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys[name]}, pinned...), &said)
	}
	records := func(name string) int {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		return len(testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, fixture.protocols[name].ID))(t))
	}
	refused := func(name, unapproved string, err error) {
		t.Helper()
		_, made := os.Stat(scratch)
		worktrees := strings.Count(runTestGit(t, fixture.repo, "worktree", "list", "--porcelain"), "worktree ")
		if err == nil || !strings.Contains(err.Error(), "has not approved") || !strings.Contains(err.Error(), fixture.keys[unapproved]) || made == nil || worktrees != 1 ||
			records(name) != 0 {
			t.Errorf("the %s load's run = %v, with its scratch made %t, %d worktrees and %d records; want it refused naming %s's key, and none of them made",
				name, err, made == nil, worktrees, records(name), unapproved)
		}
	}
	refused("approved", "approved", run("approved"))
	for _, name := range []string{"undecided", "open", "pin", "stale", "revoked"} {
		refused(name, name, run(name, fixture.pinned))
	}
	refused("partial", "partner", run("partial", fixture.pinned))
	fixture.writePlan(planMembers(t, append(slices.Clone(kept), approve("local")), open))
	refused("local", "local", run("local", fixture.pinned))
	fixture.writePlan(committed)
	runTestGit(t, fixture.repo, "switch", "-q", "-c", "side")
	fixture.commitPlan("a branch approves one more", planMembers(t, append(slices.Clone(kept), approve("branch")), open))
	refused("branch", "branch", run("branch", fixture.pinned))
	runTestGit(t, fixture.repo, "switch", "-q", trunk)

	controls, _, output, _ := fixture.check(metric.Load)
	for _, name := range names {
		if !strings.HasPrefix(controls[name], "unmeasured: ") {
			t.Errorf("after the refused runs the %s load's control says %q; want it unmeasured, credited nothing:\n%s", name, controls[name], output)
		}
	}
	for _, name := range []string{"approved", "reapproved"} {
		if err := run(name, fixture.pinned); err == nil || strings.Contains(err.Error(), "has not approved") || !strings.Contains(err.Error(), "records no single identity") {
			t.Errorf("the %s load's run = %v; want it past the approval, stopped by the identity of inputs the fixture does not record", name, err)
		}
	}
}

// TestControlPlanningAndJudgmentAgreeAcrossRetries holds a plan, a run and a check to one choice of the record that
// stands for a key's control (restoration-evidence/admission), where the plan had reused the first exact record by
// identity and the check the newest-measured. Five approved controls are each run twice for the commit judged: one
// restored both times; one regressed and then restored on a retry; one restored and then regressed; one short of its
// trials and then restored; and one whose first run found the machine changed, a recorded change that makes it no
// evidence, and then restored. The plan and the check read the first and the last as restored, and each other as
// inconclusive, naming the records that disagree: a loss or a short record is kept beside the later run, never
// overruled by it, and which of two disagreeing records came first changes nothing. A run of the restored control
// starts nothing, its record standing already, and a second check says what the first did.
func TestControlPlanningAndJudgmentAgreeAcrossRetries(t *testing.T) {
	t.Parallel()
	names := []string{"again", "lost", "won", "short", "changed"}
	var loads []restorationLoad
	for _, name := range names {
		loads = append(loads, restorationLoad{name: name, column: metric.Load, commit: strings.Repeat("a", 40)})
	}
	fixture := newRestorationFixture(t, loads)
	reason := "its load start was never recorded"
	var approvals []map[string]any
	for _, name := range names {
		fixture.freeze(name)
		approvals = append(approvals, fixture.replacement(name, "replace-"+name, fixture.targets[name], fixture.protocols[name].ID, reason))
	}
	head := fixture.commitPlan("the owner approves five replacements", planMembers(t, approvals, nil))
	first, retry, trials := time.Now().Add(time.Minute), time.Now().Add(time.Hour), 2*scorecard.RestorationTrials
	for name, loads := range map[string][2]float64{"again": {105, 104}, "lost": {140, 105}, "won": {105, 140}, "short": {105, 105}, "changed": {105, 105}} {
		measured := trials
		if name == "short" {
			measured = trials - 1
		}
		fixture.measureWith(name, head, loads[0], first, measured, func(trial *runrecord.RestorationTrial) {
			if name == "changed" && trial.Sequence == 4 {
				*trial = runrecord.RestorationTrial{Sequence: trial.Sequence, Arm: trial.Arm, Changed: "the machine: its identity differs"}
			}
		})
		fixture.measure(name, head, loads[1], retry, trials)
	}

	var planned bytes.Buffer
	testcheck.NoError(t, runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "plan", fixture.pinned}, &planned))
	byKey := map[string]string{}
	for name, key := range fixture.keys {
		byKey[key] = name
	}
	plans, current := map[string]string{}, ""
	for line := range strings.Lines(planned.String()) {
		if header, _, found := strings.Cut(line, ": control "); found && !strings.HasPrefix(line, " ") {
			_, key, _ := strings.Cut(header, ". ")
			current = byKey[key]
			continue
		}
		if said := strings.TrimSpace(line); current != "" && plans[current] == "" && (strings.HasPrefix(said, "reuses ") || strings.HasPrefix(said, "inconclusive: ")) {
			plans[current] = said
		}
	}
	controls, _, checked, _ := fixture.check(metric.Load)
	disagree := "the records that stand for the code judged disagree"
	for name, want := range map[string][2]string{
		"again": {"reuses ", "restored: "}, "lost": {"inconclusive: " + disagree, "inconclusive: " + disagree},
		"won": {"inconclusive: " + disagree, "inconclusive: " + disagree}, "short": {"inconclusive: " + disagree, "inconclusive: " + disagree},
		"changed": {"reuses ", "restored: "},
	} {
		if !strings.HasPrefix(plans[name], want[0]) || !strings.HasPrefix(controls[name], want[1]) {
			t.Errorf("the %s control is planned as %q and checked as %q; want %q and %q:\n%s\n%s", name, plans[name], controls[name], want[0], want[1], planned.String(), checked)
		}
	}
	if !strings.HasSuffix(plans["again"], ": restored") {
		t.Errorf("the plan reuses %q for the control restored twice; want a restored record", plans["again"])
	}

	store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	before := len(testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, fixture.protocols["again"].ID))(t))
	testcheck.NoError(t, store.Close())
	var said bytes.Buffer
	err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["again"], fixture.pinned}, &said)
	store = testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	after := len(testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, fixture.protocols["again"].ID))(t))
	testcheck.NoError(t, store.Close())
	if _, made := os.Stat(filepath.Join(fixture.roots.Scratch(), "restoration")); err == nil || !strings.Contains(err.Error(), "a new run needs a recorded change") || after != before || made == nil {
		t.Errorf("a run of the control whose record stands = %v, with %d records where %d stood and its scratch made %t; want it refused, starting nothing",
			err, after, before, made == nil)
	}
	if _, _, again, _ := fixture.check(metric.Load); again != checked {
		t.Errorf("a second check says\n%s\nwant what the first said:\n%s", again, checked)
	}
}

// TestAResumedControlSetsAsideWhatItsTrialLeft holds a restoration run that ended early to resuming only what it lacks, with the
// attempts it left set aside before anything reads them (restoration-evidence/admission): a historical arm publishes
// its attempts as a live run does, so a trial that died left its attempt live, where the next measurement would have
// read the historical build's reading as the cell's. The run's journal keeps two completed trials and the third,
// claimed, unfinished; the third's attempt is in the store, handed off by nothing. Run again, the control sets that
// attempt aside, keeps the two trials, builds both arms and runs from the third on, here ending there as the trial finds
// the machine changed; it publishes one record of the three trials and removes its journal and folder.
func TestAResumedControlSetsAsideWhatItsTrialLeft(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("resumed-control"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	fixture := newRestorationFixture(t, []restorationLoad{{name: "resumed", column: metric.Load, commit: strings.Repeat("a", 40)}})
	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", "package main\n\nfunc main() {}\n")
	runTestGit(t, fixture.repo, "add", "-A")
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "the arms' command")
	fixture.historical = runTestGit(t, fixture.repo, "rev-parse", "HEAD")
	// The control loads one file, a model of its own whose identity the store records where it lies.
	weights := []byte("the resumed control's model, one file")
	path := filepath.Join(fixture.roots.Models, "resumed.safetensors")
	testcheck.NoError(t, os.MkdirAll(fixture.roots.Models, 0o755))
	testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
	model := testutil.ArtifactBytesID(t, artifact.KindModel, weights)
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	testcheck.Must(artifact.CommitBatch(fixture.ctx, store, artifact.Batch{Key: "restoration/resumed model", Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(len(weights))}},
		Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: model, Kind: artifact.LocationFile, Value: path}}}}))(t)
	testcheck.NoError(t, store.Close())
	fixture.models["resumed"], fixture.inputs = model, map[string]runrecord.RestorationInput{"resumed": {Path: path, Bytes: uint64(len(weights))}}
	fixture.machine = "host before the interrupted run"
	protocol := fixture.freeze("resumed")
	head := fixture.commitPlan("the owner approves the replacement", planMembers(t, []map[string]any{
		fixture.replacement("resumed", "replace-resumed", fixture.targets["resumed"], protocol.ID, "its load start was never recorded")}, nil))

	store = testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	_, after := store.Head()
	orphan := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
		Model: protocol.Model, Recipe: protocol.Recipe, Environment: fixture.environment, Task: protocol.Task, CodeCommit: protocol.Control,
		Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Second),
		Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(90 * time.Millisecond)}}}))(t).ID
	testcheck.NoError(t, store.Close())
	folder := filepath.Join(fixture.roots.Scratch(), "restoration", "run-"+strings.TrimPrefix(protocol.ID.String(), "evidence:sha256:")[:12]+"-"+head[:12])
	testcheck.WriteTextFile(t, folder, "journal.json", fmt.Sprintf(`{"record": {"version": 1, "protocol": %q, "candidate": %q, "trials": [
		{"sequence": 1, "arm": "control", "failure": "exit 1: the first trial"}, {"sequence": 2, "arm": "candidate", "failure": "exit 1: the second trial"}]},
		"pending": {"version": 1, "protocol": %q, "arm": "control", "sequence": 3, "model": %q, "recipe": %q, "commit": %q, "after": %d}}`,
		protocol.ID, head, protocol.ID, protocol.Model, protocol.Recipe, protocol.Control, after))

	var said bytes.Buffer
	err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["resumed"], fixture.pinned}, &said)
	store = testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	dependents := testcheck.Must(store.Children(fixture.ctx, orphan))(t)
	records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, protocol.ID))(t)
	var sequences []int
	if len(records) == 1 {
		for _, trial := range records[0].Trials {
			sequences = append(sequences, trial.Sequence)
		}
	}
	_, left := os.Stat(folder)
	if err != nil || len(dependents) == 0 || !slices.Equal(sequences, []int{1, 2, 3}) || records[0].Trials[2].Changed == "" || left == nil {
		t.Fatalf("the resumed run = %v, with the orphan's %d dependents, records %d with trials %v, and its folder left %t:\n%s\n"+
			"want the orphan set aside, one record of the two kept trials and the third run again, and the folder removed", err, len(dependents), len(records), sequences,
			left == nil, said.String())
	}
}

// TestAHistoricalArmsOneAttemptHandoffIsRead holds a restoration trial to reading a historical arm's handoff in the form
// its build wrote (restoration-trials/handoff, servingattempt.ReadHandoff): builds from 65e40939c until
// contended-siblings/do (0693992c4, SQA-739) hand off their measured request's attempt as one ID, a JSON string, where
// later builds write a list, and the first pair on the card failed every control trial on it, the arm read as handing
// off no serving attempt. Both arms here are such a build, writing the one-ID form of a published attempt; every trial
// of the run's record names that attempt, none failing.
func TestAHistoricalArmsOneAttemptHandoffIsRead(t *testing.T) {
	// The trials run as under a measurement that holds the quiet machine already: no machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	fixture := newRestorationFixture(t, []restorationLoad{{name: "historical", column: metric.Load, commit: strings.Repeat("a", 40)}})
	weights := []byte("the historical control's model, one file")
	path := filepath.Join(fixture.roots.Models, "historical.safetensors")
	testcheck.NoError(t, os.MkdirAll(fixture.roots.Models, 0o755))
	testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
	model := testutil.ArtifactBytesID(t, artifact.KindModel, weights)
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	testcheck.Must(artifact.CommitBatch(fixture.ctx, store, artifact.Batch{Key: "restoration/historical model", Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(len(weights))}},
		Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: model, Kind: artifact.LocationFile, Value: path}}}}))(t)
	handedOff := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
		Model: model, Recipe: fixture.scopes["historical"], Environment: fixture.environment, Task: recipe.TaskForecast, CodeCommit: strings.Repeat("a", 40),
		Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Second),
		Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(100 * time.Millisecond)}}}))(t).ID
	testcheck.NoError(t, store.Close())

	// The arms' command writes the measured attempt's ID alone, as cmd/recipe's handoffAttempt did before SQA-739.
	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", fmt.Sprintf("package main\n\nimport \"os\"\n\nfunc main() {\n"+
		"\tif os.WriteFile(os.Getenv(%q), []byte(%q), 0o600) != nil {\n\t\tos.Exit(1)\n\t}\n}\n", servingattempt.OutputEnvironment, `"`+handedOff.String()+`"`))
	runTestGit(t, fixture.repo, "add", "-A")
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "a historical arm's command")
	fixture.historical = runTestGit(t, fixture.repo, "rev-parse", "HEAD")
	fixture.machine = testcheck.Must(controlMachine())(t)
	fixture.models["historical"], fixture.inputs = model, map[string]runrecord.RestorationInput{"historical": {Path: path, Bytes: uint64(len(weights))}}
	protocol := fixture.freeze("historical")
	fixture.commitPlan("the owner approves the replacement", planMembers(t, []map[string]any{
		fixture.replacement("historical", "replace-historical", fixture.targets["historical"], protocol.ID, "its load start was never recorded")}, nil))

	var said bytes.Buffer
	err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["historical"], fixture.pinned}, &said)
	store = testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, protocol.ID))(t)
	if err != nil || len(records) != 1 || len(records[0].Trials) != 2*protocol.Trials || slices.ContainsFunc(records[0].Trials, func(trial runrecord.RestorationTrial) bool {
		return trial.Attempt != handedOff || trial.Failure != "" || trial.Changed != ""
	}) {
		t.Fatalf("the run of arms that hand off one attempt ID = %v, records %+v:\n%s\nwant one record whose every trial names %s, none failing", err, records, said.String(), handedOff)
	}
}

// TestARunClosesAnotherCandidatesOrphanedClaim holds a restoration run to clearing the claim a run of another candidate
// left open on a cell it measures (restoration-trials/orphaned-claim): the first pilot's run, stopped at its seventh
// trial, left its control arm's claim, and every later run, of any other candidate, died on it with an alias
// compare-and-set, as no command cleared it. Here that run's journal names the claim, open in the store, with an
// attempt it held. While that run's folder lock is held, as by its process, the run is refused, naming that folder,
// and the claim stays open. Once the lock is free, its process gone, the run closes the claim, the attempt staying set
// aside by name, removes that run's folder, whose trials cannot resume under this candidate, and runs and publishes
// every trial of its own.
func TestARunClosesAnotherCandidatesOrphanedClaim(t *testing.T) {
	// The trials run as under a measurement that holds the quiet machine already: no machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	fixture := newRestorationFixture(t, []restorationLoad{{name: "claimed", column: metric.Load, commit: strings.Repeat("a", 40)}})
	weights := []byte("the claimed control's model, one file")
	path := filepath.Join(fixture.roots.Models, "claimed.safetensors")
	testcheck.NoError(t, os.MkdirAll(fixture.roots.Models, 0o755))
	testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
	model := testutil.ArtifactBytesID(t, artifact.KindModel, weights)
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	testcheck.Must(artifact.CommitBatch(fixture.ctx, store, artifact.Batch{Key: "restoration/claimed model", Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(len(weights))}},
		Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: model, Kind: artifact.LocationFile, Value: path}}}}))(t)
	attempt := func(commit string) artifact.ID {
		return testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
			Model: model, Recipe: fixture.scopes["claimed"], Environment: fixture.environment, Task: recipe.TaskForecast, CodeCommit: commit,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Second),
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(100 * time.Millisecond)}}}))(t).ID
	}
	handedOff := attempt(strings.Repeat("a", 40))
	testcheck.NoError(t, store.Close())

	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", trialAttemptsCommand(handedOff))
	runTestGit(t, fixture.repo, "add", "-A")
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "the arms' command")
	fixture.historical = runTestGit(t, fixture.repo, "rev-parse", "HEAD")
	fixture.machine = testcheck.Must(controlMachine())(t)
	fixture.models["claimed"], fixture.inputs = model, map[string]runrecord.RestorationInput{"claimed": {Path: path, Bytes: uint64(len(weights))}}
	protocol := fixture.freeze("claimed")
	fixture.commitPlan("the owner approves the replacement", planMembers(t, []map[string]any{
		fixture.replacement("claimed", "replace-claimed", fixture.targets["claimed"], protocol.ID, "its load start was never recorded")}, nil))

	// A run of another candidate stopped at its seventh trial, its control arm's claim open and an attempt under it.
	store = testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	_, after := store.Head()
	claim := testcheck.Must(runrecord.OpenRestorationClaim(fixture.ctx, store, runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: protocol.ID,
		Arm: runrecord.ArmControl, Sequence: 7, Model: model, Recipe: protocol.Recipe, Commit: protocol.Control, After: after}))(t)
	orphan := attempt(protocol.Control)
	testcheck.NoError(t, store.Close())
	other := strings.Repeat("b", 40)
	folder := filepath.Join(fixture.roots.Scratch(), "restoration", "run-"+strings.TrimPrefix(protocol.ID.String(), "evidence:sha256:")[:12]+"-"+other[:12])
	testcheck.WriteTextFile(t, folder, "journal.json", fmt.Sprintf(`{"record": {"version": 1, "protocol": %q, "candidate": %q, "trials": [
		{"sequence": 1, "arm": "control", "failure": "the old reader"}, {"sequence": 2, "arm": "candidate", "failure": "the old reader"}]},
		"pending": {"version": 1, "protocol": %q, "arm": "control", "sequence": 7, "model": %q, "recipe": %q, "commit": %q, "after": %d}}`,
		protocol.ID, other, protocol.ID, model, protocol.Recipe, protocol.Control, after))
	run := func() (string, error) {
		var said bytes.Buffer
		err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["claimed"], fixture.pinned}, &said)
		return said.String(), err
	}
	open := func() bool {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		_, found, err := runrecord.OpenRestorationClaimOf(fixture.ctx, store, model, protocol.Recipe, protocol.Control)
		testcheck.NoError(t, err)
		return found
	}

	held := testcheck.Must(processlock.Acquire(filepath.Join(folder, "restoration_run.lock"), 0o600))(t)
	said, err := run()
	testcheck.NoError(t, held.Close())
	if err == nil || !strings.Contains(err.Error(), folder) || !open() {
		t.Fatalf("a run beside the live run that holds the claim = %v, with the claim open %t:\n%s\nwant it refused naming that run's folder %s, the claim left open",
			err, open(), said, folder)
	}

	said, err = run()
	store = testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	dependents := testcheck.Must(store.Children(fixture.ctx, orphan))(t)
	records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, protocol.ID))(t)
	_, left := os.Stat(folder)
	if err != nil || open() || len(dependents) == 0 || left == nil || len(records) != 1 || len(records[0].Trials) != 2*protocol.Trials ||
		slices.ContainsFunc(records[0].Trials, func(trial runrecord.RestorationTrial) bool {
			return trial.Attempt != handedOff || trial.Failure != "" || trial.Changed != ""
		}) {
		t.Fatalf("the run once the other run is gone = %v: claim %s open %t, the orphan's %d dependents, its folder left %t, records %+v:\n%s\n"+
			"want the claim closed, the orphan set aside, the folder removed, and one record of every trial", err, claim.ID, open(), len(dependents), left == nil, records, said)
	}
}

// TestAResidentStartIsPreparedBeforeEachTrial holds a resident-start control to beginning every trial from the start
// its protocol froze, its inputs read whole into the page cache and counted resident page by page before the arm runs
// (restoration-trials/resident-start). The run had only counted what was resident, relying on the identity read and the
// previous trial's load to warm the inputs, and TabFM's first trial began with 5.74 of its 6.56 GB resident, so no
// trial of its record was compared. Here the data root lies on a tmpfs and the model is one file of holes, which
// neither a read of its bytes against their identity nor the arms, which read nothing of it, bring into the page cache:
// it begins cold, and every trial of the run's record begins with all of it resident.
func TestAResidentStartIsPreparedBeforeEachTrial(t *testing.T) {
	// The model is a file of holes on a tmpfs, which keeps no page of a hole a read reads, so the identity read before
	// each trial leaves it as cold as it found it and only the run's preparation can make it resident. The fixture's
	// data root, which must hold the model, is made there: t.TempDir makes its folder under GOTMPDIR where that is set,
	// and the gate sets GOTMPDIR to its folder on the data volume, whose filesystem keeps every page a read reads, so the
	// check's first form, which moved TMPDIR alone, passed there without the preparation.
	shm := testcheck.Must(os.MkdirTemp("/dev/shm", "overgo-resident-start-"))(t)
	t.Cleanup(func() { testcheck.NoError(t, os.RemoveAll(shm)) })
	t.Setenv("GOTMPDIR", shm)
	t.Setenv("TMPDIR", shm)
	// The trials run as under a measurement that holds the quiet machine already: no machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	const modelBytes = 64 << 10
	fixture, protocol, path := runnableRestoration(t, runrecord.LoadStartResident, modelBytes)
	if read, err := artifact.IdentifyFile(artifact.KindModel, path); err != nil || read != protocol.Model {
		t.Fatalf("the model of holes reads as %s (%v); want %s", read, err, protocol.Model)
	}
	if _, resident, err := processmeasure.PageCacheResident(path); err != nil || resident != 0 {
		t.Fatalf("the model of holes holds %d bytes resident after a read of all its bytes, as each trial's identity read is (%v); want none, so that only a prepared start makes it resident", resident, err)
	}

	var said bytes.Buffer
	err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["resident"], fixture.pinned}, &said)
	store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, protocol.ID))(t)
	if err != nil || len(records) != 1 || len(records[0].Trials) != 2*protocol.Trials || slices.ContainsFunc(records[0].Trials, func(trial runrecord.RestorationTrial) bool {
		return trial.Cache.FileBytes != modelBytes || trial.Cache.ResidentBytes != modelBytes || trial.Failure != "" || trial.Changed != ""
	}) {
		t.Fatalf("the resident-start run = %v, records %+v:\n%s\nwant one record whose every trial began with all %d bytes of its model resident", err, records, said.String(), modelBytes)
	}
}

// trialAttemptsEnvironment names, to a restoration fixture's arms' command (trialAttemptsCommand), a file listing one
// attempt a line: the command started for a trial hands off the attempt on the trial's line, read from the sequence its
// handoff is named by (runTrial's attempts-<sequence>.json), so each trial hands off an attempt of its own.
const trialAttemptsEnvironment = "OVERGO_FIXTURE_TRIAL_ATTEMPTS"

// trialAttemptsCommand is a restoration fixture's arms' command: it hands off, as a list, the attempt
// trialAttemptsEnvironment's file lists for its trial where the environment names one, and handed otherwise.
func trialAttemptsCommand(handed artifact.ID) string {
	return fmt.Sprintf(`package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func main() {
	output, handed := os.Getenv(%q), %q
	if listed := os.Getenv(%q); listed != "" {
		data, err := os.ReadFile(listed)
		sequence, number := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(filepath.Base(output), "attempts-"), ".json"))
		lines := strings.Fields(string(data))
		if err != nil || number != nil || sequence < 1 || sequence > len(lines) {
			os.Exit(1)
		}
		handed = lines[sequence-1]
	}
	if os.WriteFile(output, []byte("[\""+handed+"\"]"), 0o600) != nil {
		os.Exit(1)
	}
}
`, servingattempt.OutputEnvironment, handed.String(), trialAttemptsEnvironment)
}

// runnableRestoration is a restoration fixture whose one load, "resident", replaces a target by a protocol frozen from
// start over a model of modelBytes bytes of holes in the fixture's models, whose arms' command hands off a serving
// attempt of it (trialAttemptsCommand), approved by the plan: a run of its control runs every trial. It answers the
// fixture, the protocol and the model's path.
func runnableRestoration(t *testing.T, start runrecord.LoadStart, modelBytes int64) (*restorationFixture, runrecord.RestorationProtocol, string) {
	t.Helper()
	fixture := newRestorationFixture(t, []restorationLoad{{name: "resident", column: metric.Load, commit: strings.Repeat("a", 40)}})
	path := filepath.Join(fixture.roots.Models, "resident.safetensors")
	testcheck.NoError(t, os.MkdirAll(fixture.roots.Models, 0o755))
	holes := testcheck.Must(os.Create(path))(t)
	testcheck.NoError(t, errors.Join(holes.Truncate(modelBytes), holes.Close()))
	model := testutil.ArtifactBytesID(t, artifact.KindModel, make([]byte, modelBytes))
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	testcheck.Must(artifact.CommitBatch(fixture.ctx, store, artifact.Batch{Key: "restoration/resident model", Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(modelBytes)}},
		Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: model, Kind: artifact.LocationFile, Value: path}}}}))(t)
	handedOff := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
		Model: model, Recipe: fixture.scopes["resident"], Environment: fixture.environment, Task: recipe.TaskForecast, CodeCommit: strings.Repeat("a", 40),
		Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Second),
		Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(100 * time.Millisecond)}}}))(t).ID
	testcheck.NoError(t, store.Close())

	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", trialAttemptsCommand(handedOff))
	runTestGit(t, fixture.repo, "add", "-A")
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "the arms' command")
	fixture.historical = runTestGit(t, fixture.repo, "rev-parse", "HEAD")
	fixture.machine, fixture.start = testcheck.Must(controlMachine())(t), start
	fixture.models["resident"], fixture.inputs = model, map[string]runrecord.RestorationInput{"resident": {Path: path, Bytes: uint64(modelBytes)}}
	protocol := fixture.freeze("resident")
	fixture.commitPlan("the owner approves the replacement", planMembers(t, []map[string]any{
		fixture.replacement("resident", "replace-resident", fixture.targets["resident"], protocol.ID, "its load start was never recorded")}, nil))
	return fixture, protocol, path
}

// TestRestorationPreparesInsideMeasurement holds a restoration trial to one turn of the machine from its first read of
// its inputs to its binary's end (SQA-828): a trial that waits for the machine, the test holding its shared side as a
// landing's checks do, reads nothing of its inputs while it waits, so a turn that never comes leaves a resident start's
// model of holes cold and records no counts and no setup, only that its turn never came, from a dropped start as from a
// resident one. The checks and the start had been taken before the turn, and TabFM's trials then waited up to 2 min 10 s
// beside a landing's lanes after 6.56 GB were read in. A trial whose inputs changed still runs nothing and records the
// change.
func TestRestorationPreparesInsideMeasurement(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("restore-prepare"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	roots, _ := overgodbtest.DataRoot(t)
	const modelBytes = 64 << 10
	machine := testcheck.Must(controlMachine())(t)
	never := controlArm{worktree: filepath.Join(t.TempDir(), "arm"), binary: filepath.Join(t.TempDir(), "never-run")}
	// trialOf is the protocol of one model of holes at path from start, and its recorded identity.
	trialOf := func(path string, start runrecord.LoadStart) (runrecord.RestorationProtocol, map[string]artifact.ID) {
		holes := testcheck.Must(os.Create(path))(t)
		testcheck.NoError(t, errors.Join(holes.Truncate(modelBytes), holes.Close()))
		model := testutil.ArtifactBytesID(t, artifact.KindModel, make([]byte, modelBytes))
		return runrecord.RestorationProtocol{Model: model, Inputs: []runrecord.RestorationInput{{Path: path, Bytes: modelBytes}}, Machine: machine,
			Start: start, Task: recipe.TaskForecast}, map[string]artifact.ID{path: model}
	}
	checks, _, err := quietmachine.Await(t.Context(), quietmachine.Current(), false, func() {})
	testcheck.NoError(t, err)
	for _, start := range []runrecord.LoadStart{runrecord.LoadStartResident, runrecord.LoadStartDropped} {
		path := filepath.Join(roots.Models, string(start)+".safetensors")
		protocol, identities := trialOf(path, start)
		ctx, stop := context.WithCancelCause(t.Context())
		waits := &stopOn{needle: "measuring: waiting", stop: stop}
		trial, attempts := runTrial(ctx, waits, roots, protocol, identities, runrecord.ArmControl, never, 1)
		stop(nil)
		if _, resident, err := processmeasure.PageCacheResident(path); err != nil || resident != 0 {
			t.Errorf("a %s start's trial whose turn never came left %d bytes of its model resident (%v); want none read while it waited", start, resident, err)
		}
		if !strings.Contains(waits.said.String(), "measuring: waiting") || trial.Cache != (runrecord.LoadCache{}) || trial.SetupNS != 0 || trial.Changed != "" ||
			!strings.Contains(trial.Failure, "the quiet machine") || len(attempts) != 0 {
			t.Errorf("a %s start's trial whose turn never came = %+v, %d attempts, having said %q; want it to wait, record no counts, setup or change, and say its turn never came",
				start, trial, len(attempts), waits.said.String())
		}
	}
	testcheck.NoError(t, checks())

	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	path := filepath.Join(roots.Models, "changed.safetensors")
	protocol, identities := trialOf(path, runrecord.LoadStartResident)
	testcheck.NoError(t, os.WriteFile(path, bytes.Repeat([]byte("x"), modelBytes), 0o600))
	if trial, _ := runTrial(t.Context(), &bytes.Buffer{}, roots, protocol, identities, runrecord.ArmControl, never, 1); !strings.Contains(trial.Changed, "holds other bytes") ||
		trial.Failure != "" || trial.Cache != (runrecord.LoadCache{}) {
		t.Errorf("a trial whose input changed = %+v; want the change named, nothing run and no counts", trial)
	}
}

// TestAContendedRecordLetsTheControlRunAgain holds the reuse rule to what a record says of its code (SQA-831): a record
// short only by the work measured beside its trials, a compile beside four of them, as the series at 44b9ab95e kept
// Nemotron's and Wan's, stands for no commit: a run of the control is admitted, and the record that run publishes stands
// alone, the contended one kept beside it, never hidden. A record short by a failed candidate trial stands, and a run of
// its control still needs a recorded change.
func TestAContendedRecordLetsTheControlRunAgain(t *testing.T) {
	// The trials run as under a measurement that holds the quiet machine already: no machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	const modelBytes = 64 << 10
	run := func(fixture *restorationFixture) error {
		var said bytes.Buffer
		if err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["resident"], fixture.pinned}, &said); err != nil {
			return fmt.Errorf("%w\n%s", err, said.String())
		}
		return nil
	}
	// measured publishes a run of the fixture's control for the checkout's commit, every trial changed by change, and
	// answers the record.
	measured := func(fixture *restorationFixture, protocol runrecord.RestorationProtocol, change func(*runrecord.RestorationTrial)) runrecord.RestorationRecord {
		head := runTestGit(t, fixture.repo, "rev-parse", "HEAD")
		fixture.measureWith("resident", head, 100, time.Now(), 2*protocol.Trials, func(trial *runrecord.RestorationTrial) {
			trial.Cache.FileBytes = modelBytes
			change(trial)
		})
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, protocol.ID))(t)
		if len(records) != 1 {
			t.Fatalf("the fixture holds %d records of its protocol, want the one it published", len(records))
		}
		return records[0]
	}

	t.Run("short by its conditions", func(t *testing.T) {
		fixture, protocol, _ := runnableRestoration(t, runrecord.LoadStartDropped, modelBytes)
		head := runTestGit(t, fixture.repo, "rev-parse", "HEAD")
		contended := measured(fixture, protocol, func(trial *runrecord.RestorationTrial) {
			if slices.Contains([]int{5, 6, 8, 9}, trial.Sequence) {
				trial.Competing = []string{"compile", "go"}
			}
		})
		const aside = "short only by the work measured beside it"

		// Each trial of the run hands off an attempt of its own, of its arm's commit, in the order the trials run.
		store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
		var listed []string
		for index := range 2 * protocol.Trials {
			code := protocol.Control
			if index%2 == 1 {
				code = head
			}
			observation := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
				Model: protocol.Model, Recipe: protocol.Recipe, Environment: fixture.environment, Task: protocol.Task, CodeCommit: code, Outcome: runrecord.OutcomeSucceeded,
				StartedUnixNS: time.Now().Add(time.Hour + time.Duration(index)*time.Second).UnixNano(), MeasuredNS: uint64(200 * time.Millisecond),
				Phases:    []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(100 * time.Millisecond)}},
				Resources: runrecord.ServingResources{PeakDeviceBytes: 1 << 20}}))(t)
			listed = append(listed, observation.ID.String())
		}
		testcheck.NoError(t, store.Close())
		attempts := filepath.Join(t.TempDir(), "attempts")
		testcheck.NoError(t, os.WriteFile(attempts, []byte(strings.Join(listed, "\n")+"\n"), 0o600))
		t.Setenv(trialAttemptsEnvironment, attempts)
		ran := run(fixture)

		store = testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		standing, others, err := standingRecords(fixture.ctx, store, nil, protocol, head)
		testcheck.NoError(t, err)
		if ran != nil || len(standing) != 1 || standing[0].verdict.Record == contended.ID || len(others) != 1 || others[0].verdict.Record != contended.ID ||
			!strings.Contains(others[0].why, aside) {
			t.Fatalf("a run after a record its compile kept short = %v; the records standing are %+v and set aside %+v; want the run admitted, its record standing alone and the contended one set aside as %s",
				ran, standing, others, aside)
		}
	})

	t.Run("short by its code", func(t *testing.T) {
		fixture, protocol, _ := runnableRestoration(t, runrecord.LoadStartDropped, modelBytes)
		measured(fixture, protocol, func(trial *runrecord.RestorationTrial) {
			if trial.Sequence == 10 {
				trial.Failure = "exit 1: device lost"
			}
		})
		if err := run(fixture); err == nil || !strings.Contains(err.Error(), "a new run needs a recorded change") {
			t.Fatalf("a run after a record a failed candidate trial kept short = %v; want it refused, the record standing", err)
		}
	})
}

// answerCalibrations commits the owner's answers to the cap decision capID, 4 ms, to the paired judges' levels and to
// the calibrations' trials an arm, rounds, as the landing after the plan that asked them records them, returning that
// landing (decided.AnsweringLanding).
func (fixture *restorationFixture) answerCalibrations(capID string, rounds int) string {
	t := fixture.t
	t.Helper()
	capQuestion, levelsQuestion, roundsQuestion := "What loss on this load is still restored?", "At what confidence and power?", "How many trials an arm?"
	trials := fmt.Sprintf("%d trials an arm", rounds)
	asked := []map[string]any{
		{"id": capID, "question": capQuestion, "options": []string{"4 ms: its filed slack", "no cap"}, "recommendation": "4 ms: its filed slack",
			"blocks": []string{"restoration-controls/allowances"}, "asked": "2026-12-13"},
		{"id": "paired-judge-levels", "question": levelsQuestion, "options": []string{"one-sided confidence 0.95 and power 0.80", "one-sided confidence 0.99 and power 0.90"},
			"recommendation": "one-sided confidence 0.95 and power 0.80", "blocks": []string{"restoration-controls/allowances"}, "asked": "2026-12-13"},
		{"id": "paired-calibration-rounds", "question": roundsQuestion, "options": []string{trials, "5 trials an arm"},
			"recommendation": trials, "blocks": []string{"restoration-controls/allowances"}, "asked": "2026-12-13"},
	}
	fixture.commitPlan("the owner is asked", planMembers(t, nil, asked))
	return fixture.commitPlan("plan: the owner answers\n\nPlan, since the last landing:\n- decision "+capID+" answered: "+capQuestion+" Answer: 4 ms: its filed slack\n"+
		"- decision paired-judge-levels answered: "+levelsQuestion+" Answer: one-sided confidence 0.95 and power 0.80: the conventional levels\n"+
		"- decision paired-calibration-rounds answered: "+roundsQuestion+" Answer: "+trials, "")
}

// publishCalibrationRecord publishes a record of the calibration id frozen on terms, both arms its control: its i-th
// load, from 0, reads load(i), its first trial begins at started, and change, where given, changes each trial; it answers
// the record.
func (fixture *restorationFixture) publishCalibrationRecord(id artifact.ID, terms runrecord.RestorationProtocol, load func(int) float64, started time.Time,
	change func(*runrecord.RestorationTrial)) artifact.ID {
	t := fixture.t
	t.Helper()
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	record := runrecord.RestorationRecord{Version: artifact.InitialDocumentVersion, Protocol: id, Candidate: terms.Control,
		Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: terms.Control, SetupNS: 1}, {Arm: runrecord.ArmCandidate, Commit: terms.Control, SetupNS: 1}}}
	for index := range 2 * terms.Trials {
		arm := runrecord.ArmControl
		if index%2 == 1 {
			arm = runrecord.ArmCandidate
		}
		attempt := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
			Model: terms.Model, Recipe: terms.Recipe, Environment: fixture.environment, Task: terms.Task, CodeCommit: terms.Control, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started.Add(time.Duration(index) * time.Second).UnixNano(), MeasuredNS: uint64(time.Second),
			Phases:    []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(load(index) * float64(time.Millisecond))}},
			Resources: runrecord.ServingResources{PeakDeviceBytes: 1 << 20}}))(t)
		trial := runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: terms.InputBytes()}, SetupNS: 1,
			Attempt: attempt.ID, WallNS: uint64(time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: 1 << 30}
		if change != nil {
			change(&trial)
		}
		record.Trials = append(record.Trials, trial)
	}
	return testcheck.Must(runrecord.PublishRestorationRecord(fixture.ctx, store, record))(t).ID
}

// publishCalibration publishes a calibration of terms in store, aliased to the key of their one comparison: its cap 4 ms
// as capID answered it, and the paired judges' levels and the trials an arm as their decisions answered them, each at
// answer. It writes the calibration's wire form, its fields in the order its contract encodes them, so its bytes are
// canonical, and answers its ID.
func (fixture *restorationFixture) publishCalibration(store *overgodb.Store, terms runrecord.RestorationProtocol, capID, answer string) artifact.ID {
	t := fixture.t
	t.Helper()
	var fields []string
	for _, field := range []struct {
		name  string
		value any
	}{{"version", 1}, {"terms", terms}, {"cap_ms", 4.0}, {"cap_decision", capID}, {"cap_commit", answer}, {"confidence", 0.95}, {"power", 0.8},
		{"levels_decision", "paired-judge-levels"}, {"levels_commit", answer}, {"rounds_decision", "paired-calibration-rounds"}, {"rounds_commit", answer}} {
		fields = append(fields, strconv.Quote(field.name)+":"+string(testcheck.Must(json.Marshal(field.value))(t)))
	}
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/vnd.overgo.restoration-calibration+json", Schema: "overgo/restoration-calibration/v1"}
	content := testcheck.Must(contract.ContentBytes([]byte("{" + strings.Join(fields, ",") + "}")))(t)
	alias, _, err := artifact.MoveAlias(fixture.ctx, store, "restoration/calibration/"+terms.Comparisons[0].Key, content.Descriptor.ID)
	testcheck.NoError(t, err)
	testcheck.Must(artifact.Publish(fixture.ctx, store, testcheck.Must(artifact.NewDocumentBatch("restoration/calibrations/"+content.Descriptor.ID.String(),
		[]artifact.Content{content}, artifact.DependencyLineage(content.Descriptor.ID, terms.Model, terms.Recipe), []artifact.AliasBinding{alias}))(t)))(t)
	return content.Descriptor.ID
}

// TestACalibrationClearsAnotherProtocolsOrphanedClaim holds a calibration's run to the claims on its cell as a matched
// control's run holds them (restoration-trials/orphaned-claim), each claim judged by the run of the protocol that opened
// it. A calibration measures its key's cell at the control commit under a protocol of its own, the cell other keys'
// comparisons measure under theirs, and a run that looked only for runs of its own protocol had found none and closed
// the claim of a live run of another. Here a run of another protocol on the cell, for another candidate, keeps a journal
// of two trials whose pending claim on the control commit is open, with an attempt it held. While that run's folder lock
// is held, as by its process, the calibration's run is refused, naming that folder, and the claim stays open. Once the
// lock is free, the calibration's run closes the claim, the attempt set aside by name, keeps that run's journal with
// its two trials and no claim, so its run resumes and runs that trial again, and runs every trial of its own through
// the trial path a matched control's run takes (runTrial, one turn of the machine a trial), both arms the control's
// code, publishing the calibration's record.
func TestACalibrationClearsAnotherProtocolsOrphanedClaim(t *testing.T) {
	// The trials run as under a measurement that holds the quiet machine already: no machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	fixture := newRestorationFixture(t, []restorationLoad{{name: "calibrated", column: metric.Load, commit: strings.Repeat("a", 40)}})
	weights := []byte("the calibrated control's model, one file")
	path := filepath.Join(fixture.roots.Models, "calibrated.safetensors")
	testcheck.NoError(t, os.MkdirAll(fixture.roots.Models, 0o755))
	testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
	model := testutil.ArtifactBytesID(t, artifact.KindModel, weights)
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	testcheck.Must(artifact.CommitBatch(fixture.ctx, store, artifact.Batch{Key: "restoration/calibrated model", Artifacts: []artifact.Descriptor{{ID: model, Size: uint64(len(weights))}},
		Locations: []artifact.LocationEvent{{Action: artifact.LocationAdd, Location: artifact.Location{Artifact: model, Kind: artifact.LocationFile, Value: path}}}}))(t)
	attempt := func(commit string) artifact.ID {
		return testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, runrecord.ServingObservation{Version: artifact.InitialDocumentVersion,
			Model: model, Recipe: fixture.scopes["calibrated"], Environment: fixture.environment, Task: recipe.TaskForecast, CodeCommit: commit,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Second),
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(100 * time.Millisecond)}}}))(t).ID
	}
	handedOff := attempt(strings.Repeat("a", 40))
	testcheck.NoError(t, store.Close())

	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", fmt.Sprintf("package main\n\nimport \"os\"\n\nfunc main() {\n"+
		"\tif os.WriteFile(os.Getenv(%q), []byte(%q), 0o600) != nil {\n\t\tos.Exit(1)\n\t}\n}\n", servingattempt.OutputEnvironment, `["`+handedOff.String()+`"]`))
	runTestGit(t, fixture.repo, "add", "-A")
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "the arms' command")
	fixture.historical = runTestGit(t, fixture.repo, "rev-parse", "HEAD")
	fixture.machine = testcheck.Must(controlMachine())(t)
	input := runrecord.RestorationInput{Path: path, Bytes: uint64(len(weights))}
	fixture.models["calibrated"], fixture.inputs = model, map[string]runrecord.RestorationInput{"calibrated": input, "other": input}
	// Another protocol on the cell: the comparison of another key of the same model and recipe.
	fixture.keys["other"], fixture.targets["other"], fixture.columns["other"] = "scorecard-regressed-0123456789abcdef", 100, metric.Load
	fixture.models["other"], fixture.scopes["other"] = model, fixture.scopes["calibrated"]
	other := fixture.freeze("other")
	terms := runrecord.RestorationProtocol{Version: artifact.InitialDocumentVersion,
		Comparisons: []runrecord.RestorationComparison{{Key: fixture.keys["calibrated"], Reading: runrecord.ReadingLoad, Target: 95}}, Model: model,
		Recipe: fixture.scopes["calibrated"], Task: recipe.TaskForecast, Inputs: []runrecord.RestorationInput{input}, Machine: fixture.machine, Control: fixture.historical,
		Package: "./cmd/recipe", Arguments: []string{"measure", "-task", "forecast", path}, Start: runrecord.LoadStartDropped, Trials: scorecard.RestorationTrials,
		Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts, Stop: runrecord.RestorationEveryTrial, FrozenUnixNS: fixture.frozen.UnixNano(),
		Sources: other.Sources}
	// The calibration stands on the answers the trunk recorded, its trials an arm the rounds answered.
	capID := "practical-cap-" + strings.TrimPrefix(fixture.keys["calibrated"], "scorecard-regressed-")[:12]
	answer := fixture.answerCalibrations(capID, terms.Trials)
	store = testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	calibration := fixture.publishCalibration(store, terms, capID, answer)

	// A run of the other protocol for another candidate stopped at its third trial, its control arm's claim open and an
	// attempt under it.
	_, after := store.Head()
	claim := testcheck.Must(runrecord.OpenRestorationClaim(fixture.ctx, store, runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: other.ID,
		Arm: runrecord.ArmControl, Sequence: 3, Model: model, Recipe: other.Recipe, Commit: other.Control, After: after}))(t)
	orphan := attempt(other.Control)
	testcheck.NoError(t, store.Close())
	candidate := strings.Repeat("b", 40)
	folder := filepath.Join(fixture.roots.Scratch(), "restoration", "run-"+strings.TrimPrefix(other.ID.String(), "evidence:sha256:")[:12]+"-"+candidate[:12])
	testcheck.WriteTextFile(t, folder, "journal.json", fmt.Sprintf(`{"record": {"version": 1, "protocol": %q, "candidate": %q, "trials": [
		{"sequence": 1, "arm": "control", "failure": "the old reader"}, {"sequence": 2, "arm": "candidate", "failure": "the old reader"}]},
		"pending": {"version": 1, "protocol": %q, "arm": "control", "sequence": 3, "model": %q, "recipe": %q, "commit": %q, "after": %d}}`,
		other.ID, candidate, other.ID, model, other.Recipe, other.Control, after))
	run := func() (string, error) {
		var said bytes.Buffer
		err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "run", "-keys", fixture.keys["calibrated"], fixture.pinned}, &said)
		return said.String(), err
	}
	open := func() bool {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		_, found, err := runrecord.OpenRestorationClaimOf(fixture.ctx, store, model, other.Recipe, other.Control)
		testcheck.NoError(t, err)
		return found
	}

	held := testcheck.Must(processlock.Acquire(filepath.Join(folder, "restoration_run.lock"), 0o600))(t)
	said, err := run()
	testcheck.NoError(t, held.Close())
	if err == nil || !strings.Contains(err.Error(), folder) || !open() {
		t.Fatalf("a calibration beside the live run of another protocol that holds the claim = %v, with the claim open %t:\n%s\nwant it refused naming that run's folder %s, the claim left open",
			err, open(), said, folder)
	}

	said, err = run()
	store = testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	dependents := testcheck.Must(store.Children(fixture.ctx, orphan))(t)
	records := testcheck.Must(runrecord.RestorationRecordsOf(fixture.ctx, store, calibration))(t)
	var kept controlJournal
	keptErr := json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(folder, "journal.json")))(t), &kept)
	if err != nil || open() || len(dependents) == 0 || keptErr != nil || kept.Pending != nil || len(kept.Record.Trials) != 2 {
		t.Fatalf("the calibration once the other run is gone = %v: claim %s open %t, the orphan's %d dependents, the other run's journal %+v (%v):\n%s\n"+
			"want the claim closed, the orphan set aside, and the other run's journal kept with its two trials and no claim", err, claim.ID, open(), len(dependents), kept, keptErr, said)
	}
	if len(records) != 1 || records[0].Candidate != fixture.historical || len(records[0].Trials) != 2*terms.Trials || !strings.Contains(said, "restoration calibration "+calibration.String()) ||
		slices.ContainsFunc(records[0].Trials, func(trial runrecord.RestorationTrial) bool {
			return trial.Attempt != handedOff || trial.Failure != "" || trial.Changed != ""
		}) {
		t.Fatalf("the calibration's run published %+v:\n%s\nwant one record of every trial, both arms the control %s, and the calibration's verdict said", records, said, fixture.historical)
	}
}

// TestRestorationCalibrationRefreezesOnChangedTerms holds a substitution's calibration to the terms it was frozen on
// (SQA-836): this machine, the cell's input files, its command and start, and the commit that set its target. A freeze
// of the key after a landing, nothing else changed, keeps its unrun calibration, though its account of its inputs names
// another checkout; once the cell's inputs change, the freeze freezes it anew in its place. An adequate calibration on
// inputs that changed gives its comparison no margin: the freeze freezes the calibration anew and no comparison. One
// frozen on another machine, or at another control commit, stands no longer: the plan says so, gives its comparison no
// margin and fails, its run refuses, and the freeze freezes it anew. An adequate calibration on the terms a freeze makes
// now gives its comparison its margin, as it always has. A calibration had been kept whatever its terms: one frozen on
// another machine was refused every trial and every freeze, and an adequate one gave its comparison its stale margin.
// Its subtest holds a calibration frozen anew after its comparison to deciding its key (SQA-837).
func TestRestorationCalibrationRefreezesOnChangedTerms(t *testing.T) {
	// A calibration's run builds and runs its arms as under a measurement that holds the quiet machine already: no
	// machine-wide turn is taken.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName(t.Name()))
	t.Setenv(quietmachine.HeldEnvironment, "exclusive")
	var weights string
	// register registers a forecaster and activates its forecast recipe, so a freeze finds the cell its target was set on.
	register := func(t *testing.T, roots dataroot.Roots, store *overgodb.Store) (artifact.ID, artifact.ID) {
		directory := filepath.Join(roots.Models, "forecaster")
		config := filepath.Join(directory, "config.json")
		weights = filepath.Join(directory, "model.safetensors")
		testcheck.NoError(t, os.MkdirAll(directory, 0o755))
		testcheck.NoError(t, os.WriteFile(config, []byte(`{"model_type":"timesfm"}`), 0o600))
		testcheck.NoError(t, safetensors.Save(weights, map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
		inventory := testcheck.Must(modelartifact.FromFiles(t.Context(), directory, []modelartifact.FileSpec{
			{Path: config, Name: "config", Role: artifact.ComponentConfig}, {Path: weights, Name: "weights", Role: artifact.ComponentWeights}}, nil))(t)
		testcheck.NoError(t, modelrecipe.PublishFacts(t.Context(), store, testcheck.Must(inventory.Batch("fixture/model/forecaster"))(t)))
		definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, inventory.Manifest.ID))(t)
		testcheck.NoError(t, modelrecipetest.PublishActivation(t.Context(), store, "fixture/activation/forecaster", definition))
		return inventory.Manifest.ID, definition.ID
	}
	fixture := newRestorationFixture(t, []restorationLoad{{name: "forecaster", column: metric.Load, commit: strings.Repeat("a", 40), register: register}})
	key := fixture.keys["forecaster"]
	fixture.rows[0] = `{"id": "row-forecaster", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap ` + key + ` -target 95"}]}`
	pinned := fixture.commitPlan("the plan sets the load's target to its reading by hand", "")
	// The cell's load files are what its command lists (recipe load-files): here the files inputs.json names.
	testcheck.WriteTextFile(t, fixture.repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, fixture.repo, "cmd/recipe/main.go", "package main\n\nimport \"os\"\n\nfunc main() {\n"+
		"\tdata, err := os.ReadFile(\"inputs.json\")\n\tif err != nil || len(os.Args) < 2 || os.Args[1] != \"load-files\" {\n\t\tos.Exit(1)\n\t}\n\tos.Stdout.Write(data)\n}\n")
	listed := func(bytes int) {
		testcheck.WriteTextFile(t, fixture.repo, "inputs.json", fmt.Sprintf(`[{"path": %q, "bytes": %d}]`, weights, bytes))
	}
	listed(1000)
	capID := capDecision(key)
	answer := fixture.answerCalibrations(capID, 16)
	command := func(verb string, flags ...string) string {
		var said bytes.Buffer
		if err := runArgsIn(fixture.ctx, fixture.roots, append(append([]string{"-root", fixture.repo, "-restoration-controls", verb}, flags...), "-keys", key, pinned), &said); err != nil {
			said.WriteString("error: " + err.Error())
		}
		return said.String()
	}
	freeze := func() string { return command("freeze", "-substitution-allowance", "calibrated") }
	planned := func() string {
		var said bytes.Buffer
		if err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "plan", "-substitution-allowance", "calibrated", pinned}, &said); err != nil {
			said.WriteString("error: " + err.Error())
		}
		return said.String()
	}
	frozen := func() runrecord.RestorationCalibration {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		calibration, found, err := runrecord.RestorationCalibrationOf(fixture.ctx, store, key)
		testcheck.NoError(t, err)
		if !found {
			t.Fatalf("no calibration of %s is frozen", key)
		}
		return calibration
	}
	compared := func() (runrecord.RestorationProtocol, bool) {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		protocol, found, err := runrecord.RestorationProtocolOf(fixture.ctx, store, key)
		testcheck.NoError(t, err)
		return protocol, found
	}
	// published publishes a calibration of the key frozen on terms, standing on the owner's answers.
	published := func(terms runrecord.RestorationProtocol) artifact.ID {
		store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		return fixture.publishCalibration(store, terms, capID, answer)
	}
	tight := func(index int) float64 { return 95 + 0.5*float64(index%3) }

	said := freeze()
	first := frozen()
	if !strings.Contains(said, "froze calibration "+first.ID.String()+" for "+key) || first.Terms.Inputs[0].Bytes != 1000 {
		t.Fatalf("the key's first freeze said:\n%s\nwant its calibration frozen on the cell's 1000 bytes", said)
	}
	runTestGit(t, fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "--allow-empty", "-q", "-m", "a landing beside it")
	if said := freeze(); !strings.Contains(said, "kept calibration "+first.ID.String()+" for "+key+": it awaits its run") || frozen().ID != first.ID {
		t.Fatalf("a freeze after a landing, nothing it froze changed, said:\n%s\nwant its unrun calibration %s kept", said, first.ID)
	}
	listed(2000)
	said = freeze()
	second := frozen()
	if second.ID == first.ID || second.Terms.Inputs[0].Bytes != 2000 || !strings.Contains(said, "in place of "+first.ID.String()) {
		t.Fatalf("a freeze once the cell's inputs grew to 2000 bytes said:\n%s\nwant its unrun calibration %s frozen anew on them", said, first.ID)
	}

	fixture.publishCalibrationRecord(second.ID, second.Terms, tight, time.Now().Add(time.Minute), nil)
	listed(3000)
	said = freeze()
	third := frozen()
	if _, found := compared(); found || third.ID == second.ID || third.Terms.Inputs[0].Bytes != 3000 {
		t.Fatalf("a freeze of an adequate calibration whose inputs grew to 3000 bytes said:\n%s\nwant the calibration frozen anew on them and no comparison frozen", said)
	}

	elsewhere := third.Terms
	elsewhere.Machine = "host elsewhere\nanother machine"
	moved := published(elsewhere)
	fixture.publishCalibrationRecord(moved, elsewhere, tight, time.Now().Add(2*time.Minute), nil)
	if said := planned(); !strings.Contains(said, "calibration "+moved.String()+" no longer stands: it was frozen on another machine") ||
		!strings.Contains(said, key+" load phase: target 95, margin 0 ms") || !strings.Contains(said, "error:") {
		t.Errorf("a plan of an adequate calibration frozen on another machine said:\n%s\nwant it no longer standing, its comparison given no margin, the plan failing", said)
	}
	if said := command("run"); !strings.Contains(said, "its calibration "+moved.String()+" no longer stands on the answers and terms it froze: it was frozen on another machine") {
		t.Errorf("a run of a calibration frozen on another machine said:\n%s\nwant it refused", said)
	}
	said = freeze()
	if here := frozen(); here.ID == moved || here.Terms.Machine != third.Terms.Machine || !strings.Contains(said, "in place of "+moved.String()) {
		t.Errorf("a freeze of a calibration frozen on another machine said:\n%s\nwant it frozen anew on this one", said)
	}

	beside := frozen().Terms
	beside.Control = strings.Repeat("b", 40)
	stale := published(beside)
	if said := planned(); !strings.Contains(said, "calibration "+stale.String()+" no longer stands: it builds bbbbbbbbbbbb, not aaaaaaaaaaaa") || !strings.Contains(said, "error:") {
		t.Errorf("a plan of a calibration frozen at another control commit said:\n%s\nwant it no longer standing, the plan failing", said)
	}
	said = freeze()
	current := frozen()
	if current.ID == stale || current.Terms.Control != strings.Repeat("a", 40) {
		t.Fatalf("a freeze of a calibration frozen at another control commit said:\n%s\nwant it frozen anew at the commit that set its target", said)
	}

	fixture.publishCalibrationRecord(current.ID, current.Terms, tight, time.Now().Add(3*time.Minute), nil)
	said = freeze()
	protocol, found := compared()
	if !found || protocol.Comparisons[0].Margin != 4 || protocol.Trials != 16 || !strings.Contains(said, "froze "+protocol.ID.String()+" for "+key) {
		t.Errorf("a freeze of an adequate calibration on the terms a freeze makes now said:\n%s\nwant its comparison frozen with its 4 ms margin and 16 trials an arm", said)
	}

	// The command must produce a fileable, unanswered lead decision for exactly this frozen protocol.
	instructions := planned()
	_, after, offered := strings.Cut(instructions, "go run ./cmd/plan -add -from -\n")
	line, _, _ := strings.Cut(after, "\n")
	proposal, err := plan.Parse([]byte(line))
	if !offered || err != nil || len(proposal.Decisions) != 1 {
		t.Fatalf("missing fileable comparison in %q: %v", instructions, err)
	}
	choice := proposal.Decisions[0]
	if !choice.LeadAnswers() || choice.Answer != "" || choice.Replaces == nil || choice.Replaces.Control != protocol.ID.String() ||
		choice.Replaces.Key != key || choice.Replaces.Pin != protocol.Comparisons[0].Target {
		t.Errorf("wrong lead decision for %s: %+v", key, choice)
	}

	// SQA-837: a calibration frozen after its key's comparison decides the key, which moves only the calibration's own
	// alias. A moved input refreezes it, and the comparison is neither reused, approved nor run: the plan freezes and runs
	// the calibration, the run runs it, and once it is adequate the run says to freeze its comparison anew, which is
	// frozen after it, even on the old comparison's terms, and decides the key again.
	t.Run("a calibration frozen after its comparison", func(t *testing.T) {
		older := protocol
		listed(4000)
		said := freeze()
		refrozen := frozen()
		if bound, found := compared(); refrozen.ID == current.ID || refrozen.Terms.Inputs[0].Bytes != 4000 || !found || bound.ID != older.ID ||
			refrozen.Terms.FrozenUnixNS <= older.FrozenUnixNS {
			t.Fatalf("a freeze once an adequate calibration's inputs grew to 4000 bytes, its comparison %s frozen, said:\n%s\nwant the calibration frozen anew after that comparison", older.ID, said)
		}
		if said := planned(); !strings.Contains(said, "its comparison "+older.ID.String()+" no longer decides it: its calibration "+refrozen.ID.String()+" was frozen after it") ||
			strings.Contains(said, "before the run, the lead decides") || strings.Contains(said, "reuses ") || !strings.Contains(said, "-restoration-controls run -keys "+key) {
			t.Errorf("a plan of a calibration frozen after its comparison said:\n%s\nwant the comparison %s neither reused nor approved, and the calibration run", said, older.ID)
		}
		if said := command("run"); !strings.Contains(said, "restoration control "+refrozen.ID.String()+": the control arm") || strings.Contains(said, "has not approved") {
			t.Errorf("a run of a calibration frozen after its comparison said:\n%s\nwant the calibration %s run, not the comparison %s", said, refrozen.ID, older.ID)
		}
		adequate := fixture.publishCalibrationRecord(refrozen.ID, refrozen.Terms, tight, time.Now().Add(4*time.Minute), nil)
		if said := command("run"); !strings.Contains(said, "restoration calibration "+refrozen.ID.String()+" for "+key+": not run: its record "+adequate.String()+" is adequate") ||
			!strings.Contains(said, "its comparison "+older.ID.String()+" no longer decides it") || strings.Contains(said, "has not approved") {
			t.Errorf("a run of an adequate calibration frozen after its comparison said:\n%s\nwant it to say to freeze its comparison anew, the comparison %s not run", said, older.ID)
		}
		said = freeze()
		newer, found := compared()
		if !found || newer.ID == older.ID || newer.FrozenUnixNS <= refrozen.Terms.FrozenUnixNS {
			t.Fatalf("a freeze of an adequate calibration frozen after its comparison said:\n%s\nwant its comparison frozen anew, after it", said)
		}

		// A calibration frozen anew on the very terms it had, as one frozen on another machine is once frozen again here,
		// gives a comparison alike the bound one's: that comparison is frozen anew, after it, never kept older than it.
		elsewhere := refrozen.Terms
		elsewhere.Machine = "host elsewhere\nanother machine"
		published(elsewhere)
		if said := command("run"); !strings.Contains(said, "it was frozen on another machine") || !strings.Contains(said, "its comparison "+newer.ID.String()+" no longer decides it") {
			t.Errorf("a run of a calibration frozen on another machine after its comparison said:\n%s\nwant it refused, its comparison %s not run", said, newer.ID)
		}
		freeze()
		again := frozen()
		fixture.publishCalibrationRecord(again.ID, again.Terms, tight, time.Now().Add(5*time.Minute), nil)
		said = freeze()
		latest, found := compared()
		if !found || latest.ID == newer.ID || latest.FrozenUnixNS <= again.Terms.FrozenUnixNS || strings.Contains(said, "kept "+newer.ID.String()) {
			t.Errorf("a freeze of a comparison alike the bound one, from a calibration frozen after it, said:\n%s\nwant it frozen anew after the calibration, not %s kept", said, newer.ID)
		}
		if said := command("run"); !strings.Contains(said, "has not approved") || strings.Contains(said, "restoration calibration "+again.ID.String()) {
			t.Errorf("a run of a key whose comparison was frozen after its calibration said:\n%s\nwant the comparison %s to decide it, refused until the owner approves it", said, latest.ID)
		}
	})
}

// TestSubstitutionAllowancesRequireIndependentCalibration holds a target set to a reading by hand, as 32725959b set six,
// to the owner's answer to substitution-allowance (86be5a6fb): the allowance three attempts measured is rejected, and so
// is any mode no answer named. A calibrated plan reads the owner's practical cap for the key from the landing that
// recorded it, and a key whose cap no landing answered stops; it fails until the key has an adequate frozen
// control-against-control calibration record. A calibration of three trials an arm stands on no answer, the owner
// having decided sixteen and no answer going below five; one whose own paired losses spread too widely to resolve a loss
// of its cap in the trials an arm the owner decided has its power computed inadequate; and an adequate one, standing on
// the answers it froze, gives the key's comparison the smaller of its noise and its cap, once. Its records stand as a
// matched control's do, it runs again only where none stands, and it stands on the answers it froze only while the
// trunk records them at the landings it names (SQA-833).
func TestSubstitutionAllowancesRequireIndependentCalibration(t *testing.T) {
	t.Parallel()
	control := strings.Repeat("a", 40)
	// substituted is a fixture whose plan, at the commit returned, sets its one load's target to its 95 ms reading by
	// hand, its key, and the decision that answers the key's practical cap.
	substituted := func(t *testing.T) (*restorationFixture, string, string, string) {
		fixture := newRestorationFixture(t, []restorationLoad{{name: "substituted", column: metric.Load, commit: control}})
		key := fixture.keys["substituted"]
		fixture.rows[0] = `{"id": "row-substituted", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap ` + key + ` -target 95"}]}`
		pinned := fixture.commitPlan("the plan sets the load's target to its reading by hand", "")
		return fixture, pinned, key, "practical-cap-" + key[strings.LastIndex(key, "-")+1:][:12]
	}
	plan := func(fixture *restorationFixture, pinned, mode string) (string, error) {
		var said bytes.Buffer
		err := runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "plan", "-substitution-allowance", mode, pinned}, &said)
		return said.String(), err
	}
	fixture, pinned, key, capID := substituted(t)
	if _, err := plan(fixture, pinned, "measured"); err == nil || !strings.Contains(err.Error(), "rejected the allowance three attempts measure") {
		t.Fatalf("-substitution-allowance measured planned with %v, want it refused as the allowance the owner rejected", err)
	}
	if _, err := plan(fixture, pinned, "sideways"); err == nil || !strings.Contains(err.Error(), "takes bare or calibrated") {
		t.Errorf("-substitution-allowance sideways planned with %v, want it refused as a mode no answer named", err)
	}
	said, err := plan(fixture, pinned, "calibrated")
	if !strings.Contains(said, "stops: no calibration of it can be frozen: decided: no landing on HEAD's first-parent history records an answer to decision "+capID) || err == nil ||
		!strings.Contains(err.Error(), "1 substitutions have no adequate frozen calibration record") {
		t.Errorf("a calibrated plan with no answered cap said:\n%s(%v)\nwant the key stopped and the plan failed", said, err)
	}

	// calibrating is a substituted key's calibration, frozen at its trials an arm, both arms the control, on the owner's
	// answers: its fixture, the plan's revision that holds its target, its key and cap decision, its terms and identity.
	type calibrating struct {
		fixture            *restorationFixture
		pinned, key, capID string
		terms              runrecord.RestorationProtocol
		id                 artifact.ID
	}
	// frozen freezes the calibration at trials an arm on the answers the trunk recorded, sixteen trials an arm among
	// them; moved, it names the plan's revision as the landing of its answers, which the trunk records at a later one, as
	// a calibration does once its decisions' answering landing moves (d67cb0f25's answer, unreadable, gave way to
	// 18a60f3b8's).
	frozen := func(t *testing.T, trials int, moved bool) calibrating {
		fixture, pinned, key, capID := substituted(t)
		answer := fixture.answerCalibrations(capID, 16)
		if moved {
			answer = pinned
		}
		sources := map[string]string{}
		for _, field := range []string{"comparisons", "model", "recipe", "task", "user_size", "preset", "policy", "inputs", "machine", "control", "package", "arguments", "start",
			"trials", "order", "protected", "stop", "frozen_unix_ns"} {
			sources[field] = "the fixture"
		}
		terms := runrecord.RestorationProtocol{Version: artifact.InitialDocumentVersion,
			Comparisons: []runrecord.RestorationComparison{{Key: key, Reading: runrecord.ReadingLoad, Target: 95}}, Model: fixture.models["substituted"],
			Recipe: fixture.scopes["substituted"], Task: recipe.TaskForecast, Inputs: []runrecord.RestorationInput{{Path: "/models/substituted", Bytes: 1000}},
			Machine: testcheck.Must(controlMachine())(t), Control: control, Package: "./cmd/recipe", Arguments: []string{"measure", "-task", "forecast", "/models/substituted"},
			Start: runrecord.LoadStartDropped, Trials: trials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts,
			Stop: runrecord.RestorationEveryTrial, FrozenUnixNS: fixture.frozen.UnixNano(), Sources: sources}
		store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		return calibrating{fixture: fixture, pinned: pinned, key: key, capID: capID, terms: terms, id: fixture.publishCalibration(store, terms, capID, answer)}
	}
	// record publishes a record of the calibration whose i-th load, from 0, reads load(i) (publishCalibrationRecord).
	record := func(t *testing.T, calibration calibrating, load func(int) float64, started time.Time, change func(*runrecord.RestorationTrial)) artifact.ID {
		return calibration.fixture.publishCalibrationRecord(calibration.id, calibration.terms, load, started, change)
	}
	// planned is what a calibrated plan of the calibration's fixture says, its error last.
	planned := func(calibration calibrating) string {
		said, err := plan(calibration.fixture, calibration.pinned, "calibrated")
		if err != nil {
			said += "error: " + err.Error()
		}
		return said
	}
	// command is what -restoration-controls verb of the calibration's key says, with the flags given, its error last.
	command := func(calibration calibrating, verb string, flags ...string) string {
		var said bytes.Buffer
		args := append(append([]string{"-root", calibration.fixture.repo, "-restoration-controls", verb}, flags...), "-keys", calibration.key, calibration.pinned)
		if err := runArgsIn(calibration.fixture.ctx, calibration.fixture.roots, args, &said); err != nil {
			said.WriteString("error: " + err.Error())
		}
		return said.String()
	}
	// calibrated publishes a calibration of trials an arm and one record of it read by load, returning what a calibrated
	// plan says and the key.
	calibrated := func(t *testing.T, trials int, load func(int) float64) (string, string) {
		calibration := frozen(t, trials, false)
		record(t, calibration, load, time.Now().Add(time.Minute), nil)
		return planned(calibration), calibration.key
	}
	// tight reads within a millisecond of 95 ms: its noise, eight times its consecutive spread, reaches the 4 ms cap, while
	// its paired losses spread little enough to resolve a 4 ms loss in the decided trials an arm.
	tight := func(index int) float64 { return 95 + 0.5*float64(index%3) }
	if said, _ := calibrated(t, 3, tight); !strings.Contains(said, "no longer stands: the owner's decision paired-calibration-rounds") || !strings.Contains(said, "error:") {
		t.Errorf("a calibration of three trials an arm planned as:\n%s\nwant it standing on no answer, the owner having decided sixteen and no answer below five", said)
	}
	// wide reads its control at 95 ms and its second arm, the same code, 12 ms either side of it in turn: no loss on the
	// whole, but losses that spread too widely to resolve a 4 ms loss in the decided trials an arm.
	wide := func(index int) float64 {
		switch index % 4 {
		case 1:
			return 107
		case 3:
			return 83
		}
		return 95
	}
	// rounds is the trials an arm the owner answered every calibration runs (paired-calibration-rounds, answered).
	const rounds = 16
	if said, _ := calibrated(t, rounds, wide); !strings.Contains(said, "its power is inadequate") {
		t.Errorf("a calibration whose second arm's losses spread 12 ms either side of none planned as:\n%s\nwant its power computed inadequate for a 4 ms cap", said)
	}
	said, key = calibrated(t, rounds, tight)
	if !strings.Contains(said, ": adequate") || strings.Contains(said, "error:") || !strings.Contains(said, key+" load phase: target 95, margin 4 ms") {
		t.Errorf("an adequate calibration planned as:\n%s\nwant it adequate, the key's comparison given the smaller of its noise and its 4 ms cap, and the plan passing", said)
	}

	// A calibration's records stand as a matched control's do (SQA-833). A first record a compile beside four of its
	// trials kept short says nothing of its code and stands for nothing: the calibration reads as not run, and a clean
	// record after it stands alone, adequate.
	calibration := frozen(t, rounds, false)
	beside := func(trial *runrecord.RestorationTrial) {
		if slices.Contains([]int{5, 6, 8, 9}, trial.Sequence) {
			trial.Competing = []string{"compile", "go"}
		}
	}
	record(t, calibration, tight, time.Now().Add(time.Minute), beside)
	if said := planned(calibration); !strings.Contains(said, "calibration "+calibration.id.String()+", 16 trials an arm: not run yet") {
		t.Errorf("a calibration whose one record a compile beside four trials kept short planned as:\n%s\nwant it not run yet, the contended record standing for nothing", said)
	}
	clean := record(t, calibration, tight, time.Now().Add(time.Hour), nil)
	if said := planned(calibration); !strings.Contains(said, "record "+clean.String()+": adequate") || strings.Contains(said, "error:") {
		t.Errorf("a clean record after a contended one planned as:\n%s\nwant the clean record %s standing, adequate, and the plan passing", said, clean)
	}

	// A record that stands and is no adequate calibration is not run again: its terms run again would only pick among
	// readings of the same code, so the run refuses, saying why and the freeze a new calibration needs.
	inadequate := frozen(t, rounds, false)
	stood := record(t, inadequate, wide, time.Now().Add(time.Minute), nil)
	if said := command(inadequate, "run"); !strings.Contains(said, "has a record that stands, "+stood.String()+", and is no adequate calibration") ||
		!strings.Contains(said, "-restoration-controls freeze -substitution-allowance calibrated -keys "+inadequate.key) {
		t.Errorf("a run of a calibration whose inadequate record stands said:\n%s\nwant it refused, naming the record and the freeze a new calibration needs", said)
	}

	// A calibration whose answers' landing moved stands on no answer it froze. An adequate one gives its comparison no
	// margin and its plan fails, and its run refuses; one frozen and never run is frozen anew, never kept.
	adequate := frozen(t, rounds, true)
	record(t, adequate, tight, time.Now().Add(time.Minute), nil)
	if said := planned(adequate); !strings.Contains(said, "calibration "+adequate.id.String()+" no longer stands: the owner's decision "+adequate.capID) ||
		!strings.Contains(said, adequate.key+" load phase: target 95, margin 0 ms") || !strings.Contains(said, "error:") {
		t.Errorf("an adequate calibration whose answers moved planned as:\n%s\nwant it no longer standing, its comparison given no margin, and the plan failing", said)
	}
	if said := command(adequate, "run"); !strings.Contains(said, "its calibration "+adequate.id.String()+" no longer stands on the answers and terms it froze") {
		t.Errorf("a run of an adequate calibration whose answers moved said:\n%s\nwant it refused, its calibration no longer standing", said)
	}
	// A calibration's freeze keeps an unrun one only on the terms a freeze makes now, which this fixture registers no
	// cell to make (TestRestorationCalibrationRefreezesOnChangedTerms keeps one); its answers moved, it is never kept.
	moved := frozen(t, rounds, true)
	if said := command(moved, "freeze", "-substitution-allowance", "calibrated"); strings.Contains(said, "kept calibration") {
		t.Errorf("a freeze of a calibration never run, whose answers moved, said:\n%s\nwant it frozen anew from the answers that stand, not kept", said)
	}
}
