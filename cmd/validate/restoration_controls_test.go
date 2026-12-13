package main

import (
	"bytes"
	"context"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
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
// now for every key it decides, run for the commit judged, complete, and judged restored or regressed
// (scorecard.JudgeRestorationControl). One record decides both keys of a control whose load and whole output are read
// from the same attempts. Each other case is history, never reused, and says why: a record for another commit; one
// under a protocol frozen before the one that stands; one short of its trials, or with a trial started from a partly
// resident or unrecorded cache, measured beside other work, or missing its processor time or peak memory; and one
// rejected as no evidence: on changed inputs or machine, out of the frozen order, past its stop rule, by another commit
// than its arm's, before the freeze, or by a fallback. Attempts of the cell at the same values with no record are no
// evidence, and keys frozen under two protocols are decided by neither. A candidate that fails one trial its control
// passed is short of its trials, one failure being chance (failureNoise); one that fails two displaced its cost, which
// is evidence too.
func TestRestorationReusesOnlyExactEvidence(t *testing.T) {
	t.Parallel()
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
		{name: "a candidate that fails one trial its control passed is short of its trials", history: scorecard.ControlInconclusive, says: "4 of its candidate arm's trials",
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
		{name: "a record short of its trials is history", history: scorecard.ControlInconclusive, says: "ran 9 of the 10 trials",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, nil, func(record *runrecord.RestorationRecord) { record.Trials = record.Trials[:9] })
			}},
		{name: "a partly resident start is kept apart from the dropped ones", history: scorecard.ControlInconclusive, says: "succeeded from a dropped start",
			publish: func(fixture *controlFixture) {
				fixture.run(fixture.candidate, 105, nil, func(index int, trial *runrecord.RestorationTrial) {
					if index == 0 {
						trial.Cache.ResidentBytes = 10
					}
				}, nil)
			}},
		{name: "an unrecorded start is kept apart", history: scorecard.ControlInconclusive, says: "succeeded from a dropped start",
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
		{name: "a trial missing its processor time is short", history: scorecard.ControlInconclusive, says: "no wall, processor time or peak memory",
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
			if test.says != "" && !strings.Contains(strings.Join(append(standing.history[0].Rejected, standing.history[0].Short...), "; "), test.says) {
				t.Errorf("the record is %s for %q, want it to say %q", standing.history[0].Outcome, append(standing.history[0].Rejected, standing.history[0].Short...), test.says)
			}
			if test.reused != "" {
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
}
