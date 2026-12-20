package scorecard

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestReconstructedControlsRequireMatchedAttempts holds a reconstructed control's attempts to its matched judgement
// alone: a live cell reads none of them. A control's run publishes, on the cell its targets were set on, its historical
// arm's attempts and its candidate's, each started from dropped files under the run's own drop, the candidate's at the
// very commit the cycle measured: read as the cell's newest run, they would set its reading, and a failed trial would
// count in its failure rate, as though a cycle had measured them. The record of the control, which depends on every
// attempt its trials handed off, sets each of them aside, failed or not, so the cell keeps the cycle's own reading; an
// attempt no such record depends on stays live. The record is written as its wire contract states it, by its schema.
func TestReconstructedControlsRequireMatchedAttempts(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "control-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "control-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "control-recipe")
	protocol := testutil.ArtifactID(t, artifact.KindEvidence, "control-protocol")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "control/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: served}, {ID: protocol}}}); err != nil {
		t.Fatal(err)
	}
	cycle, historical := strings.Repeat("c", 40), strings.Repeat("a", 40)
	started := int64(0)
	// attempt commits one attempt of the cell, newer than every one before, by code: a success whose whole output took
	// so many milliseconds, its load one of them, from dropped files, or, given none, a failure.
	attempt := func(code string, took uint64) artifact.ID {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskImageGen, CodeCommit: code,
			Outcome: runrecord.OutcomeFailed, Failure: "device-lost", StartedUnixNS: started, MeasuredNS: uint64(time.Millisecond),
			LoadCache: runrecord.LoadCache{FileBytes: 1000}, Preset: media.Preset{Width: 8, Height: 8, Steps: 4, Sampler: "Euler"},
		}
		if took != 0 {
			observation.Outcome, observation.Failure, observation.MeasuredNS = runrecord.OutcomeSucceeded, "", took*uint64(time.Millisecond)
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}}
		}
		observation = testcheck.Must(runrecord.NewServingObservation(observation))(t)
		if _, err := store.Commit(ctx, testcheck.Must(observation.Batch("control/"+observation.ID.String()))(t)); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	// read is the cell's whole output and its count of failures, as the scorecard reads them now.
	read := func() (Cell, int) {
		t.Helper()
		summaries, err := servingByRecipe(ctx, store, onMachine{environment: true})
		if err != nil || summaries[served] == nil {
			t.Fatalf("the recipe's attempts read as %v (%v)", summaries[served], err)
		}
		return firstOutputCell(recipe.TaskImageGen, evaluation.BenchmarkSummary{}, false, summaries[served]), summaries[served].failures
	}

	live := []artifact.ID{attempt(cycle, 100), attempt(cycle, 100), attempt(cycle, 100)}
	if cell, failures := read(); cell.Value != 100 || failures != 0 {
		t.Fatalf("the cycle's run reads %v ms with %d failures, want 100 and none", cell.Value, failures)
	}
	type trial struct {
		Sequence int         `json:"sequence"`
		Arm      string      `json:"arm"`
		Cache    any         `json:"cache"`
		SetupNS  uint64      `json:"setup_ns"`
		Attempt  artifact.ID `json:"attempt"`
		WallNS   uint64      `json:"wall_ns"`
		Failure  string      `json:"failure,omitempty"`
	}
	var trials []trial
	var handed []artifact.ID
	for index := range 10 {
		arm, code, took := "control", historical, uint64(50)
		if index%2 == 1 {
			arm, code, took = "candidate", cycle, 900
		}
		failure := ""
		if index == 9 {
			took, failure = 0, "exit 1: device lost"
		}
		id := attempt(code, took)
		handed = append(handed, id)
		trials = append(trials, trial{Sequence: index + 1, Arm: arm, Cache: map[string]uint64{"file_bytes": 1000, "resident_bytes": 0}, SetupNS: 1, Attempt: id, WallNS: 1, Failure: failure})
	}
	if cell, failures := read(); cell.Value == 100 && failures == 0 {
		t.Fatalf("with the control's attempts live the cell reads %v ms with %d failures: the fixture's trials would not move it", cell.Value, failures)
	}
	data := testcheck.Must(json.Marshal(map[string]any{"version": 1, "protocol": protocol, "candidate": cycle,
		"builds": []map[string]any{{"arm": "control", "commit": historical, "setup_ns": 1}, {"arm": "candidate", "commit": cycle, "setup_ns": 1}}, "trials": trials}))(t)
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/vnd.overgo.restoration-control+json", Schema: "overgo/restoration-control/v1"}
	content := testcheck.Must(contract.ContentBytes(data))(t)
	batch := testcheck.Must(artifact.NewDocumentBatch("control/record", []artifact.Content{content},
		artifact.DependencyLineage(content.Descriptor.ID, append([]artifact.ID{protocol}, handed...)...), nil))(t)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}

	cell, failures := read()
	if cell.Value != 100 || failures != 0 || !slices.Contains(live, cell.Source) {
		t.Fatalf("with the control's record published the cell reads %v ms from %s with %d failures, want the cycle's 100 ms from one of %v and no failure: a reconstructed control's attempts are judged against their protocol alone",
			cell.Value, cell.Source, failures, live)
	}
	for _, id := range append(slices.Clone(live), handed...) {
		aside, err := judgedAside(ctx, store, id)
		if want := slices.Contains(handed, id); err != nil || aside != want {
			t.Errorf("attempt %s set aside = %t (%v), want %t: the control's every attempt, failed or not, and no attempt of the cycle's", id, aside, err, want)
		}
	}
}

// TestControlTrialsRequireDistinctOrderedAttempts holds a restoration control to counting each serving attempt once, in
// the order its trials ran: a record whose five control trials all hand off one attempt and whose five candidate trials
// hand off another had credited ten slots from two attempts, and one whose attempts started in the reverse of its
// trials' order, or with two trials' attempts swapped, had read a chronology no run measured; each is rejected, on
// every judging of it, as is a trial recorded twice and a record whose attempts ran in two environments. An attempt
// that supplies both a load and a whole-output reading still counts once and restores, and a failed candidate trial
// with its own attempt is counted as a failure and leaves its arm short, as before.
func TestControlTrialsRequireDistinctOrderedAttempts(t *testing.T) {
	t.Parallel()
	control, candidate := strings.Repeat("a", 40), strings.Repeat("c", 40)
	frozen := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)
	protocol := runrecord.RestorationProtocol{
		Comparisons: []runrecord.RestorationComparison{
			{Key: "scorecard-regressed-0000000000000001", Reading: runrecord.ReadingWholeOutput, Target: 93, Margin: 40},
			{Key: "scorecard-regressed-0000000000000002", Reading: runrecord.ReadingLoad, Target: 1, Margin: 1},
		},
		Model: testutil.ArtifactID(t, artifact.KindModel, "trials model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "trials recipe"),
		Task: recipe.TaskImageGen, Inputs: []runrecord.RestorationInput{{Path: "/models/trials", Bytes: 1000}}, Control: control, Start: runrecord.LoadStartDropped,
		Trials: RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts, Stop: runrecord.RestorationEveryTrial,
		FrozenUnixNS: frozen.UnixNano(), ID: testutil.ArtifactID(t, artifact.KindEvidence, "trials protocol"),
	}
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "trials environment")
	// run is a record of ten trials, the control's attempts reading 417 ms and the candidate's 54, each load 0.2 ms and
	// each started a second after the one before; change may alter the record and its attempts before they are judged.
	run := func(change func(*runrecord.RestorationRecord, map[artifact.ID]runrecord.ServingObservation)) RestorationControlVerdict {
		record := runrecord.RestorationRecord{Protocol: protocol.ID, Candidate: candidate,
			Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: control}, {Arm: runrecord.ArmCandidate, Commit: candidate}}}
		attempts := map[artifact.ID]runrecord.ServingObservation{}
		for index := range 2 * RestorationTrials {
			arm, code, whole := runrecord.ArmControl, control, 417.0
			if index%2 == 1 {
				arm, code, whole = runrecord.ArmCandidate, candidate, 54.0
			}
			id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("trials attempt %d", index))
			attempts[id] = runrecord.ServingObservation{ID: id, Model: protocol.Model, Recipe: protocol.Recipe, Environment: environment, Task: protocol.Task,
				CodeCommit: code, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: frozen.Add(time.Duration(index+1) * time.Second).UnixNano(),
				MeasuredNS: uint64(whole * float64(time.Millisecond)), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(200 * time.Microsecond)}},
				Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: uint64(whole * float64(time.Millisecond))}}}
			record.Trials = append(record.Trials, runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: 1000}, SetupNS: 1,
				Attempt: id, WallNS: uint64(time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: 1 << 30})
		}
		if change != nil {
			change(&record, attempts)
		}
		return JudgeRestorationControl(protocol, record, attempts)
	}
	for _, test := range []struct {
		name    string
		change  func(*runrecord.RestorationRecord, map[artifact.ID]runrecord.ServingObservation)
		outcome ControlOutcome
		says    string
	}{
		{"ten distinct attempts in the order their trials ran, each supplying both readings", nil, ControlRestored, ""},
		{"ten slots from two attempts", func(record *runrecord.RestorationRecord, _ map[artifact.ID]runrecord.ServingObservation) {
			for index := range record.Trials {
				record.Trials[index].Attempt = record.Trials[index%2].Attempt
			}
		}, ControlRejected, "trial 3 handed off attempt"},
		{"attempts started in the reverse of their trials' order", func(record *runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) {
			for index, trial := range record.Trials {
				observation := attempts[trial.Attempt]
				observation.StartedUnixNS = frozen.Add(time.Duration(len(record.Trials)-index) * time.Second).UnixNano()
				attempts[trial.Attempt] = observation
			}
		}, ControlRejected, "trial 2's attempt started at"},
		{"two trials' attempts swapped in time", func(record *runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) {
			second, third := attempts[record.Trials[1].Attempt], attempts[record.Trials[2].Attempt]
			second.StartedUnixNS, third.StartedUnixNS = third.StartedUnixNS, second.StartedUnixNS
			attempts[second.ID], attempts[third.ID] = second, third
		}, ControlRejected, "trial 3's attempt started at"},
		{"a trial recorded twice", func(record *runrecord.RestorationRecord, _ map[artifact.ID]runrecord.ServingObservation) {
			record.Trials[3] = record.Trials[1]
		}, ControlRejected, "trial 2 of the candidate arm stands at place 4"},
		{"attempts in two environments", func(record *runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) {
			observation := attempts[record.Trials[5].Attempt]
			observation.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "trials other environment")
			attempts[observation.ID] = observation
		}, ControlRejected, "ran in 2 environments"},
		{"a failed candidate trial with its own attempt", func(record *runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) {
			record.Trials[9].Failure = "exit 1: device lost"
		}, ControlInconclusive, "4 of its candidate arm's trials succeeded"},
	} {
		for judging := range 2 {
			verdict := run(test.change)
			said := strings.Join(slices.Concat(verdict.Rejected, verdict.Short), "; ")
			if verdict.Outcome != test.outcome || test.says != "" && !strings.Contains(said, test.says) {
				t.Errorf("%s, judging %d: the control reads %s (%s); want %s, saying %q", test.name, judging+1, verdict.Outcome, said, test.outcome, test.says)
			}
			if test.outcome == ControlInconclusive && !slices.Equal(verdict.Failed[runrecord.ArmCandidate], []int{10}) {
				t.Errorf("%s: the candidate's failed trials read %v, want trial 10 counted", test.name, verdict.Failed[runrecord.ArmCandidate])
			}
		}
	}
	// One trial can supply several independent measurements. A faster
	// decoder cannot offset a lost request, a higher peak or a longer prefill.
	protocol.Task = recipe.TaskInference
	short := runrecord.ServingUsage{InputTokens: 42, OutputTokens: 16}
	long := runrecord.ServingUsage{InputTokens: 4096, OutputTokens: 24}
	warm := runrecord.ServingUsage{InputTokens: 256, OutputTokens: 128}
	protocol.Comparisons = []runrecord.RestorationComparison{
		{Key: "first", Reading: runrecord.ReadingRequestPeak, Request: short, Target: 300},
		{Key: "prompt", Reading: runrecord.ReadingPromptPeak, Request: long, Target: 400},
		{Key: "prefill", Reading: runrecord.ReadingPromptPrefill, Request: long, Target: 100, Margin: 3},
		{Key: "rate", Reading: runrecord.ReadingWarmRate, Request: warm, Target: 128, Tolerance: 4},
	}
	for _, check := range []struct {
		name   string
		change func(*runrecord.ServingObservation, *runrecord.ServingObservation)
		want   ControlOutcome
	}{
		{"twice as fast", func(_, rate *runrecord.ServingObservation) { rate.Phases[0].DurationNS /= 2 }, ControlRestored},
		{"slower decode", func(_, rate *runrecord.ServingObservation) { rate.Phases[0].DurationNS *= 2 }, ControlRegressed},
		{"past prefill margin", func(prompt, _ *runrecord.ServingObservation) {
			prompt.Hardware[0].ElapsedNS += uint64(4 * time.Millisecond)
		}, ControlRegressed},
		{"one extra byte", func(prompt, _ *runrecord.ServingObservation) { prompt.Resources.PeakDeviceBytes++ }, ControlRegressed},
		{"absent prefill", func(prompt, _ *runrecord.ServingObservation) { prompt.Hardware = nil }, ControlInconclusive},
		{"other prompt", func(prompt, _ *runrecord.ServingObservation) { prompt.Usage.InputTokens++ }, ControlInconclusive},
		{"other machine", func(_, rate *runrecord.ServingObservation) {
			rate.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "elsewhere")
		}, ControlRejected},
		{"other commit", func(prompt, _ *runrecord.ServingObservation) { prompt.CodeCommit = control }, ControlRejected},
	} {
		verdict := run(func(record *runrecord.RestorationRecord, attempts map[artifact.ID]runrecord.ServingObservation) {
			for i := range record.Trials {
				trial := &record.Trials[i]
				request := attempts[trial.Attempt]
				request.Usage, request.Resources.PeakDeviceBytes = short, 300
				attempts[trial.Attempt] = request
				prompt, rate := request, request
				prompt.ID = testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("prompt %d", i))
				prompt.Usage, prompt.SessionReused, prompt.Resources.PeakDeviceBytes = long, true, 400
				prompt.StartedUnixNS++
				prompt.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(100 * time.Millisecond)}}
				rate.ID = testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("rate %d", i))
				rate.Usage, rate.SessionReused = warm, true
				rate.StartedUnixNS += 2
				rate.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: uint64(time.Second)}}
				if trial.Arm == runrecord.ArmCandidate {
					check.change(&prompt, &rate)
				}
				trial.Requests = []artifact.ID{prompt.ID, rate.ID}
				attempts[prompt.ID], attempts[rate.ID] = prompt, rate
			}
		})
		if verdict.Outcome != check.want {
			t.Errorf("%s: got %s, want %s (%v %v)", check.name, verdict.Outcome, check.want, verdict.Short, verdict.Rejected)
		}
		if check.want == ControlRestored {
			if got := verdict.Comparisons[3]; got.Control != 128 || got.Candidate != 256 || got.Margin != 4 {
				t.Errorf("rate comparison: %v", got)
			}
		}
	}

}

// TestMatchedLoadsRejectUnequalResidentBytes holds a restoration control to comparing loads that started from one
// page-cache state. Where its protocol starts each load resident, as a training proof's does (TabFM's), a control whose
// trials started with 1 MiB of its 1 GiB input resident and a candidate whose trials started with all of it were both
// read as "partly resident" and compared, a cold control against a warm candidate; so is a run whose first trial alone
// started cold, the control always going first. A trial that did not begin with its inputs resident whole is kept
// apart now, saying so, and the record is short of the arm it leaves too few trials (restoration-trials/resident-start),
// while trials resident to within a page of each input (the count's own resolution) are compared and restore. A trial that
// counts more resident bytes than its inputs hold is an impossible count and rejects the record, and a dropped
// protocol's trials, every one dropped, restore as before. Every judging of a record reads it alike.
//
// A trial measured beside other work is short, saying so, and kept apart, never compared (SQA-831): Nemotron's and
// Wan's controls at 44b9ab95e printed "compared true" for each trial a compile ran beside, beside the line that kept it
// apart. One that failed beside other work is counted failed.
func TestMatchedLoadsRejectUnequalResidentBytes(t *testing.T) {
	t.Parallel()
	control, candidate := strings.Repeat("a", 40), strings.Repeat("c", 40)
	frozen := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)
	const inputBytes = 1 << 30
	judge := func(start runrecord.LoadStart, resident func(index int) uint64, change func(index int, trial *runrecord.RestorationTrial)) RestorationControlVerdict {
		protocol := runrecord.RestorationProtocol{
			Comparisons: []runrecord.RestorationComparison{{Key: "scorecard-regressed-0000000000000003", Reading: runrecord.ReadingWholeOutput, Target: 1937, Margin: 567}},
			Model:       testutil.ArtifactID(t, artifact.KindModel, "resident model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "resident recipe"),
			Task: recipe.TaskTraining, Inputs: []runrecord.RestorationInput{{Path: "/models/tabfm/model.safetensors", Bytes: inputBytes}}, Control: control, Start: start,
			Trials: RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts, Stop: runrecord.RestorationEveryTrial,
			FrozenUnixNS: frozen.UnixNano(), ID: testutil.ArtifactID(t, artifact.KindEvidence, "resident protocol "+string(start)),
		}
		record := runrecord.RestorationRecord{Protocol: protocol.ID, Candidate: candidate,
			Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: control}, {Arm: runrecord.ArmCandidate, Commit: candidate}}}
		attempts := map[artifact.ID]runrecord.ServingObservation{}
		for index := range 2 * RestorationTrials {
			arm, code, whole := runrecord.ArmControl, control, 1937.0
			if index%2 == 1 {
				arm, code, whole = runrecord.ArmCandidate, candidate, 1950.0
			}
			id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("resident attempt %s %d", start, index))
			attempts[id] = runrecord.ServingObservation{ID: id, Model: protocol.Model, Recipe: protocol.Recipe, Task: protocol.Task, CodeCommit: code,
				Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: frozen.Add(time.Duration(index+1) * time.Minute).UnixNano(), MeasuredNS: uint64(whole * float64(time.Millisecond)),
				Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwareFinish, ElapsedNS: uint64(whole * float64(time.Millisecond))}}}
			trial := runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: inputBytes, ResidentBytes: resident(index)},
				SetupNS: 1, Attempt: id, WallNS: uint64(2 * time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: 1 << 30}
			if change != nil {
				change(index, &trial)
			}
			record.Trials = append(record.Trials, trial)
		}
		return JudgeRestorationControl(protocol, record, attempts)
	}
	page := uint64(os.Getpagesize())
	// beside runs the trials at the places given (from 0) beside a compile, failing those at failed.
	beside := func(places []int, failed ...int) func(int, *runrecord.RestorationTrial) {
		return func(index int, trial *runrecord.RestorationTrial) {
			if slices.Contains(places, index) {
				trial.Competing = []string{"compile", "go"}
			}
			if slices.Contains(failed, index) {
				trial.Failure = "exit 1: device lost"
			}
		}
	}
	for _, test := range []struct {
		name     string
		start    runrecord.LoadStart
		resident func(int) uint64
		change   func(int, *runrecord.RestorationTrial)
		outcome  ControlOutcome
		says     string
		apart    []int
	}{
		{"every trial wholly resident", runrecord.LoadStartResident, func(int) uint64 { return inputBytes }, nil, ControlRestored, "", nil},
		{"trials resident to within a page of their input", runrecord.LoadStartResident, func(index int) uint64 { return inputBytes - uint64(index%2)*page }, nil, ControlRestored, "", nil},
		{"a cold control against a warm candidate", runrecord.LoadStartResident, func(index int) uint64 {
			if index%2 == 0 {
				return 1 << 20
			}
			return inputBytes
		}, nil, ControlInconclusive, "trial 1 began with 1048576 of its inputs' 1073741824 bytes resident, not the whole resident start its protocol froze", []int{1, 3, 5, 7, 9}},
		{"a first trial alone started cold", runrecord.LoadStartResident, func(index int) uint64 {
			if index == 0 {
				return 1 << 20
			}
			return inputBytes
		}, nil, ControlInconclusive, "4 of its control arm's trials succeeded", []int{1}},
		{"a count of more resident bytes than the inputs hold", runrecord.LoadStartResident, func(index int) uint64 {
			if index == 3 {
				return inputBytes + page
			}
			return inputBytes
		}, nil, ControlRejected, "an impossible count", nil},
		{"a dropped protocol, every trial dropped", runrecord.LoadStartDropped, func(int) uint64 { return 0 }, nil, ControlRestored, "", nil},
		{"trials measured beside a compile", runrecord.LoadStartResident, func(int) uint64 { return inputBytes }, beside([]int{4, 5, 7, 8}), ControlInconclusive,
			"trial 5 was measured beside compile, go, so it is kept apart", []int{5, 6, 8, 9}},
		{"a trial that failed beside a compile", runrecord.LoadStartResident, func(int) uint64 { return inputBytes }, beside([]int{4, 9}, 9), ControlInconclusive,
			"trial 10 was measured beside compile, go, so it is kept apart", []int{5}},
	} {
		for judging := range 2 {
			verdict := judge(test.start, test.resident, test.change)
			var apart []int
			for _, trial := range verdict.Trials {
				if trial.Apart != "" && !trial.Compared {
					apart = append(apart, trial.Sequence)
				}
			}
			if !slices.Equal(apart, test.apart) {
				t.Errorf("%s, judging %d: the trials kept apart, not compared, are %v; want %v", test.name, judging+1, apart, test.apart)
			}
			if failed := verdict.Failed[runrecord.ArmCandidate]; test.name == "a trial that failed beside a compile" && !slices.Equal(failed, []int{10}) {
				t.Errorf("%s: the candidate's failed trials are %v; want trial 10, failed beside the compile", test.name, failed)
			}
			said := strings.Join(slices.Concat(verdict.Rejected, verdict.Short), "; ")
			for _, trial := range verdict.Trials {
				if trial.Apart != "" {
					said += "; " + trial.Apart
				}
			}
			if verdict.Outcome != test.outcome || test.says != "" && !strings.Contains(said, test.says) {
				t.Errorf("%s, judging %d: the control reads %s (%s); want %s, saying %q", test.name, judging+1, verdict.Outcome, said, test.outcome, test.says)
			}
		}
	}
}
