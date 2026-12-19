package scorecard

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestSpentAttemptCannotCloseAnUnmetTrainingTarget: a target is approved one attempt. Its outcome is read from the
// records the store holds: no verdict and its process gone is a failure, no verdict and its process alive is a run still
// going, a verdict that cannot be read or whose gain of what the target asks its cases do not support is inconclusive, a
// gain short of the target or a loss is a shortfall, and only a supported gain of what the target asks meets it. The verdict that judges it is the
// oldest of a session that trained the target's model on its objective no earlier than the attempt started, so a run made
// after a spent attempt judges nothing; once the attempt is closed, neither does any session begun after its close, so a
// failure with no verdict stays one. A spent attempt keeps its target a gap whatever the row reads, with its receipt
// and no run asked for.
func TestSpentAttemptCannotCloseAnUnmetTrainingTarget(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "trained")
	objective := testutil.ArtifactID(t, artifact.KindEvidence, "objective")
	target := TrainingTarget{
		Model: model, Name: "small", Alias: "objective.registered.text", Objective: objective,
		Steps: 128, Sequence: 512, Order: 25, MaxWall: "10m", Gain: 0.01,
	}
	const began, before, after, ended, later = 1000, 900, 1100, 1150, 1200
	attempt := runrecord.TrainingAttempt{Target: target.GapKey(), StartedUnixNS: began, ID: testutil.ArtifactID(t, artifact.KindEvidence, "attempt")}
	session := func(name string) artifact.ID { return testutil.ArtifactID(t, artifact.KindEvidence, name) }
	summary := func(value float64, supported bool, judged artifact.ID) evaluation.EvalSummary {
		return evaluation.EvalSummary{
			Suite: "view", Prompting: "plan", Record: testutil.ArtifactID(t, artifact.KindEvaluation, "verdict"), Cases: 64,
			Metrics: map[string]float64{"accuracy": value}, Directions: map[string]runrecord.Direction{"accuracy": runrecord.DirectionMaximize},
			Supported: supported, Objective: judged,
		}
	}
	verdict := func(started int64, name string, value float64, supported bool) attemptVerdict {
		return attemptVerdict{started: started, model: model, observation: session(name), base: summary(0.5, false, artifact.ID{}), trained: summary(value, supported, objective)}
	}
	met, short, unsupported := verdict(after, "met", 0.52, true), verdict(after, "short", 0.505, true), verdict(after, "unsupported", 0.52, false)
	unread := attemptVerdict{started: after, model: model, observation: session("unread"), unread: true}
	early := verdict(before, "early", 0.52, true)
	elsewhere := verdict(after, "another model", 0.52, true)
	elsewhere.model = testutil.ArtifactID(t, artifact.KindModel, "another model")
	otherwise := verdict(after, "another objective", 0.52, true)
	otherwise.trained.Objective = testutil.ArtifactID(t, artifact.KindEvidence, "another objective")
	retry := verdict(later, "retry", 0.52, true)
	worse := verdict(later, "worse", 0.4, false)
	loss, faint := verdict(after, "loss", 0.4, false), verdict(after, "faint", 0.505, false)
	for name, test := range map[string]struct {
		verdicts []attemptVerdict
		running  bool
		closed   bool
		outcome  AttemptOutcome
		judged   artifact.ID
	}{
		"no verdict, process gone":                {nil, false, false, AttemptFailed, artifact.ID{}},
		"no verdict, process alive":               {nil, true, false, AttemptRunning, artifact.ID{}},
		"a verdict from before the start":         {[]attemptVerdict{early}, false, false, AttemptFailed, artifact.ID{}},
		"another model's verdict":                 {[]attemptVerdict{elsewhere}, false, false, AttemptFailed, artifact.ID{}},
		"another objective's verdict":             {[]attemptVerdict{otherwise}, true, false, AttemptRunning, artifact.ID{}},
		"an unreadable verdict":                   {[]attemptVerdict{unread}, false, false, AttemptInconclusive, unread.observation},
		"an unsupported gain":                     {[]attemptVerdict{unsupported}, false, false, AttemptInconclusive, unsupported.observation},
		"a supported gain short of the target":    {[]attemptVerdict{short}, false, false, AttemptShortfall, short.observation},
		"an unsupported gain short of the target": {[]attemptVerdict{faint}, false, false, AttemptShortfall, faint.observation},
		"a loss":                                        {[]attemptVerdict{loss}, false, false, AttemptShortfall, loss.observation},
		"a supported gain of the target":                {[]attemptVerdict{met}, false, false, AttemptMet, met.observation},
		"a met verdict while its process ends":          {[]attemptVerdict{met}, true, false, AttemptMet, met.observation},
		"a retry after a shortfall":                     {[]attemptVerdict{retry, short}, false, false, AttemptShortfall, short.observation},
		"a retry after an unreadable verdict":           {[]attemptVerdict{retry, unread}, false, false, AttemptInconclusive, unread.observation},
		"a later loss after a met verdict":              {[]attemptVerdict{worse, met}, false, false, AttemptMet, met.observation},
		"a met verdict among those it ignores":          {[]attemptVerdict{retry, otherwise, elsewhere, met, early}, false, false, AttemptMet, met.observation},
		"a shortfall among those it ignores":            {[]attemptVerdict{retry, otherwise, elsewhere, short, early}, false, false, AttemptShortfall, short.observation},
		"a closed failure, then a run it did not cover": {[]attemptVerdict{retry}, false, true, AttemptFailed, artifact.ID{}},
		"a failure not yet closed, then a run":          {[]attemptVerdict{retry}, false, false, AttemptMet, retry.observation},
		"a closed attempt's own verdict":                {[]attemptVerdict{retry, met}, false, true, AttemptMet, met.observation},
		"a closed shortfall, then a run":                {[]attemptVerdict{retry, short}, false, true, AttemptShortfall, short.observation},
		"a closed attempt whose process number lives":   {nil, true, true, AttemptFailed, artifact.ID{}},
	} {
		attempt := attempt
		if test.closed {
			attempt.EndedUnixNS = ended
		}
		reading := target.judge(attempt, test.verdicts, test.running)
		if reading.Outcome != test.outcome || reading.Observation != test.judged || reading.Target != target.GapKey() || reading.Attempt != attempt.ID {
			t.Errorf("%s: the attempt reads %+v, want %s judged on %s", name, reading, test.outcome, test.judged)
		}
		spent := slices.Contains([]AttemptOutcome{AttemptFailed, AttemptInconclusive, AttemptShortfall}, test.outcome)
		if reading.Spent() != spent {
			t.Errorf("%s: an attempt that is %s reads spent %t, want %t", name, reading.Outcome, reading.Spent(), spent)
		}
	}

	// The row's own quality is its recipe's newest verdict, which a run after the attempt would move: the attempt's
	// reading, not that cell, says whether the target is met.
	base := 0.5
	meeting := Cell{
		Value: 0.52, Base: &base, Supported: true, Objective: objective, Direction: runrecord.DirectionMaximize,
		Source: testutil.ArtifactID(t, artifact.KindEvaluation, "verdict"),
	}
	gaps := func(cell Cell, reading *TrainingAttemptReading) []Gap {
		row := Row{Model: model, Name: "small", Task: recipe.TaskTraining, Cells: map[metric.Name]Cell{metric.Quality: cell}, Attempt: reading}
		return Record{Rows: []Row{row}}.trainingGaps([]TrainingTarget{target})
	}
	for _, outcome := range []AttemptOutcome{AttemptFailed, AttemptInconclusive, AttemptShortfall} {
		reading := TrainingAttemptReading{Target: target.GapKey(), Attempt: attempt.ID, Outcome: outcome}
		for name, cell := range map[string]Cell{"a meeting verdict": meeting, "no verdict": gap("no verdict")} {
			filed := gaps(cell, &reading)
			if len(filed) != 1 || filed[0].Key != target.GapKey() || filed[0].Spent != reading.Receipt() || !strings.Contains(filed[0].Detail, reading.Receipt()) ||
				!strings.Contains(filed[0].Detail, "stays unmet") || strings.Contains(filed[0].Detail, "cmd/train") {
				t.Errorf("an attempt that is %s beside %s files %+v, want its target open with the receipt %q and no run asked for", outcome, name, filed, reading.Receipt())
			}
		}
		if !strings.Contains(reading.Receipt(), attempt.ID.String()) || !strings.Contains(reading.Receipt(), string(outcome)) {
			t.Errorf("the receipt %q names no attempt or outcome", reading.Receipt())
		}
	}
	reached := TrainingAttemptReading{Target: target.GapKey(), Attempt: attempt.ID, Outcome: AttemptMet, Observation: met.observation}
	if filed := gaps(meeting, &reached); len(filed) != 0 {
		t.Errorf("an attempt that met its target, beside its verdict, leaves %+v", filed)
	}
	going := TrainingAttemptReading{Target: target.GapKey(), Attempt: attempt.ID, Outcome: AttemptRunning}
	if filed := gaps(gap("no verdict"), &going); len(filed) != 1 || filed[0].Spent != "" || strings.Contains(filed[0].Detail, "cmd/train") || !strings.Contains(filed[0].Detail, going.Receipt()) {
		t.Errorf("an attempt still running files %+v, want its target open, unspent, with no second run asked for", filed)
	}
	if filed := gaps(gap("no verdict"), nil); len(filed) != 1 || filed[0].Spent != "" || !strings.Contains(filed[0].Detail, "cmd/train") {
		t.Errorf("a target with no attempt files %+v, want the run it asks for", filed)
	}
	// Another target's attempt on the same row says nothing of this one.
	foreign := TrainingAttemptReading{Target: "scorecard-train-0000000000000000", Attempt: attempt.ID, Outcome: AttemptFailed}
	if filed := gaps(meeting, &foreign); len(filed) != 0 {
		t.Errorf("another target's spent attempt keeps this one open: %+v", filed)
	}
	if !strings.Contains(reached.Receipt(), met.observation.String()) {
		t.Errorf("the receipt %q names no session", reached.Receipt())
	}
	if arguments := strings.Join(target.Arguments("/models/small", "/runs/new"), " "); arguments != "-objective objective.registered.text -model /models/small -out /runs/new -steps 128 -seq 512 -order-seed 25 -freeze-lexical -max-wall 10m" {
		t.Errorf("the target's run is %q", arguments)
	}
}

// attemptReading records the one attempt at target in store, begun at started by a process now gone, and reads how it
// stands from the verdicts the store holds.
func attemptReading(t *testing.T, store *overgodb.Store, target TrainingTarget, started int64) TrainingAttemptReading {
	t.Helper()
	attempt, err := runrecord.BeginTrainingAttempt(t.Context(), store, runrecord.TrainingAttempt{
		Target: target.GapKey(), Approval: "train/attempt", Model: target.Model, Objective: target.Objective, Arguments: target.Arguments("/models/small", "/runs/new"),
		Output: "/runs/new", OS: "linux", CodeCommit: strings.Repeat("a", 40), Process: 41, StartedUnixNS: started,
	})
	testcheck.NoError(t, err)
	reading, found, err := ReadTrainingAttempt(t.Context(), store, target, func(int, int64) bool { return false })
	if err != nil || !found || reading.Attempt != attempt.ID || reading.Target != target.GapKey() {
		t.Fatalf("the attempt %s reads %+v (%t, %v)", attempt.ID, reading, found, err)
	}
	return reading
}
