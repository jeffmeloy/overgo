package loop

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// improvingWorld is an emptied plan whose scorecard run publishes the
// scripted record against the scripted reference.
type improvingWorld struct {
	fakeWorld
	published, reference *scorecard.Record
	measureErr           error
	proposed             []scorecard.Gap
	proposals            int
	// filled holds the commit each fill ran at and how many proposals had been
	// made when it ran.
	filled []string
}

func (w *improvingWorld) Fill(commit string) {
	w.filled = append(w.filled, fmt.Sprintf("%s after proposals %d", commit, w.proposals))
}

func (w *improvingWorld) Measure() (*scorecard.Record, *scorecard.Record, error) {
	if w.published != nil && len(w.steps) > 0 && w.steps[0].Measure {
		w.steps = w.steps[1:]
	}
	return w.published, w.reference, w.measureErr
}

func (w *improvingWorld) Propose(_ scorecard.Record, gaps []scorecard.Gap) (int, error) {
	w.proposed = gaps
	w.proposals++
	return 0, nil
}

// triggeredWorld is an improving world whose trigger answers from a script: worth says whether
// a dispatched measurement row's cycle is ready to run.
type triggeredWorld struct {
	improvingWorld
	worth bool
}

func (w *triggeredWorld) CycleWorthRunning() (bool, string, error) { return w.worth, "scripted", nil }

// TestDriverRunsMeasurementAsAnOrdinaryRow verifies SQA-630: a measurement row runs in its plan position with no worker
// invocation even while later rows sit behind it, an empty plan starts no measurement, a blocked trigger stops before
// measuring, and a stopped loop runs neither.
func TestDriverRunsMeasurementAsAnOrdinaryRow(t *testing.T) {
	t.Parallel()
	advance := func(w *fakeWorld, _ Step, _ string) string { w.steps = w.steps[1:]; return "" }
	published := &scorecard.Record{Commit: "b"}
	measureRow := Step{Item: "measure", ID: "run", Measure: true}
	for name, test := range map[string]struct {
		steps                  []Step
		worth, paused          bool
		wantFills, wantWorkers int
		wantReason             string
	}{
		"row before, measurement row, row after": {
			steps:       []Step{{Item: "first", ID: "do"}, measureRow, {Item: "after", ID: "do"}},
			worth:       true,
			wantFills:   1,
			wantWorkers: 2,
			wantReason:  ReasonPlanComplete,
		},
		"empty plan starts no measurement": {
			worth:      true,
			wantReason: ReasonPlanComplete,
		},
		"measurement row blocked by trigger": {
			steps:       []Step{{Item: "first", ID: "do"}, measureRow},
			worth:       false,
			wantWorkers: 1,
			wantReason:  ReasonWorkWaiting,
		},
		"the loop is stopped": {
			steps:      []Step{measureRow},
			worth:      true,
			paused:     true,
			wantReason: ReasonPaused,
		},
	} {
		behaviors := make([]func(*fakeWorld, Step, string) string, len(test.steps))
		for i := range behaviors {
			behaviors[i] = advance
		}
		world := &triggeredWorld{
			improvingWorld: improvingWorld{fakeWorld: fakeWorld{steps: test.steps, behavior: behaviors, paused: test.paused}, published: published},
			worth:          test.worth,
		}
		outcome, err := Run(world, Config{MaxAttemptsPerStep: 1, MaxInvocations: 4})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(world.filled) != test.wantFills || world.call != test.wantWorkers || outcome.Reason != test.wantReason {
			t.Errorf("%s: %d cycles, %d workers, reason=%q; want %d, %d, %q", name, len(world.filled), world.call, outcome.Reason, test.wantFills, test.wantWorkers, test.wantReason)
		}
	}
}

// TestCycleFilesDeclinesAndAcceptsNothing empties the plan against scripted
// scorecards and holds the cycle to what it does: each cell is compared with its
// reference, and a decline beyond what the reference allows, in held-out quality in the
// metric's own direction or in throughput, is proposed as a gap of its own, whatever
// else improved; a quality nothing compares (another suite, a row the record lost, no
// reference at all) is reported and proposes no decline, and no run proposes an
// unknown. A failed validation does not discard the cells that finished: they are
// compared, their declines proposed, and its failure returned for the repair it asks.
// Every run that published fills the validations the scorecard does not compare once, at
// the commit it measured, after its proposals: the fill records its claims apart from
// the checkout the proposals write. Nothing here promotes a commit.
func TestCycleFilesDeclinesAndAcceptsNothing(t *testing.T) {
	t.Parallel()
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-fitness")
	model := testutil.ArtifactID(t, artifact.KindModel, "loop-fitness")
	accuracy := func(value float64, suite string) scorecard.Cell {
		return scorecard.Cell{Value: value, Label: "accuracy, " + suite, Source: source, Direction: runrecord.DirectionMaximize,
			Contract: scorecard.Contract{Metric: "accuracy", Origin: "evaluation", Suite: suite, Protocol: "chat-template", Comparison: testutil.ArtifactID(t, artifact.KindProfile, "chat-acceptance/"+suite)}}
	}
	perplexity := func(value float64) scorecard.Cell {
		return scorecard.Cell{Value: value, Label: "perplexity, store/dna", Source: source, Direction: runrecord.DirectionMinimize,
			Contract: scorecard.Contract{Metric: "perplexity", Origin: "evaluation", Suite: "store/dna", Protocol: "raw-completion", Comparison: testutil.ArtifactID(t, artifact.KindProfile, "dna-raw-acceptance")}}
	}
	record := func(commit string, quality scorecard.Cell, throughput, failures float64) *scorecard.Record {
		cells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			cells[column] = scorecard.Cell{Value: 1, Source: source}
		}
		cells[metric.Quality] = quality
		cells[metric.Throughput] = scorecard.Cell{Value: throughput, Unit: "tok/s", Source: source, Contract: scorecard.Contract{Metric: "decode rate", Origin: "serving"}}
		cells[metric.Failures] = scorecard.Cell{Value: failures, Label: "attempts", Source: source}
		return &scorecard.Record{Commit: commit, Rows: []scorecard.Row{{Model: model, Name: "model", Task: recipe.TaskInference, Cells: cells}}}
	}
	unmeasured := func(record *scorecard.Record, column metric.Name) *scorecard.Record {
		record.Rows[0].Cells[column] = scorecard.Cell{Reason: "not measured before"}
		return record
	}
	for _, scenario := range []struct {
		name                 string
		reference, published *scorecard.Record
		measureErr           error
		// declined says a decline is proposed; unmeasured, that a measurement to take is.
		declined, unmeasured bool
	}{
		{name: "held quality and throughput, failing", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", accuracy(0.5, "mmlu"), 40, 0.1)},
		{name: "accuracy fell while throughput rose", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", accuracy(0.4, "mmlu"), 50, 0), declined: true},
		{name: "throughput fell", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", accuracy(0.5, "mmlu"), 30, 0), declined: true},
		{name: "perplexity rose", reference: record("a", perplexity(900), 40, 0), published: record("b", perplexity(950), 40, 0), declined: true},
		{name: "perplexity fell", reference: record("a", perplexity(900), 40, 0), published: record("b", perplexity(850), 40, 0)},
		{name: "another suite scores lower", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", accuracy(0.2, "mmlu-pro"), 40, 0)},
		{name: "a vanished reference row", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: &scorecard.Record{Commit: "b"}},
		{name: "a new optional metric", reference: unmeasured(record("a", accuracy(0.5, "mmlu"), 40, 0), metric.Load), published: record("b", accuracy(0.5, "mmlu"), 40, 0)},
		{name: "no earlier scorecard", published: record("b", accuracy(0.9, "mmlu"), 40, 0)},
		{name: "held-out quality missing", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", scorecard.Cell{Reason: "no held-out suite ran"}, 40, 0), unmeasured: true},
		{name: "failed validation, the finished cells compared", reference: record("a", accuracy(0.5, "mmlu"), 40, 0), published: record("b", accuracy(0.4, "mmlu"), 40, 0),
			measureErr: errors.New("validate -run: cycle lane models: overgo/internal/x: TestY skipped without declaring itself inapplicable"), declined: true},
	} {
		world := &improvingWorld{
			fakeWorld: fakeWorld{steps: []Step{{Item: "measure", ID: "run", Measure: true}}},
			published: scenario.published, reference: scenario.reference, measureErr: scenario.measureErr,
		}
		outcome, err := Run(world, Config{MaxAttemptsPerStep: 1, MaxInvocations: 1})
		if (err != nil) != (scenario.measureErr != nil) || (err == nil && outcome.Reason != ReasonPlanComplete) {
			t.Fatalf("%s: outcome=%+v err=%v", scenario.name, outcome, err)
		}
		if filled := []string{"b after proposals 1"}; !slices.Equal(world.filled, filled) {
			t.Fatalf("%s: filled %q, want one fill at the measured commit after the proposals %q", scenario.name, world.filled, filled)
		}
		has := func(prefix string) bool {
			return slices.ContainsFunc(world.proposed, func(gap scorecard.Gap) bool { return strings.HasPrefix(gap.Key, prefix) })
		}
		if has("scorecard-regressed-") != scenario.declined || has("scorecard-unmeasured-") != scenario.unmeasured || has("scorecard-unknown-") {
			t.Fatalf("%s: proposed %+v; want a decline %t, a measurement to take %t and no unknown", scenario.name, world.proposed, scenario.declined, scenario.unmeasured)
		}
	}
	world := &improvingWorld{
		fakeWorld:  fakeWorld{steps: []Step{{Item: "measure", ID: "run", Measure: true}}},
		measureErr: errors.New("validate -scorecard -publish failed"),
	}
	if outcome, err := Run(world, Config{MaxAttemptsPerStep: 1, MaxInvocations: 1}); err == nil || world.proposed != nil || world.filled != nil {
		t.Fatalf("a run that published no scorecard: outcome=%+v err=%v proposed=%v filled=%v", outcome, err, world.proposed, world.filled)
	}
}

// filingWorld files its rows while its scorecard is measured, as a cycle does when the scorecard
// is published and before its lanes run, so its proposals after the lanes find them held and
// add none.
type filingWorld struct {
	improvingWorld
	measured int
}

func (w *filingWorld) Measure() (*scorecard.Record, *scorecard.Record, error) {
	w.measured++
	if w.measured == 1 {
		w.steps = []Step{{Item: "filed-early", ID: "do"}}
	}
	return w.published, w.reference, w.measureErr
}

// TestRowsFiledBeforeTheLanesKeepTheLoopGoing holds the loop to the plan and not to the count of rows
// a cycle's last proposal added: rows filed while the scorecard was measured remain open after the
// measurement row finishes, so the worker runs them before the loop ends.
func TestRowsFiledBeforeTheLanesKeepTheLoopGoing(t *testing.T) {
	t.Parallel()
	advance := func(w *fakeWorld, _ Step, _ string) string { w.steps = nil; return "" }
	world := &filingWorld{improvingWorld: improvingWorld{
		fakeWorld: fakeWorld{steps: []Step{{Item: "measure", ID: "run", Measure: true}}, behavior: []func(*fakeWorld, Step, string) string{advance}},
		published: &scorecard.Record{Commit: "b"},
	}}
	outcome, err := Run(world, Config{MaxAttemptsPerStep: 1, MaxInvocations: 3})
	if err != nil || outcome.Reason != ReasonPlanComplete || world.call != 1 || world.measured != 1 {
		t.Fatalf("outcome=%+v err=%v: %d worker run(s) and %d cycle(s), want the measurement row once and the filed row worked once", outcome, err, world.call, world.measured)
	}
}
