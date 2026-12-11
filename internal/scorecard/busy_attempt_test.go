package scorecard

import (
	"fmt"
	"math"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestOneBusyAttemptCannotMaskADecline holds a serving timing cell to the middle of the attempts its run took that
// timed their load, three of a short timing, and its spread to how far those stand from that middle, so one attempt
// taken while the machine was busy does no harm either way. gemma-4-12B-it-fp8's published first output read 157.34
// ms, then 308.4 ms, a disturbed reading, then 132.15 ms. Read as the newest attempt, with the range of three over
// their mean as its spread, the 308.4 filed a decline that was none and then stood in the next cell's spread of 0.88,
// under which a reading of 600 ms filed nothing. Read as the median of a run that took the three, the busy attempt
// leaves the cell at 157.34 ms and files nothing, and 600 ms after it is a decline. A whole-output cell whose attempts
// read 340, 13 and 14 ms carries a spread of 2.67 that way, as one published cell did, and under it no reading at all
// could file; five times its 14 ms is a decline now. The 9 ms operation that read 8.96, 16.37, 23.03, 49.12, 18.07 and
// 30.51 ms on an idle machine, a run an attempt, as one whose other attempts failed is, reads each and judges the next
// by what the six allow. An attempt taken under another environment is no repeat of the cell's: it joins neither the
// median nor the spread. Each cell names the attempt its value is the reading of: the middle one of three, the only
// one of one, and of two, whose median lies midway and is neither's reading, the newer, the one the row's memory is
// read from. A run at the code of the one before it continues it, so its median can name an older attempt again. A
// step is a decline in the run that took it, once it is most of the run's attempts: a run whose three attempts of 100
// ms hold, a run with one slow attempt of 160 among two of 100 holds, and a run of three of 160 is a decline.
func TestOneBusyAttemptCannotMaskADecline(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "busy-model")
	here, elsewhere := testutil.ArtifactID(t, artifact.KindEvidence, "busy-environment"), testutil.ArtifactID(t, artifact.KindEvidence, "other-environment")
	text, whole := testutil.ArtifactID(t, artifact.KindRecipe, "busy-text-recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "busy-whole-recipe")
	noisy, moved := testutil.ArtifactID(t, artifact.KindRecipe, "busy-noisy-recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "busy-moved-recipe")
	stepped := testutil.ArtifactID(t, artifact.KindRecipe, "busy-stepped-recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "busy/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: here}, {ID: elsewhere}, {ID: text}, {ID: whole}, {ID: noisy}, {ID: moved}, {ID: stepped}}}); err != nil {
		t.Fatal(err)
	}
	// run names the code of a run: the attempts of one run ran one.
	run := func(index int) string { return fmt.Sprintf("%040x", index) }
	started := int64(0)
	// attempt commits one attempt that timed its load, newer than every one before it, by a run at code. The text
	// recipe's samples its prefill at the reading; another recipe's returns its whole output then.
	attempt := func(served, environment artifact.ID, code string, ms float64) artifact.ID {
		t.Helper()
		started++
		elapsed := uint64(math.Round(ms * float64(time.Millisecond)))
		value := runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskImageGen, CodeCommit: code,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: started, MeasuredNS: elapsed,
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}},
		}
		if served == text {
			value.Task = recipe.TaskInference
			value.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: elapsed}}
		}
		observation := testcheck.Must(runrecord.NewServingObservation(value))(t)
		batch := testcheck.Must(observation.Batch("busy/" + observation.ID.String()))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	// published is a recipe's first-output cell as a scorecard published now would carry it.
	published := func(served artifact.ID) Cell {
		t.Helper()
		summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{here: true, elsewhere: true}))(t)
		return firstOutputCell(recipe.TaskInference, evaluation.BenchmarkSummary{}, false, summaries[served])
	}
	// at is a later reading of a published cell: its contract and environment, another value.
	at := func(cell Cell, value float64) Cell {
		cell.Value, cell.Spread = value, 0
		return cell
	}
	near := func(got, want float64) bool { return math.Abs(got-want) <= 1e-9 }

	// An earlier run took two quiet attempts of the text cell; this run takes a quiet one, the busy one and a quiet one.
	attempt(text, here, run(1), 128)
	earlier := attempt(text, here, run(1), 157.34)
	two := published(text)
	if !near(two.Value, (128+157.34)/2) || !near(two.Spread, (157.34-128)/(157.34+128)) || two.Source != earlier {
		t.Errorf("first output of a run's attempts of 128 and 157.34 ms = %v with spread %v from %s, want the %v midway between them, their half-gap over it, and the newer attempt %s named", two.Value, two.Spread, two.Source, (128+157.34)/2, earlier)
	}
	quiet := attempt(text, here, run(2), 157.34)
	attempt(text, here, run(2), 308.4)
	attempt(text, here, run(2), 132.15)
	reference := published(text)
	if reference.Value != 157.34 || !near(reference.Spread, (157.34-132.15)/157.34) || reference.Source != quiet {
		t.Errorf("first output of a run's attempts of 157.34, 308.4 and 132.15 ms = %v with spread %v from %s, want the median 157.34 with spread %v from %s: the busy attempt widens nothing, and the run before reads in neither", reference.Value, reference.Spread, reference.Source, (157.34-132.15)/157.34, quiet)
	}
	if verdict, why := holds(metric.FirstOutput, reference, at(reference, 600)); verdict != regressed {
		t.Errorf("600 ms after attempts of 157.34, 308.4 and 132.15 ms, the reference at %v with spread %v: holds = %q (%s), want %q: the busy attempt masks the decline", reference.Value, reference.Spread, verdict, why, regressed)
	}

	// One whole-output attempt of a run some 24 times its other two.
	for _, ms := range []float64{340, 13, 14} {
		attempt(whole, here, run(2), ms)
	}
	slow := published(whole)
	if slow.Value != 14 || !near(slow.Spread, 1.0/14) {
		t.Errorf("whole output of attempts of 340, 13 and 14 ms = %v with spread %v, want the median 14 with spread 1/14", slow.Value, slow.Spread)
	}
	if verdict, why := holds(metric.FirstOutput, slow, at(slow, 70)); verdict != regressed {
		t.Errorf("70 ms after whole outputs of 340, 13 and 14 ms, the reference at %v with spread %v: holds = %q (%s), want %q: no reading could file under a spread above one", slow.Value, slow.Spread, verdict, why, regressed)
	}

	// The noisy operation, a run an attempt. Its six runs are one cell's readings, and what they allow the next is the
	// reference's to say: 115 ms holds what they held, and 116 does not.
	var readings []Record
	for index, ms := range []float64{8.96, 16.37, 23.03, 49.12, 18.07, 30.51} {
		newest := attempt(noisy, here, run(10+index), ms)
		cell := published(noisy)
		if cell.Value != ms || cell.Source != newest || cell.Spread != 0 {
			t.Errorf("the noisy operation after a run's one attempt of %v ms = %v with spread %v from %s, want that attempt, %s, and no spread: the runs before read in nothing", ms, cell.Value, cell.Spread, cell.Source, newest)
		}
		readings = append(readings, Record{Rows: []Row{measuredFixture(noisy, map[metric.Name]Cell{metric.FirstOutput: cell})}})
	}
	// The level is 16.37, the best three in a row held, and eight times the 12.44 ms the six step by is allowed beyond it.
	against := Reference(History{records: append(readings, Record{})}).Rows[0].Cells[metric.FirstOutput]
	if !near(against.Value, 16.37) || !near(against.allowed, noiseMultiple*(30.51-18.07)) {
		t.Errorf("the noisy operation's reference = %v allowing %v, want its best level 16.37 allowing eight times the 12.44 its readings step by", against.Value, against.allowed)
	}
	for ms, want := range map[float64]Verdict{115: holding, 116: regressed} {
		if verdict, why := holds(metric.FirstOutput, against, at(against, ms)); verdict != want {
			t.Errorf("the noisy operation at %v ms: holds = %q (%s), want %q: its own readings allow 99.52 ms beyond 16.37", ms, verdict, why, want)
		}
	}

	// Two attempts under another environment lie between the two a run took under this one.
	attempt(moved, here, run(2), 90)
	attempt(moved, elsewhere, run(2), 400)
	attempt(moved, elsewhere, run(2), 410)
	newest := attempt(moved, here, run(2), 100)
	if cell := published(moved); !near(cell.Value, 95) || !near(cell.Spread, 5.0/95) || cell.Source != newest || cell.Environment != here {
		t.Errorf("attempts of 90 ms here, 400 and 410 ms under another environment, then 100 ms here = %v with spread %v from %s under %s, want the 95 ms midway between the two taken here, spread 5/95, from the newer, %s", cell.Value, cell.Spread, cell.Source, cell.Environment, newest)
	}

	// A run at the code of the one before it continues it, and its median can return to an older source.
	var recurring []Record
	var sources []artifact.ID
	for index, step := range []struct {
		value, median float64
		source        int
	}{{110, 110, 0}, {90, 100, 1}, {100, 100, 2}, {50, 95, 3}, {150, 100, 2}} {
		sources = append(sources, attempt(stepped, here, run(3), step.value))
		cell := published(stepped)
		if cell.Value != step.median || cell.Source != sources[step.source] {
			t.Fatalf("median publication %d = %+v, want %v from %s", index, cell, step.median, sources[step.source])
		}
		recurring = append(recurring, Record{Rows: []Row{measuredFixture(stepped, map[metric.Name]Cell{metric.FirstOutput: cell})}})
	}
	// Its five publications are four distinct readings, too few to judge it, and the five attempts its newest cell
	// carries judge it instead: 110, 90, 100, 50 and 150 ms step by a median 35, and 90 is the best level three hold.
	if cell := Reference(History{records: append(recurring, Record{})}).Rows[0].Cells[metric.FirstOutput]; cell.unjudged != "" || cell.Value != 90 || cell.allowed != noiseMultiple*35 {
		t.Errorf("recurring median reference = %+v, want its four source/value readings passed for its five attempts: 90 allowing %v", cell, noiseMultiple*35)
	}

	// A step that stays is a decline in the run whose attempts are most of them past it.
	for _, ms := range []float64{100, 100, 100} {
		attempt(stepped, here, run(4), ms)
	}
	steady := published(stepped)
	for _, ms := range []float64{160, 100, 100} {
		attempt(stepped, here, run(5), ms)
	}
	once := published(stepped)
	if verdict, why := holds(metric.FirstOutput, steady, once); once.Value != 100 || verdict != holding {
		t.Errorf("a run with one attempt of 160 ms among two of 100 after a run of three of 100 = %v: holds = %q (%s), want 100 and %q: one slow attempt is not yet a step", once.Value, verdict, why, holding)
	}
	for _, ms := range []float64{160, 158, 162} {
		attempt(stepped, here, run(6), ms)
	}
	stayed := published(stepped)
	if verdict, why := holds(metric.FirstOutput, once, stayed); stayed.Value != 160 || verdict != regressed {
		t.Errorf("a run of three attempts of about 160 ms after runs of 100 = %v: holds = %q (%s), want 160 and %q: a step that stays is a decline in the run that took it", stayed.Value, verdict, why, regressed)
	}
}
