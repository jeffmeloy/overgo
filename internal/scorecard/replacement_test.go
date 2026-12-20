package scorecard

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestReplacementEvidenceCannotRewriteHistoricalRecovery holds a matched control to standing beside a key's history,
// never in place of it (linux-evidence/decisions). Six loads near 100 ms and then 130 ms file a decline; now the load
// reads 95 ms, or 140 ms. Where the loads recorded no start, the history cannot verify the target, and a control stands
// in for it only when an owner's decision approved replacing exactly that pin with exactly the protocol its record
// measured, and the trunk held the approval before the candidate's first trial: then a restored record restores the
// key, and a regressed one is a loss. An approval of another pin or control, none, a late one, a blocker, no frozen
// protocol, no standing record or a short one restores nothing. Where the loads recorded their files dropped, the
// history verifies the target itself: a key it holds stays held whatever its control shows, and an unfiled target stays
// regressed whatever an approved control shows. A cell from dropped files judged against a target whose start
// nobody recorded differs from it in that start alone, which the history cannot verify either (SQA-848). In every case
// what the history says of the key (Restorations) is what it said with no control at all.
func TestReplacementEvidenceCannotRewriteHistoricalRecovery(t *testing.T) {
	t.Parallel()
	for _, test := range replacementCases(t) {
		t.Run(test.name, test.check)
	}
}

// TestRestorationTargetsHoldToTheConditionsThatSetThem holds a restoration target to the conditions the reading that
// set it was read under (SQA-848): a cell at another request, there or in another environment, or timed from another
// start than a target's recorded one is open for that difference, which its history judges, and no approved matched
// control stands in for it (ReplacementBarred), whatever the control shows. Only a target's unrecorded start and an
// environment that alone is gone, the conditions no reading now can meet, are unverifiable
// (TestReplacementEvidenceCannotRewriteHistoricalRecovery's rows). It reads the rows of that test's table that name such
// a condition (replacementCases).
func TestRestorationTargetsHoldToTheConditionsThatSetThem(t *testing.T) {
	t.Parallel()
	held := 0
	for _, test := range replacementCases(t) {
		if test.differs == "" {
			continue
		}
		held++
		t.Run(test.name, test.check)
	}
	if held < 3 {
		t.Fatalf("%d rows hold a target to another request, start, or request in another environment; want one of each", held)
	}
}

// replacementCase is one key's history, its cell now and its matched control, as DecideReplacement judges them
// (replacementCases): the outcome, what the history says of a key it bars where it does (barred), and the condition
// other than an unrecorded start that holds the key to its history where one does (differs, unjudgeable's cause).
type replacementCase struct {
	name      string
	history   []Record
	now       Record
	key       string
	pin       Target
	blocker   string
	records   ControlRecords
	approvals []Replacement
	outcome   ReplacementOutcome
	barred    string
	differs   string
}

// replacementCases are the keys TestReplacementEvidenceCannotRewriteHistoricalRecovery and
// TestRestorationTargetsHoldToTheConditionsThatSetThem judge: six loads near 100 ms and then 130 ms file a decline, from
// files whose start nobody recorded or from dropped files, and the cell now reads 95 ms or 140 ms, under the history's
// conditions or another environment, request or start, beside an approved, late, misnamed or absent control.
func replacementCases(t *testing.T) []replacementCase {
	t.Helper()
	model := testutil.ArtifactID(t, artifact.KindModel, "replacement model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "replacement environment")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "replacement recipe")
	attempts := 0
	record := func(value float64, start runrecord.LoadStart) Record {
		attempts++
		row := Row{Model: model, Name: "replacement", Task: recipe.TaskImageGen, Cells: map[metric.Name]Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = gap("not read by this test")
		}
		row.Cells[metric.Load] = Cell{Value: value, Unit: "ms", Environment: environment, Start: start, Contract: Contract{Metric: "load phase", Origin: originServing, Scope: scope},
			Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("replacement attempt %d", attempts))}
		return Record{Name: fmt.Sprintf("record %d", attempts), Rows: []Row{row}}
	}
	filed := func(start runrecord.LoadStart) ([]Record, Target, string) {
		var records []Record
		for _, value := range []float64{100, 101, 99, 100, 102, 100, 130} {
			records = append(records, record(value, start))
		}
		gaps := slices.DeleteFunc(records[len(records)-1].Gaps(Reference(History{records: records})), func(gap Gap) bool { return gap.Kind != metric.Regressed })
		if len(gaps) != 1 {
			t.Fatalf("130 ms after six loads near 100 ms from %q files %+v; want one decline", start, gaps)
		}
		return records, Target{Value: gaps[0].Target}, gaps[0].Key
	}
	unrecorded, unrecordedPin, unrecordedKey := filed("")
	dropped, droppedPin, droppedKey := filed(runrecord.LoadStartDropped)
	// changed is a reading from dropped files whose cell change alters.
	changed := func(value float64, change func(*Cell)) Record {
		reading := record(value, runrecord.LoadStartDropped)
		cell := reading.Rows[0].Cells[metric.Load]
		change(&cell)
		reading.Rows[0].Cells[metric.Load] = cell
		return reading
	}
	elsewhere := changed(95, func(cell *Cell) {
		cell.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "another replacement environment")
	})
	preset := media.Preset{Width: 8, Height: 8, Steps: 4, Sampler: "Kuramoto Euler"}
	requested := changed(95, func(cell *Cell) { cell.Preset = preset })
	requestedElsewhere := changed(95, func(cell *Cell) {
		cell.Preset, cell.Environment = preset, elsewhere.Rows[0].Cells[metric.Load].Environment
	})
	protocol := runrecord.RestorationProtocol{ID: testutil.ArtifactID(t, artifact.KindEvidence, "replacement protocol")}
	other := testutil.ArtifactID(t, artifact.KindEvidence, "another protocol")
	measured := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	standing := func(outcome ControlOutcome) ControlRecords {
		return ControlRecords{Protocol: &protocol, CandidateStarted: measured,
			Standing: &RestorationControlVerdict{Protocol: protocol.ID, Record: testutil.ArtifactID(t, artifact.KindEvidence, "replacement record "+string(outcome)), Outcome: outcome}}
	}
	approval := func(key string, pin Target, control artifact.ID, approved time.Time) []Replacement {
		return []Replacement{{Key: key, Pin: pin, Control: control, Reason: "its load start was never recorded", Decision: "replace-pin", Approved: approved}}
	}
	before := measured.Add(-time.Hour)
	// accepting is the owner's acceptance of value for the dropped key's readings under environment.
	accepting := func(value float64, environment artifact.ID) []Replacement {
		accepted := approval(droppedKey, Target{Value: value}, artifact.ID{}, before)
		accepted[0].Environment = environment
		return accepted
	}
	gone := elsewhere.Rows[0].Cells[metric.Load].Environment
	return []replacementCase{
		{"an approved control restores a target its history cannot verify", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRestored, "", ""},
		{"an approved control showing a loss is a loss", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRegressed),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRegressed, "", ""},
		{"an approval held after the candidate began is late", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, protocol.ID, measured), ReplacementLate, "", ""},
		{"an approval of another pin approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, Target{Value: unrecordedPin.Value + 1}, protocol.ID, before), ReplacementUnapproved, "", ""},
		{"an approval of another control approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, other, before), ReplacementUnapproved, "", ""},
		{"an approval of another key approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval("scorecard-regressed-0000000000000000", unrecordedPin, protocol.ID, before), ReplacementUnapproved, "", ""},
		{"a control no decision approves restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored), nil, ReplacementUnapproved, "", ""},
		{"a short record restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlInconclusive),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementInconclusive, "", ""},
		{"a frozen control with no standing record restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", ControlRecords{Protocol: &protocol},
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementUnmeasured, "", ""},
		{"no frozen control and no reason is an omission", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", ControlRecords{}, nil, ReplacementOmitted, "", ""},
		{"a recorded blocker accounts for the key and restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "no command names its files", ControlRecords{}, nil,
			ReplacementBlocked, "", ""},
		{"a target its history holds stays held whatever its control shows", dropped, record(95, runrecord.LoadStartDropped), droppedKey, droppedPin, "", standing(ControlRegressed),
			approval(droppedKey, droppedPin, protocol.ID, before), ReplacementHeld, "", ""},
		{"a target without a filing stays regressed whatever an approved control shows", dropped, record(140, runrecord.LoadStartDropped), droppedKey, droppedPin, "",
			standing(ControlRestored), approval(droppedKey, droppedPin, protocol.ID, before), ReplacementBarred, "not back at its restoration target", ""},
		// SQA-848: a cell measured from dropped files, as every serving load is since e9845213e, judged against a target
		// read before any start was recorded differs from it in that start alone, which its history cannot verify.
		{"an approved control restores an unrecorded start's target from a cell's dropped start", unrecorded, record(95, runrecord.LoadStartDropped), unrecordedKey,
			unrecordedPin, "", standing(ControlRestored), approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRestored, "", ""},
		{"an approved control restores a target whose environment is gone", dropped, elsewhere, droppedKey, droppedPin, "",
			standing(ControlRestored), approval(droppedKey, droppedPin, protocol.ID, before), ReplacementRestored, "", ""},
		{"an approved control restores a target whose environment is gone and whose start nobody recorded", unrecorded, elsewhere, unrecordedKey, unrecordedPin, "",
			standing(ControlRestored), approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRestored, "", ""},
		{"a control showing a loss is a loss wherever the target was read", dropped, elsewhere, droppedKey, droppedPin, "",
			standing(ControlRegressed), approval(droppedKey, droppedPin, protocol.ID, before), ReplacementRegressed, "", ""},
		{"a target whose environment is gone is restored by no control nobody approved", dropped, elsewhere, droppedKey, droppedPin, "",
			standing(ControlRestored), nil, ReplacementUnapproved, "", ""},
		{"a value the owner accepted for the environment there is now holds a target whose environment is gone", dropped, elsewhere, droppedKey, droppedPin, "", ControlRecords{},
			accepting(96, gone), ReplacementAccepted, "", ""},
		{"a reading past the value accepted for its environment is past it", dropped, elsewhere, droppedKey, droppedPin, "", ControlRecords{},
			accepting(94, gone), ReplacementPastAccepted, "", ""},
		{"a value accepted before the environment changed holds nothing after it", dropped, elsewhere, droppedKey, droppedPin, "", ControlRecords{},
			approval(droppedKey, Target{Value: 96}, artifact.ID{}, before), ReplacementOmitted, "", ""},
		{"a value accepted for a third environment holds nothing in this one", dropped, elsewhere, droppedKey, droppedPin, "", ControlRecords{},
			accepting(96, testutil.ArtifactID(t, artifact.KindEvidence, "a third environment")), ReplacementOmitted, "", ""},
		{"an approved control restores a target whose environment is gone beside a value accepted for the old one", dropped, elsewhere, droppedKey, droppedPin, "",
			standing(ControlRestored), append(approval(droppedKey, Target{Value: 96}, artifact.ID{}, before), approval(droppedKey, droppedPin, protocol.ID, before)...), ReplacementRestored, "", ""},
		{"a better reading elsewhere restores nothing by itself", dropped, elsewhere, droppedKey, droppedPin, "", ControlRecords{}, nil, ReplacementOmitted, "", ""},
		{"a cell at another request in another environment is the history's", unrecorded, requestedElsewhere, unrecordedKey, unrecordedPin, "",
			standing(ControlRestored), approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementBarred, "measured under environment", "another environment"},
		{"an unrecorded start's target from a cell at another request is the history's", unrecorded, requested, unrecordedKey, unrecordedPin, "",
			standing(ControlRestored), approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementBarred, "the reference at a request it did not record", "another request"},
		{"a recorded start's target from a cell's other start is the history's", dropped, record(95, runrecord.LoadStartResident), droppedKey, droppedPin, "",
			standing(ControlRestored), approval(droppedKey, droppedPin, protocol.ID, before), ReplacementBarred, "its load started from", "another load start"},
	}
}

// check judges the case's key with and without its control: the control decides only what DecideReplacement lets it,
// what the history says of the key (Restorations) is what it said alone, the key is restored only where its outcome
// restores it, a key barred reads what its history says (barred) and is open for the condition it names (differs), and
// no key reads restored by its history alone but one it holds.
func (test replacementCase) check(t *testing.T) {
	history := History{records: append(append([]Record(nil), test.history...), test.now)}
	targets := map[string]Target{test.key: test.pin}
	plain, err := history.Restorations(targets)
	if err != nil || len(plain) != 1 {
		t.Fatalf("the history says %+v (%v); want one restoration", plain, err)
	}
	replaced := DecideReplacement(plain[0], test.blocker, test.records, test.approvals)
	if replaced.Outcome != test.outcome {
		t.Fatalf("the control says %s (%s); want %s", replaced.Outcome, replaced.Why, test.outcome)
	}
	with := history.WithReplacements([]ReplacedRestoration{replaced})
	if again, err := with.Restorations(targets); err != nil || len(again) != 1 || again[0].Open != plain[0].Open || again[0].Cause != plain[0].Cause {
		t.Errorf("with its control the history says %+v (%v); want what it said alone, %q", again, err, plain[0].Open)
	}
	restored := with.Restored(test.now.Rows, targets)
	if want := test.outcome.Restores(); (restored == nil) != want {
		t.Errorf("with its control the key is restored %t (%v); want %t", restored == nil, restored, want)
	}
	if test.outcome == ReplacementBarred && (restored == nil || !strings.Contains(restored.Error(), test.barred)) {
		t.Errorf("a key the history judges reads %v with an approved control; want the history's %q", restored, test.barred)
	}
	if test.differs != "" && (plain[0].Cause != test.differs || plain[0].Unverifiable()) {
		t.Errorf("the history says the key is open for %q (unverifiable %t); want it held to its target by %q, which no matched control stands in for", plain[0].Cause,
			plain[0].Unverifiable(), test.differs)
	}
	if test.outcome != ReplacementHeld && history.Restored(test.now.Rows, targets) == nil {
		t.Errorf("the key reads restored by its history alone; the history verifies no restoration of it")
	}
}

// TestAnAcceptedReplacementHoldsOnlyWithinItsPin holds an owner's accepted value to standing in a decline's target's
// place only while the cell stays within it (linux-close/peak-acceptance, SQA-852). A peak device memory read six
// times to the byte, the sixth the campaign's frozen baseline, and then a mebibyte higher in the newest record, at the
// row's base prompt and at each longer fresh prompt, files a decline of each of the three cells, its own readings
// allowing nothing, and the campaign's close finds each cell not back against its frozen baseline, its rolling
// reference and its restoration target. With no acceptance, and with ones no decision has answered, the cells stay open
// everywhere. With an answered acceptance of each key at its new reading, or above it, each decline is accepted, its
// attribution said, and the close holds; with two of the three accepted the third stays open alone; and a reading past
// the accepted value is open again everywhere. What the history itself says of each target never changes. Rows read
// now, past a target the newest record held or past an accepted value it stood within, are open whatever that record's
// replacements say (SQA-854).
func TestAnAcceptedReplacementHoldsOnlyWithinItsPin(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "accepted model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "accepted environment")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "accepted recipe")
	const held, risen = 50066327760, 50067407056
	attempts := 0
	record := func(value float64) Record {
		attempts++
		row := Row{Model: model, Name: "accepted", Task: recipe.TaskInference, Cells: map[metric.Name]Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = gap("not read by this test")
		}
		peak := func(measure string, prompt int) Cell {
			return Cell{Value: value, Unit: "bytes", Environment: environment, Prompt: prompt, Contract: Contract{Metric: measure, Origin: originServing, Scope: scope},
				Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("accepted attempt %d at %d", attempts, prompt))}
		}
		row.Cells[metric.PeakMemory] = peak("peak device memory", 0)
		for _, length := range evaluation.PromptLengths {
			row.Lengths = append(row.Lengths, peak(lengthPeakMetric(length), length))
		}
		return Record{Name: fmt.Sprintf("record %d", attempts), Rows: []Row{row}}
	}
	var readings []Record
	for range 6 {
		readings = append(readings, record(held))
	}
	baseline := readings[len(readings)-1].Name
	filing := record(risen)
	gaps := slices.DeleteFunc(filing.Gaps(Reference(History{records: append(slices.Clone(readings), filing)})), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	if len(gaps) != 1+len(evaluation.PromptLengths) {
		t.Fatalf("a peak a mebibyte over six identical readings, at each prompt, files %+v; want one decline of each of its %d cells", gaps, 1+len(evaluation.PromptLengths))
	}
	targets := map[string]Target{}
	var keys []string
	for _, gap := range gaps {
		targets[gap.Key] = Target{Value: gap.Target}
		keys = append(keys, gap.Key)
	}
	answered := time.Date(2026, 12, 14, 12, 0, 0, 0, time.UTC)
	reason := "the expert cache filled what a smaller host-rows reserve gave back, a slot's rounding over"
	// accepting is an acceptance of each of keys at value, by decision, held by the trunk since approved.
	accepting := func(keys []string, value float64, decision string, approved time.Time) []Replacement {
		var approvals []Replacement
		for _, key := range keys {
			approvals = append(approvals, Replacement{Key: key, Pin: Target{Value: value}, Reason: reason, Decision: decision, Approved: approved})
		}
		return approvals
	}
	for _, test := range []struct {
		name      string
		now       float64
		approvals []Replacement
		open      []string
	}{
		{"no acceptance leaves the declines open", risen, nil, keys},
		{"acceptances no decision answered leave them open", risen, accepting(keys, risen, "", time.Time{}), keys},
		{"answered acceptances of the new readings hold them", risen, accepting(keys, risen, "replace-pin-accepted", answered), nil},
		{"answered acceptances of more hold them", risen, accepting(keys, risen+1, "replace-pin-accepted", answered), nil},
		{"two of the three accepted leave the third open alone", risen, accepting(keys[1:], risen, "replace-pin-accepted", answered), keys[:1]},
		{"a reading past the accepted value is open again", risen + 1, accepting(keys, risen, "replace-pin-accepted", answered), keys},
		{"an acceptance of another key holds nothing", risen, accepting([]string{"scorecard-regressed-0000000000000000"}, risen, "replace-pin-other", answered), keys},
	} {
		t.Run(test.name, func(t *testing.T) {
			now := record(test.now)
			history := History{records: append(slices.Clone(readings), now)}
			plain, err := history.Restorations(targets)
			if err != nil || len(plain) != len(keys) || slices.ContainsFunc(plain, func(restoration Restoration) bool { return restoration.Open == "" }) {
				t.Fatalf("the history says %+v (%v); want each of its %d targets open, the cells not back", plain, err, len(keys))
			}
			var replaced []ReplacedRestoration
			for _, restoration := range plain {
				decided := DecideReplacement(restoration, "", ControlRecords{}, test.approvals)
				if holds := !slices.Contains(test.open, restoration.Key); decided.Outcome.Restores() != holds || holds && !strings.Contains(decided.Why, "accepted by replace-pin-accepted") {
					t.Errorf("the acceptance of %s says %s (%s); want it to hold %t, its decision said", restoration.Key, decided.Outcome, decided.Why, holds)
				}
				replaced = append(replaced, decided)
			}
			with := history.WithReplacements(replaced)
			if again, err := with.Restorations(targets); err != nil || !slices.EqualFunc(again, plain, func(a, b Restoration) bool { return a.Key == b.Key && a.Open == b.Open }) {
				t.Errorf("with the acceptances the history says %+v (%v); want what it said alone", again, err)
			}
			restored := with.Restored(now.Rows, targets)
			for _, key := range keys {
				if open := restored != nil && strings.Contains(restored.Error(), key); open != slices.Contains(test.open, key) {
					t.Errorf("-gap reads %s open %t (%v); want %t", key, open, restored, slices.Contains(test.open, key))
				}
			}
			closed := with.CheckCampaign(baseline, targets)
			if (closed == nil) != (len(test.open) == 0) {
				t.Errorf("the campaign's close holds %t (%v); want %t", closed == nil, closed, len(test.open) == 0)
			}
			if len(test.open) == len(keys) && (closed == nil || !strings.Contains(closed.Error(), "rolling") || !strings.Contains(closed.Error(), "frozen")) {
				t.Errorf("the close says %v; want the cells open against their frozen baseline and their rolling reference too", closed)
			}
		})
	}

	// SQA-854: replacements decided for one record hold nothing of rows another reads, as -gap reads the store's rows
	// beside the newest publication. With the newest record back at the targets its filing set, its history holds each
	// key (ReplacementHeld), and rows read past them now are open; with each key accepted at its reading and the newest
	// record within it (ReplacementAccepted), rows read past the accepted value are open.
	filed := map[string]Target{}
	for key, target := range targets {
		filed[key] = Target{Value: target.Value, Record: filing.Name, Digest: filing.Digest}
	}
	for _, test := range []struct {
		name      string
		history   []Record
		targets   map[string]Target
		approvals []Replacement
		outcome   ReplacementOutcome
	}{
		{"a key the newest record held is open where the rows read now are past its target", append(slices.Clone(readings), filing, record(held)), filed, nil,
			ReplacementHeld},
		{"a key accepted within its pin is open where the rows read now are past it", append(slices.Clone(readings), record(risen)), targets,
			accepting(keys, risen, "replace-pin-accepted", answered), ReplacementAccepted},
	} {
		t.Run(test.name, func(t *testing.T) {
			history, targets := History{records: test.history}, test.targets
			plain, err := history.Restorations(targets)
			if err != nil || len(plain) != len(keys) {
				t.Fatalf("the history says %+v (%v); want each of its %d targets", plain, err, len(keys))
			}
			var replaced []ReplacedRestoration
			for _, restoration := range plain {
				decided := DecideReplacement(restoration, "", ControlRecords{}, test.approvals)
				if decided.Outcome != test.outcome {
					t.Fatalf("beside the newest record %s says %s (%s); want %s", restoration.Key, decided.Outcome, decided.Why, test.outcome)
				}
				replaced = append(replaced, decided)
			}
			now := record(risen + 1)
			restored := history.WithReplacements(replaced).Restored(now.Rows, targets)
			for _, key := range keys {
				if restored == nil || !strings.Contains(restored.Error(), key) {
					t.Errorf("-gap reads %s closed (%v) where the rows read now are past it; want it open, whatever the newest record's replacements say", key, restored)
				}
			}
		})
	}
}
