package scorecard

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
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
// history verifies the target itself: a key it holds stays held whatever its control shows, and one it finds regressed
// stays regressed whatever an approved control shows. In every case what the history says of the key (Restorations) is
// what it said with no control at all.
func TestReplacementEvidenceCannotRewriteHistoricalRecovery(t *testing.T) {
	t.Parallel()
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
	for _, test := range []struct {
		name      string
		history   []Record
		now       Record
		key       string
		pin       Target
		blocker   string
		records   ControlRecords
		approvals []Replacement
		outcome   ReplacementOutcome
	}{
		{"an approved control restores a target its history cannot verify", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRestored},
		{"an approved control showing a loss is a loss", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRegressed),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementRegressed},
		{"an approval held after the candidate began is late", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, protocol.ID, measured), ReplacementLate},
		{"an approval of another pin approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, Target{Value: unrecordedPin.Value + 1}, protocol.ID, before), ReplacementUnapproved},
		{"an approval of another control approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval(unrecordedKey, unrecordedPin, other, before), ReplacementUnapproved},
		{"an approval of another key approves nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored),
			approval("scorecard-regressed-0000000000000000", unrecordedPin, protocol.ID, before), ReplacementUnapproved},
		{"a control no decision approves restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlRestored), nil, ReplacementUnapproved},
		{"a short record restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", standing(ControlInconclusive),
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementInconclusive},
		{"a frozen control with no standing record restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", ControlRecords{Protocol: &protocol},
			approval(unrecordedKey, unrecordedPin, protocol.ID, before), ReplacementUnmeasured},
		{"no frozen control and no reason is an omission", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "", ControlRecords{}, nil, ReplacementOmitted},
		{"a recorded blocker accounts for the key and restores nothing", unrecorded, record(95, ""), unrecordedKey, unrecordedPin, "no command names its files", ControlRecords{}, nil,
			ReplacementBlocked},
		{"a target its history holds stays held whatever its control shows", dropped, record(95, runrecord.LoadStartDropped), droppedKey, droppedPin, "", standing(ControlRegressed),
			approval(droppedKey, droppedPin, protocol.ID, before), ReplacementHeld},
		{"a target its history finds regressed stays regressed whatever an approved control shows", dropped, record(140, runrecord.LoadStartDropped), droppedKey, droppedPin, "",
			standing(ControlRestored), approval(droppedKey, droppedPin, protocol.ID, before), ReplacementBarred},
	} {
		t.Run(test.name, func(t *testing.T) {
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
			if test.outcome == ReplacementBarred && (restored == nil || !strings.Contains(restored.Error(), "not back at its restoration target")) {
				t.Errorf("a regression the history verifies reads %v with an approved control; want the history's regression", restored)
			}
			if !test.outcome.Restores() && history.Restored(test.now.Rows, targets) == nil {
				t.Errorf("the key reads restored by its history alone; the fixture judges nothing")
			}
		})
	}
}
