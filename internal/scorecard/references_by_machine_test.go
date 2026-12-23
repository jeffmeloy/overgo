package scorecard

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAReferenceFromAnotherMachineIsComparedWithNothing holds references-by-machine: a workflow reference is compared
// only with the readings of a record of the machine it was measured on. The publication of the Linux baseline on
// 2026-12-10 filed five rows comparing Linux Wan2.1 times with ComfyUI 0.46.0's, recorded on Windows for 835d439d4
// under references that named no machine, and each publication filed them again. Every declared reference names its
// machine; a record of another machine, or of none it names, files no gap of any, nor does a reference that names no
// machine; the parity table compares none of such a record's readings and says no reference stands on its machine;
// and a record of the reference's own machine is compared with it.
func TestAReferenceFromAnotherMachineIsComparedWithNothing(t *testing.T) {
	t.Parallel()
	// The file is read as written, so the check reads the machine each reference names whatever its type holds.
	var written struct {
		References []struct {
			Model   string            `json:"model"`
			Variant string            `json:"variant"`
			Machine runrecord.Machine `json:"machine"`
			WarmMs  float64           `json:"warm_ms"`
		} `json:"references"`
	}
	testcheck.NoError(t, json.Unmarshal(workflowReferencesJSON, &written))
	if len(written.References) != len(declaredWorkflowReferences()) {
		t.Fatalf("workflow_references.json lists %d references, and the scorecard declares %d", len(written.References), len(declaredWorkflowReferences()))
	}
	// A reference measured on its own matched requests holds no bar for a record's readings, and is not read here.
	barred := written.References[:0]
	for _, ref := range written.References {
		if ref.Machine.Host == "" || ref.Machine.OS == "" || ref.Machine.Arch == "" {
			t.Errorf("the reference of %s (%s) names the machine %+v, want the one it was measured on", ref.Model, ref.Variant, ref.Machine)
		}
		if ref.WarmMs != 0 {
			barred = append(barred, ref)
		}
	}
	written.References = barred

	elsewhere := runrecord.Machine{Host: "fixture-host-elsewhere", OS: "linux", Arch: "amd64"}
	source := testutil.ArtifactID(t, artifact.KindEvaluation, "references-by-machine")
	// Each reading takes twice its reference's time and memory, so wherever it is compared it falls short.
	const shortfall = 2
	exceeding := func(machine runrecord.Machine, references []WorkflowReference) Record {
		record := Record{Machine: machine}
		for _, ref := range references {
			driver := "the driver " + ref.Driver + " of the fixture"
			record.MachineIdentity = driver
			record.Rows = append(record.Rows, Row{Name: ref.Model, Task: ref.Task, Warm: []Cell{
				{Value: shortfall * ref.WarmMs, Unit: "ms", Direction: runrecord.DirectionMinimize, Source: source, Driver: driver, Contract: Contract{Metric: userSizeTimeMetric}},
				{Value: shortfall * float64(ref.PeakCardBytes), Unit: "bytes", Direction: runrecord.DirectionMinimize, Source: source, Driver: driver, Contract: Contract{Metric: userSizeMemoryMetric}},
			}})
		}
		return record
	}
	referenceGaps := func(record Record) []string {
		var keys []string
		for _, gap := range record.Gaps(nil) {
			if gap.Kind == metric.Reference {
				keys = append(keys, gap.Key)
			}
		}
		return keys
	}
	compared := fmt.Sprintf("(%.2fx)", float64(shortfall))
	for index, ref := range barredReferences() {
		measuredOn := written.References[index].Machine
		if measuredOn == elsewhere {
			t.Fatalf("the reference of %s (%s) was measured on %s, the machine this test reads as another", ref.Model, ref.Variant, elsewhere)
		}
		own := exceeding(measuredOn, []WorkflowReference{ref})
		if got, want := referenceGaps(own), []string{ref.key(userSizeTimeMetric), ref.key(userSizeMemoryMetric)}; !slices.Equal(got, want) {
			t.Errorf("a record of %s, the machine %s's reference of %s was measured on, filed the reference gaps %v, want its time's and memory's %v", measuredOn, ref.Reference, ref.Model, got, want)
		}
		for _, name := range []string{userSizeTimeMetric, userSizeMemoryMetric} {
			testcheck.NoError(t, own.JudgesReference(ref.key(name)))
			// The reading that would close the gap is the one the reference judges for that measure, and no other.
			if answers := own.Answers(ref.key(name)); len(answers) != 1 || answers[0].Cell.Contract.Metric != name || answers[0].Row.Name != ref.Model {
				t.Errorf("%s of %s is answered by %+v, want its own reading", name, ref.Model, answers)
			}
		}
		// A local ceiling alone cannot close a gap. Each metric needs its own live reading.
		partial := exceeding(measuredOn, []WorkflowReference{ref})
		partial.Rows[0].Warm[0].Reason = "no time recorded"
		testcheck.NoError(t, partial.JudgesReference(ref.key(userSizeMemoryMetric)))
		if err := partial.JudgesReference(ref.key(userSizeTimeMetric)); err == nil || !strings.Contains(err.Error(), "no measured") {
			t.Errorf("judged time from memory alone on %s: %v", measuredOn, err)
		}
		partial.Rows[0].Stale = "retired activation"
		if err := partial.JudgesReference(ref.key(userSizeMemoryMetric)); err == nil || !strings.Contains(err.Error(), "no measured") {
			t.Errorf("judged memory from a stale row on %s: %v", measuredOn, err)
		}
		if table := own.WorkflowParityTable(); !strings.Contains(table, compared) {
			t.Errorf("the parity table of a record of %s does not compare %s with its reference:\n%s", measuredOn, ref.Model, table)
		}
		for name, record := range map[string]Record{"another machine": exceeding(elsewhere, []WorkflowReference{ref}), "no machine": exceeding(runrecord.Machine{}, []WorkflowReference{ref})} {
			if got := referenceGaps(record); len(got) != 0 {
				t.Errorf("a record of %s filed the reference gaps %v of %s's %s, measured on %s; want none", name, got, ref.Reference, ref.Model, measuredOn)
			}
			table := record.WorkflowParityTable()
			if strings.Contains(table, compared) || !strings.Contains(table, "no reference stands on") || !strings.Contains(table, measuredOn.String()) {
				t.Errorf("the parity table of a record of %s compares its reading with %s's reference measured on %s, or does not say none stands on its machine:\n%s", name, ref.Model, measuredOn, table)
			}
		}
	}

	unnamed := testcheck.Must(parseWorkflowReferences([]byte(`{"references": [{"model": "Wan2.1-T2V-1.3B", "task": "video-gen", "variant": "t2v-81f",
		"reference": "ComfyUI 0.46.0", "warm_ms": 229230.02, "peak_card_bytes": 13543333082}]}`)))(t)
	for _, machine := range []runrecord.Machine{elsewhere, {}} {
		if gaps := exceeding(machine, unnamed).workflowReferenceGaps(unnamed); len(gaps) != 0 {
			t.Errorf("a reference that names no machine filed %+v against a record of %+v, want nothing", gaps, machine)
		}
	}
}
