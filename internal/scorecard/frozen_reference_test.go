package scorecard

import (
	"encoding/json"
	"strings"
	"testing"

	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestAFrozenReferenceIsKeptButNoLongerOwed holds a reference binary's comparison on matched requests to its own
// samples, each measure by itself. A measure whose every reading is at least as good as every one of the reference's is
// frozen: the reference stays in the document and in the scorecard's notes, and files no gap, even where the same
// request loses another measure, which stays owed beside it. Overlapping readings prove neither and stay owed. A
// frozen measure is then held to its own readings at the freeze, and a fall below every one of them is filed. Evidence
// taken on another reference binary or driver than the one pinned freezes nothing, a request the reference refused
// matches nothing, and a level with no reading of the reference beside it is never read as parity.
func TestAFrozenReferenceIsKeptButNoLongerOwed(t *testing.T) {
	t.Parallel()
	var document struct {
		References []json.RawMessage          `json:"references"`
		Server     map[string]json.RawMessage `json:"server"`
	}
	testcheck.NoError(t, json.Unmarshal(workflowReferencesJSON, &document))
	var image, driver string
	testcheck.NoError(t, json.Unmarshal(document.Server["image"], &image))
	testcheck.NoError(t, json.Unmarshal(document.Server["driver"], &driver))
	here := runrecord.Machine{Host: "fixture-host-matched", OS: "linux", Arch: "amd64"}
	type measure struct {
		Name      string    `json:"name"`
		Start     string    `json:"start,omitempty"`
		Unit      string    `json:"unit"`
		Direction string    `json:"direction"`
		Native    []float64 `json:"native"`
		Reference []float64 `json:"reference"`
		Prior     []float64 `json:"prior,omitempty"`
	}
	type matched struct {
		Bound       map[string]string `json:"bound"`
		Unsupported string            `json:"unsupported,omitempty"`
		Measures    []measure         `json:"measures,omitempty"`
	}
	bound := func(binary string) map[string]string {
		return map[string]string{"request": "requests", "model": "files", "environment": "pin", "binary": binary, "outputs": "draws", "scores": "quality", "proof": "live proof 1"}
	}
	reference := func(variant, driver string, comparison matched) json.RawMessage {
		return testcheck.Must(json.Marshal(map[string]any{
			"model": "fixture-still", "task": "image-gen", "variant": variant, "reference": "sd-server fixture",
			"machine": here, "driver": driver, "matched": comparison,
		}))(t)
	}
	ms := func(name string, native, stock []float64) measure {
		return measure{Name: name, Unit: "ms", Direction: "minimize", Native: native, Reference: stock}
	}
	first := ms("first result", []float64{2764}, []float64{3592})
	first.Start = "process"
	regressed := ms("card memory", []float64{11200}, []float64{11114})
	regressed.Unit, regressed.Prior = "MiB", []float64{10722}
	held := ms("host memory", []float64{1430}, []float64{2468})
	held.Unit, held.Prior = "MiB", []float64{1434}
	parse := func(references ...json.RawMessage) ([]WorkflowReference, error) {
		document.References = references
		return parseWorkflowReferences(testcheck.Must(json.Marshal(document))(t))
	}
	refs := testcheck.Must(parse(
		reference("fixed", driver, matched{Bound: bound(image), Measures: []measure{
			ms("warm", []float64{1338, 1347, 1352}, []float64{1436, 1440, 1451}), first, held, regressed,
			ms("save", []float64{1659}, []float64{1560}),
		}}),
		reference("changing", driver, matched{Bound: bound(image), Measures: []measure{
			ms("warm", []float64{1409, 1427, 1433}, []float64{1411, 1416, 1420}),
			ms("failures", []float64{0}, []float64{0}),
			ms("quality", []float64{100}, nil),
		}}),
		reference("stale", driver, matched{Bound: bound("another image"), Measures: []measure{ms("warm", []float64{1}, []float64{2})}}),
		reference("refused", driver, matched{Bound: bound(image), Unsupported: "unsupported weight format"}),
	))(t)
	const firstResult = "first result from a process start"
	record := Record{Machine: here, MachineIdentity: driver}
	owed := map[string]string{}
	for _, gap := range record.workflowReferenceGaps(refs) {
		if !KnownGapKey(gap.Key) || !WorkflowKey(gap.Key) || owed[gap.Key] != "" {
			t.Fatalf("gap %q has no key of its own the scorecard knows", gap.Title)
		}
		owed[gap.Key] = gap.Detail
	}
	for _, want := range []struct {
		ref     WorkflowReference
		measure string
		why     string
	}{
		{refs[0], "warm", ""},
		{refs[0], firstResult, ""},
		{refs[0], "host memory", ""},
		{refs[0], "card memory", "worse than its own"},
		{refs[0], "save", "worse than the reference's"},
		{refs[1], "warm", "overlap"},
		{refs[1], "failures", ""},
		{refs[1], "quality", "no reading of the reference"},
		{refs[2], "warm", "another reference binary"},
	} {
		detail, filed := owed[want.ref.key(want.measure)]
		if filed != (want.why != "") || !strings.Contains(detail, want.why) {
			t.Errorf("%s %s: owed %q, want %q", want.ref.Variant, want.measure, detail, want.why)
		}
	}
	if len(owed) != 5 {
		t.Errorf("%d measures are owed, want the loss, the overlap, the fall, the unmatched level and the stale evidence: %v", len(owed), owed)
	}
	notes := record.workflowReferenceNotes(refs)
	for _, kept := range []string{
		"fixture-still (fixed): sd-server fixture is kept as measured (proof live proof 1).",
		"warm ([1338 1347 1352] against [1436 1440 1451] ms)",
		"Still owed: card memory, save.",
		"Still owed: warm, quality.",
		"refused the request (unsupported weight format)",
	} {
		if !strings.Contains(notes, kept) {
			t.Errorf("the notes lack %q:\n%s", kept, notes)
		}
	}
	// Under another driver the comparison stands on nothing here: no measure is owed or frozen from it.
	if gaps := (Record{Machine: here, MachineIdentity: "another driver"}).workflowReferenceGaps(refs); len(gaps) != 0 {
		t.Errorf("a record under another driver was filed %d gaps", len(gaps))
	}
	for name, broken := range map[string]json.RawMessage{
		"a binding with no proof":            reference("fixed", driver, matched{Bound: map[string]string{"request": "r", "model": "m", "environment": "e", "binary": image, "outputs": "o", "scores": "s"}, Measures: []measure{first}}),
		"a first result that names no start": reference("fixed", driver, matched{Bound: bound(image), Measures: []measure{ms("first result", []float64{1}, []float64{2})}}),
		"an unknown measure":                 reference("fixed", driver, matched{Bound: bound(image), Measures: []measure{ms("accepted", []float64{1}, []float64{2})}}),
		"a refusal with measures":            reference("fixed", driver, matched{Bound: bound(image), Unsupported: "refused", Measures: []measure{first}}),
		"a comparison of nothing":            reference("fixed", driver, matched{Bound: bound(image)}),
	} {
		if _, err := parse(broken); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	if _, err := parse(reference("fixed", driver, matched{Bound: bound(image), Measures: []measure{first}}), reference("fixed", driver, matched{Bound: bound(image), Measures: []measure{first}})); err == nil {
		t.Error("accepted one request matched twice")
	}
	// The declared comparisons are draws both servers made, and they are redrawn as the native path changes, so nothing
	// here names a reading of theirs: each measure of Klein's fixed prompt and of Z-Image under the 7 GiB limit is filed
	// as a gap exactly when it owes (Owed), and the notes keep the reference in view.
	declared := declaredWorkflowReferences()
	var klein, limited WorkflowReference
	for _, ref := range declared {
		switch ref.Model + " " + ref.Variant {
		case "flux2-klein-4b fixed-prompt-1024":
			klein = ref
		case "z-image-turbo fixed-prompt-1024-offload":
			limited = ref
		}
	}
	measured := Record{Machine: klein.Machine, MachineIdentity: klein.Driver}
	open := map[string]bool{}
	for _, gap := range measured.workflowReferenceGaps(declared) {
		open[gap.Key] = true
	}
	if klein.Driver != driver || klein.Matched == nil || limited.Matched == nil {
		t.Fatalf("the declared Klein and limited Z-Image comparisons are not matched under driver %s", driver)
	}
	for _, ref := range []WorkflowReference{klein, limited} {
		for _, m := range ref.Matched.Measures {
			if open[ref.key(m.Label())] != (m.Owed() != "") {
				t.Errorf("%s %s: filed as a gap %t, owed %q", ref.Variant, m.Label(), open[ref.key(m.Label())], m.Owed())
			}
		}
	}
	if shown := measured.workflowReferenceNotes(declared); !strings.Contains(shown, "- flux2-klein-4b (fixed-prompt-1024): sd-server") {
		t.Errorf("the notes do not keep the declared Klein reference in view:\n%s", shown)
	}
}

// TestAFrozenMeasureIsHeldToItsReferenceAndItself holds a frozen measure's newer readings to more than a fall
// below every reading it froze on (SQA-983). Timings that fell back among the reference's are owed by the test that
// froze them, though one of the three still beats its own history. A count of fixed requests is owed on one reading
// worse than any it froze on, where the reference's own count would let it pass. A size read in four sessions is owed
// where every session stands behind every one it froze on, a tenth of the way to the reference, and not where the
// sessions move about inside their own history. A reading taken once has no history to move about in, and is owed
// for standing behind the one it froze on however far ahead of the reference it stays (SQA-994).
func TestAFrozenMeasureIsHeldToItsReferenceAndItself(t *testing.T) {
	t.Parallel()
	var document struct {
		References []json.RawMessage          `json:"references"`
		Server     map[string]json.RawMessage `json:"server"`
	}
	testcheck.NoError(t, json.Unmarshal(workflowReferencesJSON, &document))
	var image, driver string
	testcheck.NoError(t, json.Unmarshal(document.Server["image"], &image))
	testcheck.NoError(t, json.Unmarshal(document.Server["driver"], &driver))
	here := runrecord.Machine{Host: "fixture-host-held", OS: "linux", Arch: "amd64"}
	type measure struct {
		Name      string    `json:"name"`
		Unit      string    `json:"unit"`
		Direction string    `json:"direction"`
		Native    []float64 `json:"native"`
		Reference []float64 `json:"reference"`
		Prior     []float64 `json:"prior"`
	}
	ms := func(name, direction string, native, prior, stock []float64) measure {
		return measure{Name: name, Unit: "ms", Direction: direction, Native: native, Reference: stock, Prior: prior}
	}
	reference := func(variant string, measures ...measure) json.RawMessage {
		return testcheck.Must(json.Marshal(map[string]any{
			"model": "fixture-still", "task": "image-gen", "variant": variant, "reference": "sd-server fixture", "machine": here, "driver": driver,
			"matched": map[string]any{
				"bound":    map[string]string{"request": "requests", "model": "files", "environment": "pin", "binary": image, "outputs": "draws", "scores": "quality", "proof": "live proof 2"},
				"measures": measures,
			},
		}))(t)
	}
	stock := []float64{1436, 1440, 1451}
	document.References = []json.RawMessage{
		reference("fell",
			ms("warm", "minimize", []float64{1350, 1800, 1900}, []float64{1338, 1347, 1352}, stock),
			ms("failures", "minimize", []float64{0, 1}, []float64{0}, []float64{1}),
			ms("quality", "maximize", []float64{911, 0}, []float64{911}, []float64{910}),
			ms("card memory", "minimize", []float64{9880, 9874, 9893, 9870}, []float64{9374, 9372, 9380, 9376}, []float64{13744}),
			ms("host memory", "minimize", []float64{1440, 1431, 1437, 1433}, []float64{1434, 1429, 1436, 1432}, []float64{2468}),
			ms("save", "minimize", []float64{1500}, []float64{1495}, []float64{1560}),
		),
		reference("held",
			ms("warm", "minimize", []float64{1340, 1349, 1351}, []float64{1338, 1347, 1352}, stock),
			ms("failures", "minimize", []float64{0}, []float64{0}, []float64{0}),
			ms("quality", "maximize", []float64{911, 911}, []float64{911}, []float64{910}),
		),
	}
	refs := testcheck.Must(parseWorkflowReferences(testcheck.Must(json.Marshal(document))(t)))(t)
	owed := map[string]string{}
	for _, gap := range (Record{Machine: here, MachineIdentity: driver}).workflowReferenceGaps(refs) {
		owed[gap.Key] = gap.Detail
	}
	for _, want := range []struct {
		ref          WorkflowReference
		measure, why string
	}{
		{refs[0], "warm", "no longer clear the reference's"},
		{refs[0], "failures", "a newer count is worse"},
		{refs[0], "quality", "a newer count is worse"},
		{refs[0], "card memory", "worse than its own"},
		{refs[0], "host memory", ""},
		{refs[0], "save", "worse than its own"},
		{refs[1], "warm", ""},
		{refs[1], "failures", ""},
		{refs[1], "quality", ""},
	} {
		detail, filed := owed[want.ref.key(want.measure)]
		if filed != (want.why != "") || !strings.Contains(detail, want.why) {
			t.Errorf("%s %s: owed %q, want %q", want.ref.Variant, want.measure, detail, want.why)
		}
	}
	if len(owed) != 5 {
		t.Errorf("%d measures are owed, want the fall among the reference's, the two counts and the two falls below their own: %v", len(owed), owed)
	}
}

// TestNoMatchedMeasureIsOwed holds every matched measure the document keeps to its reference or to a reason on record
// (SQA-1006: the row that closes the owed measures had a check that passed with all of them open). A measure is
// frozen, or it names the debt it keeps and why. The reason answers that debt only: an overlap that becomes a loss,
// a frozen measure still carrying one, and a side with no reading (three first pictures from dropped files once stood
// in the document with none) all answer for themselves again.
func TestNoMatchedMeasureIsOwed(t *testing.T) {
	t.Parallel()
	level := MatchedMeasure{Name: "warm", Unit: "ms", Direction: runrecord.DirectionMinimize, Native: []float64{1380, 1750}, Reference: []float64{1396, 1472}}
	behind, ahead, unread := level, level, level
	behind.Native, ahead.Native, unread.Reference = []float64{1739, 1750}, []float64{1354, 1386}, nil
	reason := &Acceptance{Owed: level.Owed(), Why: "the first changed prompt uploads the encoder again"}
	for name, c := range map[string]struct {
		measure MatchedMeasure
		reason  *Acceptance
		want    string
	}{
		"level with no reason":           {level, nil, "its readings overlap the reference's"},
		"level with its reason":          {level, reason, ""},
		"level with an empty reason":     {level, &Acceptance{Owed: level.Owed()}, "its readings overlap the reference's"},
		"behind with the level's reason": {behind, reason, "every reading is worse than the reference's"},
		"ahead with a reason left on":    {ahead, reason, "it carries a reason for a debt it no longer has: its readings overlap the reference's"},
		"ahead":                          {ahead, nil, ""},
		"unread with a reason":           {unread, &Acceptance{Owed: unread.Owed(), Why: "never drawn"}, "no reading of the reference stands beside it"},
	} {
		c.measure.Accepted = c.reason
		if got := c.measure.Unanswered(); got != c.want {
			t.Errorf("%s: unanswered %q, want %q", name, got, c.want)
		}
	}
	for _, ref := range testcheck.Must(parseWorkflowReferences(workflowReferencesJSON))(t) {
		if ref.Matched == nil {
			continue
		}
		for _, m := range ref.Matched.Measures {
			if open := m.Unanswered(); open != "" {
				t.Errorf("%s (%s) %s: %s, with no reason on record for it", ref.Model, ref.Variant, m.Label(), open)
			}
		}
	}
}
