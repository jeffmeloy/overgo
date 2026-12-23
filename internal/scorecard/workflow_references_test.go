package scorecard

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWorkflowReferencesMatchComfyFixtures holds internal/scorecard/workflow_references.json
// to the exact warm wall time in fixtures/comfy/wan-official/pass_budget.json and the tighter
// of pass-1/pass-2 peak_card_bytes in fixtures/comfy/wan-official/recordings so the embedded
// scorecard ceilings stay bound to the historical ComfyUI fixtures.
// These receipts predate the machine field. Preserve the original Windows
// label separately from the new machine-stamped Linux references checked
// by TestWanProfileBindsFourLinuxReferencesAndExecutedAttention.
func TestWorkflowReferencesMatchComfyFixtures(t *testing.T) {
	t.Parallel()
	recordedOn := runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}
	var budget struct {
		Workflows []struct {
			Variant     string  `json:"variant"`
			ComfyWarmMs float64 `json:"comfy_warm_ms"`
		} `json:"workflows"`
	}
	rawBudget := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/wan-official/pass_budget.json")))(t)
	testcheck.NoError(t, json.Unmarshal(rawBudget, &budget))
	warmByVariant := make(map[string]float64, len(budget.Workflows))
	for _, w := range budget.Workflows {
		warmByVariant[w.Variant] = w.ComfyWarmMs
	}
	var references []WorkflowReference
	for _, ref := range declaredWorkflowReferences() {
		if ref.Machine == recordedOn {
			references = append(references, ref)
		}
	}
	if len(references) != 4 {
		t.Fatalf("the references recorded on %s are %d, want 4 official Wan workflows", recordedOn, len(references))
	}
	for _, ref := range references {
		wantMs, ok := warmByVariant[ref.Variant]
		if !ok {
			t.Fatalf("pass_budget.json missing variant %q", ref.Variant)
		}
		if ref.WarmMs != wantMs {
			t.Errorf("%s (%s): warm_ms = %v, want %v from pass_budget.json", ref.Model, ref.Variant, ref.WarmMs, wantMs)
		}
		var wantPeak uint64
		for _, pass := range []string{"pass-1", "pass-2"} {
			recPath := testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/recordings", pass, ref.Variant+".json"))
			var rec struct {
				PeakCardBytes uint64 `json:"peak_card_bytes"`
			}
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(recPath))(t), &rec))
			if rec.PeakCardBytes == 0 {
				t.Fatalf("%s has zero peak_card_bytes", recPath)
			}
			if wantPeak == 0 || rec.PeakCardBytes < wantPeak {
				wantPeak = rec.PeakCardBytes
			}
		}
		if ref.PeakCardBytes != wantPeak {
			t.Errorf("%s (%s): peak_card_bytes = %d, want %d (min of pass-1/pass-2 recordings)", ref.Model, ref.Variant, ref.PeakCardBytes, wantPeak)
		}
	}
}

// TestWorkflowReferenceGapsFireOnTimeOrMemoryShortfall verifies that a user-size
// video-gen reading exceeding its ComfyUI reference wall time or peak memory, in a
// record of the machine the reference was measured on, files a KnownGapKey gap and
// clears as soon as both hold within the reference.
func TestWorkflowReferenceGapsFireOnTimeOrMemoryShortfall(t *testing.T) {
	t.Parallel()
	ref := WorkflowReference{
		Model:         "Wan2.1-T2V-1.3B",
		Task:          recipe.TaskVideoGen,
		Variant:       "t2v-81f",
		Reference:     "ComfyUI 0.46.0",
		Machine:       runrecord.Machine{Host: "fixture-host-reference", OS: "linux", Arch: "amd64"},
		WarmMs:        229230.02,
		PeakCardBytes: 13543333082,
	}
	src := testutil.ArtifactID(t, artifact.KindEvaluation, "wan-user-size")
	makeRow := func(ms, bytes float64) Record {
		return Record{Machine: ref.Machine, Rows: []Row{{
			Name: ref.Model,
			Task: ref.Task,
			Warm: []Cell{
				{Value: ms, Unit: "ms", Direction: runrecord.DirectionMinimize, Source: src, Contract: Contract{Metric: userSizeTimeMetric}},
				{Value: bytes, Unit: "bytes", Direction: runrecord.DirectionMinimize, Source: src, Contract: Contract{Metric: userSizeMemoryMetric}},
			},
		}}}
	}
	if gaps := makeRow(210000, 10e9).workflowReferenceGaps([]WorkflowReference{ref}); len(gaps) != 0 {
		t.Fatalf("readings below reference filed %+v, want none", gaps)
	}
	gaps := makeRow(332000, 18e9).workflowReferenceGaps([]WorkflowReference{ref})
	if len(gaps) != 2 {
		t.Fatalf("readings above time and memory filed %d gaps (%+v), want 2", len(gaps), gaps)
	}
	for _, g := range gaps {
		if !KnownGapKey(g.Key) {
			t.Errorf("gap key %q is not recognized by KnownGapKey", g.Key)
		}
	}
	if !strings.Contains(gaps[0].Title, "wall time") || !strings.Contains(gaps[1].Title, "peak memory") {
		t.Errorf("unexpected gap titles: %q, %q", gaps[0].Title, gaps[1].Title)
	}
	if gaps[0].Key == gaps[1].Key {
		t.Error("time and memory reference gaps share a key")
	}
}

// TestAWorkflowReadingIsJudgedAgainstItsOwnStart holds a reading at a person's size to a reference of its own driver and
// load start. A reading from dropped files holds its load, so it is judged against the reference's cold time: against
// the warm one our Wan cells read 7 to 13% slow where our warm runs matched or beat ComfyUI's on three of the four. A
// reference with no cold time, or one taken under another driver, judges no such reading: it files no gap, and its key
// is refused as not judged, never read as closed. A partly resident start is neither and judged by none. The peak is
// judged whatever the start. The driver is the reading's own, as its environment names it, and not the record's alone: the
// store keeps the readings of the driver before, and built under a new one a record had passed them off as its own, so
// one within a new reference's time would have closed a gap nothing here had measured (SQA-933).
func TestAWorkflowReadingIsJudgedAgainstItsOwnStart(t *testing.T) {
	t.Parallel()
	machine := runrecord.Machine{Host: "linux", OS: "linux", Arch: "amd64"}
	source := testutil.ArtifactID(t, artifact.KindEvaluation, "wan-load-start")
	// The reference of the old driver is a declared one, whose keys JudgesReference knows.
	var declared WorkflowReference
	for _, ref := range declaredWorkflowReferences() {
		if ref.Machine == machine && ref.Variant == "t2v-81f" {
			declared = ref
		}
	}
	if declared.Driver != "615.78.08" || declared.ColdMs != 0 {
		t.Fatalf("the Linux reference of t2v-81f is %+v; want the one of driver 615.78.08, which has no cold time", declared)
	}
	cold := declared
	cold.WarmMs, cold.ColdMs, cold.PeakCardBytes = 200, 220, 1000
	const here, after = "NVRM version: for x86_64  615.78.08  Release Build", "NVRM version: for x86_64  620.85.02  Release Build"
	// taken is a record under the driver identity of readings taken under driver.
	taken := func(identity, driver string, start runrecord.LoadStart, ms, bytes float64) Record {
		return Record{Machine: machine, MachineIdentity: identity, Rows: []Row{{Name: cold.Model, Task: cold.Task, Warm: []Cell{
			{Value: ms, Unit: "ms", Direction: runrecord.DirectionMinimize, Source: source, Driver: driver, Start: start, Contract: Contract{Metric: userSizeTimeMetric}},
			{Value: bytes, Unit: "bytes", Direction: runrecord.DirectionMinimize, Source: source, Driver: driver, Contract: Contract{Metric: userSizeMemoryMetric}},
		}}}}
	}
	read := func(driver string, start runrecord.LoadStart, ms, bytes float64) Record {
		return taken(driver, driver, start, ms, bytes)
	}
	newer := cold
	newer.Driver = "620.85.02"
	for _, test := range []struct {
		name    string
		record  Record
		targets []float64
	}{
		{"a cold reading between the warm and the cold time", read(here, runrecord.LoadStartDropped, 210, 900), nil},
		{"a cold reading past the cold time", read(here, runrecord.LoadStartDropped, 230, 900), []float64{220}},
		{"a reading whose start nobody recorded", read(here, "", 210, 900), []float64{200}},
		{"a partly resident reading", read(here, runrecord.LoadStartResident, 1000, 900), nil},
		{"a peak past the reference's", read(here, runrecord.LoadStartDropped, 210, 1100), []float64{1000}},
		{"another driver", read(after, runrecord.LoadStartDropped, 1000, 1100), []float64{220, 1000}},
		{"a reading of the driver before, in a record of this one", taken(after, here, runrecord.LoadStartDropped, 1000, 1100), nil},
		{"a reading of the driver before, in a record that names none", taken("", here, runrecord.LoadStartDropped, 1000, 1100), []float64{220, 1000}},
		{"no driver named", read("", runrecord.LoadStartDropped, 1000, 1100), nil},
	} {
		var targets []float64
		for _, gap := range test.record.workflowReferenceGaps([]WorkflowReference{cold, newer}) {
			targets = append(targets, gap.Target)
		}
		if !slices.Equal(targets, test.targets) {
			t.Errorf("%s files gaps with the bars %v; want %v", test.name, targets, test.targets)
		}
	}
	for name, record := range map[string]Record{
		"a cold reading the reference has no cold time for": read(here, runrecord.LoadStartDropped, 1, 1),
		"a reading under another driver":                    read("620.85.02", "", 1, 1),
		"a reading of the reference's driver under another": taken(after, here, "", 1, 1),
	} {
		if err := record.JudgesReference(declared.key(userSizeTimeMetric)); err == nil || !strings.Contains(err.Error(), "is not judged here") {
			t.Errorf("%s closes the time's gap (%v); want it refused as not judged", name, err)
		}
	}
	if notes := taken(after, here, "", 1, 1).workflowReferenceNotes([]WorkflowReference{newer}); !strings.Contains(notes, "none of its readings was taken under driver 620.85.02") {
		t.Errorf("a record whose readings are all of the driver before notes %q; want it said that none was taken under this one", notes)
	}
	if err := read(here, runrecord.LoadStartDropped, 1, 1).JudgesReference(declared.key(userSizeMemoryMetric)); err != nil {
		t.Errorf("a peak under the reference's driver is refused: %v", err)
	}
}

// TestAnAcceptedWorkflowLevelDoesNotGrantParity holds both readings
// to the accepted request, even without a local external recording.
func TestAnAcceptedWorkflowLevelDoesNotGrantParity(t *testing.T) {
	t.Parallel()
	ref := declaredWorkflowReferences()[0]
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "driver")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "recipe")
	reading := func(commit string, ms float64) Record {
		cell := Cell{Value: ms, Unit: "ms", Start: runrecord.LoadStartDropped,
			Contract:    Contract{Origin: originServing, Metric: userSizeTimeMetric, Scope: scope},
			Environment: environment, Driver: "other driver", CodeCommit: commit,
			Source: testutil.ArtifactID(t, artifact.KindEvidence, commit)}
		peak := cell
		peak.Value, peak.Unit, peak.Contract.Metric, peak.Start = 90, "bytes", userSizeMemoryMetric, ""
		return Record{Machine: ref.Machine, MachineIdentity: cell.Driver, Commit: commit,
			Rows: []Row{{Name: ref.Model, Task: ref.Task, Recipe: scope, Warm: []Cell{cell, peak}}}}
	}
	before := reading("before", 100)
	check := func(now Record, name string, pin float64, want bool) {
		t.Helper()
		answer, err := now.AcceptedWorkflow(before, ref.key(name), environment.String(), pin)
		if (err == nil) != want || want && answer.Cell.CodeCommit != "now" {
			t.Fatalf("%s at %g: %v, want accepted %t", name, pin, err, want)
		}
	}
	now := reading("now", 99)
	check(now, userSizeTimeMetric, 100, true)
	check(now, userSizeMemoryMetric, 90, true)
	if now.JudgesReference(ref.key(userSizeTimeMetric)) == nil {
		t.Fatal("an accepted value granted parity under another driver")
	}
	check(reading("now", 101), userSizeTimeMetric, 100, false)
	check(now, userSizeTimeMetric, 101, false)
	pinned := &before.Rows[0].Warm[0]
	pinned.RunRepeats, pinned.Repeats = 3, []float64{99, 100, 101}
	pinned.RepeatSources = []artifact.ID{pinned.Source, testutil.ArtifactID(t, artifact.KindEvidence, "b"), testutil.ArtifactID(t, artifact.KindEvidence, "c")}
	check(reading("now", 100.5), userSizeTimeMetric, 100, true)
	check(reading("now", 200), userSizeTimeMetric, 100, false)
	pinned.RunRepeats, pinned.Repeats, pinned.RepeatSources = 0, nil, nil
	now.Rows[0].Warm[1].Source = before.Rows[0].Warm[1].Source
	check(now, userSizeMemoryMetric, 90, false)
	now.Rows[0].Warm[0].Start = runrecord.LoadStartResident
	check(now, userSizeTimeMetric, 100, false)
	now = reading("now", 99)
	now.Rows[0].Warm[0].Environment = testutil.ArtifactID(t, artifact.KindEvidence, "other")
	check(now, userSizeTimeMetric, 100, false)
}

// TestTheScorecardSaysNoReferenceStandsOnItsMachine holds the notes a scorecard prints of the workflow references none
// of its readings is compared with: of a model and task whose every reference stands on another machine, or names
// none, it says no reference stands on its machine and where each was measured; of one with a reference on its
// machine, nothing. A verifier is refused a reference gap's key the record can never file, of a reference standing on
// another machine or of none declared, and judges one whose reference stands on its machine.
func TestTheScorecardSaysNoReferenceStandsOnItsMachine(t *testing.T) {
	t.Parallel()
	here := runrecord.Machine{Host: "fixture-host-here", OS: "linux", Arch: "amd64"}
	there := runrecord.Machine{Host: "fixture-host-there", OS: "windows", Arch: "amd64"}
	reference := func(model string, machine runrecord.Machine) WorkflowReference {
		return WorkflowReference{Model: model, Task: recipe.TaskVideoGen, Variant: "t2v-81f", Reference: "ComfyUI 0.46.0", Machine: machine, WarmMs: 1, PeakCardBytes: 1}
	}
	references := []WorkflowReference{reference("both", here), reference("both", there), reference("there", there), reference("unnamed", runrecord.Machine{})}
	notes := Record{Machine: here}.workflowReferenceNotes(references)
	for _, want := range []string{
		"- there video-gen: no reference stands on " + here.String() + ", so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) was measured on " + there.String() + ".",
		"- unnamed video-gen: no reference stands on " + here.String() + ", so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) names no machine it was measured on.",
	} {
		if !strings.Contains(notes, want) {
			t.Errorf("the notes of a record of %s =\n%s\nwant the line %q", here, notes, want)
		}
	}
	if strings.Contains(notes, "- both ") {
		t.Errorf("the notes of a record of %s speak of a model with a reference on it:\n%s", here, notes)
	}
	if notes := (Record{}).workflowReferenceNotes(references[:1]); !strings.Contains(notes, "no reference stands on the machine this record does not name") {
		t.Errorf("the notes of a record that names no machine = %q, want it to say no reference stands on it", notes)
	}
	if notes := (Record{Machine: here}).workflowReferenceNotes(references[:2]); notes != "" {
		t.Errorf("the notes of a record whose every model has a reference on its machine = %q, want none", notes)
	}

	for _, ref := range barredReferences() {
		key := ref.key(userSizeTimeMetric)
		if err := (Record{Machine: here}).JudgesReference(key); err == nil || !strings.Contains(err.Error(), "is not judged here") || !strings.Contains(err.Error(), ref.Machine.String()) {
			t.Errorf("a record of %s judges the key %s of %s's reference measured on %s: %v", here, key, ref.Model, ref.Machine, err)
		}
	}
	if err := (Record{Machine: here}).JudgesReference(workflowReferenceKeyPrefix + "0123456789abcdef"); err == nil || !strings.Contains(err.Error(), "names no declared workflow reference") {
		t.Errorf("a reference key no declared reference has was judged: %v", err)
	}
	if err := (Record{Machine: here}).JudgesReference(gapKey(metric.Unmeasured, recipe.TaskVideoGen)); err != nil {
		t.Errorf("a key of no reference gap was refused: %v", err)
	}
}

// TestInstalledServerFilesets checks the installed runtime against the
// package lock. None of the identity records supplies a timing.
// barredReferences are the declared references that hold a warm time for a record's readings. One measured on its own
// matched requests holds none, and is judged by its own samples (TestAFrozenReferenceIsKeptButNoLongerOwed).
func barredReferences() []WorkflowReference {
	return slices.DeleteFunc(slices.Clone(declaredWorkflowReferences()), func(ref WorkflowReference) bool { return ref.WarmMs == 0 })
}

func TestInstalledServerFilesets(t *testing.T) {
	t.Parallel()
	var doc struct {
		Server     map[string]json.RawMessage `json:"server"`
		References []WorkflowReference        `json:"references"`
	}
	testcheck.NoError(t, json.Unmarshal(workflowReferencesJSON, &doc))
	if string(doc.Server["sdcpp_commit"]) != `"532d2c15c430a785a712b2d94281f04e733008a4"` {
		t.Fatal("missing installed stable-diffusion.cpp revision")
	}
	got := testcheck.Must(parseWorkflowReferences(workflowReferencesJSON))(t)
	wan := barredReferences()
	if len(got) != len(doc.References) || len(wan) != 8 || slices.ContainsFunc(wan, func(ref WorkflowReference) bool { return !slices.Contains(doc.References, ref) }) {
		t.Fatal("only the eight recorded Wan workflows have a bar for the record's readings")
	}
	for _, field := range []string{"image", "sdcpp_commit", "image_cuda", "host_cuda", "driver", "kernel", "recipes"} {
		saved := doc.Server[field]
		delete(doc.Server, field)
		if _, err := parseWorkflowReferences(testcheck.Must(json.Marshal(doc))(t)); err == nil {
			t.Errorf("accepted a reference without %s", field)
		}
		doc.Server[field] = saved
	}
	var installed map[string]map[string]json.RawMessage
	testcheck.NoError(t, json.Unmarshal(doc.Server["recipes"], &installed))
	for name, id := range map[string]string{
		"flux2-klein-4b": "004c5cd45fc1b6f0",
		"z-image-turbo":  "f3474f68ad26d594",
		"minimax-h3":     "74f340a66930dc5c",
	} {
		r := installed[name+"-sdcpp-cuda-x86"]
		if string(r["fileset"]) != strconv.Quote(id) {
			t.Fatal("wrong installed fileset for", name)
		}
		for _, field := range []string{"weights", "argv", "fileset"} {
			saved := r[field]
			delete(r, field)
			doc.Server["recipes"] = testcheck.Must(json.Marshal(installed))(t)
			if _, err := parseWorkflowReferences(testcheck.Must(json.Marshal(doc))(t)); err == nil {
				t.Errorf("accepted %s without %s", name, field)
			}
			r[field] = saved
		}
	}
	for _, wrong := range []string{"/models/Qwen3-4B-Q8_0.gguf", "--offload-to-cpu", "--audio-vae", "/models/loras", "--vae-tiling", "0bba6951258ec8f92d51114a8fa13e66828297bfff58a738f52729b3ef66fa28"} {
		changed := strings.Replace(string(workflowReferencesJSON), wrong, strings.Repeat("0", len(wrong)), 1)
		if _, err := parseWorkflowReferences([]byte(changed)); err == nil {
			t.Error("accepted substituted", wrong)
		}
	}
}
