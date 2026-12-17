package curation

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// releasedSelection is one offline EvalSet.reduce recording. The source pin
// has no exported eval-set manifest. These calls use its stage 010 state,
// fit and development views, seed 3 and the primary spec of the M2 export.
type releasedSelection struct {
	Settings struct {
		Seed      int
		HalfWidth float64 `json:"half_width,string"`
		Design    string
	}
	Pool, Count, Families int
	Excluded              map[string]int
	Digest                string
	Areas                 []struct {
		Area                               string
		Available, Needed, Take, Shortfall int
		P                                  float64 `json:"p,string"`
		Weight                             string
		Width                              string `json:"half_width"`
	}
	Scores    map[string][]int
	Intervals map[string][2]string
	Overall   string
}

func checkSelection(t *testing.T, run *nearRun, want releasedSelection, z float64, pool, eligible []string, excluded map[string]int, area, family map[string]string) {
	t.Helper()
	got, plans, err := selectFamilies(run.conversationVectors(), eligible, area, family, want.Settings.Design, want.Settings.Seed, z, want.Settings.HalfWidth)
	testcheck.NoError(t, err)
	if len(plans) != len(want.Areas) {
		t.Fatalf("got %d areas, expected %d", len(plans), len(want.Areas))
	}
	byArea := map[string]int{}
	for _, pick := range got {
		byArea[pick.Area]++
	}
	for i, expected := range want.Areas {
		if plan := plans[i]; plan.Area != expected.Area || plan.Available != expected.Available || plan.Needed != expected.Needed || plan.Take != expected.Take || plan.Selected != byArea[plan.Area] || plan.Selected > plan.Take {
			t.Fatalf("allocation %+v, want %+v", plan, expected)
		}
	}
	used := map[string]bool{}
	scores := map[string][]int{}
	var outcomes *PanelScores
	if want.Settings.Design == "estimate" {
		outcomes = &PanelScores{Values: map[string]*int{}}
	}
	for _, pick := range got {
		if outcomes != nil {
			value := int(artifact.HashUniform("population-score", pick.Conversation) % 2)
			scores[pick.Area] = append(scores[pick.Area], value)
			outcomes.Values[pick.Conversation] = &value
		}
		if used[pick.Family] {
			t.Fatalf("selected family %s twice", pick.Family)
		}
		used[pick.Family] = true
	}
	checkSelectionIntervals(t, Panel{Design: want.Settings.Design, Items: got, Areas: plans}, want, z, outcomes)
	reasons := maps.Clone(excluded)
	reasons["not-selected"] = len(eligible) - len(got)
	if len(pool) != want.Pool || len(got) != want.Count || len(used) != want.Families || digestOf(got) != want.Digest || !maps.Equal(reasons, want.Excluded) || !maps.EqualFunc(scores, want.Scores, slices.Equal[[]int]) {
		t.Fatalf("selection %s: %d from %d, %d families, %v, digest %s, want %s", want.Settings.Design, len(got), len(pool), len(used), reasons, digestOf(got), want.Digest)
	}
}

// checkSelectionIntervals compares the actual allocation and its binary
// estimates with the independent recording, including the census and the
// screen that reserved families across areas.
func checkSelectionIntervals(t *testing.T, panel Panel, want releasedSelection, z float64, outcomes *PanelScores) {
	t.Helper()
	if outcomes != nil {
		if len(want.Intervals) != len(want.Areas)+1 {
			t.Fatal("incomplete interval reference")
		}
	} else if want.Intervals != nil || want.Overall != "" {
		t.Fatal("diversity panel claims a population interval")
	}
	testcheck.NoError(t, panel.summarize(z, outcomes))
	compare := func(area, width string, planned *float64, estimate *PanelEstimate) {
		t.Helper()
		if outcomes == nil {
			if planned != nil || estimate != nil || width != "" {
				t.Fatalf("screen claims interval for %q", area)
			}
			return
		}
		if planned == nil || fmt.Sprintf("%.6f", *planned) != width || estimate == nil {
			t.Fatalf("incorrect planned width or absent estimate for %q", area)
		}
		if pair := [2]string{fmt.Sprintf("%.9f", estimate.Mean), fmt.Sprintf("%.9f", estimate.HalfWidth)}; pair != want.Intervals[area] {
			t.Fatalf("area %s got %v want %v", area, pair, want.Intervals[area])
		}
	}
	for i, a := range panel.Areas {
		recorded := want.Areas[i]
		if recorded.P != 0.5 || a.Needed-a.Take != recorded.Shortfall || recorded.Weight != fmt.Sprintf("%.9f", 1/float64(len(panel.Areas))) || outcomes != nil && (fmt.Sprintf("%.9f", a.Weight) != recorded.Weight || len(want.Scores[a.Area]) != a.Selected) {
			t.Fatalf("incorrect allocation for %q", a.Area)
		}
		compare(a.Area, recorded.Width, a.PlannedHalfWidth, a.Estimate)
	}
	compare("(overall)", want.Overall, panel.PlannedHalfWidth, panel.Estimate)
}

// TestReleasedSelectionsKeepOneItemPerFamily replays the pinned fit and development views.
func TestReleasedSelectionsKeepOneItemPerFamily(t *testing.T) {
	data := testcheck.Must(os.ReadFile("testdata/combine_sharegpt_panels.json"))(t)
	var ref struct {
		Commit                            string
		Train                             int
		Panel, Distinct, Estimate, Sample releasedSelection
		Z, Near, Boilerplate              float64
		Audit                             json.RawMessage
	}
	testcheck.NoError(t, json.Unmarshal(data, &ref))
	if ref.Commit != loadReferencePin(t).Commit || artifact.SHA256Hex(data) != "d29153d617b38a922af9e8985602eb07a0751ed0124ad5f4cdde21318e5bf16d" {
		t.Fatal("unexpected panel recording")
	}
	run, expected := stageNearRun(t)
	family, withheld := relatedFamilies(t, expected.related)
	area := map[string]string{}
	for _, row := range pinnedStageEntry(t, "testdata/combine_sharegpt_areas.jsonl.gz", "010-areas.jsonl.gz") {
		var record struct {
			ID   string `json:"conv_id"`
			Area string
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &record))
		area[record.ID] = record.Area
	}
	var edges [][2]string
	for _, row := range slices.Concat(expected.related, expected.verify) {
		if row.Table != "near_verdict" && row.Table != "related_link" {
			continue
		}
		var pair struct {
			A, B     string
			Verified int
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &pair))
		if row.Table == "related_link" || pair.Verified == 1 {
			edges = append(edges, [2]string{pair.A, pair.B})
		}
	}
	var train, pool []string
	for _, id := range run.keptIDs() {
		if withheld[id] {
			continue
		}
		switch testcheck.Must(dataset.FamilyView(family[id]))(t) {
		case dataset.SliceViewFit:
			train = append(train, id)
		case dataset.SliceViewDevelopment:
			pool = append(pool, id)
		}
	}
	if len(train) != ref.Train {
		t.Fatalf("training view %d, want %d", len(train), ref.Train)
	}
	eligible, excluded := admittedPanel(run, train, pool, family, edges)
	// Rebuild from the recorded calls, without supplying any of the
	// reference edges, assignments, thresholds or split decisions.
	var view dataset.Membership
	for _, id := range eligible {
		view.Records = append(view.Records, dataset.Record{ID: id, Group: family[id]})
	}
	source := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, data))(t)
	view = testcheck.Must(dataset.NewMembership(source, 0, dataset.SliceViewDevelopment, view.Records))(t)
	var records []dataset.Record
	for _, id := range train {
		records = append(records, dataset.Record{ID: id, Group: family[id]})
	}
	fit := testcheck.Must(dataset.NewMembership(source, view.Seed, dataset.SliceViewFit, records))(t)
	memory := dataset.MemoryLayout{Project: "combine_sharegpt", Revision: "6dfb8ff6", Rows: 65536}
	evidence, reps, err := run.developmentFamilies(t.Context(), view, &fit.ID, &memory)
	testcheck.NoError(t, err)
	// Freeze both address transcripts and denominators on the offline fixture.
	// Individual heads collide, but no novel key hits every head in its order.
	if got := evidence.Memory; got == nil || got.Fit != (dataset.MemoryCounts{
		Binding: "5a745ec6522ddb817e61707b363e97e031a31721f4c30c80c2370e58f31ce36c",
		Keys:    10983, Distinct: 3015, Common: 1248, Aliases: 33, HeadCollisions: [4]int{25, 41, 30, 36},
	}) || got.Development != (dataset.MemoryCounts{
		Binding: "7871921d1c6c271eb3ace98d8994197ffb646e087e4ac1c9dd812b6fb3e147b9",
		Keys:    6872, Distinct: 2302, Common: 799, Aliases: 29, InFit: 924, HeadCollisions: [4]int{24, 34, 18, 29},
	}) {
		t.Fatalf("memory on %d fit and %d development conversations: %+v", len(train), len(eligible), got)
	}
	// A stale selection must be refused before even the first phrase fit.
	stale := testcheck.Must(dataset.NewMembership(source, view.Seed, dataset.SliceViewFit, records[1:]))(t)
	run.phraseVectors = &conversationVectors{}
	if _, _, err := run.developmentFamilies(t.Context(), view, &stale.ID, &memory); err == nil || !strings.Contains(err.Error(), "differ from fit membership") {
		t.Fatalf("stale fit reached phrase fitting: %v", err)
	}
	run.phraseVectors = nil
	if evidence.FitMembership != fit.ID || evidence.Refusal != "" || evidence.Candidates != len(expected.candidates) || evidence.Withheld != len(withheld) || !maps.Equal(evidence.Excluded, excluded) || evidence.Duplicates == 0 {
		t.Fatalf("derived development split disagrees with recorded stages: %+v", evidence)
	}
	for _, entry := range expected.related {
		if entry.Table != "related_group" {
			continue
		}
		var group struct {
			ID             string `json:"conv_id"`
			Representative string
		}
		testcheck.NoError(t, json.Unmarshal(entry.Row, &group))
		if reps[group.ID] != group.Representative {
			t.Fatalf("representative for %s = %s, want %s", group.ID, reps[group.ID], group.Representative)
		}
	}
	// The original panel calls usable before marking any family of the
	// current area as used. The independent control replays its farthest
	// points one pick at a time with earlier families reserved.
	if ref.Panel.Count <= ref.Panel.Families || ref.Panel.Families != ref.Distinct.Count {
		t.Fatal("missing duplicate-family control")
	}
	for _, selection := range []releasedSelection{ref.Distinct, ref.Estimate, ref.Sample} {
		checkSelection(t, run, selection, ref.Z, pool, eligible, excluded, area, family)

	}
	_, negative := admittedPanel(run, train, []string{train[0], eligible[0]}, family, [][2]string{{eligible[0], train[0]}})
	if negative["related-to-train"] != 2 {
		t.Fatal("direct training family or verified edge admitted")
	}
	checkReleasedAudit(t, ref.Audit, ref.Near, ref.Boilerplate, ref.Z)
}

// checkReleasedAudit reproduces the four-task suite from test_audit.py with
// the changed last word and a training copy of the original question.
func checkReleasedAudit(t *testing.T, data json.RawMessage, near, boilerplate, z float64) {
	t.Helper()
	var want struct {
		Items, Tasks int
		Areas        []struct {
			Area  string
			Tasks []string
			Items int
			Width string `json:"half_width"`
			Item  string `json:"weight_item_average"`
			Task  string `json:"weight_task_average"`
			Equal string `json:"weight_equal"`
		}
		Multiple []string `json:"multi_task_areas"`
		Missing  []string `json:"missing_areas"`
		Copies   []struct {
			A, B         int
			Area, Shared string
		} `json:"near_copies"`
		Training struct {
			Items  int
			ByArea map[string]int `json:"by_area"`
		} `json:"overlap_with_training"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &want))
	var questions, areas []string
	tasks := map[string]map[string]bool{}
	for _, task := range []string{"t1", "t2a", "t2b", "t2c"} {
		count, name := 10, "skill2"
		if task == "t1" {
			count, name = 20, task
		}
		if tasks[name] == nil {
			tasks[name] = map[string]bool{}
		}
		tasks[name][task] = true
		for n := range count {
			words := make([]string, 40)
			for i := range words {
				words[i] = "w" + strconv.Itoa(int(artifact.HashUniform("audit-words", fmt.Sprintf("%s-%d:%d", task, n, i))%500))
			}
			questions = append(questions, strings.Join(words, " "))
			areas = append(areas, name)
		}
	}
	questions = append(questions, questions[3][:strings.LastIndexByte(questions[3], ' ')]+" changed")
	areas = append(areas, areas[3])
	size := map[string]int{}
	runs := make([]map[string]bool, len(questions))
	frequencies := map[string]map[string]int{}
	for i, text := range questions {
		name := areas[i]
		size[name]++
		runs[i] = map[string]bool{}
		if frequencies[name] == nil {
			frequencies[name] = map[string]int{}
		}
		for _, key := range tokenRuns(proseTokens(text)) {
			if !runs[i][key] {
				frequencies[name][key]++
				runs[i][key] = true
			}
		}
	}
	var multiple, missing []string
	for _, area := range []string{"skill2", "t1", "t3"} {
		if size[area] == 0 {
			missing = append(missing, area)
		}
		if len(tasks[area]) > 1 {
			multiple = append(multiple, area)
		}
	}
	if len(questions) != want.Items || len(tasks) != len(want.Areas) || !slices.Equal(multiple, want.Multiple) || !slices.Equal(missing, want.Missing) {
		t.Fatalf("areas %v multiple %v missing %v", size, multiple, missing)
	}
	for _, a := range want.Areas {
		if a.Width != decimals(z/(2*math.Sqrt(float64(size[a.Area])))) {
			t.Errorf("incorrect audit half-width for %s", a.Area)
		}
		if a.Items != size[a.Area] || !slices.Equal(a.Tasks, slices.Sorted(maps.Keys(tasks[a.Area]))) || a.Item != decimals(float64(a.Items)/float64(len(questions))) || a.Task != decimals(float64(len(a.Tasks))/float64(want.Tasks)) || a.Equal != decimals(1/float64(len(tasks))) {
			t.Errorf("incorrect effective weights for %s", a.Area)
		}
	}
	hits := map[string]int{}
	train := maps.Clone(runs[3])
	for i, set := range runs {
		name := areas[i]
		hit := false
		for key := range set {
			hit = hit || train[key]
			if float64(frequencies[name][key]) > boilerplate*float64(size[name]) {
				delete(set, key)
			}
		}
		if hit {
			hits[name]++
		}
	}
	var total int
	for _, n := range hits {
		total += n
	}
	if total != want.Training.Items || !maps.Equal(hits, want.Training.ByArea) {
		t.Errorf("training overlap %v", hits)
	}
	copies := 0
	for i, left := range runs {
		for j := i + 1; j < len(runs); j++ {
			if areas[i] != areas[j] {
				continue
			}
			count := 0
			for k := range left {
				if runs[j][k] {
					count++
				}
			}
			if count == 0 {
				continue
			}
			share := float64(count) / float64(min(len(left), len(runs[j])))
			if share < near {
				continue
			}
			if copies >= len(want.Copies) {
				t.Fatalf("unexpected copy %d,%d", i, j)
			}
			c := want.Copies[copies]
			if c.A != i || c.B != j || c.Area != areas[i] || c.Shared != decimals(share) {
				t.Fatalf("copy %d,%d share %g, want %+v", i, j, share, c)
			}
			copies++
		}
	}
	if copies != len(want.Copies) {
		t.Fatalf("found %d copies, want %d", copies, len(want.Copies))
	}
}
