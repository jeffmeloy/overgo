package dataset

import (
	"cmp"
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
	"overgo/internal/testcheck"
)

// releasedSelection is one offline EvalSet.reduce recording. The source pin
// has no exported eval-set manifest. These calls use its stage 010 state,
// fit and development views, seed 3 and the primary spec of the M2 export.
type releasedSelection struct {
	Settings struct {
		Seed int

		Design string
	}
	Pool, Count, Families int
	Excluded              map[string]int
	Digest                string
	Areas                 []struct {
		Area            string
		Available, Take int
	}
	Scores map[string][]int
}

type panelItem struct {
	Area         string `json:"area"`
	Conversation string `json:"conversation"`
	Family       string `json:"family"`
}

func panelRuns(conversation nearConversation) map[string]bool {
	found := map[string]bool{}
	for _, turn := range conversation.turns {
		if turn.kind == turnText {
			for _, run := range tokenRuns(proseTokens(turn.text)) {
				found[run] = true
			}
		}
	}
	return found
}

// admittedPanel removes both direct split edges and the longer matching
// passages which are independent of the family assignment.
func admittedPanel(run *nearRun, train, pool []string, family map[string]string, edges [][2]string) ([]string, map[string]int) {
	training, groups, linked, passages := map[string]bool{}, map[string]bool{}, map[string]bool{}, map[string]bool{}
	for _, id := range train {
		training[id] = true
		groups[family[id]] = true
		maps.Copy(passages, panelRuns(run.conversations[id]))
	}
	for _, edge := range edges {
		a, b := edge[0], edge[1]
		if training[a] {
			linked[b] = true
		}
		if training[b] {
			linked[a] = true
		}
	}
	excluded := map[string]int{}
	var eligible []string
candidates:
	for _, id := range pool {
		if groups[family[id]] || linked[id] {
			excluded["related-to-train"]++
			continue
		}
		for key := range panelRuns(run.conversations[id]) {
			if passages[key] {
				excluded["overlaps-train"]++
				continue candidates
			}
		}
		eligible = append(eligible, id)
	}
	return eligible, excluded
}

// spreadPanel chooses a medoid and then the most distant remaining question.
// A family's first pick consumes its place immediately, even within one area.
func spreadPanel(ids []string, vectors conversationVectors, take int, family map[string]string, used map[string]bool) []string {
	if len(ids) == 0 || take <= 0 {
		return nil
	}
	distance := func(a, b string) float64 {
		x, y := vectors.question[vectors.position[a]], vectors.question[vectors.position[b]]
		if x == nil || y == nil {
			return 1
		}
		return 1 - math.RoundToEven(dot(x, y)*1e9)/1e9
	}
	nearest := make([]float64, len(ids))
	for i, a := range ids {
		for _, b := range ids {
			nearest[i] += 1 - distance(a, b)
		}
	}
	var chosen []string
	for len(chosen) < take {
		best := -1
		for i, id := range ids {
			if !used[family[id]] && (best < 0 || nearest[i] > nearest[best]) {
				best = i
			}
		}
		if best < 0 {
			break
		}
		id := ids[best]
		chosen = append(chosen, id)
		used[family[id]] = true
		for i, next := range ids {
			d := distance(next, id)
			if len(chosen) == 1 || d < nearest[i] {
				nearest[i] = d
			}
		}
	}
	return chosen
}

func sampleOrder(purpose, a, b string) int {
	return cmp.Or(cmp.Compare(nearUniform(purpose, a), nearUniform(purpose, b)), cmp.Compare(a, b))
}

func checkSelection(t *testing.T, run *nearRun, want releasedSelection, pool, eligible []string, excluded map[string]int, area, family map[string]string) {
	t.Helper()
	estimate := want.Settings.Design == "estimate"
	byArea := map[string][]string{}
	designated := map[string]string{}
	for _, id := range eligible {
		f := family[id]
		if !estimate {
			byArea[area[id]] = append(byArea[area[id]], id)
			continue
		}
		if old := designated[f]; old == "" || sampleOrder("eval-set-item", id, old) < 0 {
			designated[f] = id
		}
	}
	for f, id := range designated {
		byArea[area[id]] = append(byArea[area[id]], f)
	}
	if len(byArea) != len(want.Areas) {
		t.Fatalf("areas %d, want %d", len(byArea), len(want.Areas))
	}
	var got []panelItem
	used := map[string]bool{}
	scores := map[string][]int{}
	vectors := run.conversationVectors()
	for _, plan := range want.Areas {
		ids := byArea[plan.Area]
		if estimate {
			purpose := fmt.Sprintf("eval-set-sample:%d:%s", want.Settings.Seed, plan.Area)
			slices.SortFunc(ids, func(a, b string) int { return sampleOrder(purpose, a, b) })
			if len(ids) != plan.Available {
				t.Fatalf("area %s has %d eligible families, want %d", plan.Area, len(ids), plan.Available)
			}
			if plan.Take > len(ids) {
				t.Fatalf("too few families for %s", plan.Area)
			}
			for _, f := range ids[:plan.Take] {
				id := designated[f]
				got = append(got, panelItem{plan.Area, id, f})
				scores[plan.Area] = append(scores[plan.Area], int(nearUniform("population-score", id)%2))
			}
		} else {
			groups := map[string]bool{}
			for _, id := range ids {
				groups[family[id]] = true
			}
			if len(groups) != plan.Available {
				t.Fatalf("area %s has %d families, want %d", plan.Area, len(groups), plan.Available)
			}
			for _, id := range spreadPanel(ids, vectors, plan.Take, family, used) {
				got = append(got, panelItem{plan.Area, id, family[id]})
			}
		}
	}
	clear(used)
	for _, pick := range got {
		if used[pick.Family] {
			t.Fatalf("selected family %s twice", pick.Family)
		}
		used[pick.Family] = true
	}
	reasons := maps.Clone(excluded)
	reasons["not-selected"] = len(eligible) - len(got)
	if len(pool) != want.Pool || len(got) != want.Count || len(used) != want.Families || digestOf(got) != want.Digest || !maps.Equal(reasons, want.Excluded) || !maps.EqualFunc(scores, want.Scores, slices.Equal[[]int]) {
		t.Fatalf("selection %s: %d from %d, %d families, %v, digest %s, want %s", want.Settings.Design, len(got), len(pool), len(used), reasons, digestOf(got), want.Digest)
	}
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
		switch testcheck.Must(familyView(family[id]))(t) {
		case sliceViewFit:
			train = append(train, id)
		case sliceViewDevelopment:
			pool = append(pool, id)
		}
	}
	if len(train) != ref.Train {
		t.Fatalf("training view %d, want %d", len(train), ref.Train)
	}
	eligible, excluded := admittedPanel(run, train, pool, family, edges)
	// The original panel calls usable before marking any family of the
	// current area as used. The independent control replays its farthest
	// points one pick at a time with earlier families reserved.
	if ref.Panel.Count <= ref.Panel.Families || ref.Panel.Families != ref.Distinct.Count {
		t.Fatal("missing duplicate-family control")
	}
	for _, selection := range []releasedSelection{ref.Distinct, ref.Estimate, ref.Sample} {
		checkSelection(t, run, selection, pool, eligible, excluded, area, family)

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
				words[i] = "w" + strconv.Itoa(int(nearUniform("audit-words", fmt.Sprintf("%s-%d:%d", task, n, i))%500))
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
