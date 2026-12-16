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
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// areaSettings records the inputs and measurements of golden.run_entry on
// stage 010 at evalsets/areas.py graph_areas. The level limit is leiden's
// default and the move tolerance is shared by _move_nodes and _refine in
// embed/graph.py. The recording includes both source digests.
type areaSettings struct {
	Commit                           string
	MaxLevels                        int     `json:"max_levels"`
	GainEpsilon                      float64 `json:"gain_epsilon"`
	MinSize                          int     `json:"min_size"`
	MinWeight                        float64 `json:"min_weight,string"`
	OutlierRatio                     float64 `json:"outlier_ratio,string"`
	Neighbours, Subsamples, Outliers int
	Resolutions                      []string
	Stability, Resolution            float64
}

type areaLink struct {
	to     int
	weight float64
}

// areaGraph keeps the source's insertion order. It affects the move queue as
// well as the sums in each refinement and aggregation.
type areaGraph [][]areaLink

func areaIndices(n int) []int {
	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}
	return indices
}

func areaNeighboursGraph(rows [][]float32, cfg areaSettings) (areaGraph, int) {
	n := len(rows)
	graph := make(areaGraph, n)
	if n < 2 {
		return graph, 0
	}
	k := min(cfg.Neighbours, n-1)
	nearest := make([][]int, n)
	distance := func(i, j int) float64 { return max(0, math.RoundToEven((1-dot(rows[i], rows[j]))*1e9)/1e9) }
	radius := make([]float64, n)
	for i, row := range rows {
		scores := make([]float64, n)
		for j := range rows {
			scores[j] = roundDecimals(dot(row, rows[j]))
		}
		scores[i] = math.Inf(-1)
		order := areaIndices(n)
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
		nearest[i] = order[:k]
		radius[i] = distance(i, order[k-1])
	}
	density := make([]float64, n)
	for i, found := range nearest {
		var reach float64
		for _, j := range found {
			reach += max(radius[j], distance(i, j))
		}
		density[i] = 1 / (reach / float64(k))
	}
	excluded := make(map[int]bool)
	for i, found := range nearest {
		if math.IsInf(density[i], 1) {
			continue
		}
		var sum float64
		for _, j := range found {
			sum += density[j]
		}
		if sum/float64(k)/density[i] > cfg.OutlierRatio {
			excluded[i] = true
		}
	}
	for i, found := range nearest {
		if excluded[i] {
			continue
		}
		for _, j := range found {
			if excluded[j] || j < i && slices.Contains(nearest[j], i) {
				continue
			}
			// Each neighbourhood includes its own centre in the Jaccard score.
			common := 1
			if slices.Contains(nearest[j], i) {
				common++
			}
			for _, u := range found {
				if slices.Contains(nearest[j], u) {
					common++
				}
			}
			weight := float64(common) / float64(2*(k+1)-common)
			if weight >= cfg.MinWeight {
				graph[i] = append(graph[i], areaLink{j, weight})
				graph[j] = append(graph[j], areaLink{i, weight})
			}
		}
	}
	return graph, len(excluded)
}

// areaGroups maps labels to members in node order.
func areaGroups(labels []int) map[int][]int {
	groups := map[int][]int{}
	for v, c := range labels {
		groups[c] = append(groups[c], v)
	}
	return groups
}

func (g areaGraph) move(labels []int, degree []float64, gamma, mass float64, cfg areaSettings) {
	total := map[int]float64{}
	fresh := 0
	for v, c := range labels {
		total[c] += degree[v]
		fresh = max(fresh, c+1)
	}
	queue := areaIndices(len(g))
	queued := make([]bool, len(g))
	for i := range queued {
		queued[i] = true
	}
	for len(queue) > 0 {
		v := queue[0]
		queue = queue[1:]
		queued[v] = false
		own := labels[v]
		links := map[int]float64{}
		for _, edge := range g[v] {
			links[labels[edge.to]] += edge.weight
		}
		total[own] -= degree[v]
		gain := func(c int) float64 { return links[c] - gamma*degree[v]*total[c]/mass }
		best := own
		for _, c := range slices.Sorted(maps.Keys(links)) {
			if gain(c) > gain(best)+cfg.GainEpsilon {
				best = c
			}
		}
		if gain(best) < -cfg.GainEpsilon {
			best = fresh
			fresh++
		}
		total[best] += degree[v]
		if best == own {
			continue
		}
		labels[v] = best
		for _, edge := range g[v] {
			if u := edge.to; labels[u] != best && !queued[u] {
				queue = append(queue, u)
				queued[u] = true
			}
		}
	}
}

// refine merges a singleton only into a well-connected part of its own community.
func (g areaGraph) refine(labels []int, degree []float64, gamma, mass float64, cfg areaSettings) []int {
	refined := areaIndices(len(g))
	total := slices.Clone(degree)
	merged := make([]bool, len(g))
	external := make([]float64, len(g))
	for c, nodes := range areaGroups(labels) {
		var volume float64
		for _, v := range nodes {
			volume += degree[v]
			for _, edge := range g[v] {
				if labels[edge.to] == c {
					external[v] += edge.weight
				}
			}
		}
		connected := func(a int) bool { return external[a] >= gamma*total[a]*(volume-total[a])/mass }
		for _, v := range nodes {
			if merged[v] || !connected(v) {
				continue
			}
			links := map[int]float64{}
			for _, edge := range g[v] {
				if u := edge.to; labels[u] == c && refined[u] != v {
					links[refined[u]] += edge.weight
				}
			}
			best, gain := -1, 0.0
			for _, a := range slices.Sorted(maps.Keys(links)) {
				delta := links[a] - gamma*degree[v]*total[a]/mass
				if connected(a) && delta >= gain && (best < 0 || delta > gain+cfg.GainEpsilon) {
					best, gain = a, delta
				}
			}
			if best >= 0 {
				external[best] += external[v] - 2*links[best]
				total[best] += degree[v]
				refined[v] = best
				merged[best] = true
			}
		}
	}
	return refined
}

// collapse contracts each refined community, retaining the original degrees
// including mass internal to the contracted nodes.
func (g areaGraph) collapse(parts, labels []int, degree []float64) (areaGraph, []int, []float64) {
	index := map[int]int{}
	for i, c := range slices.Sorted(maps.Keys(areaGroups(parts))) {
		index[c] = i
	}
	graph := make(areaGraph, len(index))
	next := make([]int, len(index))
	weights := make([]float64, len(index))
	slots := map[[2]int]int{}
	for v, c := range parts {
		a := index[c]
		weights[a] += degree[v]
		next[a] = labels[v]
		for _, edge := range g[v] {
			b := index[parts[edge.to]]
			if a == b {
				continue
			}
			key := [2]int{a, b}
			slot, ok := slots[key]
			if !ok {
				slot = len(graph[a])
				slots[key] = slot
				graph[a] = append(graph[a], areaLink{to: b})
			}
			graph[a][slot].weight += edge.weight
		}
	}
	for i, c := range parts {
		parts[i] = index[c]
	}
	return graph, next, weights
}

func (g areaGraph) communities(gamma float64, cfg areaSettings) []int {
	labels, original := areaIndices(len(g)), areaIndices(len(g))
	degree := make([]float64, len(g))
	var mass float64
	for v, links := range g {
		for _, edge := range links {
			degree[v] += edge.weight
		}
		mass += degree[v]
	}
	// Each contraction reduces the graph.
	for level := 0; mass > 0 && level < cfg.MaxLevels; level++ {
		g.move(labels, degree, gamma, mass, cfg)
		if len(areaGroups(labels)) == len(g) {
			break
		}
		parts := g.refine(labels, degree, gamma, mass, cfg)
		if len(areaGroups(parts)) == len(g) {
			parts = slices.Clone(labels)
		}
		g, labels, degree = g.collapse(parts, labels, degree)
		for i, v := range original {
			original[i] = parts[v]
		}
	}
	for i, v := range original {
		original[i] = labels[v]
	}
	groups := slices.Collect(maps.Values(areaGroups(original)))
	slices.SortFunc(groups, func(a, b []int) int { return cmp.Or(cmp.Compare(len(b), len(a)), cmp.Compare(a[0], b[0])) })
	for label, nodes := range groups {
		for _, i := range nodes {
			original[i] = label
		}
	}
	return original
}

// stability compares the induced graph to the same nodes in the full partition
// using the adjusted Rand index. Each pair contributes on its second endpoint.
func (g areaGraph) stability(ids []string, labels []int, gamma float64, cfg areaSettings) float64 {
	var sum float64
	for sample := range cfg.Subsamples {
		remap := map[int]int{}
		var keep []int
		purpose := fmt.Sprintf("graph-sub:%d", sample)
		for i, id := range ids {
			if nearUniform(purpose, id)%5 != 0 {
				remap[i] = len(keep)
				keep = append(keep, i)
			}
		}
		sub := make(areaGraph, len(keep))
		for i, v := range keep {
			for _, e := range g[v] {
				if to, ok := remap[e.to]; ok {
					sub[i] = append(sub[i], areaLink{to, e.weight})
				}
			}
		}
		left, right, both := map[int]int{}, map[int]int{}, map[[2]int]int{}
		var l, r, b int
		for i, y := range sub.communities(gamma, cfg) {
			x := labels[keep[i]]
			key := [2]int{x, y}
			l += left[x]
			r += right[y]
			b += both[key]
			left[x]++
			right[y]++
			both[key]++
		}
		if len(keep) < 2 || l == r && b == l {
			sum++
			continue
		}
		expected := float64(l*r) / float64(len(keep)*(len(keep)-1)/2)
		sum += (float64(b) - expected) / (float64(l+r)/2 - expected)
	}
	return roundDecimals(sum / float64(cfg.Subsamples))
}

func (g areaGraph) selectAreas(t *testing.T, ids []string, cfg areaSettings) ([]int, float64, float64) {
	var selected []int
	resolution, stability := 0.0, math.Inf(-1)
	for _, raw := range cfg.Resolutions {
		gamma := testcheck.Must(strconv.ParseFloat(raw, 64))(t)
		labels := g.communities(gamma, cfg)
		if selected == nil {
			selected, resolution = labels, gamma
		}
		if len(areaGroups(labels)[1]) < cfg.MinSize {
			continue
		}
		if score := g.stability(ids, labels, gamma, cfg); score > stability {
			selected, resolution, stability = labels, gamma, score
		}
	}
	return selected, resolution, stability
}

func replayAreaRows(t *testing.T, cfg areaSettings, run *nearRun, related []entryRow) ([]string, float64, float64, int) {
	t.Helper()
	vectors := run.conversationVectors()
	combined := vectors.combined(run.identity.dimension)
	reps := map[string]string{}
	for _, id := range vectors.ids {
		reps[id] = id
	}
	for _, e := range related {
		if e.Table != "related_group" {
			continue
		}
		var r struct {
			ID             string `json:"conv_id"`
			Representative string
		}
		testcheck.NoError(t, json.Unmarshal(e.Row, &r))
		// A membership can use a subset of the recorded conversation table.
		// Never add representatives from outside that view to the neighbour graph.
		if _, admitted := reps[r.ID]; admitted {
			reps[r.ID] = r.Representative
		}
	}
	ids := slices.Compact(slices.Sorted(maps.Values(reps)))
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		pos, ok := vectors.position[id]
		if !ok {
			t.Fatalf("no vector for representative %q", id)
		}
		rows[i] = combined[pos]
	}
	g, outliers := areaNeighboursGraph(rows, cfg)
	labels, gamma, stability := g.selectAreas(t, ids, cfg)
	groups := areaGroups(labels)
	names := map[string]string{}
	for i, id := range ids {
		names[id] = "unclustered"
		if len(groups[labels[i]]) >= cfg.MinSize {
			names[id] = fmt.Sprintf("area-%02d", labels[i])
		}
	}
	var got []string
	for _, id := range vectors.ids {
		got = append(got, string(canonicalJSON(map[string]string{"area": names[reps[id]], "conv_id": id, "source": "graph"})))
	}
	slices.Sort(got)
	t.Logf("%d conversations, %d representatives, %d outliers, resolution %g, stability %g", len(got), len(ids), outliers, gamma, stability)
	return got, gamma, stability, outliers
}

func TestReleasedAreasMatchPinnedFamilies(t *testing.T) {
	data := testcheck.Must(os.ReadFile("testdata/combine_sharegpt_area_settings.json"))(t)
	var cfg areaSettings
	testcheck.NoError(t, json.Unmarshal(data, &cfg))
	if cfg.Commit != loadReferencePin(t).Commit || artifact.SHA256Hex(data) != "7e9c3af9e8cfe98327c6cb9d370edfc4a62ab75d825dd0ea35d8057feefd8194" {
		t.Fatal("area recording differs from the pinned reference")
	}
	run, expected := stageNearRun(t)
	rows := pinnedStageEntry(t, "testdata/combine_sharegpt_areas.jsonl.gz", "010-areas.jsonl.gz")
	want := tableRows(t, rows, "area")
	got, gamma, stability, outliers := replayAreaRows(t, cfg, run, expected.related)
	// Also compare the measurements of the original stage run, absent from the entry's table.
	if gamma != cfg.Resolution || stability != cfg.Stability || outliers != cfg.Outliers {
		t.Errorf("stage 010 chose %g at %g with %d outliers", gamma, stability, outliers)
	}
	if !slices.Equal(got, want) {
		for i := range min(len(got), len(want)) {
			if got[i] != want[i] {
				t.Errorf("row %d: got %s, want %s", i, got[i], want[i])
				break
			}
		}
		t.Errorf("stage 010 differs across %d rows, expected %d", len(got), len(want))
	}
	// Replay a restricted view with the original group table. Its geometry must
	// be identical to the one obtained after removing every excluded group.
	families, withheld := relatedFamilies(t, expected.related)
	var admitted []entryRow
	for _, row := range expected.related {
		if row.Table != "related_group" {
			continue
		}
		var record struct {
			ID string `json:"conv_id"`
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &record))
		if withheld[record.ID] || testcheck.Must(familyView(families[record.ID]))(t) != sliceViewFit {
			delete(run.conversations, record.ID)
		} else {
			admitted = append(admitted, row)
		}
	}
	if len(admitted) == 0 || len(admitted) >= len(want) {
		t.Fatal("the fixture must include both fit and excluded families")
	}
	fit, _, _, _ := replayAreaRows(t, cfg, run, admitted)
	mixed, _, _, _ := replayAreaRows(t, cfg, run, expected.related)
	if len(fit) != len(admitted) || !slices.Equal(fit, mixed) {
		t.Fatal("excluded groups changed the fitted areas")
	}
	run, expected = m2NearRun(t)
	got, _, _, _ = replayAreaRows(t, cfg, run, expected.related)
	requirePinnedTable(t, "area", got)
}
