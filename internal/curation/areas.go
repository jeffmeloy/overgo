package curation

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

const scoreDecimals = 6 // combine_sharegpt rounds similarities to six decimal places.

// dot is the dot product of two float32 vectors, each product and the sum in float64. The reference takes it in
// float32 (numpy's dot of float32 arrays); the two agree to within the declared tolerance its golden runs compare
// decimals by.
func dot(a, b []float32) float64 {
	var sum float64
	for index := range a {
		sum += float64(a[index]) * float64(b[index])
	}
	return sum
}

// roundDecimals is Python's round(value, 6): the float nearest the value's six-decimal rounding.
func roundDecimals(value float64) float64 {
	rounded, err := strconv.ParseFloat(strconv.FormatFloat(value, 'f', scoreDecimals, 64), 64)
	if err != nil {
		panic(err)
	}
	return rounded
}

// conversationVectors are the question and answer vectors of every kept conversation with a user or assistant text
// turn, in id order (embed/conversation.py conversation_vectors): a side the conversation lacks is nil.
type conversationVectors struct {
	ids              []string
	position         map[string]int
	question, answer [][]float32
}

// combined is each conversation's question and answer vectors side by side, divided by the square root of the sides
// present, a missing side zero (candidates.py combined).
func (vectors conversationVectors) combined(dimension int) [][]float32 {
	rows := make([][]float32, len(vectors.ids))
	for position := range vectors.ids {
		row := make([]float32, 2*dimension)
		sides := 0
		for offset, side := range [][]float32{vectors.question[position], vectors.answer[position]} {
			if side != nil {
				copy(row[offset*dimension:], side)
				sides++
			}
		}
		scale := float32(math.Sqrt(float64(max(sides, 1))))
		for index := range row {
			row[index] /= scale
		}
		rows[position] = row
	}
	return rows
}

// AreaSettings specifies the neighbourhood graph and resolution search of
// stage 010 at evalsets/areas.py graph_areas. The level limit is leiden's
// default and the move tolerance is shared by _move_nodes and _refine in
// embed/graph.py.
type AreaSettings struct {
	MaxLevels              int     `json:"max_levels"`
	GainEpsilon            float64 `json:"gain_epsilon"`
	MinSize                int     `json:"min_size"`
	MinWeight              float64 `json:"min_weight,string"`
	OutlierRatio           float64 `json:"outlier_ratio,string"`
	Neighbours, Subsamples int
	Resolutions            []string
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

// nearestRows ranks the original indices before the area graph symmetrizes
// its edges. Phrase enrichment needs these directed neighbourhoods.
func nearestRows(rows [][]float32, k int) [][]int {
	n := len(rows)
	nearest := make([][]int, n)
	// Keep only k neighbours per row. Restore index order before every
	// stable sort so equal scores never depend on the preceding row.
	scores, order := make([]float64, n), make([]int, n)
	for i, row := range rows {
		for j := range rows {
			order[j] = j
			scores[j] = roundDecimals(dot(row, rows[j]))
		}
		scores[i] = math.Inf(-1)
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
		nearest[i] = slices.Clone(order[:k])
	}
	return nearest
}

func areaNeighboursGraph(rows [][]float32, cfg AreaSettings) (areaGraph, int) {
	n := len(rows)
	graph := make(areaGraph, n)
	if n < 2 {
		return graph, 0
	}
	k := min(cfg.Neighbours, n-1)
	nearest := nearestRows(rows, k)
	distance := func(i, j int) float64 { return max(0, math.RoundToEven((1-dot(rows[i], rows[j]))*1e9)/1e9) }
	radius := make([]float64, n)
	for i, list := range nearest {
		radius[i] = distance(i, list[k-1])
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

func (g areaGraph) move(labels []int, degree []float64, gamma, mass float64, cfg AreaSettings) {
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
func (g areaGraph) refine(labels []int, degree []float64, gamma, mass float64, cfg AreaSettings) []int {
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

func (g areaGraph) communities(gamma float64, cfg AreaSettings) []int {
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
func (g areaGraph) stability(ids []string, labels []int, gamma float64, cfg AreaSettings) float64 {
	var sum float64
	for sample := range cfg.Subsamples {
		remap := map[int]int{}
		var keep []int
		purpose := fmt.Sprintf("graph-sub:%d", sample)
		for i, id := range ids {
			if artifact.HashUniform(purpose, id)%5 != 0 {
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
		expected := float64(l) * float64(r) / (float64(len(keep)) * float64(len(keep)-1) / 2)
		sum += (float64(b) - expected) / (float64(l+r)/2 - expected)
	}
	return roundDecimals(sum / float64(cfg.Subsamples))
}

func (g areaGraph) selectAreas(ids []string, cfg AreaSettings) ([]int, float64, float64, error) {
	var selected []int
	resolution, stability := 0.0, math.Inf(-1)
	for _, raw := range cfg.Resolutions {
		gamma, err := strconv.ParseFloat(raw, 64)
		if err != nil || !checked.PositiveFinite64(gamma) {
			return nil, 0, 0, errors.Join(err, fmt.Errorf("dataset: invalid graph resolution %q", raw))
		}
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
	return selected, resolution, stability, nil
}

func (vectors conversationVectors) areas(reps map[string]string, dimension int, cfg AreaSettings) (map[string]string, float64, float64, int, error) {
	if cfg.Neighbours < 1 || cfg.MaxLevels < 1 || cfg.MinSize < 1 || cfg.Subsamples < 1 || len(cfg.Resolutions) == 0 ||
		!checked.UnitInterval64(cfg.MinWeight) || !checked.PositiveFinite64(cfg.GainEpsilon) || !checked.PositiveFinite64(cfg.OutlierRatio) {
		return nil, 0, 0, 0, fmt.Errorf("dataset: invalid area graph settings")
	}
	combined := vectors.combined(dimension)
	ids := slices.Compact(slices.Sorted(maps.Values(reps)))
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		pos, ok := vectors.position[id]
		if !ok {
			return nil, 0, 0, 0, fmt.Errorf("dataset: no vector for representative %q", id)
		}
		rows[i] = combined[pos]
	}
	g, outliers := areaNeighboursGraph(rows, cfg)
	labels, gamma, stability, err := g.selectAreas(ids, cfg)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	groups := areaGroups(labels)
	names := map[string]string{}
	for i, id := range ids {
		names[id] = "unclustered"
		if len(groups[labels[i]]) >= cfg.MinSize {
			names[id] = fmt.Sprintf("area-%02d", labels[i])
		}
	}
	return names, gamma, stability, outliers, nil
}
