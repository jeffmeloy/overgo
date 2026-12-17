package curation

import (
	"cmp"
	"context"
	"errors"
	"maps"
	"slices"
	"strings"
)

// insertionAnchors implements the matching-block rule of combine_sharegpt
// 6dfb8ff6 slop/audit.py. Match the longest contiguous block, breaking
// ties by earliest source then destination. Keep repeated tokens eligible.
// A single shared token cannot split an insertion.
func insertionAnchors(before, after []string) []bool {
	positions := map[string][]int{}
	for j, word := range after {
		positions[word] = append(positions[word], j)
	}
	anchors := make([]bool, len(after))
	type region struct{ left, right, start, end int }
	stack := []region{{0, len(before), 0, len(after)}}
	type suffix struct{ row, length int }
	runs := make([]suffix, len(after)+1)
	for len(stack) > 0 {
		area := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		clear(runs[area.start : area.end+1])
		a, b, size := 0, 0, 0
		for i := area.left; i < area.right; i++ {
			// Walk backwards so that runs[j] is still from the last row.
			for _, j := range slices.Backward(positions[before[i]]) {
				if j >= area.end {
					continue
				}
				if j < area.start {
					break
				}
				length := 1
				if runs[j].row == i {
					length += runs[j].length
				}
				runs[j+1] = suffix{i + 1, length}
				if length > size || length == size && i+1-length == a && j+1-length < b {
					a, b, size = i+1-length, j+1-length, length
				}
			}
		}
		if size < 2 {
			continue
		}
		for j := b; j < b+size; j++ {
			anchors[j] = true
		}
		if a > area.left && b > area.start {
			stack = append(stack, region{area.left, a, area.start, b})
		}
		if a+size < area.right && b+size < area.end {
			stack = append(stack, region{a + size, area.right, b + size, area.end})
		}
	}
	return anchors
}

func insertedPhrases(original, replacement string) map[string]bool {
	tokens := func(text string) ([]string, []int) {
		var words []string
		var ends []int
		runs, _ := phraseRuns([]rune(text))
		for _, run := range runs {
			for _, word := range run.tokens {
				words = append(words, word.text)
			}
			ends = append(ends, len(words))
		}
		return words, ends
	}
	before, _ := tokens(original)
	after, ends := tokens(replacement)
	kept := insertionAnchors(before, after)
	added := map[string]bool{}
	start := 0
	for _, end := range ends {
		for j := start; j < end; j++ {
			if kept[j] {
				start = j + 1
				continue
			}
			for n := 2; n <= min(phraseMaxN, j-start+1); n++ {
				added[strings.Join(after[j-n+1:j+1], " ")] = true
			}
		}
		start = end
	}
	return added
}

// Freeze each proposal when first seen, even if it is rejected or its
// supporting edits disappear in a later round (slop/audit.py).
type rewriteAudit struct {
	seen             map[string]bool
	proposed, judged []string
	added            []string
	accepted         []*phraseEntry
	rounds           []map[string]any
}

// audit judges insertions on the original fit, counting each unit once
// for log odds and each cluster once for topic dependence.
func (w *rewriteWork) audit(ctx context.Context, table *phraseTable, outcomes map[rewriteUnit]rewriteOutcome, audit *rewriteAudit) error {
	audit.added, audit.accepted = nil, nil
	holders := map[rewriteUnit][]string{}
	for _, turn := range w.turns {
		for _, span := range turn.spans {
			result := outcomes[span.unit]
			if result.attempt >= 0 && result.output != span.unit.sentence {
				holders[span.unit] = append(holders[span.unit], turn.id)
			}
		}
	}
	counts := map[string]int{}
	sources := map[string]map[string]bool{}
	for unit, ids := range holders {
		if err := ctx.Err(); err != nil {
			return err
		}
		for gram := range insertedPhrases(unit.sentence, outcomes[unit].output) {
			counts[gram]++
			if sources[gram] == nil {
				sources[gram] = map[string]bool{}
			}
			for _, id := range ids {
				sources[gram][id] = true
			}
		}
	}
	candidates := map[string][]int{}
	for gram, count := range counts {
		if count >= referenceRewrite.MinUnits {
			candidates[gram] = nil
		}
	}
	for gram, count := range counts {
		if count >= referenceRewrite.MinUnits {
			collapseShorter(gram, count, func(short string) int { return counts[short] }, candidates)
		}
	}
	for text := range candidates {
		if existing := table.entries[text]; audit.seen[text] || existing != nil && existing.split != "" {
			delete(candidates, text)
		}
	}
	if len(candidates) == 0 {
		return nil
	}
	t := &table.topics
	if len(t.refs) == 0 || table.Threshold == "" {
		return errors.New("dataset: rewrite audit lacks the original fit")
	}
	references, err := poolPhrases(ctx, candidates, t.refs, 0)
	if err != nil {
		return err
	}
	positions := map[string]int{}
	for i, c := range t.clusters {
		positions[c.id] = i
	}
	cut := fractionFloat(table.Threshold)
	for _, text := range slices.Sorted(maps.Keys(candidates)) {
		_, z := phraseOdds(counts[text], len(holders), len(references[text]), len(t.refs))
		if z <= cut {
			continue
		}
		ids := slices.Sorted(maps.Keys(sources[text]))
		audit.seen[text] = true
		audit.added = append(audit.added, text)
		audit.proposed = append(audit.proposed, dumpRow(map[string]any{
			"phrase": text, "units": counts[text], "round": len(audit.rounds) + 1, "z": decimals(z), "holders": string(canonicalJSON(ids)),
		}))
		if table.entries[text] != nil {
			continue
		}
		var held []int
		for _, id := range ids {
			i, ok := positions[cmp.Or(t.representatives[id], id)]
			if !ok {
				return errors.New("dataset: rewrite holder outside fit")
			}
			held = append(held, i)
		}
		slices.Sort(held)
		entry := &phraseEntry{text: text, z: z}
		if err := t.judge(ctx, entry, slices.Compact(held), cut, false); err != nil {
			return err
		}
		var reason, split any
		accepted := 0
		if entry.reason != "" {
			reason = entry.reason
		} else {
			split = entry.split
			accepted = 1
			audit.accepted = append(audit.accepted, entry)
		}
		audit.judged = append(audit.judged, dumpRow(map[string]any{
			"phrase": text, "origin": "rewriter", "count": entry.count, "sources": entry.sources,
			"z": decimals(z), "topic_lift": entry.lift, "accepted": accepted, "reason": reason, "split": split,
		}))
	}
	if len(audit.added) != 0 {
		audit.rounds = append(audit.rounds, map[string]any{"added": audit.added, "round": len(audit.rounds) + 1})
	}
	return nil
}

func (audit *rewriteAudit) metaDigest(cal rewriteCalibration) string {
	var meta []string
	add := func(key, value string) {
		meta = append(meta, dumpRow(map[string]any{"key": key, "value": value}))
	}
	if cal.MeaningRefused != "" {
		add("deslop-validity.meaning-refused", cal.MeaningRefused)
	}
	if cal.Scorer {
		add("deslop_fluency", "measured")
	} else {
		add("deslop_fluency", "unmeasured")
	}
	if cal.FluencyRefused != "" && (cal.Scorer || cal.Units == 0) {
		add("deslop-validity.fluency-refused", cal.FluencyRefused)
	}
	if len(audit.rounds) != 0 {
		add("deslop_audit_rounds", string(canonicalJSON(audit.rounds)))
	}
	return dumpDigest(meta)
}
