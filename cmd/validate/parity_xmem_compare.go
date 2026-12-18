package main

import (
	"errors"
	"fmt"
	"io"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/inference"
)

// compare measures the backbone against upstream FP32 and the corresponding
// upstream FP16 error. Every logit row gets its own bound. Comparing the
// effect relative to disabled separately protects against an inert reader.
func (m liveMemory) compare(out io.Writer, full liveMemory, read map[string][]float32) error {
	const vocab = 248320
	var result error
	for _, name := range []string{"hidden", "matched.gate", "wrong.gate", "matched.delta", "wrong.delta", "matched.after", "wrong.after"} {
		a, b, h := read[name], full.tensors[name], m.tensors[name]
		diff, noise := worstAbs(a, b), worstAbs(h, b)
		fmt.Fprintf(out, "%s %d values, max error %.8g vs %.8g\n", name, len(a), diff, noise)
		if !checked.Finite64(diff) || !checked.Finite64(noise) || diff > noise {
			result = errors.Join(result, fmt.Errorf("xmemtransfer: %s exceeds upstream drift", name))
		}
	}
	for _, arm := range []string{"disabled", "matched", "wrong"} {
		name := arm + ".logits"
		sets := []map[string][]float32{read, full.tensors, m.tensors}
		var logits [3][]float32
		for i, set := range sets {
			logits[i] = set[name]
			if checked.Length(logits[i], 140, vocab) != nil || !checked.AllFinite32(logits[i]) {
				return errors.New("xmemtransfer: incomplete logits")
			}
		}
		var worst, bound, score, scoreNoise, impact, impactNoise float64
		var at, over, overEffect, changed, ties, top, halfTop int
		for _, row := range m.Rows {
			size := len(row.Answers[0]) * vocab
			if at+size > len(logits[0]) {
				return errors.New("xmemtransfer: truncated logits")
			}
			var answers [3][]float64
			var choice [3]int
			for i, v := range logits {
				s, err := inference.ScoreForcedChoices(v[at:at+size], vocab, row.Answers)
				if err != nil {
					return err
				}
				if s.Tied {
					ties++
				}
				answers[i], choice[i] = s.Values, s.Index
			}
			for j, v := range answers[1] {
				score = max(score, math.Abs(answers[0][j]-v))
				scoreNoise = max(scoreNoise, math.Abs(answers[2][j]-v))
			}
			if choice[0] != choice[1] || choice[2] != choice[1] {
				changed++
			}
			for range row.Answers[0] {
				var ranks [3]int
				for i, v := range logits {
					r := v[at : at+vocab]
					ranks[i] = slices.Index(r, slices.Max(r))
				}
				if ranks[0] != ranks[1] {
					top++
				}
				if ranks[2] != ranks[1] {
					halfTop++
				}
				diff, noise := logitGap(logits, at, vocab, nil)
				worst, bound = max(worst, diff), max(bound, noise)
				if diff > noise {
					over++
				}
				if arm != "disabled" {
					x, y := logitGap(logits, at, vocab, sets)
					impact, impactNoise = max(impact, x), max(impactNoise, y)
					if x > y {
						overEffect++
					}
				}
				at += vocab
			}
		}
		fmt.Fprintf(out, "%s %d logit rows, max error %.8g vs %.8g (%d over), top changes %d vs %d, reader effect error %.8g vs %.8g (%d over), full answer error %.8g vs %.8g, %d/%d choices changed, %d ties\n", arm, at/vocab, worst, bound, over, top, halfTop, impact, impactNoise, overEffect, score, scoreNoise, changed, len(m.Rows), ties)
		if at != len(logits[0]) || over != 0 || overEffect != 0 || score > scoreNoise || top > halfTop || changed != 0 || ties != 0 {
			result = errors.Join(result, fmt.Errorf("xmemtransfer: %s downstream parity failed", arm))
		}
	}
	return result
}

func logitGap(logits [3][]float32, at, n int, sets []map[string][]float32) (float64, float64) {
	var diff, noise float64
	for i := at; i < at+n; i++ {
		a, b, c := float64(logits[0][i]), float64(logits[1][i]), float64(logits[2][i])
		if sets != nil {
			a -= float64(sets[0]["disabled.logits"][i])
			b -= float64(sets[1]["disabled.logits"][i])
			c -= float64(sets[2]["disabled.logits"][i])
		}
		diff = max(diff, math.Abs(a-b))
		noise = max(noise, math.Abs(c-b))
	}
	return diff, noise
}
