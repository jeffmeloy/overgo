//go:build modeltest

package latentvideo

import (
	"math"
	"testing"

	"overgo/internal/cuda/executor/attentiontest"
	"overgo/internal/roundoff"
	"overgo/internal/tensorstats"
)

type wanAttentionReplay struct {
	seen                    map[string]bool
	fit                     map[string]attentiontest.Loss
	profile                 map[int]attentiontest.KeyError
	choice                  int
	passed                  int
	uncond                  []attentiontest.Row
	actual, estimated, norm []float64
}

// TestWanCapturedAttentionReplay screens self-attention at block 15.
// The two fit workflows finish before either held-out capture is read.
// Guided error is a local sensitivity measure, not a denoised clip.
func TestWanCapturedAttentionReplay(t *testing.T) {
	r := wanAttentionReplay{seen: map[string]bool{}, fit: map[string]attentiontest.Loss{}, profile: map[int]attentiontest.KeyError{}}
	checkWanBlocks(t, &r)
	if len(r.seen) != 4 || len(r.fit) != 2 || r.choice < attentiontest.Global || len(r.uncond) != 0 {
		t.Fatal("need two complete fit and two disjoint held-out captures")
	}
	t.Logf("fit choice %s, strict improvements on %d/2 held-out captures, no runtime promotion", attentiontest.Names[r.choice], r.passed)
	const queries = 2 * 2 * 3 * 3
	if len(r.actual) != queries || len(r.estimated) != queries || len(r.norm) != queries {
		t.Fatal("expected two held-out workflows with two branches, three heads and three queries")
	}
	for i := range r.actual {
		total := r.actual[i] + r.estimated[i] + r.norm[i]
		if math.IsNaN(total) || math.IsInf(total, 0) {
			t.Fatalf("non-finite sensitivity on query %d", i)
		}
	}
	// An all-tied predictor has no defined rank. Report that result
	// alongside the measured ordering, with no acceptance threshold.
	for _, predictor := range []struct {
		name   string
		values []float64
	}{{"fit diagonal", r.estimated}, {"squared norm", r.norm}} {
		rank, defined := tensorstats.KendallTauB(r.actual, predictor.values)
		t.Logf("held-out query-weighted K score MSE vs %s: %d queries, tau-b %.4f, defined %t", predictor.name, queries, rank.Tau, defined)
	}
}

func (r *wanAttentionReplay) observe(t *testing.T, receipt wanBlockCaptureReceipt, branch, heads, tokens int, gain float64, q, k, v, device []float32) {
	name := receipt.Workflow
	fit := name == "t2v" || name == "inp"
	if r.seen[receipt.SHA256] || fit != (r.choice == 0) || (branch == 0) != (len(r.uncond) == 0) {
		t.Fatal("duplicate, incomplete or out-of-order capture")
	}
	const width = attentiontest.Width
	for _, data := range [][]float32{q, k, v, device} {
		if len(data) != heads*tokens*width {
			t.Fatalf("unexpected projected size %d", len(data))
		}
	}
	rows := []int{0, tokens / 2, tokens - 1}
	samples := make([]attentiontest.Row, 0, len(rows)*3)
	var diff, wideDiff, magnitude float64
	for _, h := range []int{0, heads / 2, heads - 1} {
		head := func(data []float32) []attentiontest.Vector {
			x := make([]attentiontest.Vector, tokens)
			for i := range x {
				copy(x[i][:], data[(i*heads+h)*width:])
			}
			return x
		}
		query, key := head(q), head(k)
		sample, estimate := attentiontest.Replay(query, key, head(v), rows, nil)
		selected := make([]attentiontest.Vector, len(rows))
		for i, row := range rows {
			selected[i] = query[row]
			at := (row*heads + h) * width
			for ch, x := range sample[i][attentiontest.Global].Output {
				wideDiff += math.Abs(x - float64(device[at+ch]))
				diff += math.Abs(estimate[i][ch] - float64(device[at+ch]))
				magnitude += math.Abs(x)
			}
		}
		e := attentiontest.Sensitivity(selected, key)
		profile := r.profile[h]
		if fit {
			// Equal weight per capture and branch, regardless of key count.
			for ch, x := range e.Diagonal {
				profile.Diagonal[ch] += x / 4
			}
			r.profile[h] = profile
		} else {
			for i, q := range selected {
				r.actual = append(r.actual, e.Measured[i])
				r.estimated = append(r.estimated, profile.Estimate(q))
				var squared float64
				for _, x := range q {
					squared += float64(x) * float64(x)
				}
				r.norm = append(r.norm, squared)
			}
		}
		samples = append(samples, sample...)
	}
	// Demand at least half the F32 significand bits of relative agreement
	// across the two summation orders, including Ada's FP22 partial sums.
	t.Logf("branch %d, %d keys, %d samples, replay vs device relative L1: FP32 %.6g, FP22 estimate %.6g", branch, tokens, len(samples), wideDiff/magnitude, diff/magnitude)
	if !(diff/magnitude <= math.Sqrt(roundoff.F32)) {
		t.Errorf("branch %d replay vs device relative L1 %g", branch, diff/magnitude)
	}
	if branch == 0 {
		r.uncond = samples
		return
	}
	r.seen[receipt.SHA256] = true
	var loss attentiontest.Loss
	for i := range samples {
		loss.Add(&r.uncond[i], &samples[i], gain)
	}
	var energy float64
	all := append(r.uncond, samples...)
	r.uncond = nil
	for i := range all {
		for _, x := range all[i][attentiontest.Exact].Output {
			energy += x * x
		}
	}
	for trial := attentiontest.Global; trial < attentiontest.Count; trial++ {
		var tv, overlap, rank, value float64
		for i := range all {
			s := &all[i][trial]
			if !s.Ranked || !(s.Variation >= 0 && s.Variation <= 1 && s.TopMass >= 0 && s.TopMass <= 1) {
				t.Fatalf("invalid probability comparison in row %d", i)
			}
			tv += s.Variation
			overlap += s.TopMass
			rank += s.Tau
			for ch, x := range s.ValueOnly {
				d := x - all[i][attentiontest.Exact].Output[ch]
				value += d * d
			}
		}
		if !(energy > 0 && loss.Output[trial] > 0 && loss.Guided[trial] > 0 && value > 0) || math.IsInf(energy+loss.Output[trial]+loss.Guided[trial]+value, 0) {
			t.Fatalf("invalid replay loss for %s", attentiontest.Names[trial])
		}
		n := float64(len(all))
		t.Logf("%s relative L2 %.6g, V alone %.6g, guided SSE %.6g, TV %.5g, top mass %.5g, tau-b %.5g", attentiontest.Names[trial], math.Sqrt(loss.Output[trial]/energy), math.Sqrt(value/energy), loss.Guided[trial], tv/n, overlap/n, rank/n)
	}
	if fit {
		r.fit[name] = loss
		if len(r.fit) == 2 {
			r.choice = attentiontest.Select(r.fit["t2v"], r.fit["inp"])
		}
	} else if loss.Improves(r.choice) {
		r.passed++
	}
	tiles := (tokens + attentiontest.Tile - 1) / attentiontest.Tile
	t.Logf("per head: storing F32 tile V scales adds %d B, tile centers another %d B, fitting K diagonal costs %d residual squares, applying it reads %d profile bytes per query and %d weighted terms", (tiles-1)*width*4, tiles*width*4, tokens*width, width*4, width)
}
