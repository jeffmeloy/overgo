//go:build modeltest

package inference

import (
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/model"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

const loopPicks = 32

type loopChoice struct {
	Target, Lower, Width int
}

type loopOffer struct {
	Drafts, Picks []tokenizer.TokenID
}

type loopTrial struct {
	Choice                         loopChoice
	Prompt                         []tokenizer.TokenID
	First                          tokenizer.TokenID
	Windows                        []loopOffer
	Prefill, Decode, Draft, Verify time.Duration
}

var recordLoopDrafts = flag.String("record-loop-drafts", "", "write a new lower-loop comparison to this file")

// Both schedules refer to the same weights. Each owns a different cache.
// The lower count conditions on the target's actual prefix, including the
// correction. Keep the state after reading that prefix even on a rejection.
func (c loopChoice) measure(t *testing.T, r *Runner, prompt []tokenizer.TokenID) loopTrial {
	ctx := t.Context()
	r.mu.Lock()
	defer r.mu.Unlock()
	read := func(count int) (heldRunner, *deviceKVCache) {
		h := testcheck.Must(heldForTest(r).withLoops(uint32(count), "per_loop"))(t)
		plan := testcheck.Must(h.decodeStepPlan(true, 0))(t)
		base, _, err := h.readDevicePromptLocked(ctx, plan, prompt, 0, loopPicks, nil, nil, false)
		testcheck.NoError(t, err)
		return h, base
	}
	start := time.Now()
	target, base := read(c.Target)
	defer func() { testcheck.NoError(t, base.Release()) }()
	trial := loopTrial{Choice: c, Prompt: prompt, First: base.Selected}
	var source strataDraftSource
	var lower, tail *deviceKVCache
	defer func() {
		testcheck.NoError(t, tail.Release())
		testcheck.NoError(t, lower.Release())
	}()
	if c.Lower > 0 {
		draft, past := read(c.Lower)
		lower = past
		source = func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
			guess := make([]tokenizer.TokenID, want)
			for i := range guess {
				prev, input := lower, ids[lower.Tokens:]
				if i > 0 {
					input = guess[i-1 : i]
					if tail != nil {
						prev = tail
					}
				}
				mode := deviceOutputGreedy
				if len(input) > 1 || prev.Selection.Pointer == 0 {
					mode = deviceOutputGreedySpan
				} else if prev.Selected != input[0] {
					testcheck.NoError(t, draft.forcePick(ctx, prev, input[0]))
				}
				next := testcheck.Must(draft.forwardDeviceCachedModeLocked(ctx, mode, input, prev, nil))(t)
				guess[i] = next.Selected
				if mode == deviceOutputGreedySpan {
					guess[i] = next.SpanSelected[len(input)-1]
				}
				if i == 0 {
					testcheck.NoError(t, lower.Release())
					lower = next
				} else {
					testcheck.NoError(t, tail.Release())
					tail = next
				}
			}
			return guess
		}
	}
	testcheck.NoError(t, target.cuda.ReleasePromptMemory(ctx))
	trial.Prefill = time.Since(start)
	ids := append(slices.Clone(prompt), trial.First)
	end := len(prompt) + loopPicks
	start = time.Now()
	for len(ids) < end {
		pending := ids[base.Tokens:]
		want := min(c.Width, end-len(ids)-1, q8InputSpanColumnsWindow-len(pending))
		var window loopOffer
		if want > 0 {
			before := time.Now()
			window.Drafts = source(ids, want)
			trial.Draft += time.Since(before)
		}
		before := time.Now()
		mode := deviceOutputGreedy
		if c.Width > 0 {
			mode = deviceOutputGreedySpan
		}
		span := testcheck.Must(target.forwardDeviceCachedModeLocked(ctx, mode, slices.Concat(pending, window.Drafts), base, nil))(t)
		if mode == deviceOutputGreedy {
			window.Picks = []tokenizer.TokenID{span.Selected}
		} else {
			window.Picks = slices.Clone(span.SpanSelected[len(pending)-1:])
		}
		trial.Verify += time.Since(before)
		old := len(ids)
		ids = loopWindow(ids, window.Drafts, func(i int) tokenizer.TokenID { return window.Picks[i] })
		// The last lower state consumed all guesses except the last.
		// It is valid even if that last guess alone was rejected.
		if tail != nil && len(ids) >= old+want {
			testcheck.NoError(t, lower.Release())
			lower, tail = tail, nil
		}
		if len(ids) == old+want+1 {
			testcheck.NoError(t, base.Release())
			base = span
		} else {
			// Recurrent loop layers have no within-span checkpoints.
			// Restore both prefix states. The next span consumes the
			// committed IDs since that boundary plus the correction.
			testcheck.NoError(t, span.Release())
			testcheck.NoError(t, tail.Release())
			tail = nil
		}
		trial.Windows = append(trial.Windows, window)
	}
	trial.Decode = time.Since(start)
	return trial
}

// Reconstruct every accepted prefix without consulting the decoder's
// decision or discarding any wrong output from the speed comparison.
func (run loopTrial) replay(t *testing.T) (ids []tokenizer.TokenID, offered, kept int) {
	ids = append(ids, run.First)
	pending := 1
	for _, w := range run.Windows {
		n := len(w.Drafts)
		if n != min(run.Choice.Width, loopPicks-len(ids)-1, q8InputSpanColumnsWindow-pending) || len(w.Picks) != n+1 {
			t.Fatal("wrong verify window", run.Choice, len(ids), pending, n)
		}
		offered += n
		for i, pick := range w.Picks {
			ids = append(ids, pick)
			if i == n {
				pending = 1
				break
			}
			if pick != w.Drafts[i] {
				pending += i + 1
				break
			}
			kept++
		}
	}
	if len(ids) != loopPicks || run.Prefill <= 0 || run.Verify <= 0 || run.Decode < run.Verify+run.Draft || (run.Choice.Width > 0) != (run.Draft > 0 && offered > 0) {
		t.Fatal("incomplete decode", run.Choice, len(ids), run.Decode)
	}
	return ids, offered, kept
}

type loopTotals struct {
	prefill, decode, draft, verify time.Duration
	offered, kept, wrong           int
}

// The published capture supplies the lower count's argmax on every
// target prefix. Only a contiguous run of matches counts as a draft.
// As in the live trial, the prompt's pick is made by the target.
func (x loopReference) accepted(t *testing.T, c loopChoice) (kept, offered int) {
	for _, p := range x.Prompts {
		target := p.Runs[c.Target-1]
		lower := p.Runs[c.Lower-1]
		f := lower.Forced[c.Target-1]
		if target.Loops != c.Target || f.Path != c.Target || lower.Loops != c.Lower || target.Cache != "per_loop" || lower.Cache != target.Cache || len(f.Argmax) != len(target.Greedy) {
			t.Fatal("unexpected greedy reference")
		}
		for i := 1; i < len(target.Greedy); i++ {
			n := min(c.Width, len(target.Greedy)-i-1)
			offered += n
			for range n {
				if f.Argmax[i] != target.Greedy[i] {
					break
				}
				kept++
				i++
			}
		}
	}
	return kept, offered
}

func (x loopReference) selfSpeculation(t *testing.T, q *model.VerifiedQuantization) {
	var enc *json.Encoder
	var dec *json.Decoder
	var r *Runner
	if *recordLoopDrafts != "" {
		start := time.Now()
		r = testcheck.Must(openNativeFixtureRunner(t, q.Path, OpenOptions{}))(t)
		defer func() { testcheck.NoError(t, r.Close()) }()
		t.Logf("load %v device %s", time.Since(start), testcheck.Must(r.DeviceUUID(t.Context()))(t))
		file := testcheck.Must(os.OpenFile(*recordLoopDrafts, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600))(t)
		defer func() { testcheck.NoError(t, file.Close()) }()
		enc = json.NewEncoder(file)
	} else {
		raw := testcheck.Must(os.ReadFile(filepath.Join(x.dir, "loop-drafts.jsonl")))(t)
		if artifact.SHA256Hex(raw) != "450e25b7591b90d623b9fd2402b4b9b46bd7bb8461ededb548634d611ccf48a1" {
			t.Fatal("changed loop draft capture")
		}
		dec = json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
	}
	run := func(c loopChoice, prompt []tokenizer.TokenID, totals *loopTotals) []tokenizer.TokenID {
		var row loopTrial
		if enc != nil {
			row = c.measure(t, r, prompt)
			testcheck.NoError(t, enc.Encode(row))
		} else {
			testcheck.NoError(t, dec.Decode(&row))
		}
		if row.Choice != c || !slices.Equal(prompt, row.Prompt) {
			t.Fatal("wrong schedule or prompt", c)
		}
		ids, offered, kept := row.replay(t)
		totals.offered += offered
		totals.kept += kept
		totals.decode += row.Decode
		totals.prefill += row.Prefill
		totals.draft += row.Draft
		totals.verify += row.Verify
		return ids
	}
	t.Logf("model %s prompts %s", q.SHA256, x.Model)
	var choices []loopChoice
	var dev [][]tokenizer.TokenID
	for _, p := range x.Prompts {
		dev = append(dev, dtype.ConvertSlice[tokenizer.TokenID](p.IDs))
	}
	for target := 2; target <= 4; target++ {
		var plain loopTotals
		var baseline [][]tokenizer.TokenID
		for _, prompt := range dev {
			baseline = append(baseline, run(loopChoice{Target: target}, prompt, &plain))
		}
		var best loopChoice
		var fastest time.Duration
		for lower := 1; lower < target; lower++ {
			for width := 1; width < q8InputSpanColumnsWindow; width++ {
				c := loopChoice{target, lower, width}
				kept, offered := x.accepted(t, c)
				var cost loopTotals
				for i, prompt := range dev {
					if !slices.Equal(run(c, prompt, &cost), baseline[i]) {
						cost.wrong++
					}
				}
				t.Logf("development %+v BF16 %d/%d Q8_0 %d/%d wrong %d prefill %v draft %v verify %v decode %v plain %v", c, kept, offered, cost.kept, cost.offered, cost.wrong, cost.prefill, cost.draft, cost.verify, cost.decode, plain.decode)
				if cost.wrong == 0 && (fastest == 0 || cost.decode < fastest) {
					best, fastest = c, cost.decode
				}
			}
		}
		if fastest == 0 {
			t.Logf("target %d has no exact draft", target)
			continue
		}
		choices = append(choices, best)
	}
	// No comparison passage enters the choice above.
	set := testcheck.Must(dataset.LossyPassages())(t)
	reader := testcheck.Must(OpenPromptReader(q.Path, nil))(t)
	defer func() { testcheck.NoError(t, reader.Close()) }()
	var prompts [][]tokenizer.TokenID
	for _, p := range set.Passages {
		ids := testcheck.Must(reader.GenerationTokens(p.Text, false))(t)
		prefix := ids[:len(ids)/2]
		if len(prefix) == 0 || slices.ContainsFunc(dev, func(d []tokenizer.TokenID) bool { return slices.Equal(d, prefix) }) {
			t.Fatal("empty or repeated comparison prompt")
		}
		prompts = append(prompts, prefix)
	}
	t.Logf("comparison %s prompts %d decode tokens per arm and round %d", set.Split, len(prompts), len(prompts)*(loopPicks-1))
	if dec != nil && (len(prompts) != 7 || !slices.Equal(choices, []loopChoice{{2, 1, 2}, {3, 2, 1}, {4, 1, 2}})) {
		t.Fatal("different comparison set or development choices", len(prompts), choices)
	}
	for iChoice, choice := range choices {
		wins, wrong := 0, 0
		reference := make([][]tokenizer.TokenID, len(prompts))
		for round := range 5 {
			var totals [2]loopTotals
			for i, prompt := range prompts {
				var ids [2][]tokenizer.TokenID
				for j := range ids {
					arm := (round + i + j) % 2
					c := choice
					if arm == 0 {
						c = loopChoice{Target: choice.Target}
					}
					ids[arm] = run(c, prompt, &totals[arm])
				}
				if round == 0 {
					reference[i] = ids[0]
				}
				if !slices.Equal(reference[i], ids[0]) || !slices.Equal(ids[0], ids[1]) {
					totals[1].wrong++
				}
			}
			a, b := totals[0], totals[1]
			wrong += b.wrong
			if b.wrong == 0 && b.decode < a.decode {
				wins++
			}
			t.Logf("%+v round %d prefill %v/%v decode %v/%v ratio %.4f kept %d/%d wrong %d", choice, round+1, a.prefill, b.prefill, a.decode, b.decode, float64(a.decode)/float64(b.decode), b.kept, b.offered, b.wrong)
		}
		t.Logf("%+v wins %d/5 qualified %t", choice, wins, wins == 5)
		if dec != nil && (wrong != 0 || wins != [3]int{0, 0, 3}[iChoice]) {
			t.Fatal("changed paired result", choice, wins, wrong)
		}
	}
	if dec != nil {
		if dec.Decode(new(loopTrial)) != io.EOF {
			t.Fatal("trailing trial")
		}
	} else {
		t.Logf("peak device %d host %d bytes", testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
	}
}
