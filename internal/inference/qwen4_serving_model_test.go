//go:build modeltest

package inference

import (
	"context"
	"errors"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func qwen4ServingShard(t *testing.T) string {
	t.Helper()
	const name = "Qwen4-35B-A3B"
	pin := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t)
	return pin.Paths()[0]
}

// TestQwen4ExpertPlacementPreservesBothModels reads the same forced
// histories at the load's placement. A full card needs no expert tier.
// With a constrained budget the next load ranks its experts from a
// separate development continuation, never from the comparison prompts.
func TestQwen4ExpertPlacementPreservesBothModels(t *testing.T) {
	// Serial: each load occupies most of the card.
	ctx := t.Context()
	histories, q8 := qwen4ReferencePaths(t)
	flash := testcheck.Must(dataroot.Resolve())(t).ResolveModelPath(strataRoundModel)
	requireFlashNext(t, flash)
	for _, m := range []struct{ name, path string }{{"Qwen4", qwen4ServingShard(t)}, {"FlashNext", flash}} {
		t.Run(m.name, func(t *testing.T) {
			profile := filepath.Join(t.TempDir(), "development.strp")
			var baseline [3][]tokenizer.TokenID
			var long []tokenizer.TokenID
			load := func(ranked bool) bool {
				t.Helper()
				opts := OpenOptions{HoldExperts: true}
				if ranked {
					opts.ExpertProfile = profile
				}
				start := time.Now()
				r := testcheck.Must(openFixtureRunnerWithOptions(t, m.path, opts))(t)
				defer func() { testcheck.NoError(t, r.Close()) }()
				loaded := time.Since(start)
				h := heldForTest(r)
				testcheck.NoError(t, r.ServeProjections(ctx, h.realizedProjections()))
				read := func() devicestats.ExpertPlacement {
					t.Helper()
					mem := testcheck.Must(r.DeviceMemory(ctx))(t)
					if mem.Experts == nil {
						if !r.hasPreloadedWeights() || h.rawWeights.HasExpertResidency() || ranked || m.name == "FlashNext" {
							t.Fatal("missing expert tier")
						}
						return devicestats.ExpertPlacement{}
					}
					a := *mem.Experts
					if a.CardExperts == 0 || a.LoadCardExperts == 0 || a.HostExperts == 0 || a.Routes < a.CardRoutes {
						t.Fatal("invalid placement", a)
					}
					return a
				}
				before := read()
				t.Logf("ranked %t load-time %v context %d residency %s tier %+v", ranked, loaded, r.Spec().ContextLength, r.RealizedResidency(), before)
				measure := func(prompt, forced []tokenizer.TokenID) []tokenizer.TokenID {
					t.Helper()
					pre := testcheck.Must(r.DeviceExecutionStats())(t)
					pass := testcheck.Must(r.MeasurePass(ctx, prompt, forced))(t)
					post := testcheck.Must(r.DeviceExecutionStats())(t)
					metrics := testcheck.Must(h.cuda.Metrics(ctx))(t)
					after := read()
					var products []string
					for _, key := range pass.Executed.Keys {
						if key.Op == tensor.OpMoE {
							products = append(products, key.Name)
						}
					}
					if len(pass.Selected) != len(forced)+1 || pass.Decode <= 0 || pass.FirstOutput <= 0 || pass.PeakDeviceBytes == 0 || len(products) == 0 {
						t.Fatal("unmeasured request", len(pass.Selected), pass.Decode, pass.FirstOutput, pass.PeakDeviceBytes, products)
					}
					routes, hits := after.Routes-before.Routes, after.CardRoutes-before.CardRoutes
					if hits > routes || after.LoadCardExperts != before.LoadCardExperts || after.HostExperts != 0 && routes == 0 {
						t.Fatal("invalid routing census", before, after)
					}
					t.Logf("prompt %d forced %d picks %x first-output %v throughput %.2f peak-device-memory %d card %d misses %d/%d H2D %d D2H %d prefetch %d graphs %d captures %d updates %d products %v", len(prompt), len(forced), strataTokensDigest(t, pass.Selected), pass.FirstOutput, float64(len(forced))/pass.Decode.Seconds(), pass.PeakDeviceBytes, after.CardExperts, routes-hits, routes, post.HostToDeviceBytes-pre.HostToDeviceBytes, post.DeviceToHostBytes-pre.DeviceToHostBytes, metrics.PrefetchedExperts, post.GraphLaunches-pre.GraphLaunches, post.GraphInstantiations-pre.GraphInstantiations, post.GraphUpdates-pre.GraphUpdates, products)
					before = after
					return pass.Selected
				}
				// The longest English continuation and an independently
				// tokenized word list cover decode and long prompt reads.
				dev := histories[6]
				development := measure(dev.Prompt, dev.Tokens[:len(dev.Tokens)-1])
				if m.name == "Qwen4" {
					checkQwen4PlacementPicks(t, dev, q8[6], development, before.HostExperts != 0)
				}
				if before.HostExperts != 0 && !ranked && m.name == "Qwen4" {
					p := testcheck.Must(r.ExpertProfile(ctx))(t)
					if p.Routed == 0 || p.Routed > len(p.Pairs) {
						t.Fatal("empty route profile", p.Routed)
					}
					t.Logf("profile %d of %d pairs", p.Routed, len(p.Pairs))
					testcheck.NoError(t, p.Write(profile))
				}
				if long == nil {
					text, _ := flashNextPrompt(t, r, 4096)
					long = testcheck.Must(r.TokenizeSamplingText(text))(t)
				}
				control := histories[0]
				forced := control.Tokens[:len(control.Tokens)-1]
				short := measure(control.Prompt, forced)
				extended := measure(long, forced)
				for i, picks := range [][]tokenizer.TokenID{development, short, extended} {
					if !ranked {
						baseline[i] = picks
					} else if !slices.Equal(picks, baseline[i]) {
						t.Errorf("placement changed fixed picks %v to %v", baseline[i], picks)
					}
				}
				if m.name == "Qwen4" && !slices.Equal(short, control.Tokens) {
					t.Errorf("lost Qwen4 development path %v, want %v", short, control.Tokens)
				}
				// After the long prompt has displaced experts, the same
				// forced control must still return the same picks.
				if again := measure(control.Prompt, forced); !slices.Equal(again, short) {
					t.Errorf("changed after long read: %v, want %v", again, short)
				}
				return before.HostExperts != 0
			}
			if load(false) && m.name == "Qwen4" {
				load(true)
			}
		})
	}
}

// checkQwen4PlacementPicks separates routing changes from arithmetic.
// On the same 32 GiB load, interleaving the direct and grouped products
// twice each restored all 78 original picks with direct products. Grouped
// prefill stopped at position seven. Later positions are conditional only.
func checkQwen4PlacementPicks(t *testing.T, dev qwen4History, q8 qwen4Prediction, picks []tokenizer.TokenID, grouped bool) {
	t.Helper()
	want := slices.Clone(dev.Tokens)
	if grouped {
		want[7], want[42], want[55], want[57], want[63] = 248046, 7172, 5187, 13643, 975
	}
	var parent, quantized int
	for i, pick := range picks {
		if pick == dev.Parent[i] {
			parent++
		}
		if pick == q8.IDs[i] {
			quantized++
		}
		if pick != want[i] {
			t.Errorf("position %d grouped %t: got %d, want %d, parent %d, Q8 %d (lead %g)", i, grouped, pick, want[i], dev.Parent[i], q8.IDs[i], q8.Margins[i])
		}
	}
	t.Logf("identical histories: parent %d/%d Q8 %d/%d", parent, len(picks), quantized, len(picks))
}

// TestQwen4DraftAndRollbackMatchOrdinaryDecode checks a single attached
// head. Pair each request with the same tokens, seed and placement, then
// read on from a cache that has rejected at least one proposed token.
func TestQwen4DraftAndRollbackMatchOrdinaryDecode(t *testing.T) {
	// Serial: the attached and plain decodes share the runner.
	path := qwen4ServingShard(t)
	r := testcheck.Must(openFixtureRunnerWithOptions(t, path, OpenOptions{Draft: path, HoldExperts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	h := heldForTest(r)
	if h.hyperDraft == nil || h.hyperDraft.file != nil || len(h.hyperDraft.weights.Tensors()) != 30 || r.SpeculativeDraftTokens() != 1 || r.Spec().NGram == nil {
		t.Fatal("missing verified embedded head or n-gram table")
	}
	histories, _ := qwen4ReferencePaths(t)
	c := histories[6]
	ctx := t.Context()
	clearCache := func() {
		t.Helper()
		_, err := h.yieldPromptCaches(ctx, nil)
		testcheck.NoError(t, err)
	}
	type result struct {
		ids                        []tokenizer.TokenID
		cached, proposed, accepted int
	}
	run := func(prompt []tokenizer.TokenID, limit int, draft, sample, cache bool, cancelAt int) result {
		t.Helper()
		config := sampling.Config{Seed: 42}
		if sample {
			config.Temperature = .7
			config.TopK = 20
			config.TopP = .9
		}
		var out result
		opts := modelapi.GenerateOptions{PromptTokenIDs: prompt, PlainDecode: !draft, SpeculativeDecode: draft, CachePrompt: cache, DeviceGreedy: !sample, MaxNewTokens: limit, Sampler: testcheck.Must(sampling.New(config))(t)}
		request, cancel := context.WithCancel(ctx)
		defer cancel()
		opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) { out.cached = p.Cached }
		opts.OnDraftSpan = func(n, accepted int) {
			if !draft || n != 1 || accepted < 0 || accepted > n {
				t.Fatalf("invalid span %d/%d, draft %t", accepted, n, draft)
			}
			out.proposed += n
			out.accepted += accepted
		}
		var first time.Time
		var emitted []tokenizer.TokenID
		opts.OnToken = func(e modelapi.TokenEvent) error {
			if len(emitted) == 0 {
				first = time.Now()
			}
			emitted = append(emitted, e.ID)
			if len(emitted) == cancelAt {
				cancel()
			}
			return nil
		}
		pre := testcheck.Must(r.DeviceExecutionStats())(t)
		start := time.Now()
		ids, _, err := r.Generate(request, "", opts)
		end := time.Now()
		if cancelAt != 0 {
			if !errors.Is(err, context.Canceled) || len(emitted) != cancelAt {
				t.Fatalf("cancellation at %d emitted %d, err %v", cancelAt, len(emitted), err)
			}
		} else {
			testcheck.NoError(t, err)
		}
		if len(emitted) == 0 || !slices.Equal(ids, slices.Concat(prompt, emitted)) || draft && limit > 2 && cancelAt == 0 && out.proposed == 0 {
			t.Fatalf("invalid emissions %v, received %d ids, %d proposals", emitted, len(ids), out.proposed)
		}
		out.ids = emitted
		post := testcheck.Must(r.DeviceExecutionStats())(t)
		t.Logf("draft %t sampled %t prompt %d reused %d generated %d hash %x accepted %d/%d first-output %v throughput %.2f peak-device-memory %d graphs %d captures %d", draft, sample, len(prompt), out.cached, len(emitted), strataTokensDigest(t, emitted), out.accepted, out.proposed, first.Sub(start), float64(len(emitted)-1)/end.Sub(first).Seconds(), testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, post.GraphLaunches-pre.GraphLaunches, post.GraphInstantiations-pre.GraphInstantiations)
		return out
	}
	// Alternate the order, including a sampled request so rejections
	// must advance the random stream exactly once per emitted token.
	for _, sample := range []bool{false, true} {
		var plain, with result
		for _, draft := range []bool{sample, !sample} {
			clearCache()
			got := run(c.Prompt, 32, draft, sample, false, 0)
			if draft {
				with = got
			} else {
				plain = got
			}
		}
		if !slices.Equal(plain.ids, with.ids) || !sample && !slices.Equal(plain.ids, c.Tokens[:32]) {
			t.Errorf("sampled %t plain %v drafted %v", sample, plain.ids, with.ids)
		}
	}
	clearCache()
	first := run(c.Prompt, 32, true, true, true, 0)
	if first.proposed == first.accepted {
		t.Fatal("no proposal was rolled back")
	}
	prefix := slices.Concat(c.Prompt, first.ids)
	reused := run(prefix, 8, true, false, true, 0)
	clearCache()
	fresh := run(prefix, 8, false, false, false, 0)
	if reused.cached == 0 || !slices.Equal(reused.ids, fresh.ids) {
		t.Errorf("cache after rejection reused %d tokens, got %v, fresh %v", reused.cached, reused.ids, fresh.ids)
	}
	// Two stops inside and at the end of the first accepted span.
	for _, sample := range []bool{false, true} {
		for _, at := range []int{2, 3} {
			clearCache()
			canceled := run(c.Prompt, 32, true, sample, true, at)
			want := c.Tokens
			if sample {
				want = first.ids
			}
			if !slices.Equal(canceled.ids, want[:at]) {
				t.Fatalf("changed prefix before cancellation at %d: %v", at, canceled.ids)
			}
		}
	}
	again := run(c.Prompt, 16, true, false, true, 0)
	if !slices.Equal(again.ids, c.Tokens[:16]) {
		t.Errorf("post-cancellation tokens %v", again.ids)
	}
	clearCache()
	checkQwen4RejectedState(t, r, c)
}

// checkQwen4RejectedState changes just the rejected token and compares
// every retained tensor. Use F32 storage to make all layers readable.
func checkQwen4RejectedState(t *testing.T, r *Runner, c qwen4History) {
	t.Helper()
	ctx := t.Context()
	saved := testcheck.Must(r.Projections())(t)
	defer func() { testcheck.NoError(t, r.ServeProjections(context.WithoutCancel(ctx), saved)) }()
	testcheck.NoError(t, r.ServeProjections(ctx, ExactProjections))
	h := testcheck.Must(r.lockOpen())(t)
	defer r.mu.Unlock()
	read := func(rejected tokenizer.TokenID) *KVCache {
		t.Helper()
		base := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputGreedySpan, c.Prompt, nil, nil))(t)
		defer func() { testcheck.NoError(t, base.Release(ctx)) }()
		span := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputGreedySpan, []tokenizer.TokenID{c.Tokens[0], rejected}, base, nil, 1))(t)
		defer func() { testcheck.NoError(t, span.Release(ctx)) }()
		if span.SpanSelected[0] == rejected {
			t.Fatal("expected a wrong proposal")
		}
		testcheck.NoError(t, h.commitSpanCheckpoint(ctx, span, base, c.Tokens[:1]))
		if int(span.Tokens) != len(c.Prompt)+1 || span.Position != span.Tokens || len(span.ngramHistory) == 0 {
			t.Fatal("changed token boundary or missing lexical history")
		}
		got := testcheck.Must(h.downloadDeviceCache(ctx, span))(t)
		history := got.Layers[r.spec.NGram.Layer].States[model.CacheStateNGramHistory].Value.Data
		if !slices.Equal(history, span.ngramHistory) {
			t.Fatal("host lexical history differs from committed device state")
		}
		return got
	}
	a, b := read(c.Prompt[0]), read(c.Prompt[1])
	if c.Prompt[0] == c.Prompt[1] || len(a.Layers) != int(r.spec.BlockCount) || !reflect.DeepEqual(a, b) {
		t.Fatal("rejected token altered committed recurrent, n-gram or attention state")
	}
}
