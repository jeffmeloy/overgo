//go:build modeltest

package inference

import (
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/gguf"
	"overgo/internal/jsonfile"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/parity"
	"overgo/internal/strictjson"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The offline observer's card and repeated card blobs are indexed by the
// corresponding pinned host blob. Never calibrate against the served output.
type loopCalibration struct {
	Host     string                                   `json:"host_index_sha256"`
	Revision string                                   `json:"revision"`
	Build    string                                   `json:"observer_sha256"`
	Hardware string                                   `json:"hardware"`
	Stages   map[string]struct{ Card, Repeat string } `json:"stages"`
}

type loopReference struct {
	parity.LoopCapture
	dir    string
	bounds map[string]parity.Bound
}

func (x *loopReference) load(t *testing.T, sha string, n int) []float32 {
	t.Helper()
	if !artifact.ValidHexDigest(sha) {
		t.Fatalf("invalid reference digest %q", sha)
	}
	return testcheck.Must((parity.Tensor{Sha256: sha, Shape: []int{n}}).Load(x.dir, sha+".f32"))(t)
}

func readLoopReference(t *testing.T, roots dataroot.Roots, pin model.Recipe, source string) loopReference {
	t.Helper()
	data := testcheck.Must(os.ReadFile("../parity/testdata/dory2.json"))(t)
	if artifact.SHA256Hex(data) != parity.LoopCaptureSHA256 {
		t.Fatal("loop reference index changed")
	}
	x := loopReference{dir: roots.References("dory2-c7a20095")}
	testcheck.NoError(t, strictjson.DecodeBytes(data, &x.LoopCapture))
	if pin.Loop == nil || x.Model != source || x.Revision != pin.Loop.Loader.Revision || !maps.Equal(x.Build, pin.Loop.Loader.Build) {
		t.Fatal("BF16 reference model or loader differs")
	}
	var card loopCalibration
	const path = "../parity/testdata/dory2_card.json"
	testcheck.NoError(t, jsonfile.DecodeStrict(path, &card))
	if card.Host != parity.LoopCaptureSHA256 || card.Revision != x.Revision || !artifact.ValidHexDigest(card.Build) || card.Build == x.Observer || card.Hardware == "" || card.Hardware == "host" {
		t.Fatal("card calibration is not bound to the pinned reference")
	}
	t.Logf("reference observer %s on %s", card.Build, card.Hardware)
	x.bounds = make(map[string]parity.Bound)
	s := pin.Spec()
	for _, p := range x.Prompts {
		for _, r := range p.Runs {
			if r.Cache == "last_loop" && r.Loops == 1 {
				continue
			}
			calibrate := func(sha string, n int) {
				if _, ok := x.bounds[sha]; ok {
					return
				}
				pair, ok := card.Stages[sha]
				if !ok {
					t.Fatalf("no calibration for %s", sha)
				}
				bound, repeat, err := parity.Calibrate(x.load(t, pair.Card, n), x.load(t, sha, n), x.load(t, pair.Repeat, n))
				testcheck.NoError(t, err)
				if !repeat {
					t.Fatalf("reference card repeat changed for %s", sha)
				}
				x.bounds[sha] = bound
			}
			for _, sha := range slices.Concat([]string{r.Input, r.Output, r.Block}, r.State) {
				calibrate(sha, len(p.IDs)*int(s.EmbeddingLength))
			}
			for _, path := range r.Forced {
				calibrate(path.SHA, x.Tokens*int(s.VocabularySize))
			}
		}
	}
	return x
}

// Both learned matrices take BF16 operands. With those inputs fixed,
// each product is exact in F32. The final dot and bias round at most
// width+1 times per implementation. Compute its absolute term sum from
// the file, before serving. A different BF16 activation gets no extra
// allowance for crossing a rounding boundary.
func conditioningBounds(t *testing.T, r *Runner, count int) []parity.Bound {
	t.Helper()
	w := r.weights.Loop
	read := func(info gguf.TensorInfo) []float32 {
		return testcheck.Must(model.LoadHostTensor(t.Context(), r.file, info))(t).Data
	}
	up, ub, down, db := read(w.CondUp), read(w.CondUpBias), read(w.CondDown), read(w.CondDownBias)
	width := int(r.spec.Loop.ConditioningWidth)
	bounds := make([]parity.Bound, count)
	for pass := range count {
		features := r.spec.Loop.ConditionFeatures(uint32(pass), uint32(count))
		dtype.RoundBF16Slice(features)
		hidden := make([]float32, width)
		for i, bias := range ub {
			z := float64(bias)
			for j, v := range features {
				z += float64(v) * float64(up[i*len(features)+j])
			}
			hidden[i] = dtype.RoundBF16(float32(z / (1 + math.Exp(-z))))
		}
		var magnitude float64
		for i, bias := range db {
			sum := math.Abs(float64(bias))
			for j, v := range hidden {
				sum += math.Abs(float64(v) * float64(down[i*width+j]))
			}
			magnitude = max(magnitude, sum)
		}
		bounds[pass] = parity.Bound{Rounding: &parity.Roundings{F32: 2 * (width + 1), Magnitude: magnitude}}
	}
	return bounds
}

func (x loopReference) compare(t *testing.T, name, digest string, got []float32, bound parity.Bound) []float32 {
	t.Helper()
	want := x.load(t, digest, len(got))
	if bound.Rounding == nil && bound.CardHost == nil {
		t.Fatalf("%s has no reference bound", name)
	}
	comparison := parity.StageComparison{Name: name, Bound: bound}
	testcheck.NoError(t, comparison.Add(want, got))
	if comparison.Outside > 0 {
		t.Errorf("%s %s", name, comparison)
	} else {
		t.Logf("%s %s", name, comparison)
	}
	return want
}

func (x loopReference) checkPrompt(t *testing.T, h heldRunner, p parity.LoopPrompt, index int, bounds []parity.Bound, measured []tokenizer.TokenID, reading *loopReading) {
	r := h.Runner
	ctx := t.Context()
	run := p.Runs[index]
	ids := testcheck.Must(r.TokenizeText(p.Prompt, true, p.Name == "second_turn"))(t)
	if !slices.EqualFunc(ids, p.IDs, func(id tokenizer.TokenID, n uint32) bool { return uint32(id) == n }) {
		t.Fatalf("prompt tokens %v, reference %v", ids, p.IDs)
	}
	var base *deviceKVCache
	defer func() {
		if base != nil {
			testcheck.NoError(t, base.Release())
		}
	}()
	taps := make([][]float32, 3+2*run.Loops)
	for chunk := range slices.Chunk(ids, x.Chunk) {
		var rows [][]float32
		plan := deviceOutputPlan{mode: deviceOutputLogits, tapRows: &rows}
		next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{{Tokens: chunk, Past: base, Reserve: uint32(len(ids) + x.Tokens)}}, plan))(t)
		if base != nil {
			testcheck.NoError(t, base.Release())
		}
		base = next[0]
		if len(rows) != len(taps) {
			t.Fatalf("got %d recorder taps, want %d", len(rows), len(taps))
		}
		for i, row := range rows {
			if i >= 3 && i < 3+run.Loops && taps[i] != nil {
				if !slices.Equal(row, taps[i]) {
					t.Fatalf("conditioning changed across chunks at pass %d", i-2)
				}
				continue
			}
			taps[i] = append(taps[i], row...)
		}
	}
	if reading != nil {
		reading.memory(t, h, base)
	}
	if bounds != nil {
		for pass, sha := range run.Conditioning {
			x.compare(t, fmt.Sprintf("condition/%d", pass+1), sha, taps[3+pass], bounds[pass])
		}
		for i, sha := range []string{run.Input, run.Output, run.Block} {
			x.compare(t, []string{"gdp_input", "gdp_output", "input_block"}[i], sha, taps[i], x.bounds[sha])
		}
		for pass, sha := range run.State {
			x.compare(t, fmt.Sprintf("state/%d", pass+1), sha, taps[3+run.Loops+pass], x.bounds[sha])
		}

	}
	// All counts' greedy histories, sharing the prompt and each distinct
	// teacher-forced prefix. A chosen final token has no following logit row.
	width := r.VocabularyLen()
	type prefix struct {
		parent int
		token  tokenizer.TokenID
	}
	caches := []*deviceKVCache{base}
	defer func() {
		for _, c := range caches[1:] {
			testcheck.NoError(t, c.Release())
		}
	}()
	children := make(map[prefix]int)
	for j, f := range run.Forced {
		path := p.Runs[j]
		if path.Loops != f.Path || path.Cache != "per_loop" {
			t.Fatal("replay path differs from captured continuation")
		}
		got := make([]float32, 0, width*x.Tokens)
		at := 0
		for i := range x.Tokens {
			if i != 0 {
				k := prefix{at, tokenizer.TokenID(path.Greedy[i-1])}
				if _, ok := children[k]; !ok {
					c := testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, []tokenizer.TokenID{k.token}, caches[at], nil))(t)
					children[k] = len(caches)
					caches = append(caches, c)
				}
				at = children[k]
			}
			got = append(got, caches[at].Logits...)
		}
		if reading != nil {
			reading.observe(t, p.Name, j, path, width, got)
		}
		if bounds == nil {
			continue
		}
		bound := x.bounds[f.SHA]
		want := x.compare(t, fmt.Sprintf("logits/path-%d", f.Path), f.SHA, got, bound)
		var logitBound float64
		if bound.CardHost != nil {
			logitBound = testcheck.Must(bound.Limit())(t)
		}
		matched, required := 0, 0
		for i, id := range f.Argmax {
			a, b := want[i*width:][:width], got[i*width:][:width]
			if slices.Index(a, slices.Max(a)) != id {
				t.Fatal("reference argmax changed")
			}
			pick := slices.Index(b, slices.Max(b))
			if pick == id {
				matched++
			}
			if lead := greedyLead(a, id); bound.CardHost != nil && lead > 2*logitBound {
				required++
				if pick != id {
					t.Errorf("path %d row %d chose %d, want %d with lead %g", f.Path, i, pick, id, lead)
				}
				if measured != nil && path.Loops == run.Loops && int(measured[i]) != id {
					t.Errorf("served greedy step %d chose %d, want %d with lead %g", i, measured[i], id, lead)
				}
			}
		}
		t.Logf("path %d top-1 %d/%d required %d", f.Path, matched, x.Tokens, required)
	}
}

type passageRows struct {
	ids    []tokenizer.TokenID
	logits []float32
}

func describePassages(t *testing.T, r *Runner, set dataset.LossySet, baseline []passageRows, repeat bool) {
	t.Helper()
	byKind := make(map[string]*LossyDelta)
	for i, p := range set.Passages {
		ids := testcheck.Must(r.TokenizeText(p.Text, true, false))(t)
		if repeat {
			baseline[i] = passageRows{ids, testcheck.Must(r.TeacherLogits(t.Context(), ids))(t)}
		} else if !slices.Equal(baseline[i].ids, ids) {
			t.Fatalf("%s tokens changed", p.Digest)
		}
		rows := testcheck.Must(r.TeacherLogits(t.Context(), ids))(t)
		if repeat && !slices.EqualFunc(baseline[i].logits, rows, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Fatalf("%s BF16 repeat changed", p.Digest)
		}
		if byKind[p.Kind] == nil {
			byKind[p.Kind] = new(LossyDelta)
		}
		testcheck.NoError(t, byKind[p.Kind].Observe(p.Digest, ids[1:], r.VocabularyLen(), baseline[i].logits, rows))
		if !repeat {
			baseline[i] = passageRows{}
		}
	}
	for _, kind := range slices.Sorted(maps.Keys(byKind)) {
		d := byKind[kind]
		t.Logf("%s KL(BF16||other) %.9g nats top-1 %d/%d first greedy difference %+v", kind, d.MeanKL, d.Agreed, d.Positions, d.FirstDifference)
	}
}

func TestDoryMatchesItsReference(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	pin := testcheck.Must(model.OpenPinnedRecipe("dory2", roots.ResolveModelPath("NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF")))(t)
	q := testcheck.Must(pin.VerifyQuantization(ctx, roots.Models))(t)
	x := readLoopReference(t, roots, pin, q.SourceSHA256)
	t.Run("self-speculation", func(t *testing.T) { x.selfSpeculation(t, q) })
	t.Run("loops", func(t *testing.T) {
		x.requests(t, pin.Paths()[0], q.Path)
	})
	set := testcheck.Must(dataset.LossyPassages())(t)
	t.Logf("BF16 %s Q8_0 %s passages %s split %s", x.Model, q.SHA256, set.Source, set.Split)
	baseline := make(map[uint32][]passageRows)
	var vocab artifact.ID
	// One load of each file. Drop the serving caches between counts so the
	// scheduled graph and the measured peak belong to this count alone.
	for arm, path := range []string{pin.Paths()[0], q.Path} {
		t.Run([]string{"BF16", "Q8_0"}[arm], func(t *testing.T) {
			start := time.Now()
			r := testcheck.Must(openNativeFixtureRunner(t, path, OpenOptions{}))(t)
			load := time.Since(start)
			defer func() { testcheck.NoError(t, r.Close()) }()
			if arm == 0 {
				vocab = testcheck.Must(r.TokenizerID())(t)
			} else if vocab != testcheck.Must(r.TokenizerID())(t) {
				t.Fatal("tokenizer differs")
			}
			original := r.program.Model
			for j, count := range pin.Loop.Counts {
				t.Run(fmt.Sprint(count), func(t *testing.T) {
					r.program.Model = testcheck.Must(original.WithLoopCount(count))(t)
					h := heldForTest(r)
					testcheck.NoError(t, r.ServeProjections(t.Context(), h.realizedProjections()))
					r.promptChunkTokens = x.Chunk
					var bounds []parity.Bound
					if arm == 0 {
						bounds = conditioningBounds(t, r, int(count))
					}
					p := x.Prompts[1]
					ids := testcheck.Must(r.TokenizeText(p.Prompt, true, false))(t)
					forced := make([]tokenizer.TokenID, x.Tokens-1)
					for i := range forced {
						forced[i] = tokenizer.TokenID(p.Runs[j].Greedy[i])
					}
					pass := testcheck.Must(r.MeasurePass(t.Context(), ids, forced))(t)
					if pass.Decode <= 0 || pass.PeakDeviceBytes == 0 || len(pass.Selected) != x.Tokens {
						t.Fatal("incomplete serving measurement")
					}
					t.Logf("shared load %s peak-device-memory %d bytes decode %d tokens in %s (%.3f tokens/s)", load, pass.PeakDeviceBytes, len(forced), pass.Decode, float64(len(forced))/pass.Decode.Seconds())
					if arm == 0 {
						for _, prompt := range x.Prompts {
							if run := prompt.Runs[j]; run.Loops != int(count) || run.Cache != pin.Loop.KVCacheMode {
								t.Fatal("reference count or cache mode differs")
							}
							var measured []tokenizer.TokenID
							if prompt.Name == p.Name {
								measured = pass.Selected
							}
							t.Run(prompt.Name, func(t *testing.T) { x.checkPrompt(t, h, prompt, j, bounds, measured, nil) })
						}
						baseline[count] = make([]passageRows, len(set.Passages))
					}
					if len(baseline[count]) != len(set.Passages) {
						t.Fatal("missing BF16 baseline")
					}
					describePassages(t, r, set, baseline[count], arm == 0)
				})
			}
		})
	}
}

type loopReading struct {
	rows      map[string][]float32
	quantized bool
	delta     LossyDelta
	elements  map[uint32]uint64
}

func (m *loopReading) observe(t *testing.T, name string, j int, path parity.LoopRun, width int, got []float32) {
	key := fmt.Sprintf("%s/%d", name, j)
	if !m.quantized {
		m.rows[key] = got
		return
	}
	ids := make([]tokenizer.TokenID, len(path.Greedy))
	for i, id := range path.Greedy {
		ids[i] = tokenizer.TokenID(id)
	}
	testcheck.NoError(t, m.delta.Observe(testcheck.Must(artifact.JSONID(artifact.KindDatasetShard, path.Greedy))(t), ids, width, m.rows[key], got))
	delete(m.rows, key)
}

func (m *loopReading) memory(t *testing.T, h heldRunner, c *deviceKVCache) {
	t.Helper()
	var elements uint64
	for i, k := range c.storage.keys {
		p := h.cacheLayer(i)
		if h.spec.Loop.Pattern[p.Layer] != '*' {
			continue
		}
		if p.SharedKV {
			if k.Pointer != 0 || c.storage.values[i].Pointer != 0 || c.Keys[i] != c.Keys[p.KVSource] || c.Values[i] != c.Values[p.KVSource] {
				t.Fatal("repeated attention owns a second allocation or lost the final cache")
			}
			continue
		}
		if k.Pointer == 0 || c.storage.values[i].Pointer == 0 {
			t.Fatal("missing attention cache")
		}
		elements += testcheck.Must(k.Shape.Elements())(t) + testcheck.Must(c.storage.values[i].Shape.Elements())(t)
	}
	if elements == 0 || h.loops.cache == "last_loop" && elements != m.elements[c.Tokens] {
		t.Fatalf("attention cache has %d elements, one loop has %d", elements, m.elements[c.Tokens])
	}
	if h.loops.count == 1 {
		if m.elements == nil {
			m.elements = make(map[uint32]uint64)
		}
		m.elements[c.Tokens] = elements
	}
	t.Logf("attention KV capacity %d elements", elements)
}

func (x loopReference) requests(t *testing.T, paths ...string) {
	readings := make([]loopReading, len(x.Prompts[0].Runs))
	for arm, path := range paths {
		t.Run([]string{"BF16", "Q8_0"}[arm], func(t *testing.T) {
			r := testcheck.Must(openNativeFixtureRunner(t, path, OpenOptions{}))(t)
			defer func() { testcheck.NoError(t, r.Close()) }()
			r.promptChunkTokens = x.Chunk
			original := r.program.Model.LayerCount()
			states := map[string]bool{}
			for i, run := range x.Prompts[0].Runs {
				if run.Cache == "last_loop" && run.Loops == 1 {
					continue
				}
				t.Run(fmt.Sprintf("%s-%d", run.Cache, run.Loops), func(t *testing.T) {
					m := &readings[i]
					m.quantized = arm != 0
					var bounds []parity.Bound
					if arm == 0 {
						m.rows = make(map[string][]float32)
						bounds = conditioningBounds(t, r, run.Loops)
					}
					h := testcheck.Must(heldForTest(r).withLoops(uint32(run.Loops), run.Cache))(t)
					for _, p := range x.Prompts {
						var measured []tokenizer.TokenID
						if p.Name == x.Prompts[1].Name {
							var eval modelapi.PromptEvaluation
							opts := modelapi.GenerateOptions{LoopCount: uint32(run.Loops), LoopCache: run.Cache, MaxNewTokens: x.Tokens, CachePrompt: true,
								PromptTokenIDs: dtype.ConvertSlice[tokenizer.TokenID](p.IDs), OnPromptEvaluated: func(e modelapi.PromptEvaluation) { eval = e }}
							out, _, err := r.Generate(t.Context(), "", opts)
							testcheck.NoError(t, err)
							if len(out) != len(p.IDs)+x.Tokens || eval.Cached != 0 || states[eval.RequestState] || eval.RequestState != h.requestStateID() || r.program.Model.LayerCount() != original {
								t.Fatalf("wrong output, request state or cache reuse: %d tokens %+v", len(out), eval)
							}
							states[eval.RequestState] = true
							measured = out[len(p.IDs):]
							// Continue the exact prefix. Omitting the file defaults must
							// select the same cache as naming them explicitly.
							opts.PromptTokenIDs = out
							opts.MaxNewTokens = 1
							if opts.LoopCount == r.spec.Loop.DefaultLoops && opts.LoopCache == r.spec.Loop.KVCacheMode {
								opts.LoopCount, opts.LoopCache = 0, ""
							}
							eval = modelapi.PromptEvaluation{}
							_, _, err = r.Generate(t.Context(), "", opts)
							testcheck.NoError(t, err)
							if eval.Cached != len(out)-1 || eval.RequestState != h.requestStateID() {
								t.Fatalf("same-schedule continuation: %+v, want %d reused tokens", eval, len(out)-1)
							}
						}
						if run.Cache == "last_loop" {
							m.elements = readings[0].elements
						}
						x.checkPrompt(t, h, p, i, bounds, measured, m)
					}
					if arm != 0 {
						d := m.delta
						t.Logf("KL(BF16||Q8_0) %.9g nats top-1 %d/%d first greedy difference %+v", d.MeanKL, d.Agreed, d.Positions, d.FirstDifference)
					}
				})
			}
		})
	}
}
