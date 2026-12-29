//go:build modeltest

package inference

import (
	"encoding/json"
	"fmt"
	"image"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/parity"
	"overgo/internal/projector"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The independent b13584 recorder ran the same token histories on host
// and card. Each stage uses twice its observed backend distance. A second
// card execution must reproduce the original blob byte for byte.
type glimmerCalibration struct {
	Host, Card, Repeat string
	Distances          []float64
}

type glimmerTrace struct {
	Name, Inputs, Logits string
	Greedy               []tokenizer.TokenID
	Rounds               []struct {
		Anchor   tokenizer.TokenID
		Position int
		Proposed []tokenizer.TokenID
	}
}

func TestMuseGlimmerMatchesItsReference(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	pin := testcheck.Must(model.OpenPinnedRecipe("muse-glimmer", roots.ResolveModelPath("Muse-Glimmer-1.5-30B-GGUF")))(t)
	if pin.HeaderOnly() || !pin.Spec().Profile().Runtime.MMQ {
		t.Fatal("the pinned release lacks its served quantized profile")
	}
	testcheck.NoError(t, pin.VerifyDigests(ctx))
	var host struct {
		Images []struct {
			Name, RGB     string
			Width, Height int
			Embedding     parity.Tensor
		}
		Date    string
		Prompts []struct {
			Name, Rendered, IDs string
			Strength            int
		}
	}
	var card struct {
		Images       []struct{ Name, Embedding string }
		Host         string
		Layers       []int32
		Batch, Vocab int
		Prompts      []glimmerTrace
	}
	read := func(name, sha string) []byte {
		data := testcheck.Must(os.ReadFile(name))(t)
		if artifact.SHA256Hex(data) != sha {
			t.Fatalf("%s digest differs", name)
		}
		return data
	}
	testcheck.NoError(t, json.Unmarshal(read("../parity/testdata/muse_glimmer.json", "a81cbd2f7488a97f393bdf939b674012eb8556eb2b7485f5a9a796c62d034210"), &card))
	testcheck.NoError(t, json.Unmarshal(read("../parity/testdata/muse_glimmer_host.json", card.Host), &host))
	var calibration map[string][]glimmerCalibration
	testcheck.NoError(t, json.Unmarshal(read("testdata/glimmer_calibration.json", "f86eb52a7c8b967a6c953f4777ba18f8e9d15005c19c3e79cc6f2dd89d6b7d78"), &calibration))
	sources := roots.References("muse-glimmer", "b13584-forced")
	read(filepath.Join(sources, "forced.cpp"), "b6f771a510d13a6f115d0d23b3f14f4436628de70f49daa69a0dbb5dad655bcb")
	read(filepath.Join(sources, "calibrate.go"), "9b39033cc9006a19582fe115edb48b75431d09e862c7b6c8d5e3978c875bcd99")

	t.Run("dflash2", func(t *testing.T) {
		checkDraftArithmetic(t)
		var dev []draftPrompt
		for i, p := range card.Prompts {
			if p.Name != "draft-code" && p.Name != "draft-prose" {
				continue
			}
			if len(p.Rounds) == 0 || i >= len(host.Prompts) || host.Prompts[i].Name != p.Name {
				t.Fatal("missing reference draft")
			}
			var ids []tokenizer.TokenID
			testcheck.NoError(t, json.Unmarshal(read(roots.References("muse-glimmer", "b13584-host", p.Name+".json"), host.Prompts[i].IDs), &ids))
			dev = append(dev, draftPrompt{p, ids})
		}
		blockComparison(t, roots, pin, dev, read)
	})
	// A replay of the draft capture needs the pins but no second device load.
	parent := t
	var r *Runner
	open := func(t *testing.T) {
		if r != nil {
			return
		}
		start := time.Now()
		r = testcheck.Must(openNativeFixtureRunner(t, pin.Paths()[0], OpenOptions{}))(t)
		parent.Cleanup(func() { testcheck.NoError(parent, r.Close()) })
		h := heldForTest(r)
		if h.realizedProjections() != (ProjectionPath{NativeProducts, F32Cache}) {
			t.Fatal("the served path differs from the full-precision KV reference")
		}
		cold := time.Since(start)
		restore := testcheck.Must(r.ReleaseDevice(ctx))(t)
		start = time.Now()
		testcheck.NoError(t, restore(ctx))
		t.Logf("cold runner open and placement %s, warm device reload %s (file cache uncontrolled)", cold, time.Since(start))
		r.promptChunkTokens = card.Batch
		if r.VocabularyLen() != card.Vocab || len(card.Prompts) != len(host.Prompts) {
			t.Fatal("inconsistent reference")
		}
	}
	t.Run("vision", func(t *testing.T) {
		ctx := t.Context()
		tower := testcheck.Must(projector.OpenSession(ctx, pin.Paths()[1], projector.OpenOptions{CUDA: true}))(t)
		defer func() { testcheck.NoError(t, tower.Close()) }()
		open(t)
		dir := roots.References("muse-glimmer", "b13584-vision")
		read(filepath.Join(dir, "answer.cpp"), "55fa271c589fcdf67eb2f94c6ef38d1be86afe841edbfd52fad33ede59501578")
		var answers []struct {
			Name, Card, Host, Repeat string
			IDs, Answer              []tokenizer.TokenID
		}
		testcheck.NoError(t, json.Unmarshal(read("testdata/glimmer_vision.json", "84b1a1d693864ad700f62ac62b913f74f0dc0f20ab6edd506ca483b790bf1514"), &answers))
		if len(answers) != 3 || len(host.Images) != len(answers) || len(card.Images) != len(answers) {
			t.Fatal("missing vision cases")
		}
		for i, pic := range host.Images {
			t.Run(pic.Name, func(t *testing.T) {
				ref, a := card.Images[i], answers[i]
				if ref.Name != pic.Name || a.Name != pic.Name || len(a.Answer) == 0 || a.Repeat != a.Card {
					t.Fatal("invalid answer capture")
				}
				cpu := roots.References("muse-glimmer", "b13584-host")
				rgb := read(filepath.Join(cpu, pic.Name+".rgb"), pic.RGB)
				im := image.NewRGBA(image.Rect(0, 0, pic.Width, pic.Height))
				for j := range pic.Width * pic.Height {
					copy(im.Pix[j*4:], rgb[j*3:][:3])
					im.Pix[j*4+3] = 255
				}
				testcheck.Must(tower.DeviceMemoryStats(true))(t)
				got := testcheck.Must(tower.BuildImagePrompt(t.Context(), r, im, "", "Describe the image in one word.", false))(t)
				stats := testcheck.Must(tower.DeviceMemoryStats(false))(t)
				if stats.CurrentBytes == 0 || stats.PeakBytes == 0 {
					t.Fatal("no device projection")
				}
				t.Logf("projector current %d peak %d bytes", stats.CurrentBytes, stats.PeakBytes)
				ids, inputs, err := modelapi.CompileProjectedInputs(got, uint32(r.spec.EmbeddingLength))
				testcheck.NoError(t, err)
				rows, width := pic.Embedding.Shape[0], pic.Embedding.Shape[1]
				if !slices.Equal(ids, a.IDs) || len(inputs.EmbeddingOverrides) != rows || got.EmbeddingWidth != width {
					t.Fatalf("wrong image prompt: %d ids, %d rows, width %d", len(ids), len(inputs.EmbeddingOverrides), got.EmbeddingWidth)
				}
				hostRows := testcheck.Must(pic.Embedding.Load(cpu, pic.Embedding.Sha256+".f32"))(t)
				cardRows := testcheck.Must((parity.Tensor{Shape: pic.Embedding.Shape, Sha256: ref.Embedding}).Load(roots.References("muse-glimmer", "b13584-cuda"), ref.Embedding+".f32"))(t)
				var missed int
				var worst float64
				for j, row := range inputs.EmbeddingOverrides {
					if ids[row.TokenIndex] != 200092 {
						t.Fatal("image rows misplaced")
					}
					want := cardRows[j*width:][:width]
					d := testcheck.MaxAbsDiff(want, hostRows[j*width:][:width])
					stage := parity.StageComparison{Bound: parity.Bound{CardHost: &d}}
					testcheck.NoError(t, stage.Add(want, row.Embedding))
					if stage.Outside != 0 {
						missed++
					}
					worst = max(worst, stage.Worst)
				}
				t.Logf("worst embedding difference %g", worst)
				if missed > 0 {
					t.Errorf("%d/%d rows outside twice their reference distance", missed, rows)
				}
				load := func(sha string) []float32 {
					return testcheck.Must((parity.Tensor{Shape: []int{len(a.Answer), card.Vocab}, Sha256: sha}).Load(dir, sha+".f32"))(t)
				}
				want := load(a.Card)
				d := testcheck.MaxAbsDiff(want, load(a.Host))
				scores := parity.StageComparison{Bound: parity.Bound{CardHost: &d}}
				limit := testcheck.Must(scores.Bound.Limit())(t)
				h := heldForTest(r)
				var base *deviceKVCache
				defer func() {
					if base != nil {
						testcheck.NoError(t, base.Release())
					}
				}()
				matched, separated := 0, 0
				for j, id := range a.Answer {
					appendix := deviceBatchAppend{Tokens: ids, Projected: &inputs, Reserve: uint32(len(ids) + len(a.Answer))}
					if j > 0 {
						appendix.Tokens = a.Answer[j-1 : j]
						appendix.Projected = nil
						appendix.Past = base
					}
					next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(t.Context(), []deviceBatchAppend{appendix}, deviceOutputPlan{mode: deviceOutputLogits}))(t)
					if base != nil {
						testcheck.NoError(t, base.Release())
					}
					base = next[0]
					row := want[j*card.Vocab:][:card.Vocab]
					testcheck.NoError(t, scores.Add(row, base.Logits))
					if slices.Index(row, slices.Max(row)) != int(id) {
						t.Fatal("invalid reference leader")
					}
					same := slices.Index(base.Logits, slices.Max(base.Logits)) == int(id)
					if same {
						matched++
					}
					if glimmerLead(row, int(id)) > 2*limit {
						separated++
						if !same {
							t.Errorf("separated leader differs at %d", j)
						}
					}
				}
				t.Logf("teacher forced %d/%d leaders match, %d separated, %s", matched, len(a.Answer), separated, scores)
				if scores.Outside > 0 {
					t.Fatal("answer logits differ")
				}
			})
		}
	})
	for i, p := range card.Prompts {
		t.Run(p.Name, func(t *testing.T) {
			open(t)
			h := heldForTest(r)
			ref := host.Prompts[i]
			bounds := calibration[p.Name]
			if ref.Name != p.Name || len(bounds) != 2 || len(bounds[0].Distances) != len(card.Layers) || len(bounds[1].Distances) != 1 || bounds[0].Card != p.Inputs || bounds[1].Card != p.Logits {
				t.Fatal("missing reference calibration")
			}
			for _, stage := range bounds {
				if stage.Repeat != stage.Card || !artifact.ValidHexDigest(stage.Host) {
					t.Fatal("invalid calibration")
				}
			}
			campaign := parity.NewCampaign(filepath.Join(t.TempDir(), "campaign.log"))
			messages, opts := glimmerPrompt(t, p.Name, host.Date)
			prompt := testcheck.Must(r.FormatChatWithOptions(messages, opts))(t)
			var ids []tokenizer.TokenID
			dir := roots.References("muse-glimmer", "b13584-host")
			campaign.Run("render", func() (parity.Verdict, float64, string, error) {
				if prompt != string(read(filepath.Join(dir, p.Name+".txt"), ref.Rendered)) {
					return parity.Failed, 0, "", fmt.Errorf("template differs")
				}
				return parity.Oracle, 0, "byte exact", nil
			})
			campaign.Run("tokens", func() (parity.Verdict, float64, string, error) {
				testcheck.NoError(t, json.Unmarshal(read(filepath.Join(dir, p.Name+".json"), ref.IDs), &ids))
				got := testcheck.Must(r.TokenizeText(prompt, true, true))(t)
				if !slices.Equal(got, ids) {
					return parity.Failed, 0, "", fmt.Errorf("prompt tokens differ")
				}
				return parity.Oracle, 0, fmt.Sprintf("%d exact", len(ids)), nil
			})
			if campaign.Failed() {
				t.Fatal("prompt differs")
			}
			forced := p.Greedy[:len(p.Greedy)-1]
			pass := testcheck.Must(r.MeasurePass(t.Context(), ids, forced))(t)
			if pass.PeakDeviceBytes == 0 || pass.Decode <= 0 || pass.FirstOutput <= 0 || len(pass.Selected) != len(p.Greedy) {
				t.Fatal("incomplete serving measurement")
			}
			t.Logf("peak %d bytes first output %s decode %.3f tokens/s", pass.PeakDeviceBytes, pass.FirstOutput, float64(len(forced))/pass.Decode.Seconds())
			device := roots.References("muse-glimmer", "b13584-cuda")
			load := func(sha string, shape ...int) []float32 {
				return testcheck.Must((parity.Tensor{Shape: shape, Sha256: sha}).Load(device, sha+".f32"))(t)
			}
			width := int(r.spec.EmbeddingLength)
			inputs := load(p.Inputs, len(ids)+len(forced), len(card.Layers), width)
			logits := load(p.Logits, len(p.Greedy), card.Vocab)
			var stages []parity.StageComparison
			for j, layer := range card.Layers {
				stages = append(stages, parity.StageComparison{Name: fmt.Sprintf("layer-%d", layer), Bound: parity.Bound{CardHost: &bounds[0].Distances[j]}})
			}
			scores := parity.StageComparison{Name: "logits", Bound: parity.Bound{CardHost: &bounds[1].Distances[0]}}
			var base *deviceKVCache
			defer func() {
				if base != nil {
					testcheck.NoError(t, base.Release())
				}
			}()
			consumed := 0
			var rows [][]float32
			capture := testcheck.Must(newLayerInputCapture(card.Layers, r.program.Model.LayerCount()))(t)
			plan := deviceOutputPlan{mode: deviceOutputLogits, tapRows: &rows, tapLayers: capture}
			step := func(chunk []tokenizer.TokenID) {
				next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(t.Context(), []deviceBatchAppend{{Tokens: chunk, Past: base, Reserve: uint32(len(ids) + len(p.Greedy))}}, plan))(t)
				if base != nil {
					testcheck.NoError(t, base.Release())
				}
				base = next[0]
				if len(rows) != len(stages) {
					t.Fatalf("got %d tap layers", len(rows))
				}
				for j, row := range rows {
					if len(row) != width*len(chunk) {
						t.Fatalf("wrong layer input width %d", len(row))
					}
					for k := range chunk {
						index := ((consumed+k)*len(rows) + j) * width
						want, got := inputs[index:index+width], row[k*width:][:width]
						prev := stages[j].Worst
						testcheck.NoError(t, stages[j].Add(want, got))
						if stages[j].Outside > 0 && stages[j].Worst > prev {
							for d, v := range want {
								if math.Abs(float64(v)-float64(got[d])) == stages[j].Worst {
									t.Logf("%s position %d (prompt %d) channel %d want %g got %g", stages[j].Name, consumed+k, len(ids), d, v, got[d])
									break
								}
							}
						}
					}
				}
				consumed += len(chunk)
			}
			for chunk := range slices.Chunk(ids, card.Batch) {
				step(chunk)
			}
			limit := testcheck.Must(scores.Bound.Limit())(t)
			matched, required := 0, 0
			for j, id := range p.Greedy {
				if j > 0 {
					step(forced[j-1 : j])
				}
				want := logits[j*card.Vocab:][:card.Vocab]
				testcheck.NoError(t, scores.Add(want, base.Logits))
				if slices.Index(want, slices.Max(want)) != int(id) {
					t.Fatal("wrong reference argmax")
				}
				same := slices.Index(base.Logits, slices.Max(base.Logits)) == int(id)
				if same {
					matched++
				}
				if glimmerLead(want, int(id)) > 2*limit {
					required++
					if !same || pass.Selected[j] != id {
						t.Errorf("separated logit leader differs at %d", j)
					}
				}
			}
			t.Logf("argmax %d/%d exact, %d separated, %d within twice the bound", matched, len(p.Greedy), required, len(p.Greedy)-required)
			for _, s := range append(stages, scores) {
				if campaign.Failed() {
					t.Logf("diagnostic %s %s", s.Name, s)
					continue
				}
				campaign.Run(s.Name, func() (parity.Verdict, float64, string, error) {
					if s.Outside != 0 {
						return parity.Failed, s.Worst, "", fmt.Errorf("%s", s)
					}
					return parity.Oracle, s.Worst, s.String(), nil
				})
			}
			if campaign.Failed() {
				t.Fatal("served comparison failed")
			}
		})
	}
	t.Run("cells", func(t *testing.T) {
		open(t)
		for i, p := range card.Prompts {
			if p.Name != "draft-prose" && p.Name != "long" {
				continue
			}
			t.Run(p.Name, func(t *testing.T) {
				ref := host.Prompts[i]
				var ids []tokenizer.TokenID
				testcheck.NoError(t, json.Unmarshal(read(filepath.Join(roots.References("muse-glimmer", "b13584-host"), p.Name+".json"), ref.IDs), &ids))
				bounds := calibration[p.Name]
				if len(bounds) != 2 || len(bounds[1].Distances) != 1 || bounds[1].Card != p.Logits || bounds[1].Repeat != p.Logits {
					t.Fatal("missing reference logits or calibration")
				}
				device := roots.References("muse-glimmer", "b13584-cuda")
				output := parity.Tensor{Shape: []int{len(p.Greedy), card.Vocab}, Sha256: p.Logits}
				logits := testcheck.Must(output.Load(device, p.Logits+".f32"))(t)
				checkGlimmerCells(t, r, ids, p.Greedy, p.Name == "long", logits, parity.Bound{CardHost: &bounds[1].Distances[0]})
			})
		}
	})
	t.Run("chat", func(t *testing.T) {
		open(t)
		testcheck.NoError(t, r.ServeProjections(t.Context(), ProjectionPath{NativeProducts, F32Cache}))
		for i, p := range card.Prompts {
			if p.Name != "plain" && p.Name != "tool" && p.Name != "tool-result" && p.Name != "reasoning" {
				continue
			}
			t.Run(p.Name, func(t *testing.T) {
				messages, opts := glimmerPrompt(t, p.Name, host.Date)
				prompt := testcheck.Must(r.FormatChatWithOptions(messages, opts))(t)
				ids := testcheck.Must(r.TokenizeText(prompt, true, true))(t)
				if !strings.Contains(prompt, fmt.Sprintf("Reasoning strength: %d.", host.Prompts[i].Strength)) {
					t.Fatal("template strength differs")
				}
				checkGlimmerChat(t, r, prompt, ids, opts.Tools, p, host.Prompts[i].Strength)
			})
		}
	})
}

// First replay the captured token IDs including the turn terminator. Then
// sample the same request, keeping its generation cap separate from the
// numeric strength rendered by the template.
func checkGlimmerChat(t *testing.T, r *Runner, prompt string, ids []tokenizer.TokenID, tools []modelapi.ChatTool, ref glimmerTrace, strength int) {
	for _, live := range []bool{false, true} {
		stream := testcheck.Must(r.NewChatOutputStreamForPrompt(prompt, ids, tools))(t)
		decode := stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()
		var reasoning, body strings.Builder
		var calls int
		accept := func(event modelapi.TokenEvent) error {
			deltas, err := stream.Accept(event.Piece)
			for _, d := range deltas {
				reasoning.WriteString(d.ReasoningContent)
				body.WriteString(d.Content)
				if d.Started {
					calls++
				}
			}
			return err
		}
		tokens := ref.Greedy
		limit := len(tokens)
		if live {
			limit = 384
			sampler := testcheck.Must(sampling.New(sampling.Config{Temperature: 1, TopP: 0.95, TopK: 64, Seed: 42}))(t)
			out, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: limit, PlainDecode: true, Sampler: sampler, OnToken: accept, TokenEventDecoder: decode})
			testcheck.NoError(t, err)
			tokens = out[len(ids):]
		} else {
			for _, id := range tokens {
				testcheck.NoError(t, accept(modelapi.TokenEvent{ID: id, Piece: testcheck.Must(decode(id))(t)}))
			}
		}
		msg := testcheck.Must(stream.Finish())(t)
		end := len(tokens) > 0 && r.vocab.IsEOG(tokens[len(tokens)-1])
		t.Logf("live=%t strength=%d limit=%d produced=%d end=%t reasoning=%t content=%t calls=%d", live, strength, limit, len(tokens), end, reasoning.Len() != 0, body.Len() != 0, calls)
		if msg.ReasoningContent != reasoning.String() || msg.Content != body.String() || len(msg.ToolCalls) != calls || reasoning.Len() == 0 {
			t.Fatal("recipient deltas differ from complete message")
		}
		if !live && ref.Name == "reasoning" {
			if end || msg.Content != "" || calls != 0 {
				t.Fatal("the truncated trace ended as an answer")
			}
			continue
		}
		if !end {
			t.Fatal("no end of turn")
		}
		if ref.Name == "tool" {
			if calls != 1 || msg.ToolCalls[0].Function.Name != "lookup_gate" || msg.ToolCalls[0].Function.Arguments != `{"flight":"AP42"}` {
				t.Fatal("flight lookup differs")
			}
		} else if calls != 0 || body.Len() == 0 || ref.Name == "plain" && !strings.Contains(msg.Content, "Mercury") || ref.Name == "tool-result" && !strings.Contains(msg.Content, "B9") {
			t.Fatal("missing visible reply or unexpected call")
		}
	}
}

func glimmerLead(logits []float32, id int) float64 {
	second := float32(-math.MaxFloat32)
	for k, v := range logits {
		if k != id {
			second = max(second, v)
		}
	}
	return float64(logits[id]) - float64(second)
}

// Compare the published offline ceilings to a complete native append.
// The wall clock includes host dispatch and reading the final logits. No
// draft, sampling, tap or prompt reuse is part of these measurements.
func BenchmarkGlimmerCells(t *testing.B) {
	workload := testcheck.Must(os.ReadFile("../parity/testdata/glimmer_forge.json"))(t)
	if artifact.SHA256Hex(workload) != "0900c4ed0821764564bb216445ee9c0b510eaf59359599c8fc88b760b8b8b540" {
		t.Fatal("Forge workload digest differs")
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	pin := testcheck.Must(model.OpenPinnedRecipe("muse-glimmer", roots.ResolveModelPath("Muse-Glimmer-1.5-30B-GGUF")))(t)
	testcheck.NoError(t, pin.VerifyDigests(t.Context()))
	r := testcheck.Must(openNativeFixtureRunner(t, pin.Paths()[0], OpenOptions{}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	type series struct {
		Warmup, Repetitions, Position int
		MaxMS                         map[int]float64 `json:"max_ms"`
	}
	var w struct {
		Layers, Runs int
		Token        tokenizer.TokenID
		Decode       struct {
			series
			KV uint32
		}
		Prefill series
	}
	testcheck.NoError(t, json.Unmarshal(workload, &w))
	testcheck.NoError(t, r.ServeProjections(t.Context(), NativeProjections))
	h := heldForTest(r)
	if len(r.cellLayers) != w.Layers || h.realizedProjections() != NativeProjections || len(w.Decode.MaxMS)+len(w.Prefill.MaxMS) != 9 {
		t.Fatal("missing 52-layer cell workload")
	}
	times := make(map[int][]float64)
	measure := func(s series, m int, capacity uint32) {
		t.Helper()
		var past *deviceKVCache
		defer func() {
			if past != nil {
				testcheck.NoError(t, past.Release())
			}
		}()
		forward := func(ids []tokenizer.TokenID) *deviceKVCache {
			t.Helper()
			appendRows := deviceBatchAppend{Tokens: ids, Past: past, Reserve: capacity}
			return testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(t.Context(), []deviceBatchAppend{appendRows}, deviceOutputPlan{mode: deviceOutputLogits}))(t)[0]
		}
		if s.Position > 0 {
			past = forward(slices.Repeat([]tokenizer.TokenID{w.Token}, s.Position))
		}
		ids := slices.Repeat([]tokenizer.TokenID{w.Token}, m)
		var allocated uint32
		var elapsed time.Duration
		for i := range s.Warmup + s.Repetitions {
			start := time.Now()
			out := forward(ids)
			if i >= s.Warmup {
				elapsed += time.Since(start)
			}
			allocated = out.storedCapacity()
			if out.Tokens != uint32(s.Position+m) || allocated < capacity || len(out.Logits) != r.VocabularyLen() {
				t.Fatalf("M=%d incomplete append at %d (KV=%d)", m, out.Tokens, allocated)
			}
			if past != nil {
				testcheck.NoError(t, past.Release())
				past = out
				testcheck.NoError(t, trimDeviceCacheSuffix(past, uint32(s.Position), r.program.Decode.Session, r.cacheType))
			} else {
				testcheck.NoError(t, out.Release())
			}
		}
		times[m] = append(times[m], float64(elapsed)/float64(time.Millisecond)/float64(s.Repetitions))
		if len(times[m]) == w.Runs {
			median := slices.Sorted(slices.Values(times[m]))[w.Runs/2]
			t.ReportMetric(median, fmt.Sprintf("ms/append-%d", m))
			t.Logf("Q6_K M=%d position=%d KV=%d allocated=%d runs_ms=%.3f median_ms=%.3f Forge 3090 ceiling_ms=%.2f met=%t", m, s.Position, capacity, allocated, times[m], median, s.MaxMS[m], median <= s.MaxMS[m])
		}
	}
	for t.Loop() {
		clear(times)
		for range w.Runs {
			for _, m := range slices.Sorted(maps.Keys(w.Decode.MaxMS)) {
				measure(w.Decode.series, m, w.Decode.KV)
			}
			for _, m := range slices.Sorted(maps.Keys(w.Prefill.MaxMS)) {
				measure(w.Prefill, m, uint32(m))
			}
		}
	}
}

// Read the same histories with both caches. Probe the input following a
// sliding and a global layer near each end of the trunk, including after
// the first logical page has been overwritten on the long passage.
func checkGlimmerCells(t *testing.T, r *Runner, prompt, greedy []tokenizer.TokenID, wrap bool, logits []float32, bound parity.Bound) {
	forced := greedy[:len(greedy)-1]
	layers := []int32{3, 4, 47, 48}
	type sample struct {
		rows   [][]float32
		logits []float32
	}
	run := func(path ProjectionPath) []sample {
		t.Helper()
		testcheck.NoError(t, r.ServeProjections(t.Context(), path))
		h := heldForTest(r)
		if got := h.realizedProjections(); got != path {
			t.Fatalf("requested %v, realized %v", path, got)
		}
		var past *deviceKVCache
		defer func() {
			if past != nil {
				testcheck.NoError(t, past.Release())
			}
		}()
		capture := testcheck.Must(newLayerInputCapture(layers, r.program.Model.LayerCount()))(t)
		var samples []sample
		step := func(ids []tokenizer.TokenID, record bool) {
			t.Helper()
			plan := deviceOutputPlan{mode: deviceOutputLogits}
			var rows [][]float32
			if record {
				plan.tapLayers, plan.tapRows = capture, &rows
			}
			next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(t.Context(), []deviceBatchAppend{{
				Tokens: ids, Past: past, Reserve: uint32(len(prompt) + len(forced)),
			}}, plan))(t)
			if past != nil {
				testcheck.NoError(t, past.Release())
			}
			past = next[0]
			if record {
				if len(rows) != len(layers) || len(past.Logits) != r.VocabularyLen() {
					t.Fatal("missing layer or output readings")
				}
				for j, row := range rows {
					width := int(r.spec.EmbeddingLength)
					if len(row) != width*len(ids) {
						t.Fatalf("tap %d length %d", layers[j], len(row))
					}
					rows[j] = slices.Clone(row[len(row)-width:])
				}
				samples = append(samples, sample{rows, slices.Clone(past.Logits)})
			}
		}
		start := time.Now()
		for chunk := range slices.Chunk(prompt, r.promptChunkTokens) {
			step(chunk, past == nil || int(past.Tokens)+len(chunk) == len(prompt))
		}
		prefill := time.Since(start)
		start = time.Now()
		for i := range forced {
			step(forced[i:i+1], true)
		}
		t.Logf("%v, %d prompt tokens in %s, %d forced steps with taps in %s", path, len(prompt), prefill, len(forced), time.Since(start))
		cells := past.storage.cells
		if path.Cache == F32Cache {
			if cells != nil {
				t.Fatal("F32 pass used cells")
			}
			return samples
		}
		if cells == nil || past.staleCells() || cells.stale(1) != wrap {
			t.Fatalf("expected live cells with wrap=%v", wrap)
		}
		var sliding, global int
		for i, held := range r.cellLayers {
			heads, width, window := r.layerProgram(i).AttentionCells()
			if !held || heads != 2 || width != 128 || cells.layers[i].ring != (wrap && window != 0) {
				t.Fatalf("layer %d invalid cell geometry or ring", i)
			}
			switch window {
			case 0:
				global++
			case 2048:
				sliding++
			default:
				t.Fatalf("unexpected window %d", window)
			}
		}
		if sliding != 39 || global != 13 {
			t.Fatalf("got %d sliding and %d global layers", sliding, global)
		}
		const perLayer = 2 * 2 * (128 + 2*128/tensor.QSAScaleGroup)
		bytes := r.attentionCellBytes(cells.capacity)
		t.Logf("%d bytes at capacity %d, %d ring pages, %d bytes/token before wrap, %d after, F32 %d bytes/token", bytes, cells.capacity, cells.ringPages, 52*perLayer, 13*perLayer, 52*2*2*128*4)
		if bytes >= uint64(cells.capacity)*52*2*2*128*4/3 {
			t.Fatal("int8 cache took more than a third of full KV storage")
		}
		return samples
	}
	ref := run(ProjectionPath{NativeProducts, F32Cache})
	got := run(NativeProjections)
	worst := make([]float64, len(layers)+1)
	// The first chunk in a long prompt has no separate reference score.
	// The last prompt row and each forced continuation do.
	offset := len(ref) - len(greedy)
	if len(got) != len(ref) || offset != 0 && offset != 1 || (offset == 1) != (len(prompt) > r.promptChunkTokens) {
		t.Fatalf("incomplete replay: reference %d, full %d, cells %d", len(greedy), len(ref), len(got))
	}
	full := parity.StageComparison{Name: "F32 logits", Bound: bound}
	scores := parity.StageComparison{Name: "int8 logits", Bound: bound}
	limit := testcheck.Must(bound.Limit())(t)
	var changed, outside, separated, matched int
	for i, want := range ref {
		var delta float64
		for j, row := range append(want.rows, want.logits) {
			actual := got[i].logits
			if j < len(layers) {
				actual = got[i].rows[j]
			}
			delta = 0
			for k, v := range row {
				delta = max(delta, math.Abs(float64(v)-float64(actual[k])))
			}
			if !(delta <= math.MaxFloat32) {
				t.Fatalf("non-finite sample %d stage %d", i, j)
			}
			worst[j] = max(worst[j], delta)
		}
		leader := slices.Max(want.logits)
		id := slices.Index(want.logits, leader)
		pick := slices.Index(got[i].logits, slices.Max(got[i].logits))
		if id != pick {
			changed++
			t.Logf("sample %d F32 %d cells %d lead %g", i, id, pick, glimmerLead(want.logits, id))
		}
		// Record the tighter F32 comparison separately from the independent
		// host/card budget. A loss here keeps the ring off the served path.
		if delta > 0.02*float64(leader-slices.Min(want.logits)) {
			outside++
		}
		if i < offset {
			// Only the F32 run supplies scores for this intermediate row.
			// Check drift separately so it cannot count as a recorded match.
			if delta > limit || id != pick && glimmerLead(want.logits, id) > 2*limit {
				t.Errorf("first prompt chunk exceeds F32 comparison budget: max logit change %g, limit %g", delta, limit)
			}
			continue
		}
		j := i - offset
		width := len(want.logits)
		row := logits[j*width:][:width]
		testcheck.NoError(t, full.Add(row, want.logits))
		testcheck.NoError(t, scores.Add(row, got[i].logits))
		top := int(greedy[j])
		if top != slices.Index(row, slices.Max(row)) {
			t.Fatalf("wrong reference leader at %d", j)
		}
		if pick == top {
			matched++
		}
		if glimmerLead(row, top) > 2*limit {
			separated++
			if id != top || pick != top {
				t.Errorf("separated reference leader changed at %d: reference %d, F32 %d, cells %d", j, top, id, pick)
			}
		}
	}
	t.Logf("exceeded 2%% of F32 spread at %d/%d samples, reference leaders %d/%d exact, %d separated, %s", outside, len(ref), matched, len(greedy), separated, scores)
	if full.Outside != 0 || scores.Outside != 0 {
		t.Errorf("cache replay exceeds reference calibration: %s, %s", full, scores)
	}
	t.Logf("worst absolute error after sliding/global pairs at inputs %v and logits %g, changed %d/%d", layers, worst, changed, len(ref))
}

func glimmerPrompt(t *testing.T, name, date string) ([]modelapi.ChatMessage, modelapi.ChatFormatOptions) {
	effort := "low"
	var question string
	options := modelapi.ChatFormatOptions{AddGenerationPrompt: true, TemplateKwargs: map[string]any{"current_date": date}}
	switch name {
	case "plain":
		question = "Answer with only the name of the planet closest to the Sun."
	case "reasoning":
		question = "A train leaves at 09:18 and arrives 97 minutes later. Give the arrival time in HH:MM."
		effort = "medium"
	case "tool", "tool-result":
		question = "Use lookup_gate for flight AP42."
		effort = "high"
		tool, err := modelapi.FunctionTool("lookup_gate", "Read the gate for a flight number.", []byte(`{"type":"object","properties":{"flight":{"type":"string"}},"required":["flight"]}`))
		testcheck.NoError(t, err)
		options.Tools = []modelapi.ChatTool{tool}
	case "draft-prose":
		question = "Describe the first hour of a ferry crossing in one paragraph."
	case "draft-code":
		question = "Write a Go function that reverses a slice of integers in place."
	case "long":
		var q strings.Builder
		q.WriteString("Remember the copper key.\n")
		for i := range 1100 {
			fmt.Fprintf(&q, "On shelf %d the clerk recorded a blue notebook.\n", i)
		}
		question = q.String() + "Which key was mentioned at the start?"
	case "default":
		question = "Reply with the word ready."
		effort = ""
	}
	options.EnableThinking = effort != "low"
	if effort != "" {
		options.TemplateKwargs["reasoning_effort"] = effort
	}
	messages := []modelapi.ChatMessage{{Role: "user", Content: question}}
	if name == "tool-result" {
		messages = append(messages, modelapi.ChatMessage{Role: "assistant", ToolCalls: []modelapi.ChatToolCall{{ID: "gate1", Type: "function", Function: modelapi.ChatToolFunction{Name: "lookup_gate", Arguments: `{"flight":"AP42"}`}}}}, modelapi.ChatMessage{Role: "tool", ToolCallID: "gate1", Name: "lookup_gate", Content: `{"gate":"B9"}`})
	}
	return messages, options
}
