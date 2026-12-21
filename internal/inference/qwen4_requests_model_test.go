//go:build modeltest

package inference

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/projector"
	"overgo/internal/servingtest"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestQwen4ProjectorMatchesParent checks the installed projector on the
// two request colors and an asymmetric image with structure inside patches.
// Qwen/Qwen4-35B-A3B c93e56b8, original Transformers e0eb2810 eager CPU,
// Qwen2VLImageProcessor on the parent preprocessing config. Each bound is
// the L2 distance of that parent's BF16 row to its FP32 row on the same
// pixels. The model, processor and receipt hashes are in the fixture.
func TestQwen4ProjectorMatchesParent(t *testing.T) {
	const name = "Qwen4-35B-A3B"
	pin := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t)
	paths := pin.Paths()
	path := paths[len(paths)-1]
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	id, _, err := memo.Identify(t.Context(), path, artifact.KindTensorSet)
	testcheck.NoError(t, err)
	if id.DigestHex() != "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e" {
		t.Fatal("installed projector differs from the pinned BF16 release")
	}
	var ref struct {
		Cases []struct {
			Name, Pixels  string
			Width, Height int
			Grid          [3]int
			Reference     []byte
			Bounds        []float64
		}
	}
	readQwen4Reference(t, "testdata/qwen4_parent_vision.json.gz", "ad857431c6fa66c751d53e5cec840e168b2c2c130027f5c7250604655b83401c", &ref)
	_, _, profile, err := projector.InspectProjection(t.Context(), path, nil, memo.Claim)
	testcheck.NoError(t, err)
	vision := testcheck.Must(projector.OpenAs[*projector.Qwen3VLRunner](t.Context(), path, projector.OpenOptions{CUDA: true, MediaPreprocess: profile}))(t)
	defer func() { testcheck.NoError(t, vision.Close()) }()
	for _, c := range ref.Cases {
		t.Run(c.Name, func(t *testing.T) {
			im := image.NewRGBA(image.Rect(0, 0, c.Width, c.Height))
			switch c.Name {
			case "red", "blue":
				fill := color.RGBA{R: 255, A: 255}
				if c.Name == "blue" {
					fill = color.RGBA{B: 255, A: 255}
				}
				draw.Draw(im, im.Bounds(), image.NewUniform(fill), image.Point{}, draw.Src)
			case "pattern":
				for y := range c.Height {
					for x := range c.Width {
						im.SetRGBA(x, y, color.RGBA{R: uint8(x / 13 % 2 * 255), G: uint8(y / 19 % 2 * 255), B: uint8((x + y) / 31 % 2 * 255), A: 255})
					}
				}
			default:
				t.Fatal("unexpected image", c.Name)
			}
			in := testcheck.Must(projector.PreprocessQwen3VLFrames([]image.Image{im}, vision.Spec(), profile.Image))(t)
			grid := [3]int{in.GridT, in.GridH, in.GridW}
			if pixels := artifact.SHA256Hex(binaryschema.LittleEndian.Float32s(in.PixelValues)); pixels != c.Pixels || grid != c.Grid {
				t.Fatalf("processed grid %v pixels %s, expected %v %s", grid, pixels, c.Grid, c.Pixels)
			}
			got := testcheck.Must(vision.EncodeImage(t.Context(), im, profile.Image))(t)
			width := vision.Spec().OutputHidden
			if len(got.DeepstackEmbeddings) != 0 || got.Embeddings.Shape != tensor.MustShape(uint64(width), uint64(len(c.Bounds))) ||
				len(c.Reference) != len(got.Embeddings.Data)*binaryschema.Uint32Bytes {
				t.Fatalf("wrong projection %v, expected %d rows", got.Embeddings.Shape, len(c.Bounds))
			}
			var worst float64
			for i, bound := range c.Bounds {
				var sum float64
				for j := range width {
					idx := i*width + j
					delta := float64(got.Embeddings.Data[idx]) - float64(binaryschema.LittleEndian.Float32(c.Reference[idx*binaryschema.Uint32Bytes:]))
					sum += delta * delta
				}
				distance := math.Sqrt(sum)
				if !(distance <= bound) {
					t.Errorf("row %d L2 %g, parent BF16 %g", i, distance, bound)
				}
				if bound > 0 {
					worst = max(worst, distance/bound)
				}
			}
			t.Logf("%d rows, largest distance relative to parent BF16 %g", len(c.Bounds), worst)
		})
	}
}

// TestQwen4ServingMatchesReferenceAndPreservesFlashNext checks the installed
// banks behind the two replay controls. Both have Q8 dense projections.
// Only the reference trunk has separate Q8 banks throughout. Keep the
// measured partial widths represented in the independent continuation set.
func TestQwen4ServingMatchesReferenceAndPreservesFlashNext(t *testing.T) {
	const name = "Qwen4-35B-A3B"
	pin := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t)
	flash := testcheck.Must(dataroot.Resolve())(t).ResolveModelPath(strataRoundModel)
	requireFlashNext(t, flash)
	for _, sample := range []struct {
		path    string
		uniform bool
	}{{pin.Paths()[0], true}, {flash, false}} {
		file := testcheck.Must(gguf.Open(sample.path))(t)
		defer file.Close()
		spec := testcheck.Must(model.ReadSpec(file))(t)
		weights := testcheck.Must(model.ReadWeights(file, spec))(t)
		var mixed, dense bool
		for _, layer := range weights.Layers {
			for _, bank := range []*gguf.TensorInfo{layer.FeedForwardGateExperts, layer.FeedForwardUpExperts, layer.FeedForwardDownExperts} {
				mixed = mixed || bank == nil || bank.Type != dtype.Q8_0
			}
		}
		for _, info := range file.Tensors {
			dense = dense || info.Type == dtype.Q8_0 && info.Dimensions == 2
		}
		if !dense || len(weights.Layers) == 0 || mixed == sample.uniform {
			t.Errorf("%s: Q8 matrices %v, mixed banks %v on %d layers", sample.path, dense, mixed, len(weights.Layers))
		}
	}
	histories, _ := qwen4ReferencePaths(t)
	for _, width := range []int{29, 30, 31, 32} {
		if !slices.ContainsFunc(histories, func(h qwen4History) bool { return len(h.Prompt) == width }) {
			t.Errorf("missing crossover control at width %d", width)
		}
	}
}

// TestQwen4OrdinaryRequests checks the installed Q8_0 model and its BF16 projector in one session.
// These are development prompts. Parent logit comparisons and held-out scores need independent evidence.
func TestQwen4OrdinaryRequests(t *testing.T) {
	const name = "Qwen4-35B-A3B"
	dir := modeltest.Directory(t, name)
	pin := testcheck.Must(model.OpenPinnedRecipe(name, dir))(t)
	paths := pin.Paths()
	r := testcheck.Must(openFixtureRunnerWithOptions(t, paths[0], OpenOptions{HoldExperts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	prompt := func(input string, tools []modelapi.ChatTool) string {
		t.Helper()
		return testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: input}}, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true}))(t)
	}

	generate := func(text string, opts modelapi.GenerateOptions, tools []modelapi.ChatTool, cancelAt int) ([]tokenizer.TokenID, modelapi.ChatMessage, modelapi.PromptEvaluation) {
		t.Helper()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		stream := testcheck.Must(r.NewChatOutputStreamForPrompt(text, opts.PromptTokenIDs, tools))(t)
		opts.TokenEventDecoder = stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()
		var evaluation modelapi.PromptEvaluation
		opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) { evaluation = p }
		var args strings.Builder
		var first time.Time
		var delivered []tokenizer.TokenID
		opts.OnDraftSpan = func(int, int) { t.Error("unexpected draft during ordinary generation") }
		opts.OnToken = func(event modelapi.TokenEvent) error {
			if len(event.Logits) != 0 {
				t.Fatal("ordinary device selection returned a diagnostic logit row")
			}
			if len(delivered) == 0 {
				first = time.Now()
			}
			delivered = append(delivered, event.ID)
			deltas, err := stream.Accept(event.Piece)
			for _, d := range deltas {
				args.WriteString(d.Arguments)
			}
			if len(delivered) == cancelAt {
				cancel()
			}
			return err
		}
		start := time.Now()
		ids, _, err := r.Generate(ctx, text, opts)
		if cancelAt == 0 {
			testcheck.NoError(t, err)
		} else if !errors.Is(err, context.Canceled) || len(delivered) != cancelAt {
			t.Fatalf("cancel at %d delivered %v, err %v", cancelAt, delivered, err)
		}
		if evaluation.Tokens == 0 || len(delivered) == 0 || len(ids) != evaluation.Tokens+len(delivered) || !slices.Equal(ids[evaluation.Tokens:], delivered) {
			t.Fatalf("prompt %+v, got %d ids for %d emissions", evaluation, len(ids), len(delivered))
		}
		msg := testcheck.Must(stream.Finish())(t)
		if len(tools) != 0 && (len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "get_weather" || msg.ToolCalls[0].Function.Arguments != `{"city":"Oslo"}` || args.String() != msg.ToolCalls[0].Function.Arguments) {
			t.Fatalf("tool calls %+v, streamed arguments %q", msg.ToolCalls, args.String())
		}
		t.Logf("prompt %+v, first-output %s, %d subsequent tokens in %s", evaluation, first.Sub(start), len(delivered)-1, time.Since(first))
		return ids, msg, evaluation
	}
	plain := modelapi.GenerateOptions{MaxNewTokens: 64, ParseSpecial: true, DeviceGreedy: true, PlainDecode: true}
	ordinary := func(question string, opts modelapi.GenerateOptions) (qwen4Reply, string) {
		t.Helper()
		text := prompt(question, nil)
		ids, answer, read := generate(text, opts, nil, 0)
		if read.Cached != 0 {
			t.Fatalf("unexpected cached prefix for %q: %+v", question, read)
		}
		return qwen4Reply{text, ids, read.Tokens}, strings.TrimSpace(answer.Content)
	}
	// Qwen/Qwen4-35B-A3B at c93e56b8, tokenizer-compat chat template with thinking off.
	arithmetic, answer := ordinary("What is 2 + 2? Reply with the number only.", plain)
	if answer != "4" {
		t.Fatalf("arithmetic %q from %v", answer, arithmetic.ids)
	}

	opts := plain
	opts.CachePrompt = true
	text := prompt("Return a JSON object with key x and number 42.", nil)
	reference, whole, _ := generate(text, opts, nil, 0)
	replay, again, read := generate(text, opts, nil, 0)
	var object map[string]int
	body := strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(whole.Content), "```json"), "```")
	testcheck.NoError(t, json.Unmarshal([]byte(body), &object))
	if read.Cached == 0 || !slices.Equal(replay, reference) || again.Content != whole.Content || object["x"] != 42 {
		t.Fatalf("replay %+v gave %q after %q", read, again.Content, whole.Content)
	}
	generate(prompt("Count from 1 to 10.", nil), opts, nil, 2)
	france, fresh := ordinary("Respond with just the capital of France.", opts)
	if fresh != "Paris" {
		t.Fatalf("post-cancellation response %q", fresh)
	}

	tools := []modelapi.ChatTool{testcheck.Must(modelapi.FunctionTool("get_weather", "Look up current weather.", []byte(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)))(t)}
	generate(prompt("Use the tool to find the weather in Oslo.", tools), opts, tools, 0)

	path := paths[len(paths)-1]
	vision := testcheck.Must(projector.OpenSession(t.Context(), path, projector.OpenOptions{CUDA: true}))(t)
	defer func() { testcheck.NoError(t, vision.Close()) }()
	text = prompt("<image>What color is this image? Answer with one word.", nil)
	before, after, found := strings.Cut(text, "<image>")
	if !found {
		t.Fatal("no image slot in the chat prompt")
	}
	for _, example := range []struct {
		fill   color.RGBA
		answer string
	}{{color.RGBA{255, 0, 0, 255}, "red"}, {color.RGBA{0, 0, 255, 255}, "blue"}} {
		im := image.NewRGBA(image.Rect(0, 0, 256, 256))
		draw.Draw(im, im.Bounds(), image.NewUniform(example.fill), image.Point{}, draw.Src)
		encoded := testcheck.Must(vision.BuildImagesPrompt(t.Context(), r, []image.Image{im}, []string{before, after}, modelapi.PromptOptions{History: true}))(t)
		ids, projection, err := modelapi.CompileProjectedInputs(encoded, r.Spec().EmbeddingLength)
		testcheck.NoError(t, err)
		opts.PromptTokenIDs, opts.ProjectedInputs = ids, &projection
		_, reply, read := generate(text, opts, nil, 0)
		if read.Cached != 0 || strings.TrimSpace(strings.ToLower(reply.Content)) != example.answer {
			t.Fatalf("image %s, prompt %+v, got %q", example.answer, read, reply.Content)
		}
	}
	t.Logf("runner peak-device-memory %d bytes", testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes)
	addition, _ := ordinary("What is 3 + 3? Reply with the number only.", plain)
	germany, _ := ordinary("Respond with just the capital of Germany.", plain)
	checkQwen4Rows(t, r, dir, paths[:len(paths)-1], []qwen4Reply{arithmetic, france, addition, germany})

	// The presence of an answer is a smoke check only. Compare the same
	// generation with the independent parent before reporting the panel.
	panel := [][2]string{
		{"Capital of Italy?", "Rome"}, {"Capital of Austria?", "Vienna"}, {"Capital of Japan?", "Tokyo"}, {"Capital of Spain?", "Madrid"},
		{"Only the capital of Kenya.", "Nairobi"}, {"Only the capital of India.", "New Delhi"}, {"Only the capital of Egypt.", "Cairo"}, {"Only the capital of Peru.", "Lima"},
		{"Answer only. Capital of Canada?", "Ottawa"}, {"Answer only. Capital of Norway?", "Oslo"}, {"Answer only. Capital of Portugal?", "Lisbon"}, {"Answer only. Capital of Chile?", "Santiago"},
		{"Return only the capital of Poland.", "Warsaw"}, {"Return only the capital of Brazil.", "Brasília"}, {"Return only the capital of Ireland.", "Dublin"}, {"Return only the capital of Finland.", "Helsinki"},
		{"7+4?", "11"}, {"15-8?", "7"}, {"6*9?", "54"}, {"32/8?", "4"},
		{"Number only. 12+19?", "31"}, {"Number only. 47-8?", "39"}, {"Number only. 7*9?", "63"}, {"Number only. 63/9?", "7"},
		{"Opposite of hot?", "cold"}, {"Opposite of left?", "right"}, {"Opposite of open?", "closed"}, {"Opposite of north?", "south"},
		{"Translate chien to English.", "dog"}, {"Translate gato to English.", "cat"}, {"Translate pomme to English.", "apple"}, {"Translate Wasser to English.", "water"},
		{"日本的首都？", "东京"}, {"中国的首都？", "北京"}, {"英国的首都？", "伦敦"}, {"美国的首都？", "华盛顿"},
		{"Only the chemical symbol for silver.", "Ag"}, {"Only the chemical symbol for tin.", "Sn"}, {"Only the chemical symbol for lead.", "Pb"}, {"Only the chemical symbol for gold.", "Au"},
	}
	// Original Transformers e0eb2810 Qwen4ExpTextModel on the BF16
	// parent in eager CPU FP32, without a cache. For each incumbent path
	// the parent saw prompt + tokens[:-1] and scored from the last
	// prompt position through the stop decision. The fixture pins both
	// sources. After a disagreement these are conditional picks only.
	histories, q8 := qwen4ReferencePaths(t)
	if len(histories) != len(panel) {
		t.Fatalf("got %d parent paths for %d requests", len(histories), len(panel))
	}
	eog := r.SamplingEOGTokens()
	var retained, complete, agreed, control, positions, replayed int
	var q8Agreed, q8Control int
	var completed, short, literal, normalized, matched, generated int
	for i, pair := range panel {
		ids, answer, read := generate(prompt(pair[0], nil), modelapi.GenerateOptions{
			MaxNewTokens: 512, ParseSpecial: true, DeviceGreedy: true, PlainDecode: true,
		}, nil, 0)
		tokens := ids[read.Tokens:]
		c := histories[i]
		if !slices.Equal(ids[:read.Tokens], c.Prompt) || !slices.Contains(eog, c.Tokens[len(c.Tokens)-1]) {
			t.Fatalf("case %d changed prompt or invalid parent path", i)
		}
		if slices.Equal(c.Tokens, c.Parent) {
			complete++
			if slices.Equal(tokens, c.Parent) {
				retained++
			} else {
				t.Errorf("case %d lost a complete parent match", i)
			}
		}
		picks := tokens
		if !slices.Equal(tokens, c.Tokens) {
			// Only a changed reply needs another pass. Force the original
			// history, never score a free suffix against different inputs.
			picks = qwen4ForcedPicks(t, r, c.Prompt, c.Tokens, tokens)
			replayed++
		}
		for j, want := range c.Parent {
			if c.Tokens[j] == want {
				control++
			}
			if picks[j] == want {
				agreed++
			}
			if c.Tokens[j] == q8[i].IDs[j] {
				q8Control++
			}
			if picks[j] == q8[i].IDs[j] {
				q8Agreed++
			} else {
				t.Logf("case %d position %d: native %d, Q8 %d (lead %g), parent %d", i, j, picks[j], q8[i].IDs[j], q8[i].Margins[j], want)
			}
		}
		positions += len(picks)
		generated += len(tokens)
		body := strings.TrimSpace(answer.Content)
		stopped := slices.Contains(eog, tokens[len(tokens)-1])
		if stopped {
			completed++
			if len(tokens) <= 16 {
				short++
			}
		}
		if body == pair[1] {
			literal++
		}
		if strings.EqualFold(strings.TrimSuffix(body, "."), pair[1]) {
			normalized++
		}
		if strings.Contains(strings.ToLower(body), strings.ToLower(pair[1])) {
			matched++
		} else {
			t.Errorf("case %d %q missing %q from %q", i, pair[0], pair[1], body)
		}
		if !stopped || read.Cached != 0 {
			t.Errorf("case %d stopped=%t cached=%d, generated %d tokens", i, stopped, read.Cached, len(tokens))
		}
		t.Logf("continuation %s", testcheck.Must(json.Marshal(struct {
			Case           int
			Prompt, Tokens []tokenizer.TokenID
			Answer         string
		}{i, ids[:read.Tokens], tokens, body}))(t))
	}
	t.Logf("%d requests, %d generated tokens, %d ended by 16, %d ended by 512, %d contained the answer, %d literal, %d normalized", len(panel), generated, short, completed, matched, literal, normalized)
	t.Logf("retained %d/%d complete parent matches, agreed at %d/%d fixed positions (control %d), replayed %d changed paths", retained, complete, agreed, positions, control, replayed)
	if agreed < control {
		t.Errorf("parent agreement fell from %d to %d of %d identical prefixes", control, agreed, positions)
	}
	t.Logf("native matched Q8 at %d/%d fixed positions (control %d)", q8Agreed, positions, q8Control)
	if q8Agreed < q8Control {
		t.Errorf("Q8 agreement fell from %d to %d of %d identical prefixes", q8Control, q8Agreed, positions)
	}
	checkQwen4CausalPass(t, r, histories, q8)
}

// checkQwen4CausalPass scores the same complete sequences as Transformers
// on the existing load. Require every pick against the independent run
// with GGML normalization and report untouched Transformers separately.
func checkQwen4CausalPass(t *testing.T, r *Runner, histories []qwen4History, q8 []qwen4Prediction) {
	t.Helper()
	saved := testcheck.Must(r.Projections())(t)
	defer func() { testcheck.NoError(t, r.ServeProjections(context.WithoutCancel(t.Context()), saved)) }()
	testcheck.NoError(t, r.ServeProjections(t.Context(), ExactProjections))
	h := testcheck.Must(r.lockOpen())(t)
	defer r.mu.Unlock()
	var original, total int
	for i, c := range histories {
		ids := slices.Concat(c.Prompt, c.Tokens[:len(c.Tokens)-1])
		cache := testcheck.Must(h.forwardDeviceCachedModeLocked(t.Context(), deviceOutputGreedySpan, ids, nil, nil))(t)
		picks := cache.SpanSelected
		testcheck.NoError(t, cache.Release(t.Context()))
		if len(picks) != len(ids) {
			t.Fatalf("case %d: got %d selections for %d inputs", i, len(picks), len(ids))
		}
		for j, got := range picks[len(c.Prompt)-1:] {
			total++
			if got == q8[i].IDs[j] {
				original++
			} else {
				t.Logf("case %d position %d: exact %d, upstream Q8 %d (lead %g)", i, j, got, q8[i].IDs[j], q8[i].Margins[j])
			}
			if got != q8[i].Floor[j] {
				t.Errorf("case %d position %d: exact %d, Q8 with GGML normalization %d", i, j, got, q8[i].Floor[j])
			}
		}
	}
	t.Logf("exact causal pass matched unmodified Q8 at %d/%d fixed positions", original, total)
}

func qwen4ForcedPicks(t *testing.T, r *Runner, prompt, original, generated []tokenizer.TokenID) []tokenizer.TokenID {
	t.Helper()
	path := testcheck.Must(r.Projections())(t)
	defer func() { testcheck.NoError(t, r.ServeProjections(context.WithoutCancel(t.Context()), path)) }()
	testcheck.NoError(t, r.ServeProjections(t.Context(), heldForTest(r).realizedProjections()))
	pass := testcheck.Must(r.MeasurePass(t.Context(), prompt, original[:len(original)-1]))(t)
	if len(pass.Selected) != len(original) {
		t.Fatalf("forced replay returned %d picks for %d positions", len(pass.Selected), len(original))
	}
	for j := range min(len(original), len(generated)) {
		if pass.Selected[j] != generated[j] {
			t.Fatalf("forced and ordinary picks differ at shared prefix %d", j)
		}
		if generated[j] != original[j] {
			return pass.Selected
		}
	}
	t.Fatal("one continuation ended without a differing stop decision")
	return nil
}

type qwen4Reply struct {
	prompt string
	ids    []tokenizer.TokenID
	tokens int
}

// checkQwen4Rows compares ordinary and instrumented selection, then compares
// the full vocabulary at the prompt and after the first generated token to
// an independent causal forward of prompt + answer, without a cache.
//
// The fixture uses Transformers e0eb2810 Qwen4ExpTextModel in CPU FP32 with
// gguf-py dequantizing the pinned Q8_0 shards. The adapter splits the joined
// projections, undoes the GGML value-head permutation, restores RMS offsets
// and A_log, and reads only the requested embedding and expert rows. The
// original model computes all 40 layers, followed by the GGUF output matrix.
// Each row records the reference minimum, linear 8-bit scale, largest
// rounding error and unrounded lead. The change to any pairwise gap is
// bounded by max(delta)-min(delta) plus the errors of the two endpoints.
// A common offset changes neither probabilities nor the greedy decision.
// Keep the raw diagnostic separate. In the France discovery case 5 prompt
// and 2 decode logits missed the absolute half-lead with unrounded scores.
func checkQwen4Rows(t *testing.T, r *Runner, dir string, paths []string, replies []qwen4Reply) {
	t.Helper()
	var ref struct {
		Revision string
		Shards   []string
		Cases    []struct {
			Prompt []tokenizer.TokenID
			Rows   []struct {
				Winner                 tokenizer.TokenID
				Lead, Low, Unit, Error float64
				Logits                 []byte
			}
		}
	}
	readQwen4Reference(t, "testdata/qwen4_rows.json.gz", qwen4RowsDigest, &ref)
	var receipt hfrepo.SourceReceipt
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Clean(dir)+".source.json"))(t), &receipt))
	if receipt.Revision != ref.Revision || len(paths) != len(ref.Shards) {
		t.Fatal("reference and installed revision or shard count differ")
	}
	for i, path := range paths {
		name := filepath.ToSlash(testcheck.Must(filepath.Rel(dir, path))(t))
		if !slices.ContainsFunc(receipt.Files, func(f hfrepo.SourceFile) bool { return f.Path == name && f.SHA256 == ref.Shards[i] }) {
			t.Fatalf("reference uses a different shard for %s", name)
		}
	}
	if len(ref.Cases) != len(replies) {
		t.Fatalf("got %d reference cases for %d requests", len(ref.Cases), len(replies))
	}
	// Retaining logits disables the Q8 argmax fusion. Check the complete
	// prompt, answer and natural stop before enabling row capture.
	for i, c := range ref.Cases {
		if len(c.Rows) != 2 {
			t.Fatalf("case %d needs prompt and decode rows", i)
		}
		want := append(slices.Clone(c.Prompt), c.Rows[0].Winner, c.Rows[1].Winner)
		if replies[i].tokens != len(c.Prompt) || !slices.Equal(replies[i].ids, want) {
			t.Fatalf("case %d ordinary IDs %v after %d prompt tokens, want %v after %d", i, replies[i].ids, replies[i].tokens, want, len(c.Prompt))
		}
	}
	native := testcheck.Must(r.Projections())(t)
	if native.Products != NativeProducts {
		t.Fatalf("ordinary requests used %v", native)
	}
	previous := r.strataTestGreedyRows
	defer func() { r.strataTestGreedyRows = previous }()
	// Never serve through the diagnostic product policy. Change only the
	// products for the independent FP32 comparison and restore on exit.
	defer func() { testcheck.NoError(t, r.ServeProjections(context.WithoutCancel(t.Context()), native)) }()
	var singles [4][][]float32
	for _, products := range []ProductPrecision{NativeProducts, ExactProducts} {
		if products != native.Products {
			testcheck.NoError(t, r.ServeProjections(t.Context(), ProjectionPath{Products: products, Cache: native.Cache}))
		}
		for i, c := range ref.Cases {
			var host [][]float32
			for _, card := range []bool{false, true} {
				r.strataTestGreedyRows = card
				index := 0
				ids, _, err := r.Generate(t.Context(), replies[i].prompt, modelapi.GenerateOptions{
					MaxNewTokens: len(c.Rows), DeviceGreedy: card, PlainDecode: true, ParseSpecial: true,
					OnToken: func(event modelapi.TokenEvent) error {
						if index >= len(c.Rows) {
							t.Fatalf("extra token %d", event.ID)
						}
						want := c.Rows[index]
						if event.ID != want.Winner || len(event.Logits) != len(want.Logits) || len(event.Logits) != int(r.spec.VocabularySize) {
							t.Fatalf("case %d row %d device %t got token %d (%d logits), want %d (%d)", i, index, card, event.ID, len(event.Logits), want.Winner, len(want.Logits))
						}
						if card {
							if !slices.EqualFunc(host[index], event.Logits, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
								t.Fatalf("case %d row %d changed under device selection", i, index)
							}
						} else {
							host = append(host, slices.Clone(event.Logits))
							lo, hi := math.Inf(1), math.Inf(-1)
							for token, logit := range event.Logits {
								original := want.Low + float64(want.Logits[token])*want.Unit
								delta := float64(logit) - original
								lo, hi = min(lo, delta), max(hi, delta)
							}
							raw := max(math.Abs(lo), math.Abs(hi)) + want.Error
							change := hi - lo + 2*want.Error
							// The winner is the maximum, so its recorded code is 255.
							// Bound every change relative to it as well as every pair.
							winner := float64(event.Logits[want.Winner]) - (want.Low + float64(want.Logits[want.Winner])*want.Unit)
							decision := max(hi-winner, winner-lo) + 2*want.Error
							t.Logf("%s case %d row %d: raw %g (half-lead met %t), every pair %g (met %t), winner vs all %g, lead %g", products, i, index, raw, 2*raw < want.Lead, change, change < want.Lead, decision, want.Lead)
							if !(decision < want.Lead) {
								t.Errorf("%s case %d row %d: winner error %g reaches lead %g", products, i, index, decision, want.Lead)
							}
							if !(change < want.Lead) {
								t.Errorf("%s case %d row %d: pairwise error %g reaches lead %g", products, i, index, change, want.Lead)
							}
							if products == ExactProducts && !(2*raw < want.Lead) {
								t.Errorf("case %d row %d: exact raw %g reaches half the lead %g", i, index, raw, want.Lead)
							}
						}
						index++
						return nil
					},
				})
				testcheck.NoError(t, err)
				if index != len(c.Rows) || len(ids) != len(c.Prompt)+index || !slices.Equal(ids[:len(c.Prompt)], c.Prompt) {
					t.Fatalf("case %d device %t got %d rows from %v", i, card, index, ids)
				}
			}
			if products == NativeProducts {
				singles[i] = host
				checkQwen4Splits(t, r, i, c.Prompt, [2]tokenizer.TokenID{c.Rows[0].Winner, c.Rows[1].Winner}, host)
			}
		}
		if products == NativeProducts {
			for i := range 2 {
				checkQwen4Batch(t, r, [2]qwen4Reply{replies[i], replies[i+2]}, [2][][]float32{singles[i], singles[i+2]})
			}
		}
	}
}

// checkQwen4Splits replays each input geometry independently. Varying
// the prompt width changes the products, so compare all bits within a
// geometry and both independent decisions across geometries.
func checkQwen4Splits(t *testing.T, r *Runner, index int, prompt []tokenizer.TokenID, want [2]tokenizer.TokenID, served [][]float32) {
	t.Helper()
	if !slices.Contains(r.SamplingEOGTokens(), want[1]) {
		t.Fatalf("case %d has no independent end token", index)
	}
	ctx := t.Context()
	h := testcheck.Must(r.lockOpen())(t)
	defer r.mu.Unlock()
	out := testcheck.Must(compileDeviceOutputPlan(deviceOutputLogits, 0, r.spec.VocabularySize))(t)
	read := func(width int) [2][]float32 {
		t.Helper()
		var past *deviceKVCache
		defer func() {
			if past != nil {
				testcheck.NoError(t, past.Release(ctx))
			}
		}()
		appendRows := func(tokens []tokenizer.TokenID) {
			t.Helper()
			previous := past
			past = testcheck.Must(h.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{
				Tokens: tokens, Past: previous, Reserve: uint32(len(prompt) + len(want)),
			}}, h.promptReadPlan(out, len(tokens))))(t)[0]
			if previous != nil {
				testcheck.NoError(t, previous.Release(ctx))
			}
		}
		if width == 0 {
			for i := range prompt {
				appendRows(prompt[i : i+1])
			}
		} else {
			at := len(prompt) - width
			if at > 0 {
				appendRows(prompt[:at])
			}
			appendRows(prompt[at:])
		}
		rows := [2][]float32{slices.Clone(past.Logits)}
		appendRows(want[:1])
		rows[1] = slices.Clone(past.Logits)
		return rows
	}
	// The 32-column dense and routed tiles meet four 8-column Q8
	// spans. Include both sides of the final partial span, the two
	// reference lengths and the single-token continuation.
	for _, width := range []int{0, 1, 8, 24, 25, 28, 31, 32, 33, 37} {
		if width > len(prompt) {
			continue
		}
		first, repeat := read(width), read(width)
		for row, values := range first {
			if len(values) != len(served[row]) || len(repeat[row]) != len(values) || greedyTokenID(values) != want[row] {
				t.Fatalf("case %d width %d row %d: got %d/%d logits and token %d, want %d and %d", index, width, row, len(values), len(repeat[row]), greedyTokenID(values), len(served[row]), want[row])
			}
			var maxChange float64
			for token, x := range values {
				bits := math.Float32bits(x)
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) || bits != math.Float32bits(repeat[row][token]) || width == len(prompt) && bits != math.Float32bits(served[row][token]) {
					t.Fatalf("case %d width %d row %d token %d: replay %g, repeat %g, served %g", index, width, row, token, x, repeat[row][token], served[row][token])
				}
				maxChange = max(maxChange, math.Abs(float64(x)-float64(served[row][token])))
			}
			t.Logf("case %d width %d row %d max logit change from whole read %g", index, width, row, maxChange)
		}
	}
}

// checkQwen4Batch reads the two equal-width requests side by side and then
// reverses the lanes. Compare all logits with the uncached single reads,
// including the first decode from each request's own state.
func checkQwen4Batch(t *testing.T, r *Runner, pair [2]qwen4Reply, rows [2][][]float32) {
	t.Helper()
	ctx := t.Context()
	h := testcheck.Must(r.lockOpen())(t)
	defer r.mu.Unlock()
	plan := testcheck.Must(compileDeviceOutputPlan(deviceOutputLogits, 0, r.spec.VocabularySize))(t)
	if pair[0].tokens != pair[1].tokens {
		t.Fatal("batched controls must have the same width")
	}
	read := func(order [2]int) {
		t.Helper()
		var appends [2]deviceBatchAppend
		for lane, i := range order {
			appends[lane] = deviceBatchAppend{Tokens: pair[i].ids[:pair[i].tokens], Reserve: uint32(len(pair[i].ids))}
		}
		for row := range 2 {
			next := testcheck.Must(h.forwardDeviceCachedBatchLocked(ctx, appends[:], plan))(t)
			for _, state := range next {
				defer func() { testcheck.NoError(t, state.Release(ctx)) }()
			}
			if len(next) != len(order) {
				t.Fatalf("got %d batch outputs for %d inputs", len(next), len(order))
			}
			for lane, i := range order {
				reply := pair[i]
				state := next[lane]
				if state.Tokens != uint32(reply.tokens+row) || !slices.EqualFunc(rows[i][row], state.Logits, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Fatalf("batched read %v lane %d row %d differs from the single read after %d tokens", order, lane, row, state.Tokens)
				}
				appends[lane] = deviceBatchAppend{Tokens: reply.ids[reply.tokens : reply.tokens+1], Past: state, Reserve: uint32(len(reply.ids))}
			}
		}
	}
	read([2]int{0, 1})
	read([2]int{1, 0})
}
