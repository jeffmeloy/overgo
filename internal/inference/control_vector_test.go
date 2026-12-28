package inference

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/controlvector"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestResidualControlVector(t *testing.T) {
	t.Parallel()
	first := controlvector.Map{Model: "llama", Layers: 1, Width: 8, Mode: "add", Directions: map[int][]float32{1: {1, 0, 0, 0, 0, 0, 0, 0}}}
	second := controlvector.Map{Model: "llama", Layers: 1, Width: 8, Mode: "add", Directions: map[int][]float32{1: {0, -1, 0, 0, 0, 0, 0, 0}}}
	cfg := controlvector.Config{Mode: "add", Strength: 0.5, First: 1, Last: 1, Maps: []controlvector.Map{first}}
	path := testutil.HermeticLlamaGGUF(t, 16)
	open := func(c controlvector.Config) *Runner {
		r := testcheck.Must(openFixtureRunnerWithResidency(t, path, OpenOptions{Control: c}, recipe.ResidencyHostReference))(t)
		t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
		return r
	}
	stock := open(controlvector.Config{})
	zero := cfg
	zero.Strength = 0
	idle := open(zero)
	active := open(cfg)
	prompt := []tokenizer.TokenID{1, 4}
	predict := func(r *Runner) [][]float32 { return generatePromptCacheFixture(t, r, prompt, false, false, 0).logits }
	baseline := predict(stock)
	if len(baseline) == 0 || !reflect.DeepEqual(predict(idle), baseline) || reflect.DeepEqual(predict(active), baseline) {
		t.Fatal("zero must preserve logits and the active graph must change them")
	}
	signature := func(r *Runner) [32]byte { return testcheck.Must(r.sessionModelSignature())(t) }
	if signature(stock) != signature(idle) || signature(active) == signature(stock) || stock.currentAdapterSignature() != idle.currentAdapterSignature() {
		t.Fatal("wrong session identity")
	}
	ctx := t.Context()
	save := func(r *Runner) (*KVCache, []byte) {
		_, cache, err := r.ForwardCached(ctx, prompt[:1], nil)
		testcheck.NoError(t, err)
		return cache, testcheck.Must(r.SaveCache(cache))(t)
	}
	_, plain := save(stock)
	_, disabled := save(idle)
	live, encoded := save(active)
	if !bytes.Equal(plain, disabled) || bytes.Equal(plain, encoded) {
		t.Fatal("cache identity mismatch")
	}
	if _, err := stock.LoadCache(encoded); err == nil {
		t.Fatal("stock runner reused controlled cache")
	}
	if _, err := active.LoadCache(plain); err == nil {
		t.Fatal("controlled runner reused stock cache")
	}
	if _, _, err := idle.ForwardCached(ctx, prompt[1:], live); err == nil {
		t.Fatal("foreign cache accepted in memory")
	}
	generatePromptCacheFixture(t, active, prompt, true, false, 0)
	state, kept, err := active.SavePromptState(ctx)
	testcheck.NoError(t, err)
	if kept == 0 {
		t.Fatal("controlled prompt missing")
	}
	if _, err := stock.RestorePromptState(ctx, state); err == nil {
		t.Fatal("reused a controlled prompt in a stock session")
	}
	for _, change := range []string{"strength", "mode", "values"} {
		next := cfg
		switch change {
		case "strength":
			next.Strength = -1
		case "mode":
			next.Mode = "project"
		case "values":
			next.Maps = []controlvector.Map{second}
		}
		other := open(next)
		if _, err := other.RestorePromptState(ctx, state); err == nil {
			t.Fatalf("reused prompt after changing %s", change)
		}
		if _, err := other.LoadCache(encoded); err == nil {
			t.Fatalf("reused KV after changing %s", change)
		}
	}
	if _, err := active.RestorePromptState(ctx, state); err != nil {
		t.Fatal(err)
	}
	restored := testcheck.Must(active.LoadCache(encoded))(t)
	got, _, err := active.ForwardCached(ctx, prompt[1:], restored)
	testcheck.NoError(t, err)
	full := testcheck.Must(active.Forward(ctx, prompt))(t)
	if !slices.Equal(got.Data, full.Data[8:]) {
		t.Fatalf("incremental %v full %v", got.Data, full.Data)
	}
	for _, mode := range []string{"add", "project", "project-pos"} {
		cfg.Mode = mode
		if mode != "add" {
			cfg.Maps = []controlvector.Map{first, second}
		}
		p := testcheck.Must(controlvector.Compile(cfg, "llama", 1, 8))(t)
		b := tensor.NewBuilder()
		x := b.Input("residual", dtype.F32, tensor.MustShape(8, 3))
		data := []float32{2, -4, 1, 2, 3, 4, 5, 6, -2, 4, 1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 3, 4, 5, 6}
		feeds := map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: data}}
		if p.Apply(b, feeds, "", 2, x) != x || idle.control.Apply(b, feeds, "", 1, x) != x || len(feeds) != 1 {
			t.Fatal("inactive layer created a binding")
		}
		y := p.Apply(b, feeds, "", 1, x)
		testcheck.NoError(t, b.Err())
		want := slices.Clone(data)
		for i := 0; i < len(want); i += 8 {
			switch mode {
			case "add":
				want[i] += 0.5
			case "project":
				want[i] *= 0.5
				want[i+1] *= 0.5
			case "project-pos":
				want[i] -= 0.5 * max(0, want[i])
				want[i+1] += 0.5 * max(0, -want[i+1])
			}
		}
		actual := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, feeds))(t)[y]
		if !slices.Equal(actual.Data, want) {
			t.Fatalf("%s=%v want %v", mode, actual.Data, want)
		}
	}
	// Compare the inputs to three actual decoder blocks. A direction on
	// block two changes only the input to block three, at every position.
	path = testutil.QuantizedLlamaGGUF(t, 3)
	direction := make([]float32, 32)
	direction[7] = -2
	m := controlvector.Map{Model: "llama", Layers: 3, Width: 32, Mode: "add", Directions: map[int][]float32{1: direction, 2: direction}}
	bound := controlvector.Config{Mode: "add", Strength: 0.5, First: 2, Last: 2, Maps: []controlvector.Map{m}}
	middle := open(bound)
	bound.First, bound.Last = 1, 1
	early := open(bound)
	if signature(middle) == signature(early) {
		t.Fatal("different layer ranges shared a session identity")
	}
	direction[7] = 6 // The runner must own a snapshot of the selected row.
	taps := func(r *Runner) []float32 {
		return testcheck.Must(r.ExtractLayerInputs(ctx, prompt, []int32{0, 1, 2}))(t).Data
	}
	unchanged := taps(open(controlvector.Config{}))
	controlled := taps(middle)
	for pos := range prompt {
		unchanged[(pos*3+2)*32+7]--
	}
	if !slices.Equal(controlled, unchanged) {
		t.Fatal("layer control affected the wrong positions, block or channels")
	}
	cfg.Strength = float32(math.Inf(1))
	if _, err := controlvector.Compile(cfg, "llama", 1, 8); err == nil {
		t.Fatal("infinite strength accepted")
	}
}

func TestRequestControlIsolation(t *testing.T) {
	t.Parallel()
	path := testutil.HermeticLlamaGGUF(t, 16)
	r := testcheck.Must(openFixtureRunnerWithResidency(t, path, OpenOptions{}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
	prompt := []tokenizer.TokenID{1, 4}
	m := controlvector.Map{Model: "llama", Layers: 1, Width: 8, Mode: "add", Directions: map[int][]float32{1: {1, 0, 0, 0, 0, 0, 0, 0}}}
	cfg := controlvector.Config{Mode: "add", Strength: 1, First: 1, Last: 1, Maps: []controlvector.Map{m}}
	program := testcheck.Must(controlvector.Compile(cfg, "llama", 1, 8))(t)
	evaluate := func(c *controlvector.Program, stop bool) ([]float32, error) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var result []float32
		_, _, err := r.Generate(ctx, "", modelapi.GenerateOptions{
			PromptTokenIDs: prompt, MaxNewTokens: 1, ContinueAfterEOG: true, Control: c, CachePrompt: true,
			OnToken: func(event modelapi.TokenEvent) error {
				result = slices.Clone(event.Logits)
				if stop {
					cancel()
				}
				return ctx.Err()
			},
		})
		return result, err
	}
	plain := testcheck.Must(evaluate(nil, false))(t)
	before, n, err := r.SavePromptState(t.Context())
	testcheck.NoError(t, err)
	controlled, err := evaluate(program, true)
	if !errors.Is(err, context.Canceled) || len(plain) == 0 || len(controlled) != len(plain) || slices.Equal(plain, controlled) {
		t.Fatalf("cancelled request did not apply a private control: %v, %v", controlled, err)
	}
	after, kept, err := r.SavePromptState(t.Context())
	testcheck.NoError(t, err)
	if n == 0 || n != kept || !bytes.Equal(before, after) {
		t.Fatal("cancelled request changed the saved prompt")
	}
	const turns = 8
	done := make(chan error, turns)
	for i := range turns {
		go func() {
			want := plain
			var c *controlvector.Program
			if i%2 == 0 {
				c, want = program, controlled
			}
			got, err := evaluate(c, false)
			if err == nil && !slices.Equal(got, want) {
				err = fmt.Errorf("turn %d received foreign logits", i)
			}
			done <- err
		}()
	}
	for range turns {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	if r.control != nil {
		t.Fatal("request control retained after generation")
	}
}

func TestRequestStateEntersTheCacheSignature(t *testing.T) {
	t.Parallel()
	t.Run("state-edit", checkRecurrentEdit)
	path := testutil.HermeticLlamaGGUF(t, 16)
	r := testcheck.Must(openFixtureRunnerWithResidency(t, path, OpenOptions{PromptCacheEntries: 2}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
	for _, path := range []string{"first", "second"} {
		r.loraAdapters = append(r.loraAdapters, loadedLoRA{adapter: &model.LoRAAdapter{Path: path}, scale: 1})
	}
	cfg := controlvector.Config{Mode: "add", Strength: 1, First: 1, Last: 1, Maps: []controlvector.Map{{Model: "llama", Layers: 1, Width: 8, Mode: "add", Directions: map[int][]float32{1: {1, 0, 0, 0, 0, 0, 0, 0}}}}}
	control := testcheck.Must(controlvector.Compile(cfg, "llama", 1, 8))(t)
	stock := r.currentAdapterSignature()
	var prompt modelapi.PromptEvaluation
	options := modelapi.GenerateOptions{
		PromptTokenIDs: []tokenizer.TokenID{1, 4}, MaxNewTokens: 1, ContinueAfterEOG: true, CachePrompt: true,
		Control: control, LoRAConfigured: true, LoRA: []modelapi.LoRAScale{{ID: 0, Scale: 0.25}, {ID: 1, Scale: 0.5}},
		OnPromptEvaluated: func(e modelapi.PromptEvaluation) { prompt = e },
	}
	run := func(t *testing.T, hit bool) string {
		t.Helper()
		prompt = modelapi.PromptEvaluation{}
		_, _, err := r.Generate(t.Context(), "", options)
		testcheck.NoError(t, err)
		if prompt.RequestState == "" || prompt.Tokens != 2 || (prompt.Cached > 0) != hit || r.currentAdapterSignature() != stock || len(heldForTest(r).promptCaches) > 2 {
			t.Fatalf("hit=%v prompt=%+v restored=%v entries=%d", hit, prompt, r.currentAdapterSignature() == stock, len(heldForTest(r).promptCaches))
		}
		return prompt.RequestState
	}
	first := run(t, false)
	t.Run("equal", func(t *testing.T) {
		slices.Reverse(options.LoRA)
		if run(t, true) != first {
			t.Fatal("scale order changed state")
		}
	})
	t.Run("different", func(t *testing.T) {
		options.Control = nil
		if run(t, false) == first {
			t.Fatal("control missing from identity")
		}
		options.Control = control
		if run(t, true) != first {
			t.Fatal("switching back missed the original state")
		}
		options.LoRA[0].Scale = 0.75
		if run(t, false) == first {
			t.Fatal("scale missing from identity")
		}
	})
	t.Run("media", func(t *testing.T) {
		saved := options
		defer func() { options = saved }()
		options.ProjectedInputs = &modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: make([]float32, r.spec.EmbeddingLength)}}}
		run(t, false)
		run(t, true)
		options.Control = nil
		run(t, false)
		options.LoRA = slices.Clone(options.LoRA)
		options.LoRA[0].Scale = 1
		run(t, false)
	})
	t.Run("failed", func(t *testing.T) {
		options.PromptTokenIDs = []tokenizer.TokenID{}
		options.LoRA[0].Scale = 0.125
		if _, _, err := r.Generate(t.Context(), "", options); err == nil || r.currentAdapterSignature() != stock {
			t.Fatalf("invalid prompt failed to restore state: %v", err)
		}
		options.LoRA[0].ID = options.LoRA[1].ID
		if _, _, err := r.Generate(t.Context(), "", options); err == nil || r.currentAdapterSignature() != stock {
			t.Fatalf("invalid scales changed state: %v", err)
		}
	})
}

func checkRecurrentEdit(t *testing.T) {
	r := testcheck.Must(openFixtureRunnerWithResidency(t, writeHermeticQwen35GGUF(t), OpenOptions{PromptCacheEntries: 4}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
	const width, heads = 4, 2
	c := modelapi.StateEditConfig{Operator: "latentport.lptune.v1", Schedule: "once_before_consuming_first_generated_token", Scale: 0.25, Epsilon: 1e-12, Layers: []uint32{0, 1, 2}}
	bias, gain := make([]float32, 3*heads*width*width), make([]float32, 3*heads*width)
	for i := range bias {
		bias[i] = float32(i%13-6) / 8
	}
	prepare := func(strength float32) *modelapi.StateEdit {
		c.Strength = strength
		return testcheck.Must(modelapi.PrepareStateEdit(r.ModelID(), c, width, []uint32{1, 0}, bias, gain))(t)
	}
	ids := []tokenizer.TokenID{1, 4}
	run := func(edit *modelapi.StateEdit, hit bool) (string, []modelapi.TokenEvent) {
		t.Helper()
		var metric modelapi.PromptEvaluation
		var events []modelapi.TokenEvent
		_, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{StateEdit: edit, PromptTokenIDs: ids, CachePrompt: true, MaxNewTokens: 3, ContinueAfterEOG: true, PlainDecode: true,
			OnPromptEvaluated: func(m modelapi.PromptEvaluation) { metric = m },
			OnToken: func(e modelapi.TokenEvent) error {
				e.Logits = slices.Clone(e.Logits)
				events = append(events, e)
				return nil
			}})
		testcheck.NoError(t, err)
		if len(events) != 3 || len(events[0].Logits) == 0 || (metric.Cached > 0) != hit {
			t.Fatalf("events=%d, expected hit=%v, prompt=%+v", len(events), hit, metric)
		}
		return metric.RequestState, events
	}
	stock, plain := run(nil, false)
	zero, unchanged := run(prepare(0), true)
	if stock != zero || !reflect.DeepEqual(plain, unchanged) {
		t.Fatal("zero edit changed plain generation")
	}
	edit := prepare(1)
	key, got := run(edit, false)
	other, _ := run(prepare(2), false)
	bias[0]++
	changed, _ := run(prepare(1), false)
	again, repeated := run(edit, true)
	bias[0]--
	if key == stock || key == other || key == changed || key != again || !reflect.DeepEqual(got, repeated) || !reflect.DeepEqual(plain[0], got[0]) || slices.Equal(plain[1].Logits, got[1].Logits) {
		t.Fatal("edit changed the prompt, missed its boundary or contaminated reuse")
	}
	// Hand-edit the host cache once, then take two plain steps. No gain
	// here, so the only arithmetic is the scaled bias in runtime order.
	_, cache, err := r.ForwardCached(t.Context(), ids, nil)
	testcheck.NoError(t, err)
	for layer := range c.Layers {
		state := cache.Layers[layer].Value.Data
		for i := range state {
			head, key, value := i/(width*width), i%width, (i/width)%width
			state[i] += c.Scale * bias[((layer*heads+1-head)*width+key)*width+value]
		}
	}
	for i := 1; i < len(got); i++ {
		hidden, next, err := r.ForwardCached(t.Context(), []tokenizer.TokenID{got[i-1].ID}, cache)
		testcheck.NoError(t, err)
		cache = next
		logits := testcheck.Must(heldForTest(r).logits(t.Context(), r.outputTensor(), hidden.LastRowView().Data))(t)
		if !slices.Equal(logits, got[i].Logits) {
			t.Fatalf("step %d differs from one manual edit", i)
		}
	}
	c.Strength = 0
	c.Layers[1] = 0
	if _, err := modelapi.PrepareStateEdit(r.ModelID(), c, width, []uint32{1, 0}, bias, gain); err == nil {
		t.Fatal("accepted duplicate edit layers at zero strength")
	}
	c.Layers[1] = 1
	gain[0] = float32(math.NaN())
	if _, err := modelapi.PrepareStateEdit(r.ModelID(), c, width, []uint32{1, 0}, bias, gain); err == nil {
		t.Fatal("accepted a non-finite edit")
	}
	gain[0] = 0
	c.Schedule = "each_token"
	if _, err := modelapi.PrepareStateEdit(r.ModelID(), c, width, []uint32{1, 0}, bias, gain); err == nil {
		t.Fatal("accepted a repeated edit")
	}
}
