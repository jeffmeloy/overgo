package inference

import (
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestCogVLMVisualEmbeddingAdmission(t *testing.T) {
	complete := []modelapi.EmbeddingOverride{
		{TokenIndex: 1, Embedding: []float32{1}},
		{TokenIndex: 0, Embedding: []float32{2}},
	}
	testcheck.NoError(t, validateCogVLMVisualOverrides(2, complete))
	for _, test := range []struct {
		name      string
		overrides []modelapi.EmbeddingOverride
		contains  string
	}{
		{"partial", complete[:1], "one projected embedding per token"},
		{"duplicate", []modelapi.EmbeddingOverride{complete[0], complete[0]}, "duplicate"},
		{"range", []modelapi.EmbeddingOverride{complete[0], {TokenIndex: 2}}, "out of range"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := validateCogVLMVisualOverrides(2, test.overrides)
			if err == nil || !strings.Contains(err.Error(), test.contains) {
				t.Fatalf("error = %v, want containing %q", err, test.contains)
			}
		})
	}
}

func TestCogVLMMixedVisualExpertBlockAdmission(t *testing.T) {
	overrides := []modelapi.EmbeddingOverride{
		{TokenIndex: 1, Embedding: []float32{1}},
		{TokenIndex: 2, Embedding: []float32{2}},
		{TokenIndex: 4, Embedding: []float32{3}},
	}
	blocks := testcheck.Must(validateVisualExpertBlocks(6, []modelapi.AttentionBlock{{Start: 4, End: 5}, {Start: 1, End: 3}}, overrides))(t)
	if len(blocks) != 2 || blocks[0] != (modelapi.AttentionBlock{Start: 1, End: 3}) {
		t.Fatalf("ordered blocks = %v", blocks)
	}
	for _, test := range []struct {
		name      string
		blocks    []modelapi.AttentionBlock
		overrides []modelapi.EmbeddingOverride
	}{
		{name: "overlap", blocks: []modelapi.AttentionBlock{{Start: 1, End: 3}, {Start: 2, End: 4}}, overrides: overrides},
		{name: "missing", blocks: []modelapi.AttentionBlock{{Start: 1, End: 3}}, overrides: overrides[:1]},
		{name: "outside", blocks: []modelapi.AttentionBlock{{Start: 1, End: 3}}, overrides: []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: []float32{1}}, {TokenIndex: 1, Embedding: []float32{2}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := validateVisualExpertBlocks(6, test.blocks, test.overrides); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func TestCogVLMVisualGraphWeightSelection(t *testing.T) {
	builder := tensor.NewBuilder()
	normal := builder.Input("text_qkv", dtype.F32, tensor.MustShape(2, 6))
	weights := model.LayerGraphWeights{
		AttentionQKV: normal, AttentionQ: normal, AttentionK: normal, AttentionV: normal,
		AttentionOutput: normal, FeedForwardGate: normal,
		FeedForwardUp: normal, FeedForwardDown: normal,
	}
	visual := []*tensor.Tensor{
		builder.Input("visual_qkv", dtype.F32, tensor.MustShape(2, 6)),
		builder.Input("visual_output", dtype.F32, tensor.MustShape(2, 2)),
		builder.Input("visual_gate", dtype.F32, tensor.MustShape(2, 3)),
		builder.Input("visual_up", dtype.F32, tensor.MustShape(2, 3)),
		builder.Input("visual_down", dtype.F32, tensor.MustShape(3, 2)),
	}
	testcheck.NoError(t, selectCogVLMVisualGraphWeights(&weights, visual))
	if weights.AttentionQ != nil || weights.AttentionK != nil || weights.AttentionV != nil ||
		weights.AttentionQKV != visual[0] || weights.AttentionOutput != visual[1] ||
		weights.FeedForwardGate != visual[2] || weights.FeedForwardUp != visual[3] ||
		weights.FeedForwardDown != visual[4] {
		t.Fatalf("visual graph weights were not selected: %+v", weights)
	}
}

func TestSelectedModelTensorsIncludesCogVLMVisualBank(t *testing.T) {
	names := []string{
		"token_embd.weight", "blk.0.vis_attn_qkv.weight", "blk.0.vis_attn_output.weight",
		"blk.0.vis_gate.weight", "blk.0.vis_up.weight", "blk.0.vis_down.weight",
	}
	infos := make([]gguf.TensorInfo, len(names))
	for index, name := range names {
		infos[index] = gguf.TensorInfo{Name: name}
	}
	visual := func(index int) *gguf.TensorInfo { return &infos[index] }
	selected := selectedModelTensors(&gguf.File{Tensors: infos}, model.Weights{
		TokenEmbedding: infos[0],
		Layers: []model.LayerWeights{{
			VisualAttentionQKV: visual(1), VisualAttentionOutput: visual(2),
			VisualFeedForwardGate: visual(3), VisualFeedForwardUp: visual(4),
			VisualFeedForwardDown: visual(5),
		}},
	})
	got := make(map[string]bool, len(selected))
	for _, info := range selected {
		got[info.Name] = true
	}
	for _, name := range names {
		if !got[name] {
			t.Fatalf("selected tensors omit %q", name)
		}
	}
	ngram := gguf.TensorInfo{Name: "per_layer_token_embd.weight"}
	for _, test := range []struct {
		name    string
		weights model.Weights
		want    int
	}{
		{"file-backed-ngram", model.Weights{TokenEmbedding: infos[0], NGramTokenEmbedding: &ngram}, 1},
		{"per-layer-embedding", model.Weights{TokenEmbedding: infos[0], PerLayerTokenEmbedding: &ngram}, 2},
	} {
		t.Run(test.name, func(t *testing.T) {
			got := selectedModelTensors(&gguf.File{Tensors: []gguf.TensorInfo{infos[0], ngram}}, test.weights)
			if len(got) != test.want || got[0].Name != infos[0].Name {
				t.Fatalf("selected tensors = %v", got)
			}
		})
	}
}

func TestF32RequiredModelTensorsIncludesConvolutionKernels(t *testing.T) {
	infos := []gguf.TensorInfo{
		{Name: "ssm"}, {Name: "q"}, {Name: "k"}, {Name: "v"}, {Name: "short"}, {Name: "ngram"},
	}
	pointer := func(index int) *gguf.TensorInfo { return &infos[index] }
	names := f32RequiredModelTensors(model.Weights{Layers: []model.LayerWeights{{
		SSMConv1D: pointer(0), SSMQueryConv: pointer(1), SSMKeyConv: pointer(2),
		SSMValueConv: pointer(3), ShortConvKernel: pointer(4), NGramConv: pointer(5),
	}}})
	for _, info := range infos {
		if _, ok := names[info.Name]; !ok {
			t.Fatalf("F32-required tensors omit %q", info.Name)
		}
	}
}

func TestApplyEmbeddingOverrides(t *testing.T) {
	activation := reference.Value{
		Shape: tensor.MustShape(3, 3),
		Data:  []float32{1, 2, 3, 4, 5, 6, 7, 8, 9},
	}
	err := applyEmbeddingOverrides(&activation, []modelapi.EmbeddingOverride{
		{TokenIndex: 1, Embedding: []float32{10, 11, 12}},
	})
	testcheck.NoError(t, err)
	want := []float32{1, 2, 3, 10, 11, 12, 7, 8, 9}
	for index := range want {
		if activation.Data[index] != want[index] {
			t.Fatalf("embedding[%d] = %v, want %v", index, activation.Data[index], want[index])
		}
	}
}

func TestApplyGemmaRawEmbeddingOverridesScalesOnlyTokens(t *testing.T) {
	activation := reference.Value{
		Shape: tensor.MustShape(2, 2),
		Data:  []float32{1, 2, 3, 4},
	}
	err := applyScaledRawEmbeddingOverrides(&activation, []modelapi.EmbeddingOverride{
		{TokenIndex: 1, Embedding: []float32{5, 6}},
	}, 2)
	testcheck.NoError(t, err)
	want := []float32{2, 4, 5, 6}
	for index, value := range want {
		if activation.Data[index] != value {
			t.Fatalf("activation[%d] = %g, want %g", index, activation.Data[index], value)
		}
	}
}

func TestApplyEmbeddingOverridesRejectsInvalidInput(t *testing.T) {
	tests := []struct {
		name      string
		overrides []modelapi.EmbeddingOverride
		contains  string
	}{
		{"index", []modelapi.EmbeddingOverride{{TokenIndex: 2, Embedding: []float32{1, 2}}}, "out of range"},
		{"width", []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: []float32{1}}}, "width"},
		{"duplicate", []modelapi.EmbeddingOverride{
			{TokenIndex: 0, Embedding: []float32{1, 2}},
			{TokenIndex: 0, Embedding: []float32{3, 4}},
		}, "duplicate"},
		{"non-finite", []modelapi.EmbeddingOverride{{TokenIndex: 0, Embedding: []float32{1, float32(math.NaN())}}}, "non-finite"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			activation := reference.Value{Shape: tensor.MustShape(2, 2), Data: make([]float32, 4)}
			err := applyEmbeddingOverrides(&activation, test.overrides)
			if err == nil || !strings.Contains(err.Error(), test.contains) {
				t.Fatalf("error = %v, want containing %q", err, test.contains)
			}
		})
	}
}

func TestMultimodalInputAdmission(t *testing.T) {
	t.Parallel()
	for _, architecture := range []string{"qwen3vl", "glm4", "hunyuan-dense"} {
		supported := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture}, AttentionSpec: model.AttentionSpec{RopeSections: [4]int32{2, 2, 0, 0}}}}}
		supported = attachFixtureProgram(supported)
		_, _, err := forwardProjected(t, supported, nil, modelapi.ProjectedInputs{MultiAxisPositions: &modelapi.MultiAxisPositions{}})
		if err == nil || !strings.Contains(err.Error(), "token sequence is empty") {
			t.Fatalf("%s multimodal error = %v", architecture, err)
		}
	}

	unsupported := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama"}}}}
	unsupported = attachFixtureProgram(unsupported)
	_, _, err := forwardProjected(t, unsupported, []tokenizer.TokenID{0}, modelapi.ProjectedInputs{MultiAxisPositions: &modelapi.MultiAxisPositions{}})
	if err == nil || !strings.Contains(err.Error(), "does not support") {
		t.Fatalf("unsupported multimodal error = %v", err)
	}
}

func TestMultimodalInputRejectsIncompleteAxes(t *testing.T) {
	t.Parallel()
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen3vl", ContextLength: 4}, AttentionSpec: model.AttentionSpec{RopeSections: [4]int32{1, 1, 0, 0}}}}}
	runner = attachFixtureProgram(runner)
	positions := modelapi.MultiAxisPositions{{0}, {0}, nil, {0}}
	_, _, err := forwardProjected(t, runner, []tokenizer.TokenID{0}, modelapi.ProjectedInputs{MultiAxisPositions: &positions})
	if err == nil || !strings.Contains(err.Error(), "position 2") {
		t.Fatalf("incomplete multi-axis error = %v", err)
	}
}

// forwardProjected runs the cached forward that Generate enters for projected inputs.
//   - it holds the runner's lock because that forward requires it
//   - the forward starts with no cache
func forwardProjected(
	t *testing.T,
	runner *Runner,
	tokenIDs []tokenizer.TokenID,
	inputs modelapi.ProjectedInputs,
) (reference.Value, *KVCache, error) {
	t.Helper()
	runner.mu.Lock()
	defer runner.mu.Unlock()
	return heldForTest(runner).forwardCachedWithProjectedInputsLocked(t.Context(), tokenIDs, nil, inputs)
}

func TestProjectedInputDeepstackAdmission(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{CommonSpec: model.CommonSpec{Architecture: "granite", EmbeddingLength: 2}, MultimodalSpec: model.MultimodalSpec{DeepstackLayerCount: 1,
		DeepstackMapping: []int32{0, 1}},
	}}}
	runner = attachFixtureProgram(runner)
	_, _, err := forwardProjected(
		t, runner, nil,
		modelapi.ProjectedInputs{DeepstackEmbeddings: []reference.Value{{}}},
	)
	if err == nil || !strings.Contains(err.Error(), "token sequence is empty") {
		t.Fatalf("Granite projected input error = %v", err)
	}
}

func TestProjectedAttentionBlockIDs(t *testing.T) {
	blocks := []modelapi.AttentionBlock{{Start: 1, End: 3}, {Start: 4, End: 5}}
	ids, err := projectedAttentionBlockIDs(
		model.AttentionBlocksUncached, 6, false, blocks,
	)
	testcheck.NoError(t, err)
	want := []float32{-1, 0, 0, -1, 1, -1}
	if !slices.Equal(ids, want) {
		t.Fatalf("attention block IDs = %v, want %v", ids, want)
	}
	if _, err = projectedAttentionBlockIDs(
		model.AttentionBlocksNone, 6, false, blocks,
	); err == nil || !strings.Contains(err.Error(), "does not support") {
		t.Fatalf("unsupported block error = %v", err)
	}
	if _, err = projectedAttentionBlockIDs(
		model.AttentionBlocksUncached, 6, true, blocks,
	); err == nil || !strings.Contains(err.Error(), "uncached") {
		t.Fatalf("cached block error = %v", err)
	}
	if _, err = projectedAttentionBlockIDs(
		model.AttentionBlocksUncached, 6, false,
		[]modelapi.AttentionBlock{{Start: 1, End: 4}, {Start: 3, End: 5}},
	); err == nil || !strings.Contains(err.Error(), "overlaps") {
		t.Fatalf("overlap error = %v", err)
	}
}

func TestAppendUniqueGraphOutputs(t *testing.T) {
	builder := tensor.NewBuilder()
	first := builder.Input("first", dtype.F32, tensor.MustShape(1))
	second := builder.Input("second", dtype.F32, tensor.MustShape(1))
	outputs := []*tensor.Tensor{first}
	outputs = appendUniqueGraphOutputs(
		outputs, map[*tensor.Tensor]struct{}{first: {}}, first, second, second,
	)
	if !slices.Equal(outputs, []*tensor.Tensor{first, second}) {
		t.Fatalf("unique graph outputs = %v", outputs)
	}
}

func TestCompileProjectedRequestPlan(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{spec: model.Spec{
		CommonSpec: model.CommonSpec{Architecture: "gemma4", ContextLength: 2, EmbeddingLength: 4},
	}}}
	runner = attachFixtureProgram(runner)
	plan := testcheck.Must(runner.compileProjectedRequestPlan(2, false, modelapi.ProjectedInputs{
		BidirectionalAttentionBlocks: []modelapi.AttentionBlock{{Start: 0, End: 2}},
	}))(t)
	if plan.overridePolicy != model.EmbeddingOverrideRawScaled || plan.multiPositions != nil ||
		!slices.Equal(plan.attentionBlockIDs, []float32{0, 0}) || plan.visualMode {
		t.Fatalf("projected request plan = %+v", plan)
	}
}

func TestProjectedInputsSignatureIncludesMediaPayload(t *testing.T) {
	first := modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{
		TokenIndex: 2, Embedding: []float32{1, 2},
	}}}
	second := modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{
		TokenIndex: 2, Embedding: []float32{1, 3},
	}}}
	if projectedInputsSignature(first) == projectedInputsSignature(second) {
		t.Fatal("distinct projected media produced one cache signature")
	}
	first.DeepstackEmbeddings = []reference.Value{{Shape: tensor.MustShape(2, 3), Data: []float32{0, 0, 0, 0, 1, 2}}}
	before := projectedInputsSignature(first)
	first.DeepstackEmbeddings[0].Data[5] = 3
	if before == projectedInputsSignature(first) {
		t.Fatal("changed tower stream reused a media signature")
	}
}

func TestDeepstackLayerMapping(t *testing.T) {
	base := reference.Value{Shape: tensor.MustShape(1, 1), Data: []float32{10}}
	streams := []reference.Value{
		{Shape: base.Shape, Data: []float32{20}},
		{Shape: base.Shape, Data: []float32{30}},
	}
	granite := model.Spec{CommonSpec: model.CommonSpec{Architecture: "granite", BlockCount: 4}, MultimodalSpec: model.MultimodalSpec{DeepstackLayerCount: 2,
		DeepstackMapping: []int32{0, 2, -1, 1}},
	}
	granite = bindFixtureSpec(granite)
	for _, test := range []struct {
		layer uint32
		want  float32
		ok    bool
	}{
		{layer: 0},
		{layer: 1, want: 30, ok: true},
		{layer: 2},
		{layer: 3, want: 20, ok: true},
	} {
		got := deepstackInputForLayer(fixtureLayerPlan(granite, int(test.layer)).DeepstackBefore, base, streams)
		if (got != nil) != test.ok || got != nil && got.Data[0] != test.want {
			t.Fatalf("Granite layer %d stream = %v, want %v/%v", test.layer, got, test.want, test.ok)
		}
	}
	for _, architecture := range []string{"qwen3vl", "qwen3vlmoe"} {
		qwen := model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture, BlockCount: 2}, MultimodalSpec: model.MultimodalSpec{DeepstackLayerCount: 2}}
		qwen = bindFixtureSpec(qwen)
		for layer, want := range []float32{20, 30} {
			got := deepstackInputForLayer(fixtureLayerPlan(qwen, layer).DeepstackAfter, base, streams)
			if got == nil || got.Data[0] != want {
				t.Fatalf("%s layer %d stream = %v, want %v", architecture, layer, got, want)
			}
		}
		if got := deepstackInputForLayer(fixtureLayerPlan(qwen, 0).DeepstackBefore, base, streams); got != nil {
			t.Fatalf("%s pre-layer stream = %v", architecture, got)
		}
	}
	if got := deepstackInputForLayer(model.DeepstackSource(-3), base, streams); got != nil {
		t.Fatalf("invalid deepstack source = %v", got)
	}
}

func TestAddDeepstackEmbedding(t *testing.T) {
	shape := tensor.MustShape(2, 2)
	got := testcheck.Must(addDeepstackEmbedding(
		reference.Value{Shape: shape, Data: []float32{1, 2, 3, 4}},
		reference.Value{Shape: shape, Data: []float32{10, 20, 30, 40}},
	))(t)
	want := []float32{11, 22, 33, 44}
	for index := range want {
		if got.Data[index] != want[index] {
			t.Fatalf("deepstack sum[%d] = %v, want %v", index, got.Data[index], want[index])
		}
	}
}

func TestProjectedPromptRejectsInvalidRowsBeforeDeviceGather(t *testing.T) {
	r := fixtureRunner(model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen4exp", ContextLength: 2, EmbeddingLength: 4}}, model.Weights{})
	row := modelapi.EmbeddingOverride{TokenIndex: 1, Embedding: []float32{1, 2, 3, 4}}
	check := func(rows ...modelapi.EmbeddingOverride) error {
		_, err := r.compileProjectedRequestPlan(2, false, modelapi.ProjectedInputs{EmbeddingOverrides: rows})
		return err
	}
	testcheck.NoError(t, check(row))
	for _, rows := range [][]modelapi.EmbeddingOverride{
		{row, row}, {{TokenIndex: 2, Embedding: row.Embedding}}, {{Embedding: row.Embedding[:3]}}, {{Embedding: []float32{1, 2, 3, float32(math.Inf(1))}}},
	} {
		if check(rows...) == nil {
			t.Errorf("accepted invalid projected rows %v", rows)
		}
	}
}
