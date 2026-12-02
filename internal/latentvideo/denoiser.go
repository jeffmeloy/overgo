// Latent-video denoiser: a conditioned diffusion transformer routed through
// the shared tensor graph. Two graphs own the compute: a context graph
// projecting the text context to per-block cross-attention K/V once per
// branch, and a step graph running patch embedding, every transformer
// block, and the modulated head. The graph is the single arithmetic
// definition; reference and CUDA executors both consume it. Host boundaries
// are layout-only (patchify/unpatchify) plus the sampling/timestep math in
// sampler.go and timestep.go.
package latentvideo

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/model"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// DenoiserPolicy: published pipeline facts the checkpoint cannot carry.
type DenoiserPolicy struct {
	NumTrainTimesteps   int
	SinusoidalPeriod    int
	RotaryFrequencyBase float64
	VAEStride           [tensor.TripleExtent]int
}

// wanImageContextLen is the CLIP-vision token count (256 patches + 1 CLS)
// prepended to text tokens in Wan 2.1 I2V / Fun checkpoints.
const wanImageContextLen = 257

// DenoiserConfig: checkpoint config.json facts plus policy.
type DenoiserConfig struct {
	Dim, FFNDim, FreqDim int
	InDim, OutDim        int
	NumHeads, NumLayers  int
	TextLen              int
	HasImageBranch       bool
	ImageContextLen      int
	HasCameraAdapter     bool
	Eps                  float64
	PatchSize            [tensor.TripleExtent]int
	Policy               DenoiserPolicy
}

func detectImageBranch(source *safetensors.Source) (bool, int) {
	if _, ok := source.Tensors["blocks.0.cross_attn.k_img.weight"]; ok {
		return true, wanImageContextLen
	}
	return false, 0
}

func detectCameraAdapter(source *safetensors.Source) bool {
	_, ok := source.Tensors["control_adapter.conv.weight"]
	return ok
}

// LoadDenoiserConfig: config.json plus the patch geometry carried by the
// patch embedding tensor shape, or, for a single repackaged .safetensors file
// carrying no config.json beside it, derived directly from its tensor shapes.
func LoadDenoiserConfig(dir string, policy DenoiserPolicy) (DenoiserConfig, error) {
	source, err := openDenoiserSource(dir)
	if err != nil {
		return DenoiserConfig{}, err
	}
	defer source.Close()
	patch, ok := source.Tensors["patch_embedding.weight"]
	if !ok {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: patch_embedding.weight rank-5 tensor is absent")
	}
	patchShape, err := safetensors.HostShape(patch, tensor.MaxDimensions+tensor.SingletonExtent)
	if err != nil {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: patch embedding: %w", err)
	}
	patchSize := [tensor.TripleExtent]int{
		patchShape[tensor.PairedExtent],
		patchShape[tensor.TripleExtent],
		patchShape[tensor.MaxDimensions],
	}
	raw, readErr := os.ReadFile(filepath.Join(dir, "config.json"))
	if readErr != nil {
		if !isSafetensorsPath(dir) {
			return DenoiserConfig{}, readErr
		}
		return deriveDenoiserConfigFromTensors(source, patchShape, patchSize, policy)
	}
	var parsed struct {
		Dim       int     `json:"dim"`
		FFNDim    int     `json:"ffn_dim"`
		FreqDim   int     `json:"freq_dim"`
		InDim     int     `json:"in_dim"`
		OutDim    int     `json:"out_dim"`
		NumHeads  int     `json:"num_heads"`
		NumLayers int     `json:"num_layers"`
		TextLen   int     `json:"text_len"`
		Eps       float64 `json:"eps"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return DenoiserConfig{}, err
	}
	hasImageBranch, imageContextLen := detectImageBranch(source)
	cfg := DenoiserConfig{
		Dim: parsed.Dim, FFNDim: parsed.FFNDim, FreqDim: parsed.FreqDim,
		InDim: parsed.InDim, OutDim: parsed.OutDim,
		NumHeads: parsed.NumHeads, NumLayers: parsed.NumLayers,
		TextLen: parsed.TextLen, HasImageBranch: hasImageBranch, ImageContextLen: imageContextLen,
		HasCameraAdapter: detectCameraAdapter(source),
		Eps:              parsed.Eps,
		PatchSize:        patchSize,
		Policy:           policy,
	}
	if !checked.Equal(cfg.Dim, patchShape[tensor.FirstOffset]) {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: patch embedding shape %v incompatible with dim=%d", patch.Shape, cfg.Dim)
	}
	if !checked.Equal(cfg.InDim, patchShape[tensor.SingletonExtent]) {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: patch embedding shape %v incompatible with dim=%d in_dim=%d", patch.Shape, cfg.Dim, cfg.InDim)
	}
	return cfg, cfg.validate()
}

// deriveDenoiserConfigFromTensors reconstructs Wan's DenoiserConfig from a
// single-file safetensors checkpoint's tensor shapes (no config.json beside it).
func deriveDenoiserConfigFromTensors(source *safetensors.Source, patchShape []int, patchSize [tensor.TripleExtent]int, policy DenoiserPolicy) (DenoiserConfig, error) {
	dim, inDim := patchShape[tensor.FirstOffset], patchShape[tensor.SingletonExtent]
	const wanHeadDim, wanTextLen, wanEps = 128, 512, 1e-6
	numHeads, ok := checked.DivExactInt(dim, wanHeadDim)
	if !ok {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: dim %d not divisible by head dim %d", dim, wanHeadDim)
	}
	ffn, ok := source.Tensors["blocks.0.ffn.0.weight"]
	if !ok || len(ffn.Shape) != tensor.PairedExtent {
		return DenoiserConfig{}, errors.New("denoiser config: blocks.0.ffn.0.weight missing or not 2-d")
	}
	time0, ok := source.Tensors["time_embedding.0.weight"]
	if !ok || len(time0.Shape) != tensor.PairedExtent {
		return DenoiserConfig{}, errors.New("denoiser config: time_embedding.0.weight missing or not 2-d")
	}
	head, ok := source.Tensors["head.head.weight"]
	if !ok || len(head.Shape) != tensor.PairedExtent {
		return DenoiserConfig{}, errors.New("denoiser config: head.head.weight missing or not 2-d")
	}
	patchVol := patchSize[0] * patchSize[1] * patchSize[2]
	outDim, ok := checked.DivExactInt(int(head.Shape[0]), patchVol)
	if !ok {
		return DenoiserConfig{}, fmt.Errorf("denoiser config: head.head.weight rows %d not divisible by patch volume %d", head.Shape[0], patchVol)
	}
	layers := 0
	for {
		if _, exists := source.Tensors[denoiserBlockPrefix(layers)+"modulation"]; !exists {
			break
		}
		layers++
	}
	hasImageBranch, imageContextLen := detectImageBranch(source)
	cfg := DenoiserConfig{
		Dim: dim, FFNDim: int(ffn.Shape[0]), FreqDim: int(time0.Shape[1]),
		InDim: inDim, OutDim: outDim, NumHeads: numHeads, NumLayers: layers,
		TextLen: wanTextLen, HasImageBranch: hasImageBranch, ImageContextLen: imageContextLen,
		HasCameraAdapter: detectCameraAdapter(source),
		Eps:              wanEps, PatchSize: patchSize, Policy: policy,
	}
	return cfg, cfg.validate()
}

func (c DenoiserConfig) validate() error {
	for _, field := range [...]struct {
		name  string
		value int
	}{
		{"dim", c.Dim}, {"ffn_dim", c.FFNDim}, {"freq_dim", c.FreqDim},
		{"in_dim", c.InDim}, {"out_dim", c.OutDim}, {"num_heads", c.NumHeads},
		{"num_layers", c.NumLayers}, {"text_len", c.TextLen},
		{"num_train_timesteps", c.Policy.NumTrainTimesteps},
		{"sinusoidal_period", c.Policy.SinusoidalPeriod},
	} {
		if !checked.PositiveInts(field.value) {
			return fmt.Errorf("denoiser config: %s must be positive, got %d", field.name, field.value)
		}
	}
	if !checked.PositiveFinite64(c.Eps) || !checked.PositiveFinite64(c.Policy.RotaryFrequencyBase) {
		return fmt.Errorf("denoiser config: eps/rotary base must be positive")
	}
	headWidth, ok := checked.DivExactInt(c.Dim, c.NumHeads)
	if !ok {
		return fmt.Errorf("denoiser config: dim %d must split across heads (%d)", c.Dim, c.NumHeads)
	}
	if !checked.EvenInt(headWidth) {
		return fmt.Errorf("denoiser config: dim %d must split into even-width heads (%d)", c.Dim, c.NumHeads)
	}
	for axis := range c.PatchSize {
		if !checked.PositiveInts(c.PatchSize[axis], c.Policy.VAEStride[axis]) {
			return fmt.Errorf("denoiser config: patch/vae stride axis %d must be positive", axis)
		}
	}
	return nil
}

func (c DenoiserConfig) patchIn() int {
	return c.InDim * c.PatchSize[0] * c.PatchSize[1] * c.PatchSize[2]
}

func (c DenoiserConfig) patchOut() int {
	return c.OutDim * c.PatchSize[0] * c.PatchSize[1] * c.PatchSize[2]
}

// LatentGeometry: compiled latent extent for one requested clip. Channels is
// the VAE latent channel count (OutDim, 16); InputChannels is the denoiser's
// patch-embedding input width (InDim: 16 for T2V, 36 for InP, 48 for Control,
// 32 for Camera).
type LatentGeometry struct {
	Channels                                int
	InputChannels                           int
	LatentFrames, LatentHeight, LatentWidth int
	Grid                                    [3]int
	Seq                                     int
}

func (c DenoiserConfig) CompileLatentGeometry(frames, width, height int) (LatentGeometry, error) {
	volume, err := media.DownsampledVolume(frames, height, width, c.Policy.VAEStride)
	if err != nil {
		return LatentGeometry{}, fmt.Errorf("latent geometry: %w", err)
	}
	geometry := LatentGeometry{
		Channels:      c.OutDim,
		InputChannels: c.InDim,
		LatentFrames:  volume.Frames,
		LatentHeight:  volume.Height,
		LatentWidth:   volume.Width,
	}
	geometry.Grid, err = media.VolumePatchGrid(volume, c.PatchSize)
	if err != nil {
		return LatentGeometry{}, fmt.Errorf("latent geometry: %w", err)
	}
	geometry.Seq, err = media.VolumeElements(geometry.Grid)
	if err != nil {
		return LatentGeometry{}, fmt.Errorf("latent geometry: %w", err)
	}
	return geometry, nil
}

func (g LatentGeometry) Elements() int {
	return g.Channels * g.LatentFrames * g.LatentHeight * g.LatentWidth
}

// InputElements is the flattened element count of one denoiser input tensor
// (InputChannels * LatentFrames * LatentHeight * LatentWidth), defaulting to
// Channels when InputChannels was left unset in struct-literal tests.
func (g LatentGeometry) InputElements() int {
	channels := g.InputChannels
	if channels <= 0 {
		channels = g.Channels
	}
	return channels * g.LatentFrames * g.LatentHeight * g.LatentWidth
}

// DenoiserWeights: the full F32 tensor set, loaded once and shared by both
// graphs without duplication.
// DenoiserWeights: a denoiser's tensors by name. A loaded set holds every
// tensor decoded to F32. An opened one holds the timestep conditioning's, which
// compile reads, and decodes each other tensor only as it is taken (each), from
// a source it keeps open until Close, so a session's upload holds one of them
// on the host at a time.
type DenoiserWeights struct {
	values map[string][]float32
	// open decodes one of names, the tensors values does not hold, sorted.
	open  func(name string) ([]float32, error)
	names []string
	close func() error
	Bytes int64
}

func (w *DenoiserWeights) tensor(name string) []float32 {
	if w == nil {
		return nil
	}
	return w.values[name]
}

// decoded is a tensor's F32 values: held, or decoded from an opened set's source.
func (w *DenoiserWeights) decoded(name string) ([]float32, error) {
	if values, held := w.values[name]; held || w.open == nil {
		return values, nil
	}
	return w.open(name)
}

// each gives every tensor to take in turn, the held ones first, decoding each
// other one only for the call that takes it.
func (w *DenoiserWeights) each(take func(name string, values []float32) error) error {
	for _, name := range slices.Sorted(maps.Keys(w.values)) {
		if err := take(name, w.values[name]); err != nil {
			return err
		}
	}
	for _, name := range w.names {
		values, err := w.open(name)
		if err != nil {
			return fmt.Errorf("denoiser weights %s payload: %w", name, err)
		}
		if err := take(name, values); err != nil {
			return err
		}
	}
	return nil
}

// Close gives back the source an opened set decodes from; it decodes nothing after.
func (w *DenoiserWeights) Close() error {
	if w == nil || w.close == nil {
		return nil
	}
	close := w.close
	w.open, w.names, w.close = nil, nil, nil
	return close()
}

// timestepTensors are the timestep conditioning's tensors, which compile reads from the host (TimestepWeights).
var timestepTensors = []string{
	"time_embedding.0.weight", "time_embedding.0.bias", "time_embedding.2.weight", "time_embedding.2.bias",
	"time_projection.1.weight", "time_projection.1.bias",
}

func denoiserBlockPrefix(layer int) string {
	return fmt.Sprintf("blocks.%d.", layer)
}

// denoiserTensorLengths: complete name -> element-count contract.
func denoiserTensorLengths(c DenoiserConfig) map[string]int {
	d, f := c.Dim, c.FFNDim
	lengths := map[string]int{
		"patch_embedding.weight":   d * c.patchIn(),
		"patch_embedding.bias":     d,
		"time_embedding.0.weight":  d * c.FreqDim,
		"time_embedding.0.bias":    d,
		"time_embedding.2.weight":  d * d,
		"time_embedding.2.bias":    d,
		"time_projection.1.weight": 6 * d * d,
		"time_projection.1.bias":   6 * d,
		"head.modulation":          2 * d,
		"head.head.weight":         c.patchOut() * d,
		"head.head.bias":           c.patchOut(),
	}
	for layer := 0; layer < c.NumLayers; layer++ {
		prefix := denoiserBlockPrefix(layer)
		for _, attention := range []string{"self_attn.", "cross_attn."} {
			for _, projection := range []string{"q", "k", "v", "o"} {
				lengths[prefix+attention+projection+".weight"] = d * d
				lengths[prefix+attention+projection+".bias"] = d
			}
			lengths[prefix+attention+"norm_q.weight"] = d
			lengths[prefix+attention+"norm_k.weight"] = d
		}
		if c.HasImageBranch {
			for _, projection := range []string{"k_img", "v_img"} {
				lengths[prefix+"cross_attn."+projection+".weight"] = d * d
				lengths[prefix+"cross_attn."+projection+".bias"] = d
			}
			lengths[prefix+"cross_attn.norm_k_img.weight"] = d
		}
		lengths[prefix+"ffn.0.weight"] = f * d
		lengths[prefix+"ffn.0.bias"] = f
		lengths[prefix+"ffn.2.weight"] = d * f
		lengths[prefix+"ffn.2.bias"] = d
		lengths[prefix+"modulation"] = 6 * d
		lengths[prefix+"norm3.weight"] = d
		lengths[prefix+"norm3.bias"] = d
	}
	return lengths
}

// LoadDenoiserWeights: reads every denoiser tensor as F32 exactly once.
func LoadDenoiserWeights(dir string, c DenoiserConfig) (*DenoiserWeights, error) {
	weights, err := openDenoiserWeights(dir, c)
	if err != nil {
		return nil, err
	}
	err = weights.each(func(name string, values []float32) error {
		weights.values[name] = values
		return nil
	})
	return weights, errors.Join(err, weights.Close())
}

// openDenoiserWeights checks every denoiser tensor's storage and decodes the
// timestep conditioning's; each other tensor is decoded as it is taken, from
// the source the set keeps open until Close.
func openDenoiserWeights(dir string, c DenoiserConfig) (_ *DenoiserWeights, err error) {
	source, err := openDenoiserSource(dir)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, source.Close())
		}
	}()
	lengths := denoiserTensorLengths(c)
	weights := &DenoiserWeights{values: make(map[string][]float32, len(timestepTensors)), close: source.Close}
	for name, want := range lengths {
		payload, ok := source.Tensors[name]
		if !ok {
			return nil, fmt.Errorf("denoiser weights: tensor %s is absent", name)
		}
		if (payload.DType != "F32" && payload.DType != "F16" && payload.DType != "BF16") || payload.Elements() != uint64(want) {
			return nil, fmt.Errorf("denoiser weights: tensor %s dtype=%s elements=%d, want F32/F16/BF16 %d", name, payload.DType, payload.Elements(), want)
		}
		weights.Bytes += payload.Size()
		if !slices.Contains(timestepTensors, name) {
			weights.names = append(weights.names, name)
		} else if weights.values[name], err = safetensors.ReadF32(payload); err != nil {
			return nil, fmt.Errorf("denoiser weights %s payload: %w", name, err)
		}
	}
	slices.Sort(weights.names)
	weights.open = func(name string) ([]float32, error) { return safetensors.ReadF32(source.Tensors[name]) }
	return weights, nil
}

// TimestepWeights: the timestep-conditioning slices bound to this artifact.
func (w *DenoiserWeights) TimestepWeights(c DenoiserConfig) TimestepConditioningWeights {
	return TimestepConditioningWeights{
		Embed0W: w.tensor("time_embedding.0.weight"), Embed0B: w.tensor("time_embedding.0.bias"),
		Embed2W: w.tensor("time_embedding.2.weight"), Embed2B: w.tensor("time_embedding.2.bias"),
		ProjectW: w.tensor("time_projection.1.weight"), ProjectB: w.tensor("time_projection.1.bias"),
		FreqDim: c.FreqDim, Dim: c.Dim, Period: c.Policy.SinusoidalPeriod,
	}
}

// DenoiserProgram: both compiled graphs plus their weight bindings.
type DenoiserProgram struct {
	Config   DenoiserConfig
	Geometry LatentGeometry

	// matmulWeightType: storage type of every rank-2 projection weight input
	// (F32 exact; BF16 = storage rounding for the device tensor-core path).
	matmulWeightType dtype.Type
	matmulCompute    tensor.MulMatCompute
	blockOptions     model.ConditionedDiffusionBlockOptions
	history          denoiserHistory
	attention        sampling.NormalizedAttention
	weightNames      []string

	weights         *DenoiserWeights
	timestepWeights TimestepConditioningWeights

	contextInput        *tensor.Tensor
	imageContextInput   *tensor.Tensor
	contextWeightInputs tensor.WeightBindings
	contextKeys         []*tensor.Tensor
	contextValues       []*tensor.Tensor

	stepPatch       *tensor.Tensor
	stepCameraBias  *tensor.Tensor
	stepBlockE      *tensor.Tensor
	stepHeadE       *tensor.Tensor
	stepCrossKeys   []*tensor.Tensor
	stepCrossValues []*tensor.Tensor
	// stepNegativeKeys and stepNegativeValues are each block's inputs of a negative context's keys and values, which
	// NAG guides its cross-attention away from; a program without NAG has none.
	stepNegativeKeys   []*tensor.Tensor
	stepNegativeValues []*tensor.Tensor
	stepHistoryKeys    []*tensor.Tensor
	stepHistoryVals    []*tensor.Tensor
	currentSelfKeys    []*tensor.Tensor
	currentSelfVals    []*tensor.Tensor
	stepWeightInputs   tensor.WeightBindings

	// Blocks expose every intra-block seam for parity probes; Head is the
	// [patchOut, seq] pre-unpatchify output.
	Blocks []model.ConditionedDiffusionBlockResult
	Head   *tensor.Tensor

	// Paired CFG graphs (batch=2) sharing identical weight bindings with the
	// single-branch graphs; built when neither NAG nor chunk history is active.
	pairContextInput        *tensor.Tensor
	pairImageContextInput   *tensor.Tensor
	pairContextWeightInputs tensor.WeightBindings
	pairContextKeys         []*tensor.Tensor
	pairContextValues       []*tensor.Tensor
	pairStepPatch           *tensor.Tensor
	pairStepCameraBias      *tensor.Tensor
	pairStepBlockE          *tensor.Tensor
	pairStepHeadE           *tensor.Tensor
	pairStepCrossKeys       []*tensor.Tensor
	pairStepCrossValues     []*tensor.Tensor
	pairStepWeightInputs    tensor.WeightBindings
	PairHead                *tensor.Tensor
}

func crossContextWeights(bind tensor.WeightInputs, prefix, suffix string, d uint64) model.ConditionedDiffusionAttentionWeights {
	return model.ConditionedDiffusionAttentionWeights{
		Key:       bind.Input(prefix+"k"+suffix+".weight", d, d),
		KeyBias:   bind.Input(prefix+"k"+suffix+".bias", d),
		Value:     bind.Input(prefix+"v"+suffix+".weight", d, d),
		ValueBias: bind.Input(prefix+"v"+suffix+".bias", d),
		KeyNorm:   bind.Input(prefix+"norm_k"+suffix+".weight", d),
	}
}

func attentionQueryOutputWeights(bind tensor.WeightInputs, prefix string, d uint64) model.ConditionedDiffusionAttentionWeights {
	return model.ConditionedDiffusionAttentionWeights{
		Query: bind.Input(prefix+"q.weight", d, d), QueryBias: bind.Input(prefix+"q.bias", d),
		Output: bind.Input(prefix+"o.weight", d, d), OutputBias: bind.Input(prefix+"o.bias", d),
		QueryNorm: bind.Input(prefix+"norm_q.weight", d),
	}
}

func selfAttentionWeights(bind tensor.WeightInputs, prefix string, d uint64) model.ConditionedDiffusionAttentionWeights {
	weights := attentionQueryOutputWeights(bind, prefix, d)
	weights.Key = bind.Input(prefix+"k.weight", d, d)
	weights.KeyBias = bind.Input(prefix+"k.bias", d)
	weights.Value = bind.Input(prefix+"v.weight", d, d)
	weights.ValueBias = bind.Input(prefix+"v.bias", d)
	weights.KeyNorm = bind.Input(prefix+"norm_k.weight", d)
	return weights
}

// DenoiserPrecision: storage-rounding levers. MatmulWeights selects the
// rank-2 projection weight storage (F32 exact; BF16 device tensor-core
// path). RoundAttentionStorage declares BF16 rounding of attention q/k/v in
// the graph (backends may fuse to a tensor-core flash kernel).
type DenoiserPrecision struct {
	MatmulWeights         dtype.Type
	RoundAttentionStorage bool
	// EightBitAttention computes every block's attention in 8 bits (tensor.AttentionAttributes.EightBit), a speed
	// choice a request makes through its preset (generationPolicy.EightBitAttention).
	EightBitAttention bool
}

// denoiserHistory fixes one chunk's retained self-attention boundary.
type denoiserHistory struct {
	Tokens     int
	StartFrame int
}

// compileDenoiserProgramHistory adds retained rotated-K/value inputs.
func compileDenoiserProgramHistory(c DenoiserConfig, weights *DenoiserWeights, geometry LatentGeometry, precision DenoiserPrecision, history denoiserHistory, attention sampling.NormalizedAttention) (*DenoiserProgram, error) {
	if !checked.PositiveInts(history.Tokens, history.StartFrame) {
		return nil, fmt.Errorf("denoiser history: tokens/start frame must be positive")
	}
	return compileDenoiserProgram(c, weights, geometry, precision, history, attention)
}

// compileDenoiserProgram builds the context and step graphs; where attention is NAG's, each block's step graph takes a
// negative context's keys and values beside the prompt's (stepNegativeKeys) and guides its cross-attention by them.
func compileDenoiserProgram(c DenoiserConfig, weights *DenoiserWeights, geometry LatentGeometry, precision DenoiserPrecision, history denoiserHistory, attention sampling.NormalizedAttention) (*DenoiserProgram, error) {
	matmulWeightType := precision.MatmulWeights
	if weights == nil {
		return nil, fmt.Errorf("denoiser program: weights are nil")
	}
	if !checked.PositiveInts(geometry.Seq) {
		return nil, fmt.Errorf("denoiser program: geometry has no tokens")
	}
	switch matmulWeightType {
	case dtype.F32, dtype.BF16:
	default:
		return nil, fmt.Errorf("denoiser program: matmul weight type %s is unsupported", matmulWeightType)
	}
	matmulCompute := tensor.MulMatComputeExact
	if checked.Equal(matmulWeightType, dtype.BF16) {
		matmulCompute = tensor.MulMatComputeBF16TensorCore
	}
	d := uint64(c.Dim)
	heads := uint64(c.NumHeads)
	headWidth := d / heads
	textLen := uint64(c.TextLen)
	program := &DenoiserProgram{
		Config: c, Geometry: geometry, weights: weights,
		timestepWeights: weights.TimestepWeights(c), matmulWeightType: matmulWeightType,
		matmulCompute: matmulCompute, history: history, attention: attention,
	}
	options := model.ConditionedDiffusionBlockOptions{
		Dim: d, Heads: heads, FFNDim: uint64(c.FFNDim), Epsilon: float32(c.Eps),
		RotaryBase:            float32(c.Policy.RotaryFrequencyBase),
		AxisChannels:          model.ThreeAxisRotaryChannels(headWidth),
		RoundAttentionStorage: precision.RoundAttentionStorage,
		EightBitAttention:     precision.EightBitAttention,
		Attention:             [3]float64{attention.Scale, attention.Tau, attention.Alpha},
	}
	for axis := range options.AxisPositions {
		options.AxisPositions[axis] = make([]uint32, geometry.Seq)
	}
	for token := 0; token < geometry.Seq; token++ {
		spatial := geometry.Grid[1] * geometry.Grid[2]
		options.AxisPositions[0][token] = uint32(history.StartFrame + token/spatial)
		options.AxisPositions[1][token] = uint32(token % spatial / geometry.Grid[2])
		options.AxisPositions[2][token] = uint32(token % geometry.Grid[2])
	}
	program.blockOptions = options
	diffusion, err := model.CompileConditionedDiffusionProgram(options)
	if err != nil {
		return nil, err
	}

	// Context graph: per-block cross-attention K/V from text (and, for I2V / Fun
	// checkpoints carrying k_img/v_img/norm_k_img, CLIP-vision image) context.
	imgLen := uint64(c.ImageContextLen)
	type contextGraphSpec struct {
		input, imageInput *tensor.Tensor
		weightInputs      tensor.WeightBindings
		keys, values      []*tensor.Tensor
	}
	buildContext := func(batch uint64) (contextGraphSpec, error) {
		var spec contextGraphSpec
		contextBuilder := tensor.NewBuilder()
		contextBuilder.SetMulMatCompute(matmulCompute)
		contextBind := tensor.WeightInputs{Builder: contextBuilder, Bindings: &spec.weightInputs, MatrixType: matmulWeightType}
		spec.input = contextBuilder.Input("context", dtype.F32, tensor.MustShape(d, textLen*batch))
		if c.HasImageBranch {
			spec.imageInput = contextBuilder.Input("image_context", dtype.F32, tensor.MustShape(d, imgLen*batch))
		}
		capSlots := c.NumLayers
		if c.HasImageBranch {
			capSlots *= 2
		}
		spec.keys = make([]*tensor.Tensor, 0, capSlots)
		spec.values = make([]*tensor.Tensor, 0, capSlots)
		appendBranch := func(input *tensor.Tensor, tokens uint64, suffix string) error {
			for layer := 0; layer < c.NumLayers; layer++ {
				prefix := denoiserBlockPrefix(layer) + "cross_attn."
				key, value, err := diffusion.BuildCrossContext(
					contextBuilder, input, crossContextWeights(contextBind, prefix, suffix, d),
				)
				if err != nil {
					return fmt.Errorf("denoiser program context layer %d (%q): %w", layer, suffix, err)
				}
				if batch > 1 {
					key = contextBuilder.Reshape(key, headWidth, heads, tokens, batch)
					value = contextBuilder.Reshape(value, headWidth, heads, tokens, batch)
				}
				spec.keys = append(spec.keys, key)
				spec.values = append(spec.values, value)
			}
			return nil
		}
		if err := appendBranch(spec.input, textLen, ""); err != nil {
			return contextGraphSpec{}, err
		}
		if c.HasImageBranch {
			if err := appendBranch(spec.imageInput, imgLen, "_img"); err != nil {
				return contextGraphSpec{}, err
			}
		}
		if err := contextBuilder.Err(); err != nil {
			return contextGraphSpec{}, fmt.Errorf("denoiser program context graph: %w", err)
		}
		return spec, nil
	}

	singleCtx, err := buildContext(1)
	if err != nil {
		return nil, err
	}
	program.contextInput, program.imageContextInput = singleCtx.input, singleCtx.imageInput
	program.contextWeightInputs, program.contextKeys, program.contextValues = singleCtx.weightInputs, singleCtx.keys, singleCtx.values

	single, err := program.buildStepGraph(1, nil)
	if err != nil {
		return nil, err
	}
	program.stepPatch, program.stepCameraBias, program.stepBlockE, program.stepHeadE = single.patch, single.cameraBias, single.blockE, single.headE
	program.stepCrossKeys, program.stepCrossValues = single.crossKeys, single.crossValues
	program.stepNegativeKeys, program.stepNegativeValues = single.negativeKeys, single.negativeValues
	program.stepHistoryKeys, program.stepHistoryVals = single.historyKeys, single.historyValues
	program.currentSelfKeys, program.currentSelfVals = single.currentSelfKeys, single.currentSelfVals
	program.stepWeightInputs = single.weightInputs
	program.Blocks, program.Head = single.blocks, single.head
	for _, node := range single.weightInputs {
		program.weightNames = append(program.weightNames, node.Name)
	}
	for _, node := range singleCtx.weightInputs {
		if single.weightInputs.Node(node.Name) == nil {
			program.weightNames = append(program.weightNames, node.Name)
		}
	}

	if !attention.On() && !checked.PositiveInts(history.Tokens) {
		pairCtx, err := buildContext(tensor.PairedExtent)
		if err != nil {
			return nil, err
		}
		program.pairContextInput, program.pairImageContextInput = pairCtx.input, pairCtx.imageInput
		program.pairContextWeightInputs, program.pairContextKeys, program.pairContextValues = pairCtx.weightInputs, pairCtx.keys, pairCtx.values
		paired, err := program.buildStepGraph(tensor.PairedExtent, nil)
		if err != nil {
			return nil, err
		}
		program.pairStepPatch, program.pairStepCameraBias, program.pairStepBlockE, program.pairStepHeadE = paired.patch, paired.cameraBias, paired.blockE, paired.headE
		program.pairStepCrossKeys, program.pairStepCrossValues = paired.crossKeys, paired.crossValues
		program.pairStepWeightInputs = paired.weightInputs
		program.PairHead = paired.head
	}
	return program, nil
}

// stepGraphSpec holds one compiled step graph (single, paired, or skip-layer).
type stepGraphSpec struct {
	patch, cameraBias, blockE, headE, head *tensor.Tensor
	crossKeys, crossValues                 []*tensor.Tensor
	crossSourceIndices                     []int
	negativeKeys, negativeValues           []*tensor.Tensor
	historyKeys, historyValues             []*tensor.Tensor
	currentSelfKeys, currentSelfVals       []*tensor.Tensor
	weightInputs                           tensor.WeightBindings
	blocks                                 []model.ConditionedDiffusionBlockResult
}

func (p *DenoiserProgram) buildStepGraph(batch uint64, skipBlocks []int) (stepGraphSpec, error) {
	c := p.Config
	d := uint64(c.Dim)
	heads := uint64(c.NumHeads)
	headWidth := d / heads
	textLen := uint64(c.TextLen)
	imgLen := uint64(c.ImageContextLen)
	seq := uint64(p.Geometry.Seq)

	stepOptions := p.blockOptions
	stepOptions.Batch = batch
	stepDiffusion, err := model.CompileConditionedDiffusionProgram(stepOptions)
	if err != nil {
		return stepGraphSpec{}, err
	}
	var spec stepGraphSpec
	builder := tensor.NewBuilder()
	builder.SetMulMatCompute(p.matmulCompute)
	bind := tensor.WeightInputs{Builder: builder, Bindings: &spec.weightInputs, MatrixType: p.matmulWeightType}
	spec.patch = builder.Input("patch_tokens", dtype.F32, tensor.MustShape(uint64(c.patchIn()), seq*batch))
	spec.blockE = builder.Input("conditioning_block", dtype.F32, tensor.MustShape(uint64(media.PairedShiftScaleGateWidth(c.Dim))))
	spec.headE = builder.Input("conditioning_head", dtype.F32, tensor.MustShape(d))
	embedW := bind.Input("patch_embedding.weight", uint64(c.patchIn()), d)
	embedB := bind.Input("patch_embedding.bias", d)
	hidden := builder.Add(builder.MulMat(embedW, spec.patch), embedB)
	if c.HasCameraAdapter {
		spec.cameraBias = builder.Input("camera_bias", dtype.F32, tensor.MustShape(d, seq))
		if batch > 1 {
			hidden = builder.Reshape(builder.Add(builder.Reshape(hidden, d, seq, batch), spec.cameraBias), d, seq*batch)
		} else {
			hidden = builder.Add(hidden, spec.cameraBias)
		}
	}

	crossShape := tensor.MustShape(headWidth, heads, textLen)
	var imgCrossShape tensor.Shape
	if batch > 1 {
		crossShape = tensor.MustShape(headWidth, heads, textLen, batch)
		if c.HasImageBranch {
			imgCrossShape = tensor.MustShape(headWidth, heads, imgLen, batch)
		}
	} else if c.HasImageBranch {
		imgCrossShape = tensor.MustShape(headWidth, heads, imgLen)
	}
	var imgCrossKeys, imgCrossValues []*tensor.Tensor
	var imgCrossSourceIndices []int
	for layer := range c.NumLayers {
		if slices.Contains(skipBlocks, layer) {
			continue
		}
		prefix := denoiserBlockPrefix(layer)
		crossKey := builder.Input(prefix+"cross_key", dtype.F32, crossShape)
		crossValue := builder.Input(prefix+"cross_value", dtype.F32, crossShape)
		spec.crossKeys = append(spec.crossKeys, crossKey)
		spec.crossValues = append(spec.crossValues, crossValue)
		spec.crossSourceIndices = append(spec.crossSourceIndices, layer)
		var imgKey, imgValue *tensor.Tensor
		if c.HasImageBranch {
			imgKey = builder.Input(prefix+"image_cross_key", dtype.F32, imgCrossShape)
			imgValue = builder.Input(prefix+"image_cross_value", dtype.F32, imgCrossShape)
			imgCrossKeys = append(imgCrossKeys, imgKey)
			imgCrossValues = append(imgCrossValues, imgValue)
			imgCrossSourceIndices = append(imgCrossSourceIndices, c.NumLayers+layer)
		}
		blockWeights := model.ConditionedDiffusionBlockWeights{
			Modulation:      bind.Input(prefix+"modulation", uint64(media.PairedShiftScaleGateWidth(c.Dim))),
			SelfAttention:   selfAttentionWeights(bind, prefix+"self_attn.", d),
			CrossAttention:  attentionQueryOutputWeights(bind, prefix+"cross_attn.", d),
			CrossNormWeight: bind.Input(prefix+"norm3.weight", d),
			CrossNormBias:   bind.Input(prefix+"norm3.bias", d),
			FFNExpand:       bind.Input(prefix+"ffn.0.weight", d, uint64(c.FFNDim)),
			FFNExpandBias:   bind.Input(prefix+"ffn.0.bias", uint64(c.FFNDim)),
			FFNContract:     bind.Input(prefix+"ffn.2.weight", uint64(c.FFNDim), d),
			FFNContractBias: bind.Input(prefix+"ffn.2.bias", d),
		}
		var result model.ConditionedDiffusionBlockResult
		var historyKey, historyValue *tensor.Tensor
		if batch == 1 && checked.PositiveInts(p.history.Tokens) {
			historyKey = builder.Input(prefix+"self_history_key", dtype.F32, tensor.MustShape(headWidth, heads, uint64(p.history.Tokens)))
			historyValue = builder.Input(prefix+"self_history_value", dtype.F32, tensor.MustShape(headWidth, heads, uint64(p.history.Tokens)))
			spec.historyKeys = append(spec.historyKeys, historyKey)
			spec.historyValues = append(spec.historyValues, historyValue)
		}
		switch {
		case batch == 1 && p.attention.On():
			negativeKey := builder.Input(prefix+"negative_cross_key", dtype.F32, crossShape)
			negativeValue := builder.Input(prefix+"negative_cross_value", dtype.F32, crossShape)
			spec.negativeKeys = append(spec.negativeKeys, negativeKey)
			spec.negativeValues = append(spec.negativeValues, negativeValue)
			result, err = stepDiffusion.BuildGuidedBlock(
				builder, hidden, spec.blockE, crossKey, crossValue, negativeKey, negativeValue, historyKey, historyValue, blockWeights,
			)
		case historyKey != nil:
			result, err = stepDiffusion.BuildBlockWithSelfHistory(
				builder, hidden, spec.blockE, crossKey, crossValue, historyKey, historyValue, blockWeights,
			)
		case imgKey != nil:
			result, err = stepDiffusion.BuildBlockWithExtraCross(
				builder, hidden, spec.blockE, crossKey, crossValue, imgKey, imgValue, blockWeights,
			)
		default:
			result, err = stepDiffusion.BuildBlock(
				builder, hidden, spec.blockE, crossKey, crossValue, blockWeights,
			)
		}
		if err != nil {
			return stepGraphSpec{}, fmt.Errorf("denoiser program block %d: %w", layer, err)
		}
		spec.blocks = append(spec.blocks, result)
		spec.currentSelfKeys = append(spec.currentSelfKeys, result.SelfKeyCache)
		spec.currentSelfVals = append(spec.currentSelfVals, result.SelfValueCache)
		hidden = result.Output
	}
	spec.crossKeys = append(spec.crossKeys, imgCrossKeys...)
	spec.crossValues = append(spec.crossValues, imgCrossValues...)
	spec.crossSourceIndices = append(spec.crossSourceIndices, imgCrossSourceIndices...)
	head, err := stepDiffusion.BuildHead(
		builder, hidden, spec.headE,
		bind.Input("head.modulation", uint64(tensor.PairedExtent)*d),
		bind.Input("head.head.weight", d, uint64(c.patchOut())),
		bind.Input("head.head.bias", uint64(c.patchOut())),
	)
	if err != nil {
		return stepGraphSpec{}, fmt.Errorf("denoiser program head: %w", err)
	}
	spec.head = head
	if err := builder.Err(); err != nil {
		return stepGraphSpec{}, fmt.Errorf("denoiser program step graph: %w", err)
	}
	return spec, nil
}

func (p *DenoiserProgram) weightFeeds(inputs tensor.WeightBindings, feeds map[*tensor.Tensor]reference.Value) error {
	if p.weights == nil {
		return fmt.Errorf("denoiser host weights released to resident session")
	}
	return graphruntime.AddHostWeights(feeds, inputs, p.weights.decoded)
}

func feedValue(node *tensor.Tensor, data []float32, what string) (reference.Value, error) {
	elements, err := node.Shape.Elements()
	if err != nil || uint64(len(data)) != elements {
		return reference.Value{}, fmt.Errorf("denoiser feed %s: have %d elements, need %d", what, len(data), elements)
	}
	return reference.Value{Shape: node.Shape, Data: data}, nil
}

// contextProjection: one branch's per-block cross-attention K/V.
type contextProjection struct {
	Keys, Values [][]float32
}

func (p *DenoiserProgram) buildContextHostFeeds(textNode, imgNode *tensor.Tensor, branches ...[]float32) (map[*tensor.Tensor]reference.Value, error) {
	if !p.Config.HasImageBranch {
		combined := slices.Concat(branches...)
		value, err := feedValue(textNode, combined, "context")
		if err != nil {
			return nil, err
		}
		return map[*tensor.Tensor]reference.Value{textNode: value}, nil
	}
	imgElems := p.Config.ImageContextLen * p.Config.Dim
	txtElems := p.Config.TextLen * p.Config.Dim
	need := imgElems + txtElems
	imgAll := make([]float32, 0, len(branches)*imgElems)
	txtAll := make([]float32, 0, len(branches)*txtElems)
	for i, branch := range branches {
		if len(branch) != need {
			return nil, fmt.Errorf("denoiser context branch %d: have %d elements, need %d (%d image + %d text)", i, len(branch), need, imgElems, txtElems)
		}
		imgAll = append(imgAll, branch[:imgElems]...)
		txtAll = append(txtAll, branch[imgElems:]...)
	}
	txtVal, err := feedValue(textNode, txtAll, "context")
	if err != nil {
		return nil, err
	}
	imgVal, err := feedValue(imgNode, imgAll, "image context")
	if err != nil {
		return nil, err
	}
	return map[*tensor.Tensor]reference.Value{textNode: txtVal, imgNode: imgVal}, nil
}

// ProjectContext: runs the context graph once for one text (or image+text) context.
func (p *DenoiserProgram) ProjectContext(run graphruntime.Runner, context []float32) (contextProjection, error) {
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.contextWeightInputs)+2)
	if err := p.weightFeeds(p.contextWeightInputs, feeds); err != nil {
		return contextProjection{}, err
	}
	hostFeeds, err := p.buildContextHostFeeds(p.contextInput, p.imageContextInput, context)
	if err != nil {
		return contextProjection{}, err
	}
	maps.Copy(feeds, hostFeeds)
	outputs := make([]*tensor.Tensor, 0, 2*len(p.contextKeys))
	outputs = append(outputs, p.contextKeys...)
	outputs = append(outputs, p.contextValues...)
	results, err := run(outputs, feeds)
	if err != nil {
		return contextProjection{}, fmt.Errorf("denoiser context projection: %w", err)
	}
	projection := contextProjection{}
	for layer := range p.contextKeys {
		projection.Keys = append(projection.Keys, results[p.contextKeys[layer]].Data)
		projection.Values = append(projection.Values, results[p.contextValues[layer]].Data)
	}
	return projection, nil
}

// Forward: one step-graph execution over embedded patch tokens; outputs
// selects which graph tensors to materialize (Head plus any seams).
func (p *DenoiserProgram) Forward(
	run graphruntime.Runner,
	patchTokens, blockE, headE []float32,
	context contextProjection,
	outputs []*tensor.Tensor,
) (map[*tensor.Tensor]reference.Value, error) {
	if len(context.Keys) != len(p.stepCrossKeys) || len(context.Values) != len(p.stepCrossValues) {
		return nil, fmt.Errorf("denoiser forward: context projection has %d/%d layers, need %d", len(context.Keys), len(context.Values), len(p.stepCrossKeys))
	}
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.stepWeightInputs)+3+2*len(p.stepCrossKeys))
	if err := p.weightFeeds(p.stepWeightInputs, feeds); err != nil {
		return nil, err
	}
	for _, feed := range []struct {
		node *tensor.Tensor
		data []float32
		what string
	}{
		{p.stepPatch, patchTokens, "patch tokens"},
		{p.stepBlockE, blockE, "block conditioning"},
		{p.stepHeadE, headE, "head conditioning"},
	} {
		value, err := feedValue(feed.node, feed.data, feed.what)
		if err != nil {
			return nil, err
		}
		feeds[feed.node] = value
	}
	for layer := range p.stepCrossKeys {
		key, err := feedValue(p.stepCrossKeys[layer], context.Keys[layer], "cross key")
		if err != nil {
			return nil, err
		}
		value, err := feedValue(p.stepCrossValues[layer], context.Values[layer], "cross value")
		if err != nil {
			return nil, err
		}
		feeds[p.stepCrossKeys[layer]] = key
		feeds[p.stepCrossValues[layer]] = value
	}
	return run(outputs, feeds)
}

// PatchifyLatent: channel-major latent -> token-major patch columns, the
// layout consumed by the step graph's embedding matmul.
func (p *DenoiserProgram) PatchifyLatent(sample []float32) ([]float32, error) {
	c, g := p.Config, p.Geometry
	need := g.InputElements()
	if len(sample) != need {
		return nil, fmt.Errorf("patchify: sample has %d elements, need %d", len(sample), need)
	}
	out := make([]float32, g.Seq*c.patchIn())
	hostmath.PatchifyChannelMajor(out, sample, c.InDim, g.LatentFrames, g.LatentHeight, g.LatentWidth,
		c.PatchSize[0], c.PatchSize[1], c.PatchSize[2])
	return out, nil
}

// UnpatchifyLatent: token-major head patches -> channel-major latent.
func (p *DenoiserProgram) UnpatchifyLatent(patches []float32) ([]float32, error) {
	c, g := p.Config, p.Geometry
	patchOut := c.patchOut()
	if len(patches) != g.Seq*patchOut {
		return nil, fmt.Errorf("unpatchify: patches have %d elements, need %d", len(patches), g.Seq*patchOut)
	}
	outputFrames := g.Grid[0] * c.PatchSize[0]
	out := make([]float32, c.OutDim*outputFrames*g.LatentHeight*g.LatentWidth)
	hostmath.UnpatchifyChannelMajor(out, patches, c.OutDim, outputFrames, g.LatentHeight, g.LatentWidth,
		c.PatchSize[0], c.PatchSize[1], c.PatchSize[2])
	return out, nil
}

const (
	// WanSamplerFlowUniPC names the authors' UniPC flow sampler.
	WanSamplerFlowUniPC = "flow UniPC"
	// WanSamplerComfyUniPC names ComfyUI's BH1 UniPC flow sampler.
	WanSamplerComfyUniPC = "uni_pc"
)

// wanSamplingConfig is a validated (sampler, schedule) pair resolved before
// execution so DenoiseWithBackend and recorded media.Preset.Sampler always
// agree and unknown strings never silently fall back.
type wanSamplingConfig struct {
	Sampler  string
	Schedule string
	comfy    bool
}

func resolveWanSampling(sampler, schedule string) (wanSamplingConfig, error) {
	sampler = strings.TrimSpace(sampler)
	schedule = strings.TrimSpace(schedule)
	switch {
	case (sampler == "" || sampler == WanSamplerFlowUniPC) && schedule == "":
		return wanSamplingConfig{Sampler: WanSamplerFlowUniPC}, nil
	case (sampler == "" || sampler == WanSamplerComfyUniPC) && schedule == sampling.ScheduleSimple:
		return wanSamplingConfig{Sampler: WanSamplerComfyUniPC, Schedule: sampling.ScheduleSimple, comfy: true}, nil
	default:
		return wanSamplingConfig{}, fmt.Errorf("latent video: unsupported Wan sampler/schedule (%q, %q)", sampler, schedule)
	}
}

func (c wanSamplingConfig) recordedSampler() string {
	if c.Schedule == "" {
		return c.Sampler
	}
	return c.Sampler + " / " + c.Schedule
}

// DenoiseRequest: one guided sampling run. InitialSample seeds the
// trajectory directly (e.g. a captured noise tensor); when nil the Philox
// noise plan generates it.
type DenoiseRequest struct {
	Steps      int
	Shift      float64
	GuideScale float64
	// Sampler and Schedule select the validated flow sampler and sigma schedule
	// ("uni_pc" + "simple" for ComfyUI BH1 UniPC; empty / "flow UniPC" + "" for
	// the authors' schedule). Any other combination is refused before execution.
	Sampler  string
	Schedule string
	// Guidance is how the guidance varies over the steps (sampling.Guidance).
	Guidance      sampling.Guidance
	CondContext   []float32
	UncondContext []float32
	// ConditioningLatent carries the extra (InDim - OutDim) channel-major latent
	// planes concatenated after the 16 noisy latent channels for conditioned Wan
	// checkpoints (InP: 20 ch, Control: 32 ch, Camera: 16 ch); empty for T2V.
	ConditioningLatent []float32
	// CameraBias carries the [Seq * Dim] additive token bias produced by
	// WanCamAdapter for camera-conditioned checkpoints (HasCameraAdapter).
	CameraBias    []float32
	InitialSample []float32
	Noise         sampling.CounterNoisePlan
	TraceSteps    bool
	// StepHook: optional per-step progress observer (heartbeat for long runs).
	StepHook func(step int, timestep int64)
}

// denoiseStepTrace: per-step sampler boundary tensors.
type denoiseStepTrace struct {
	Timestep                           int64
	SampleIn, CondOutput, UncondOutput []float32
	ModelOutput, SampleOut             []float32
}

// denoiseResult: final latent plus optional per-step traces and pass counts.
type denoiseResult struct {
	Latent          []float32
	Timesteps       []int64
	Sigmas          []float32
	Steps           []denoiseStepTrace
	PairedSteps     int
	SequentialSteps int
}

// denoiseBackend: one execution engine for the guided step loop. Branch
// contexts are opaque engine-resident cross-attention projections;
// ForwardHead returns the head patches [seq*patchOut] for one branch.
type denoiseBackend interface {
	ProjectBranchContexts(conditional, unconditional []float32) (any, any, error)
	ForwardHead(patchTokens, blockE, headE []float32, branchContext any) ([]float32, error)
}

// pairedDenoiseBackend is implemented by engines that can execute both CFG
// passes in one batched launch when live device memory holds both.
type pairedDenoiseBackend interface {
	ForwardHeadPair(patchTokens, blockE, headE []float32, condContext, uncondContext any) (condPatches, uncondPatches []float32, paired bool, err error)
}

// skipLayerDenoiseBackend is implemented by engines that can execute a
// single-branch step pass with selected blocks set to identity (SkipLayerGuidanceDiT).
type skipLayerDenoiseBackend interface {
	ForwardHeadSkip(patchTokens, blockE, headE []float32, branchContext any, skipBlocks []int) ([]float32, error)
}

type cameraBiasDenoiseBackend interface {
	SetCameraBias(bias []float32) error
}

// graphRunnerBackend: the host-feed adapter; reference.Execute or any
// graphruntime.Runner satisfies the loop through it.
type graphRunnerBackend struct {
	program *DenoiserProgram
	run     graphruntime.Runner
}

// ProjectBranchContexts projects the conditional then unconditional context.
func (b graphRunnerBackend) ProjectBranchContexts(conditional, unconditional []float32) (any, any, error) {
	cond, err := b.program.ProjectContext(b.run, conditional)
	if err != nil {
		return nil, nil, err
	}
	uncond, err := b.program.ProjectContext(b.run, unconditional)
	return cond, uncond, err
}

func (b graphRunnerBackend) ForwardHead(patchTokens, blockE, headE []float32, branchContext any) ([]float32, error) {
	projection, ok := branchContext.(contextProjection)
	if !ok {
		return nil, fmt.Errorf("denoise forward: branch context is %T, need ContextProjection", branchContext)
	}
	values, err := b.program.Forward(b.run, patchTokens, blockE, headE, projection, []*tensor.Tensor{b.program.Head})
	if err != nil {
		return nil, err
	}
	return values[b.program.Head].Data, nil
}

// Denoise: the full guided UniPC trajectory through the step graph.
func (p *DenoiserProgram) Denoise(run graphruntime.Runner, request DenoiseRequest) (denoiseResult, error) {
	return p.DenoiseWithBackend(graphRunnerBackend{program: p, run: run}, request)
}

// DenoiseWithBackend: the guided UniPC trajectory over one execution engine, walked by the flow sampler interface.
func (p *DenoiserProgram) DenoiseWithBackend(backend denoiseBackend, request DenoiseRequest) (denoiseResult, error) {
	var result denoiseResult
	samplingCfg, err := resolveWanSampling(request.Sampler, request.Schedule)
	if err != nil {
		return result, err
	}
	if err := request.Guidance.Validate(); err != nil {
		return result, fmt.Errorf("denoise: %w", err)
	}
	if err := request.Guidance.SkipLayer.ValidateLayers(p.Config.NumLayers); err != nil {
		return result, fmt.Errorf("denoise: %w", err)
	}
	if request.Guidance.TemporalAttention.On() {
		for _, name := range p.weightNames {
			if scale := request.Guidance.TemporalAttention.WeightScale(name); scale != 1 {
				return result, fmt.Errorf("denoise: temporal attention multiplier %g matched weight %s on a resident session", scale, name)
			}
		}
	}
	elements := p.Geometry.Elements()
	condNeed := p.Geometry.InputElements() - elements
	if len(request.ConditioningLatent) != condNeed {
		return result, fmt.Errorf("denoise: conditioning latent has %d elements, need %d", len(request.ConditioningLatent), condNeed)
	}
	var combinedInput []float32
	if condNeed > 0 {
		combinedInput = make([]float32, p.Geometry.InputElements())
	}
	var (
		timesteps     []int64
		stepTimesteps []float64
		sigmas        []float32
		sampler       sampling.FlowSampler
	)
	if samplingCfg.comfy {
		table, tableErr := sampling.ShiftedFlowTable(p.Config.Policy.NumTrainTimesteps, request.Shift)
		if tableErr != nil {
			return result, tableErr
		}
		sigmas, err = sampling.SimpleScheduleForUniPC(table, request.Steps)
		if err != nil {
			return result, err
		}
		timesteps = make([]int64, request.Steps)
		stepTimesteps = make([]float64, request.Steps)
		scale := float32(p.Config.Policy.NumTrainTimesteps)
		for i := range request.Steps {
			ts := sigmas[i] * scale
			stepTimesteps[i] = float64(ts)
			timesteps[i] = int64(ts)
		}
		sampler, err = sampling.NewComfyUniPCSampler(sigmas, elements)
	} else {
		timesteps, sigmas, err = sampling.UniPCSchedule(p.Config.Policy.NumTrainTimesteps, request.Steps, request.Shift)
		if err != nil {
			return result, err
		}
		stepTimesteps = make([]float64, len(timesteps))
		for i, ts := range timesteps {
			stepTimesteps[i] = float64(ts)
		}
		sampler, err = sampling.NewUniPCSampler(sigmas, elements)
	}
	if err != nil {
		return result, err
	}
	result.Timesteps, result.Sigmas = timesteps, sigmas
	sample := make([]float32, elements)
	if request.InitialSample != nil {
		if len(request.InitialSample) != elements {
			return result, fmt.Errorf("denoise: initial sample has %d elements, need %d", len(request.InitialSample), elements)
		}
		copy(sample, request.InitialSample)
	} else if err := request.Noise.Fill(sample); err != nil {
		return result, err
	}
	condContext, uncondContext, err := backend.ProjectBranchContexts(request.CondContext, request.UncondContext)
	if err != nil {
		return result, err
	}
	if p.Config.HasCameraAdapter {
		cb, ok := backend.(cameraBiasDenoiseBackend)
		if !ok {
			return result, errors.New("denoise: camera-conditioned denoiser requires a camera-bias backend")
		}
		if err := cb.SetCameraBias(request.CameraBias); err != nil {
			return result, fmt.Errorf("denoise: %w", err)
		}
	}
	guider := sampling.Guider{Scale: request.GuideScale, Guidance: request.Guidance}
	guided := make([]float32, elements)
	// stepped observes the sample a step reached.
	stepped := func(step int, sample []float32) {
		if request.TraceSteps {
			result.Steps[step].SampleOut = append([]float32(nil), sample...)
		}
		if request.StepHook != nil {
			request.StepHook(step, timesteps[step])
		}
	}
	latent, err := sampling.Walk(context.Background(), sampler, sample, func(i int, sample []float32) ([]float32, error) {
		if i > 0 {
			stepped(i-1, sample)
		}
		timestep := timesteps[i]
		// A step the guidance zeroes gives no velocity and runs neither pass.
		step := guider.At(i, float64(sigmas[i]))
		if step.Zeroed() {
			return guided, step.Combine(guided, nil, nil)
		}
		headE, blockE, err := CompileTimestepConditioning([]float64{stepTimesteps[i]}, p.timestepWeights)
		if err != nil {
			return nil, err
		}
		modelInput := sample
		if condNeed > 0 {
			copy(combinedInput, sample)
			copy(combinedInput[elements:], request.ConditioningLatent)
			modelInput = combinedInput
		}
		patchTokens, err := p.PatchifyLatent(modelInput)
		if err != nil {
			return nil, err
		}
		var condOut, uncondOut []float32
		pairedRan := false
		if step.Unconditional() {
			if pairBackend, ok := backend.(pairedDenoiseBackend); ok {
				condPatches, uncondPatches, paired, pairErr := pairBackend.ForwardHeadPair(patchTokens, blockE, headE, condContext, uncondContext)
				if pairErr != nil {
					return nil, fmt.Errorf("denoise step %d paired branch: %w", i, pairErr)
				}
				if paired {
					if condOut, err = p.UnpatchifyLatent(condPatches); err != nil {
						return nil, fmt.Errorf("denoise step %d conditional unpatchify: %w", i, err)
					}
					if uncondOut, err = p.UnpatchifyLatent(uncondPatches); err != nil {
						return nil, fmt.Errorf("denoise step %d unconditional unpatchify: %w", i, err)
					}
					pairedRan = true
					result.PairedSteps++
				}
			}
		}
		if !pairedRan {
			result.SequentialSteps++
			branch := func(context any) ([]float32, error) {
				patches, err := backend.ForwardHead(patchTokens, blockE, headE, context)
				if err != nil {
					return nil, err
				}
				return p.UnpatchifyLatent(patches)
			}
			condOut, err = branch(condContext)
			if err != nil {
				return nil, fmt.Errorf("denoise step %d conditional branch: %w", i, err)
			}
			// At guidance 1 the guided output is the conditional one, so the unconditioned pass is not run.
			if step.Unconditional() {
				if uncondOut, err = branch(uncondContext); err != nil {
					return nil, fmt.Errorf("denoise step %d unconditional branch: %w", i, err)
				}
			}
		}
		if err := step.Combine(guided, condOut, uncondOut); err != nil {
			return nil, err
		}
		if slgBlocks, err := request.Guidance.SkipLayer.BlocksAt(float64(sigmas[i])); err != nil {
			return nil, fmt.Errorf("denoise step %d skip-layer blocks: %w", i, err)
		} else if len(slgBlocks) > 0 {
			skipBackend, ok := backend.(skipLayerDenoiseBackend)
			if !ok {
				return nil, fmt.Errorf("denoise step %d: backend %T does not support skip-layer guidance", i, backend)
			}
			slgPatches, err := skipBackend.ForwardHeadSkip(patchTokens, blockE, headE, condContext, slgBlocks)
			if err != nil {
				return nil, fmt.Errorf("denoise step %d skip-layer branch: %w", i, err)
			}
			slgOut, err := p.UnpatchifyLatent(slgPatches)
			if err != nil {
				return nil, fmt.Errorf("denoise step %d skip-layer unpatchify: %w", i, err)
			}
			if err := request.Guidance.SkipLayer.ApplyVelocity(guided, condOut, slgOut); err != nil {
				return nil, fmt.Errorf("denoise step %d skip-layer combine: %w", i, err)
			}
		}
		if request.Guidance.ProjectedDenoised && step.Unconditional() {
			if err := step.ApplyProjectedDenoised(guided, sample, condOut, uncondOut, float64(sigmas[i])); err != nil {
				return nil, fmt.Errorf("denoise step %d projected denoised: %w", i, err)
			}
		}
		if request.TraceSteps {
			result.Steps = append(result.Steps, denoiseStepTrace{
				Timestep:   timestep,
				SampleIn:   append([]float32(nil), sample...),
				CondOutput: condOut, UncondOutput: uncondOut,
				ModelOutput: append([]float32(nil), guided...),
			})
		}
		return guided, nil
	})
	if err != nil {
		return result, err
	}
	stepped(len(timesteps)-1, latent)
	result.Latent = latent
	return result, nil
}
