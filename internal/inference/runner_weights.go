package inference

import (
	"slices"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/tensor/dtype"
)

// servedProjections is the path a checkpoint is served on: native products over int8 cells, a prompt chunk that starts
// them read over its own keys and values (FreshProjections), for one served from its own BF16 projections where a
// layer uses the same projection for keys and values, full KV for MMQ, native otherwise. The directory loader
// preserves FP8 feed-forward weights, while a converted file may have widened them to BF16. The two sources have
// separate reference comparisons. On the native source, the prompt attention over int8 K/V changed a choice leading
// by 0.713 (case 2406); read over the prompt's own keys and values, gemma-4-12B-it answers its 24 cases as
// transformers does (TestModelsAnswerAsTransformersDoes, TestGemmaPrecisionAxes), and against native it read every
// prompt of its paired protocol sooner at the same peak and context (docs/verification/gemma-native-precision.json),
// where the exact projections it served before lost every bound.
func servedProjections(directory string, layers []model.LayerWeights, mmq bool) ProjectionPath {
	// The recorded MMQ profile uses full-precision KV. Its int8 ring
	// changes close token choices, so leave that path to explicit trials.
	if mmq {
		return ProjectionPath{NativeProducts, F32Cache}
	}
	if directory == "" {
		return NativeProjections
	}
	tied := false
	for _, layer := range layers {
		for _, weight := range [...]*gguf.TensorInfo{layer.AttentionQ, layer.AttentionK, layer.AttentionOutput,
			layer.FeedForwardGate, layer.FeedForwardUp, layer.FeedForwardDown} {
			if weight == nil || weight.Type != dtype.BF16 {
				return NativeProjections
			}
		}
		if layer.AttentionV == nil {
			tied = true
		} else if layer.AttentionV.Type != dtype.BF16 {
			return NativeProjections
		}
	}
	if tied {
		return FreshProjections
	}
	return NativeProjections
}

// catalogLayers: the model's layers, then each draft head's.
func catalogLayers(weights model.Weights) []model.LayerWeights {
	layers := slices.Clone(weights.Layers)
	for _, draft := range weights.DraftCatalogs() {
		layers = append(layers, draft.Layer)
	}
	return layers
}

// expertBankRank: a routed-expert bank is [inner, rows, experts].
const expertBankRank = 3

// nativeExpertBankTensors identifies complete layers whose expert banks execute at file width.
// Each bank retains its own dtype and an adapted layer keeps its F32 merge path.
func nativeExpertBankTensors(weights model.Weights, adapted map[string]struct{}) map[string]struct{} {
	result := make(map[string]struct{})
	for _, layer := range catalogLayers(weights) {
		banks := slices.DeleteFunc([]*gguf.TensorInfo{
			layer.FeedForwardGateUpExperts,
			layer.FeedForwardGateExperts,
			layer.FeedForwardUpExperts,
			layer.FeedForwardDownExperts,
		}, func(info *gguf.TensorInfo) bool { return info == nil })
		if len(banks) == 0 || slices.ContainsFunc(banks, func(info *gguf.TensorInfo) bool {
			_, isAdapted := adapted[info.Name]
			return isAdapted || info.Dimensions != expertBankRank ||
				(info.Type != dtype.BF16 && info.Type != dtype.F32 && !info.Type.IsQuantized())
		}) {
			continue
		}
		for _, info := range banks {
			result[info.Name] = struct{}{}
		}
	}
	return result
}

func f32RequiredModelTensors(weights model.Weights) map[string]struct{} {
	result := make(map[string]struct{})
	for _, layer := range catalogLayers(weights) {
		for _, info := range []*gguf.TensorInfo{
			layer.SSMConv1D,
			layer.SSMQueryConv,
			layer.SSMKeyConv,
			layer.SSMValueConv,
			layer.ShortConvKernel,
			layer.NGramConv,
		} {
			if info != nil {
				result[info.Name] = struct{}{}
			}
		}
	}
	return result
}

// getRowsSourceTensors: embedding table inventory.
func getRowsSourceTensors(weights model.Weights) map[string]struct{} {
	result := make(map[string]struct{})
	result[weights.TokenEmbedding.Name] = struct{}{}
	for _, info := range []*gguf.TensorInfo{
		weights.PositionEmbedding,
		weights.PerLayerTokenEmbedding,
	} {
		if info != nil {
			result[info.Name] = struct{}{}
		}
	}
	return result
}

func selectedModelTensors(file *gguf.File, weights model.Weights) []gguf.TensorInfo {
	names := make(map[string]struct{})
	for _, info := range weights.TensorInfos() {
		if weights.NGramTokenEmbedding != nil && info.Name == weights.NGramTokenEmbedding.Name {
			continue
		}
		names[info.Name] = struct{}{}
	}
	result := make([]gguf.TensorInfo, 0, len(names))
	for _, info := range file.Tensors {
		if _, ok := names[info.Name]; ok {
			result = append(result, info)
		}
	}
	return result
}
