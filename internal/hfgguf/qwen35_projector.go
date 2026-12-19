package hfgguf

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
)

const (
	qwen35VisionNormEpsilon   = 1e-6
	qwen35VisionDefaultRope   = 10000 // Upstream Qwen3_5VisionConfig default.
	qwen35VisionChannels      = 3
	qwen35TemporalPatchSlices = 2
)

// qwen35VisionLayerPrefix begins a repeated vision block's tensor name.
const qwen35VisionLayerPrefix = "model.visual.blocks."

type qwen35VisionConfig struct {
	DType             string   `json:"dtype"`
	Depth             uint32   `json:"depth"`
	HiddenActivation  string   `json:"hidden_act"`
	HiddenSize        uint32   `json:"hidden_size"`
	InChannels        uint32   `json:"in_channels"`
	InitializerRange  float32  `json:"initializer_range"`
	IntermediateSize  uint32   `json:"intermediate_size"`
	ModelType         string   `json:"model_type"`
	Heads             uint32   `json:"num_heads"`
	Positions         uint32   `json:"num_position_embeddings"`
	OutputHidden      uint32   `json:"out_hidden_size"`
	PatchSize         uint32   `json:"patch_size"`
	MergeSize         uint32   `json:"spatial_merge_size"`
	TemporalPatchSize uint32   `json:"temporal_patch_size"`
	RopeTheta         *float32 `json:"rope_theta"`
	DeepstackIndexes  []int    `json:"deepstack_visual_indexes"`
}

type qwen35VisionProcessor struct {
	Size struct {
		LongestEdge  uint32 `json:"longest_edge"`
		ShortestEdge uint32 `json:"shortest_edge"`
	} `json:"size"`
	PatchSize         uint32    `json:"patch_size"`
	TemporalPatchSize uint32    `json:"temporal_patch_size"`
	MergeSize         uint32    `json:"merge_size"`
	ImageMean         []float32 `json:"image_mean"`
	ImageStd          []float32 `json:"image_std"`
	ProcessorClass    string    `json:"processor_class"`
	ProcessorType     string    `json:"image_processor_type"`
}

// Qwen35ProjectorConversion: typed Qwen 3.5 vision artifact.
func Qwen35ProjectorConversion(repository *hfrepo.Repository) ([]gguf.Metadata, []gguf.TensorData, error) {
	if repository == nil || repository.Tensors == nil || repository.Identity.ModelType != "qwen3_5" {
		return nil, nil, errors.New("HF/GGUF adapter: invalid Qwen 3.5 projector repository")
	}
	metadata, views, err := QwenProjectorView(repository)
	if err != nil {
		return nil, nil, err
	}
	data := make([]gguf.TensorData, len(views))
	for i, v := range views {
		var r io.Reader
		if source, ok := v.Payload.(safetensors.Tensor); ok {
			r = source.Reader()
		} else {
			r, err = v.Open()
			if err != nil {
				return nil, nil, err
			}
		}
		data[i] = gguf.TensorData{Name: v.Name, Shape: v.Shape, Type: v.Type, Data: r}
	}
	return metadata, data, nil
}

// QwenProjectorView reads the published vision tower with its temporal patch split and optional deepstack mergers.
func QwenProjectorView(repository *hfrepo.Repository) ([]gguf.Metadata, []gguf.ViewTensor, error) {
	if repository == nil || repository.Tensors == nil || (repository.Identity.ModelType != "qwen3_5" && repository.Identity.ModelType != "qwen3_vl") {
		return nil, nil, errors.New("HF/GGUF adapter: unsupported vision repository")
	}
	config, err := qwenVisionConfig(repository)
	if err != nil {
		return nil, nil, err
	}
	ropeTheta, err := resolveQwen35VisionRope(config.RopeTheta)
	if err != nil {
		return nil, nil, err
	}
	var processor qwen35VisionProcessor
	file, err := os.Open(readnotes.Path(filepath.Join(repository.Directory, "preprocessor_config.json")))
	if err != nil {
		return nil, nil, fmt.Errorf("HF/GGUF adapter: Qwen 3.5 processor: %w", err)
	}
	var decodeErr error
	if config.ModelType == "qwen3_vl" {
		var published struct {
			qwen35VisionProcessor
			CropSize        *struct{} `json:"crop_size"`
			DataFormat      string    `json:"data_format"`
			DefaultSquare   bool      `json:"default_to_square"`
			Device          *string   `json:"device"`
			DisableGrouping *bool     `json:"disable_grouping"`
			Crop            bool      `json:"do_center_crop"`
			RGB             bool      `json:"do_convert_rgb"`
			Pad             bool      `json:"do_pad"`
			InputFormat     *string   `json:"input_data_format"`
			PadSize         *struct{} `json:"pad_size"`
			ReturnTensors   *string   `json:"return_tensors"`
			Min             uint32    `json:"min_pixels"`
			Max             uint32    `json:"max_pixels"`
			Resample        int       `json:"resample"`
			Normalize       bool      `json:"do_normalize"`
			Rescale         bool      `json:"do_rescale"`
			Resize          bool      `json:"do_resize"`
			Scale           float64   `json:"rescale_factor"`
		}
		decodeErr = strictjson.DecodeBounded(file, 1<<20, &published)
		processor = published.qwen35VisionProcessor
		if decodeErr == nil && (published.Min == 0 || published.Min > published.Max || published.Min != processor.Size.ShortestEdge || published.Max != processor.Size.LongestEdge ||
			published.Crop || published.Pad || !published.RGB || published.DataFormat != "channels_first" ||
			!published.Normalize || !published.Rescale || !published.Resize || published.Resample != 3 || published.Scale != 1.0/255) {
			decodeErr = errors.New("HF/GGUF adapter: unsupported image processor")
		}
	} else {
		decodeErr = strictjson.DecodeBounded(file, 1<<20, &processor)
	}
	closeErr := file.Close()
	if decodeErr != nil || closeErr != nil {
		return nil, nil, errors.Join(decodeErr, closeErr)
	}
	if err := validateQwen35VisionConfig(config, processor); err != nil {
		return nil, nil, err
	}
	side := uint32(math.Sqrt(float64(config.Positions)))
	metadata := []gguf.Metadata{
		metadata("general.architecture", gguf.ValueTypeString, "clip"),
		metadata("general.name", gguf.ValueTypeString, filepath.Base(repository.Directory)+" multimodal projector"),
		metadata("clip.projector_type", gguf.ValueTypeString, "qwen3vl_merger"),
		metadata("clip.has_vision_encoder", gguf.ValueTypeBool, true),
		metadata("clip.use_gelu", gguf.ValueTypeBool, true),
		metadata("clip.vision.image_size", gguf.ValueTypeUint32, side*config.PatchSize),
		metadata("clip.vision.patch_size", gguf.ValueTypeUint32, config.PatchSize),
		metadata("clip.vision.embedding_length", gguf.ValueTypeUint32, config.HiddenSize),
		metadata("clip.vision.feed_forward_length", gguf.ValueTypeUint32, config.IntermediateSize),
		metadata("clip.vision.projection_dim", gguf.ValueTypeUint32, config.OutputHidden),
		metadata("clip.vision.block_count", gguf.ValueTypeUint32, config.Depth),
		metadata("clip.vision.attention.head_count", gguf.ValueTypeUint32, config.Heads),
		metadata("clip.vision.spatial_merge_size", gguf.ValueTypeUint32, config.MergeSize),
		metadata("clip.vision.rope.freq_base", gguf.ValueTypeFloat32, ropeTheta),
		metadata("clip.vision.attention.layer_norm_epsilon", gguf.ValueTypeFloat32, float32(qwen35VisionNormEpsilon)),
		gguf.ArrayMetadata("clip.vision.image_mean", gguf.ValueTypeFloat32, processor.ImageMean),
		gguf.ArrayMetadata("clip.vision.image_std", gguf.ValueTypeFloat32, processor.ImageStd),
	}
	if config.ModelType == "qwen3_vl" {
		layers := make([]bool, config.Depth)
		for _, layer := range config.DeepstackIndexes {
			layers[layer] = true
		}
		metadata = append(metadata, gguf.ArrayMetadata("clip.vision.is_deepstack_layers", gguf.ValueTypeBool, layers),
			gguf.Uint32Metadata("clip.vision.image_min_pixels", processor.Size.ShortestEdge),
			gguf.Uint32Metadata("clip.vision.image_max_pixels", processor.Size.LongestEdge))
	}
	tensors, err := qwen35ProjectorTensors(repository.Tensors, config)
	if err != nil {
		return nil, nil, err
	}
	return metadata, tensors, nil
}

func validateQwen35VisionConfig(config qwen35VisionConfig, processor qwen35VisionProcessor) error {
	side := uint32(math.Sqrt(float64(config.Positions)))
	if config.HiddenActivation != "gelu_pytorch_tanh" || config.InChannels != qwen35VisionChannels ||
		config.Depth == 0 || config.HiddenSize == 0 || config.IntermediateSize == 0 || config.Heads == 0 ||
		config.Positions == 0 || side*side != config.Positions || config.OutputHidden == 0 || config.PatchSize == 0 ||
		config.MergeSize == 0 || config.TemporalPatchSize != qwen35TemporalPatchSlices || config.HiddenSize%config.Heads != 0 ||
		processor.PatchSize != config.PatchSize || processor.TemporalPatchSize != config.TemporalPatchSize ||
		processor.MergeSize != config.MergeSize ||
		len(processor.ImageMean) != qwen35VisionChannels || len(processor.ImageStd) != qwen35VisionChannels {
		return errors.New("HF/GGUF adapter: Qwen 3.5 vision configuration is unsupported")
	}
	for channel := range processor.ImageStd {
		if processor.ImageStd[channel] <= 0 || !finiteFloat32(processor.ImageMean[channel]) || !finiteFloat32(processor.ImageStd[channel]) {
			return fmt.Errorf("HF/GGUF adapter: Qwen 3.5 processor channel %d is invalid", channel)
		}
	}
	return nil
}

func resolveQwen35VisionRope(configured *float32) (float32, error) {
	if configured == nil {
		return qwen35VisionDefaultRope, nil
	}
	if *configured <= 0 || !finiteFloat32(*configured) {
		return 0, errors.New("HF/GGUF adapter: Qwen 3.5 vision rope theta is invalid")
	}
	return *configured, nil
}

func finiteFloat32(value float32) bool {
	return !math.IsNaN(float64(value)) && !math.IsInf(float64(value), 0)
}

func qwen35ProjectorTensors(source *safetensors.Source, config qwen35VisionConfig) ([]gguf.ViewTensor, error) {
	result := make([]gguf.ViewTensor, 0, len(source.Tensors))
	for _, sourceName := range source.Names() {
		if !strings.HasPrefix(sourceName, "model.visual.") {
			continue
		}
		tensor := source.Tensors[sourceName]
		if tensor.DType != "BF16" {
			return nil, fmt.Errorf("HF/GGUF adapter: Qwen 3.5 projector tensor %q uses %s", sourceName, tensor.DType)
		}
		if sourceName == "model.visual.patch_embed.proj.weight" {
			parts, err := qwen35TemporalPatchTensors(tensor, config)
			if err != nil {
				return nil, err
			}
			result = append(result, parts...)
			continue
		}
		destination, ok := qwen35ProjectorTensorName(sourceName)
		if index, suffix, found := safetensors.LayerName(sourceName, "model.visual.deepstack_merger_list."); found {
			i, err := strconv.Atoi(index)
			if err != nil || i < 0 || i >= len(config.DeepstackIndexes) {
				return nil, errors.Join(err, fmt.Errorf("HF/GGUF adapter: invalid deepstack index %s", index))
			}
			switch suffix {
			case "norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias":
				destination, ok = fmt.Sprintf("v.deepstack.%d.%s", config.DeepstackIndexes[i], strings.TrimPrefix(suffix, "linear_")), true
			}
		}
		if !ok {
			return nil, fmt.Errorf("HF/GGUF adapter: Qwen 3.5 projector tensor %q has no mapping", sourceName)
		}
		result = append(result, gguf.ViewTensor{
			Name: destination, Shape: gguf.ReverseShape(tensor.Shape), Type: gguf.DTypeBF16, Payload: tensor,
		})
	}
	sort.Slice(result, func(left, right int) bool { return result[left].Name < result[right].Name })
	return result, nil
}

func qwen35ProjectorTensorName(source string) (string, bool) {
	fixed := map[string]string{
		"model.visual.patch_embed.proj.bias":    "v.patch_embd.bias",
		"model.visual.pos_embed.weight":         "v.position_embd.weight",
		"model.visual.merger.norm.weight":       "v.post_ln.weight",
		"model.visual.merger.norm.bias":         "v.post_ln.bias",
		"model.visual.merger.linear_fc1.weight": "mm.0.weight",
		"model.visual.merger.linear_fc1.bias":   "mm.0.bias",
		"model.visual.merger.linear_fc2.weight": "mm.2.weight",
		"model.visual.merger.linear_fc2.bias":   "mm.2.bias",
	}
	if destination, ok := fixed[source]; ok {
		return destination, true
	}
	layer, rest, named := safetensors.LayerName(source, qwen35VisionLayerPrefix)
	if !named {
		return "", false
	}
	suffixes := map[string]string{
		"attn.qkv.weight": "attn_qkv.weight", "attn.qkv.bias": "attn_qkv.bias",
		"attn.proj.weight": "attn_out.weight", "attn.proj.bias": "attn_out.bias",
		"mlp.linear_fc1.weight": "ffn_up.weight", "mlp.linear_fc1.bias": "ffn_up.bias",
		"mlp.linear_fc2.weight": "ffn_down.weight", "mlp.linear_fc2.bias": "ffn_down.bias",
		"norm1.weight": "ln1.weight", "norm1.bias": "ln1.bias",
		"norm2.weight": "ln2.weight", "norm2.bias": "ln2.bias",
	}
	destination, ok := suffixes[rest]
	if !ok {
		return "", false
	}
	return "v.blk." + layer + "." + destination, true
}

func qwen35TemporalPatchTensors(tensor safetensors.Tensor, config qwen35VisionConfig) ([]gguf.ViewTensor, error) {
	want := []uint64{uint64(config.HiddenSize), qwen35VisionChannels, uint64(config.TemporalPatchSize), uint64(config.PatchSize), uint64(config.PatchSize)}
	if len(tensor.Shape) != len(want) {
		return nil, errors.New("HF/GGUF adapter: Qwen 3.5 temporal patch rank is invalid")
	}
	for index := range want {
		if tensor.Shape[index] != want[index] {
			return nil, fmt.Errorf("HF/GGUF adapter: Qwen 3.5 temporal patch shape is %v", tensor.Shape)
		}
	}
	shape := []uint64{uint64(config.PatchSize), uint64(config.PatchSize), qwen35VisionChannels, uint64(config.HiddenSize)}
	result := make([]gguf.ViewTensor, qwen35TemporalPatchSlices)
	for temporal := range result {
		name := "v.patch_embd.weight"
		if temporal == 1 {
			name += ".1"
		}
		result[temporal] = gguf.ViewTensor{
			Name:  name,
			Shape: shape, Type: gguf.DTypeBF16, Open: func() (io.Reader, error) { return qwen35TemporalPatchReader(tensor, temporal, config), nil },
		}
	}
	return result, nil
}

func qwen35TemporalPatchReader(tensor safetensors.Tensor, selected int, config qwen35VisionConfig) io.Reader {
	reader, writer := io.Pipe()
	go func() {
		defer writer.Close()
		planeBytes := int(config.PatchSize * config.PatchSize * 2)
		planes := [][]byte{make([]byte, planeBytes), make([]byte, planeBytes)}
		source := tensor.Reader()
		for output := uint32(0); output < config.HiddenSize; output++ {
			for range config.InChannels {
				for temporal := range planes {
					if _, err := io.ReadFull(source, planes[temporal]); err != nil {
						_ = writer.CloseWithError(err)
						return
					}
				}
				if _, err := writer.Write(planes[selected]); err != nil {
					_ = writer.CloseWithError(err) // the reader has gone, with its own error: it reads nothing more
					return
				}
			}
		}
	}()
	return reader
}
