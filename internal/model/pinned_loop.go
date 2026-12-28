package model

import (
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/gitauthority"
)

// The two small checkpoint declarations stay byte-identical to the reference
// revision, beside their license. The weights and loader stay outside the tree.
//
//go:embed pinned
var pinnedConfigs embed.FS

// The GGUF card's "Loop Count and KV Cache" names the supported counts and
// starting point. The checkpoint default and conditioning limit are separate.
// Build uses the same executable digest map as cmd/validate's referenceSpec.
type loopDeclaration struct {
	ConfigSHA256     string   `json:"config_sha256"`
	GenerationSHA256 string   `json:"generation_sha256"`
	Counts           []uint32 `json:"counts"`
	Recommended      uint32   `json:"recommended"`
	KVCacheMode      string   `json:"kv_cache_mode"`
	Loader           struct {
		Source   string            `json:"source"`
		Revision string            `json:"revision"`
		Build    map[string]string `json:"build"`
	} `json:"loader"`
}

// LoopRecipe holds the physical block layout and generation settings. It
// describes the checkpoint independently of any execution profile.
type LoopRecipe struct {
	loopDeclaration
	InputLayers       uint32   `json:"n_input_layers"`
	RecurrentLayers   uint32   `json:"n_recurrent_layers"`
	OutputLayers      uint32   `json:"n_output_layers"`
	DefaultLoops      uint32   `json:"n_recurrent_loops"`
	ConditioningWidth uint32   `json:"loop_conditioning_hidden_size"`
	MaxLoops          uint32   `json:"loop_conditioning_max_loops"`
	AdapterRank       uint32   `json:"loop_adapter_rank"`
	InputMixing       bool     `json:"loop_input_mixing"`
	Householders      uint32   `json:"linear_num_householder"`
	LayerTypes        []string `json:"layer_types"`
	Sampling          struct {
		DoSample    bool     `json:"do_sample"`
		Temperature float32  `json:"temperature"`
		TopP        float32  `json:"top_p"`
		BOS         uint32   `json:"bos_token_id"`
		Pad         uint32   `json:"pad_token_id"`
		EndTokens   []uint32 `json:"eos_token_id"`
	} `json:"-"`
}

type loopConfig struct {
	LoopRecipe
	Architecture string  `json:"model_type"`
	Blocks       uint32  `json:"num_hidden_layers"`
	Context      uint32  `json:"max_position_embeddings"`
	Width        uint32  `json:"hidden_size"`
	FeedForward  uint32  `json:"intermediate_size"`
	Activation   string  `json:"hidden_act"`
	Epsilon      float32 `json:"rms_norm_eps"`
	Vocabulary   uint32  `json:"vocab_size"`
	Heads        uint32  `json:"num_attention_heads"`
	KVHeads      uint32  `json:"num_key_value_heads"`
	HeadWidth    uint32  `json:"head_dim"`
	Conv         uint32  `json:"linear_conv_kernel_dim"`
	KeyHeads     uint32  `json:"linear_num_key_heads"`
	KeyWidth     uint32  `json:"linear_key_head_dim"`
	ValueHeads   uint32  `json:"linear_num_value_heads"`
	ValueWidth   uint32  `json:"linear_value_head_dim"`
	BOS          uint32  `json:"bos_token_id"`
	EOS          uint32  `json:"eos_token_id"`
	Pad          uint32  `json:"pad_token_id"`
}

func (r *Recipe) bindLoop(file *gguf.File, pin loopDeclaration) error {
	load := func(name, digest string, dest any) error {
		data, err := pinnedConfigs.ReadFile("pinned/" + r.pin.Architecture + "/" + name)
		if err != nil {
			return err
		}
		if artifact.SHA256Hex(data) != digest {
			return fmt.Errorf("%s differs from reference SHA-256", name)
		}
		return json.Unmarshal(data, dest)
	}
	var c loopConfig
	if err := load("config.json", pin.ConfigSHA256, &c); err != nil {
		return err
	}
	if err := load("generation_config.json", pin.GenerationSHA256, &c.Sampling); err != nil {
		return err
	}
	c.loopDeclaration = pin
	if err := c.matchHeader(file); err != nil {
		return err
	}
	r.Loop = &c.LoopRecipe
	r.spec = Spec{
		CommonSpec: CommonSpec{
			Architecture: c.Architecture, BlockCount: c.Blocks, ContextLength: c.Context,
			EmbeddingLength: c.Width, FeedForwardLength: c.FeedForward, HiddenActivation: c.Activation,
			RMSNormEpsilon: c.Epsilon, VocabularySize: c.Vocabulary,
		},
		AttentionSpec: AttentionSpec{HeadCount: c.Heads, HeadCountKV: c.KVHeads, KeyLength: c.HeadWidth, ValueLength: c.HeadWidth},
		RecurrentSpec: RecurrentSpec{
			SSMConvKernel: c.Conv, SSMInnerSize: c.ValueHeads * c.ValueWidth, SSMStateSize: c.KeyWidth,
			SSMTimeStepRank: c.ValueHeads, SSMGroupCount: c.KeyHeads,
		},
	}
	return nil
}

func (c *loopConfig) matchHeader(file *gguf.File) error {
	if c.Loader.Source == "" || !gitauthority.ValidObjectID(c.Loader.Revision) || !artifact.ValidHexDigest(c.Loader.Build["llama-debug"]) {
		return errors.New("incomplete reference loader")
	}
	if !slices.Contains(c.Counts, c.DefaultLoops) || !slices.Contains(c.Counts, c.Recommended) {
		return errors.New("undeclared default or recommended loop count")
	}
	for i, count := range c.Counts {
		if count == 0 || count > c.MaxLoops || i > 0 && count <= c.Counts[i-1] {
			return fmt.Errorf("invalid declared loop count %d", count)
		}
	}
	if c.InputLayers+c.RecurrentLayers+c.OutputLayers != c.Blocks || len(c.LayerTypes) != int(c.Blocks) {
		return errors.New("loop layout differs from physical block count")
	}
	// The reference loader's layer_pattern distinguishes linear attention,
	// full attention and feed-forward blocks (src/models/dory2.cpp).
	var pattern strings.Builder
	for _, kind := range c.LayerTypes {
		switch kind {
		case "linear_attention":
			pattern.WriteByte('M')
		case "full_attention":
			pattern.WriteByte('*')
		case "mlp":
			pattern.WriteByte('-')
		default:
			return fmt.Errorf("unknown layer type %q", kind)
		}
	}
	vocab, _ := file.MetadataValue("tokenizer.ggml.tokens")
	tokens, _ := vocab.Data.([]string)
	if len(tokens) != int(c.Vocabulary) || c.BOS != c.Sampling.BOS || c.Pad != c.Sampling.Pad || !slices.Contains(c.Sampling.EndTokens, c.EOS) {
		return errors.New("reference vocabulary or special tokens disagree")
	}
	// Check every architecture and sampling field, including derived widths,
	// independently of the tensor-table digest.
	for _, field := range []struct {
		key  string
		want any
	}{
		{"general.architecture", c.Architecture},
		{"general.sampling.temp", c.Sampling.Temperature}, {"general.sampling.top_p", c.Sampling.TopP},
		{"tokenizer.ggml.bos_token_id", c.BOS}, {"tokenizer.ggml.eos_token_id", c.EOS},
		{"tokenizer.ggml.padding_token_id", c.Pad},
		{".block_count", c.Blocks}, {".embedding_length", c.Width},
		{".context_length", c.Context}, {".feed_forward_length", c.FeedForward},
		{".attention.layer_norm_rms_epsilon", c.Epsilon},
		{".attention.head_count", c.Heads}, {".attention.head_count_kv", c.KVHeads},
		{".attention.key_length", c.HeadWidth}, {".attention.value_length", c.HeadWidth},
		{".input_layer_count", c.InputLayers}, {".recurrent_layer_count", c.RecurrentLayers},
		{".output_layer_count", c.OutputLayers}, {".num_loops", c.DefaultLoops},
		{".layer_pattern", pattern.String()}, {".recurrent_kv_cache_mode", c.KVCacheMode},
		{".loop_conditioning.hidden_size", c.ConditioningWidth}, {".loop_conditioning.max_loops", c.MaxLoops},
		{".loop_adapter_rank", c.AdapterRank}, {".loop_input_mixing", c.InputMixing},
		{".ssm.conv_kernel", c.Conv}, {".ssm.inner_size", c.ValueHeads * c.ValueWidth},
		{".ssm.state_size", c.KeyWidth}, {".ssm.time_step_rank", c.ValueHeads},
		{".ssm.group_count", c.KeyHeads}, {".ssm.householder_count", c.Householders},
	} {
		key := field.key
		if strings.HasPrefix(key, ".") {
			key = c.Architecture + key
		}
		if v, ok := file.MetadataValue(key); !ok || v.Data != field.want {
			return fmt.Errorf("%s is %v, reference declares %v", key, v.Data, field.want)
		}
	}
	return nil
}
