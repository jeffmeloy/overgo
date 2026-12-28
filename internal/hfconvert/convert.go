// Package hfconvert converts a plain HF safetensors checkpoint to GGUF.
// Arch selected from config.json model_type; dims and vocabulary derive
// entirely from config.json and tokenizer files.
package hfconvert

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/tokenizer"
)

type modelConfig struct {
	ModelType        string          `json:"model_type"`
	HiddenSize       uint32          `json:"hidden_size"`
	IntermediateSize uint32          `json:"intermediate_size"`
	MaxPositions     uint32          `json:"max_position_embeddings"`
	AttentionHeads   uint32          `json:"num_attention_heads"`
	HiddenLayers     uint32          `json:"num_hidden_layers"`
	KVHeads          uint32          `json:"num_key_value_heads"`
	HeadDim          uint32          `json:"head_dim"`
	RMSEpsilon       float32         `json:"rms_norm_eps"`
	RopeTheta        float32         `json:"rope_theta"`
	Vocabulary       uint32          `json:"vocab_size"`
	TiedEmbeddings   bool            `json:"tie_word_embeddings"`
	EOS              json.RawMessage `json:"eos_token_id"`
}

type tokenizerFile struct {
	Added []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	PreTokenizer  json.RawMessage `json:"pre_tokenizer"`
	PostProcessor json.RawMessage `json:"post_processor"`
	Normalizer    json.RawMessage `json:"normalizer"`
	Decoder       json.RawMessage `json:"decoder"`
	Model         struct {
		Type                    string             `json:"type"`
		UnknownToken            *string            `json:"unk_token"`
		Vocab                   map[string]int     `json:"vocab"`
		Merges                  *[]json.RawMessage `json:"merges"`
		IgnoreMerges            bool               `json:"ignore_merges"`
		ByteFallback            bool               `json:"byte_fallback"`
		Dropout                 *float64           `json:"dropout"`
		FuseUnknown             bool               `json:"fuse_unk"`
		ContinuingSubwordPrefix *string            `json:"continuing_subword_prefix"`
		EndOfWordSuffix         *string            `json:"end_of_word_suffix"`
	} `json:"model"`
}

// archProfiles: supported architectures; prefix doubles as general.architecture.
// attentionBias marks archs whose q/k/v projections carry biases.
// ropePermute: catalog llama RoPE is interleaved (RoPELayoutNormal) so HF
// rotate-half q/k rows permute; catalog qwen2 RoPE is NeoX (rotate-half) and
// consumes the HF layout unpermuted.
type archProfile struct {
	prefix        string
	attentionBias bool
	ropePermute   bool
}

var archProfiles = map[string]archProfile{
	"llama": {prefix: "llama", ropePermute: true},
	"qwen2": {prefix: "qwen2", attentionBias: true},
}

// Options: one HF checkpoint export.
type Options struct {
	Directory     string
	OutputPath    string
	ProjectorPath string
	Name          string
}

type Report struct {
	Tensors          int
	ProjectorTensors int
	VocabSize        int
	OutputBytes      int64
}

func Convert(options Options) (Report, error) {
	directory, err := filepath.Abs(options.Directory)
	if err != nil {
		return Report{}, err
	}
	if strings.TrimSpace(options.OutputPath) == "" && strings.TrimSpace(options.ProjectorPath) == "" {
		return Report{}, errors.New("HF converter: model or projector output is required")
	}
	// Shard discovery (single file or index) is OpenSource's contract.
	var config modelConfig
	if err := jsonfile.Decode(filepath.Join(directory, "config.json"), &config); err != nil {
		return Report{}, fmt.Errorf("HF converter: config: %w", err)
	}
	if config.ModelType == "qwen3_5" {
		return convertQwen35(directory, options)
	}
	// A composite checkpoint names its decoder's family under its language
	// config; the wrapper's model type names the product.
	identity, err := hfrepo.InspectIdentity(directory)
	if err != nil {
		return Report{}, err
	}
	if hfgguf.IsDeepSeekOCRRepository(identity) {
		return convertDeepSeekOCR(directory, options)
	}
	if strings.TrimSpace(options.ProjectorPath) != "" {
		return Report{}, fmt.Errorf("HF converter: projector output is unsupported for %q", config.ModelType)
	}
	profile, ok := archProfiles[config.ModelType]
	if !ok {
		return Report{}, fmt.Errorf("HF converter: model type %q is unsupported", config.ModelType)
	}
	if err := validateConfig(config); err != nil {
		return Report{}, err
	}
	source, err := safetensors.OpenSource(directory)
	if err != nil {
		return Report{}, err
	}
	defer source.Close()
	name := strings.TrimSpace(options.Name)
	if name == "" {
		name = filepath.Base(directory)
	}
	metadata, err := modelMetadata(directory, name, profile, config)
	if err != nil {
		return Report{}, err
	}
	tensors, err := modelTensors(source, profile, config)
	if err != nil {
		return Report{}, err
	}
	if err := modelartifact.ValidateGeneratedCatalog(metadata, tensors); err != nil {
		return Report{}, err
	}
	if err := gguf.WriteFileExclusive(options.OutputPath, metadata, tensors, gguf.WriteOptions{}); err != nil {
		return Report{}, err
	}
	written, err := os.Stat(options.OutputPath)
	if err != nil {
		return Report{}, err
	}
	return Report{
		Tensors: len(tensors), VocabSize: int(config.Vocabulary), OutputBytes: written.Size(),
	}, nil
}

func validateConfig(config modelConfig) error {
	if config.HiddenLayers == 0 || config.HiddenSize == 0 || config.IntermediateSize == 0 ||
		config.AttentionHeads == 0 || config.KVHeads == 0 || config.Vocabulary == 0 ||
		config.MaxPositions == 0 || config.RMSEpsilon <= 0 || config.RopeTheta <= 0 {
		return errors.New("HF converter: configuration is incomplete")
	}
	if config.HeadDim == 0 && config.HiddenSize%config.AttentionHeads != 0 {
		return errors.New("HF converter: hidden size is not divisible by head count")
	}
	return nil
}

// headDim: explicit head_dim is authoritative (may differ from hidden/heads,
// e.g. MiniCPM5 128 vs 96); fallback hidden/heads.
func (c modelConfig) headDim() uint32 {
	if c.HeadDim != 0 {
		return c.HeadDim
	}
	return c.HiddenSize / c.AttentionHeads
}

func modelMetadata(directory, name string, profile archProfile, config modelConfig) ([]gguf.Metadata, error) {
	prefix := profile.prefix + "."
	metadata := []gguf.Metadata{
		gguf.StringMetadata("general.architecture", profile.prefix),
		gguf.StringMetadata("general.name", name),
		gguf.Uint32Metadata(prefix+"block_count", config.HiddenLayers),
		gguf.Uint32Metadata(prefix+"context_length", config.MaxPositions),
		gguf.Uint32Metadata(prefix+"embedding_length", config.HiddenSize),
		gguf.Uint32Metadata(prefix+"feed_forward_length", config.IntermediateSize),
		gguf.Uint32Metadata(prefix+"attention.head_count", config.AttentionHeads),
		gguf.Uint32Metadata(prefix+"attention.head_count_kv", config.KVHeads),
		gguf.Float32Metadata(prefix+"attention.layer_norm_rms_epsilon", config.RMSEpsilon),
		gguf.Float32Metadata(prefix+"rope.freq_base", config.RopeTheta),
		gguf.Uint32Metadata(prefix+"attention.key_length", config.headDim()),
		gguf.Uint32Metadata(prefix+"attention.value_length", config.headDim()),
		gguf.Uint32Metadata(prefix+"rope.dimension_count", config.headDim()),
		gguf.Uint32Metadata(prefix+"vocab_size", config.Vocabulary),
	}
	tokenizerItems, err := tokenizerMetadata(directory, config.Vocabulary, config.EOS, false)
	if err != nil {
		return nil, err
	}
	template, err := chatTemplateMetadata(directory)
	if err != nil {
		return nil, err
	}
	metadata = append(metadata, tokenizerItems...)
	return append(metadata, template...), nil
}

func noSpecialTokens() specialTokenIDs {
	return specialTokenIDs{bos: -1, eos: -1, unknown: -1, padding: -1}
}

// tokenizerMetadata retains the complete EOS declaration, with generation
// configuration taking precedence over the model configuration.
func tokenizerMetadata(directory string, vocabulary uint32, configuredEOS json.RawMessage, embedding bool) ([]gguf.Metadata, error) {
	encoded, err := os.ReadFile(readnotes.Path(filepath.Join(directory, "tokenizer.json")))
	if err != nil {
		return nil, fmt.Errorf("HF converter: read tokenizer: %w", err)
	}
	var file tokenizerFile
	if err := json.Unmarshal(encoded, &file); err != nil {
		return nil, fmt.Errorf("HF converter: parse tokenizer: %w", err)
	}
	pre, err := preTokenizerName(file.PreTokenizer, file.Model.IgnoreMerges)
	if err != nil {
		return nil, err
	}
	if pre == "kimi" {
		if err := validateKimiRankDeclaration(file); err != nil {
			return nil, err
		}
	}
	tokens := make([]string, vocabulary)
	types := make([]int32, vocabulary)
	seen := make([]bool, vocabulary)
	for token, id := range file.Model.Vocab {
		if id < 0 || id >= len(tokens) || seen[id] {
			return nil, fmt.Errorf("HF converter: invalid tokenizer ID %d", id)
		}
		tokens[id], types[id], seen[id] = token, tokenTypeNormal, true
	}
	for _, added := range file.Added {
		if added.ID < 0 || added.ID >= len(tokens) {
			return nil, fmt.Errorf("HF converter: added token ID %d is out of range", added.ID)
		}
		if seen[added.ID] && tokens[added.ID] != added.Content {
			return nil, fmt.Errorf("HF converter: added token ID %d is inconsistent", added.ID)
		}
		tokens[added.ID], seen[added.ID] = added.Content, true
		types[added.ID] = tokenTypeUserDefined
		if added.Special {
			types[added.ID] = tokenTypeControl
		}
	}
	// llama.cpp pads embedding rows beyond the tokenizer with [PAD{id}] UNUSED tokens.
	for id, present := range seen {
		if !present {
			tokens[id], types[id] = "[PAD"+strconv.Itoa(id)+"]", tokenTypeUnused
		}
	}
	var rawMerges []json.RawMessage
	if file.Model.Merges != nil {
		rawMerges = *file.Model.Merges
	}
	merges, err := mergeStrings(rawMerges)
	if err != nil {
		return nil, err
	}
	special, err := resolveSpecialTokens(directory, file, tokens, configuredEOS)
	if err != nil {
		return nil, err
	}
	if special.unknown >= 0 {
		types[special.unknown] = tokenTypeUnknown
	}
	metadata := []gguf.Metadata{
		gguf.StringMetadata("tokenizer.ggml.model", "gpt2"),
		gguf.StringMetadata("tokenizer.ggml.pre", pre),
		gguf.ArrayMetadata("tokenizer.ggml.tokens", gguf.ValueTypeString, tokens),
		gguf.ArrayMetadata("tokenizer.ggml.token_type", gguf.ValueTypeInt32, types),
		gguf.ArrayMetadata("tokenizer.ggml.merges", gguf.ValueTypeString, merges),
	}
	for _, item := range []struct {
		key string
		id  int
	}{
		{"tokenizer.ggml.bos_token_id", special.bos},
		{"tokenizer.ggml.eos_token_id", special.eos},
		{"tokenizer.ggml.unknown_token_id", special.unknown},
		{"tokenizer.ggml.padding_token_id", special.padding},
	} {
		if item.id >= 0 {
			metadata = append(metadata, gguf.Uint32Metadata(item.key, uint32(item.id)))
		}
	}
	addsBOS, err := postProcessorAddsBOS(file.PostProcessor)
	if err != nil {
		return nil, err
	}
	metadata = append(metadata,
		gguf.BoolMetadata("tokenizer.ggml.add_bos_token", addsBOS),
		gguf.BoolMetadata("tokenizer.ggml.add_eos_token", false),
	)
	if len(special.eog) > 1 {
		metadata = append(metadata, gguf.ArrayMetadata(tokenizer.MetadataEOSTokenIDs, gguf.ValueTypeUint32, special.eog))
	}
	extension, err := dnaTokenizerMetadata(directory, vocabulary)
	if err != nil {
		return nil, err
	}
	metadata = append(metadata, extension...)
	if embedding {
		suffix, err := embeddingTerminal(file)
		if err != nil {
			return nil, err
		}
		metadata = append(metadata, gguf.StringMetadata("embedding.terminal", suffix))
	}
	return metadata, nil
}

type dnaTokenizerConfig struct {
	K             uint32   `json:"k"`
	StartID       uint32   `json:"dna_start_id"`
	Vocabulary    uint32   `json:"dna_vocab_size"`
	SpecialTokens []string `json:"dna_special_tokens"`
	AutoTags      bool     `json:"auto_dna_tags"`
}

func dnaTokenizerMetadata(directory string, modelVocabulary uint32) ([]gguf.Metadata, error) {
	path := filepath.Join(directory, "dna_config.json")
	encoded, err := os.ReadFile(readnotes.Path(path))
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("HF converter: read DNA tokenizer facts: %w", err)
	}
	var config dnaTokenizerConfig
	if err := json.Unmarshal(encoded, &config); err != nil {
		return nil, fmt.Errorf("HF converter: parse DNA tokenizer facts: %w", err)
	}
	if err := tokenizer.ValidateDNAExtension(
		config.K, config.StartID, config.Vocabulary, config.SpecialTokens, modelVocabulary,
	); err != nil {
		return nil, fmt.Errorf("HF converter: DNA tokenizer facts: %w", err)
	}
	return []gguf.Metadata{
		gguf.Uint32Metadata(tokenizer.MetadataDNAK, config.K),
		gguf.Uint32Metadata(tokenizer.MetadataDNAStartID, config.StartID),
		gguf.Uint32Metadata(tokenizer.MetadataDNAVocabulary, config.Vocabulary),
		gguf.ArrayMetadata(tokenizer.MetadataDNASpecialTokens, gguf.ValueTypeString, config.SpecialTokens),
		gguf.BoolMetadata(tokenizer.MetadataDNAAutoTags, config.AutoTags),
	}, nil
}

const (
	tokenTypeNormal      = 1
	tokenTypeUnknown     = 2
	tokenTypeControl     = 3
	tokenTypeUserDefined = 4
	tokenTypeUnused      = 5
)

// HF pre-tokenizer Split regexes mapped to GGUF pre names the runtime
// supports. A Sequence of Split nodes keys on the newline-joined regexes:
// llama3-family tokenizers (MiniCPM5) isolate 1-3 digit runs first, then
// split with the main regex — composition equals llama.cpp's llama-bpe.
// A ByteLevel that splits by its own expression counts as one more Split.
const (
	digitSplitRegex  = `\p{N}{1,3}`
	llama3SplitRegex = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	// DeepSeek-V3's second and third splits, as Unlimited-OCR's tokenizer
	// file writes them: the line breaks in its classes are the characters
	// themselves, where the files above write them as escapes.
	deepSeekV3ScriptRegex = "[一-龥぀-ゟ゠-ヿ]+"
	deepSeekV3WordRegex   = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
)

var splitRegexPre = map[string]string{
	tokenizer.BPEPatternGPT4O:                 "gpt-4o",
	tokenizer.BPEPatternGPT2:                  "gpt-2",
	tokenizer.BPEPatternQwen2:                 "qwen2",
	tokenizer.BPEPatternQwen35:                "qwen35",
	tokenizer.BPEPatternKimi:                  "kimi",
	digitSplitRegex + "\n" + llama3SplitRegex: "llama-bpe",
	digitSplitRegex + "\n" + deepSeekV3ScriptRegex + "\n" + deepSeekV3WordRegex: "deepseek-v3",
}

type preTokenizerNode struct {
	Type    string `json:"type"`
	Pattern struct {
		Regex string `json:"Regex"`
	} `json:"pattern"`
	Pretokenizers  []preTokenizerNode `json:"pretokenizers"`
	Behavior       string             `json:"behavior"`
	Invert         *bool              `json:"invert"`
	AddPrefixSpace *bool              `json:"add_prefix_space"`
	TrimOffsets    *bool              `json:"trim_offsets"`
	UseRegex       *bool              `json:"use_regex"`
}

func validateKimiRankDeclaration(file tokenizerFile) error {
	model := file.Model
	if model.Type != "BPE" || model.Merges == nil || len(*model.Merges) != 0 || !model.IgnoreMerges ||
		model.ByteFallback || model.Dropout != nil || model.UnknownToken != nil || model.FuseUnknown ||
		model.ContinuingSubwordPrefix != nil || model.EndOfWordSuffix != nil {
		return errors.New("HF converter: Kimi rank BPE requires ignore_merges:true, an explicit empty merges array and no unsupported BPE options")
	}
	if strictjson.HasValue(file.Normalizer) {
		return errors.New("HF converter: Kimi rank BPE requires a null normalizer")
	}
	var root preTokenizerNode
	if err := json.Unmarshal(file.PreTokenizer, &root); err != nil || root.Type != "Sequence" || len(root.Pretokenizers) != 2 {
		return errors.Join(err, errors.New("HF converter: Kimi rank BPE requires Split then ByteLevel"))
	}
	split, byteLevel := root.Pretokenizers[0], root.Pretokenizers[1]
	if split.Type != "Split" || split.Pattern.Regex != tokenizer.BPEPatternKimi || split.Behavior != "Isolated" ||
		split.Invert == nil || *split.Invert || byteLevel.Type != "ByteLevel" ||
		byteLevel.AddPrefixSpace == nil || *byteLevel.AddPrefixSpace ||
		byteLevel.TrimOffsets == nil || !*byteLevel.TrimOffsets ||
		byteLevel.UseRegex == nil || *byteLevel.UseRegex {
		return errors.New("HF converter: unsupported Kimi Split or ByteLevel declaration")
	}
	var decoder struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(file.Decoder, &decoder); err != nil || decoder.Type != "ByteLevel" {
		return errors.Join(err, errors.New("HF converter: Kimi rank BPE requires a ByteLevel decoder"))
	}
	return nil
}

// preTokenizerName names a runtime rule only for a declaration of the shape the
// rules cut: Splits that keep what they match and the rest, then one ByteLevel
// that adds no space. Anything else is refused: the model's own tokenizer may
// cut it otherwise, and a wrong name encodes text to IDs the model never saw.
func preTokenizerName(raw json.RawMessage, ignoreMerges bool) (string, error) {
	if !strictjson.HasValue(raw) {
		return "gpt-2", nil
	}
	var root preTokenizerNode
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", fmt.Errorf("HF converter: parse pre-tokenizer: %w", err)
	}
	nodes := root.Pretokenizers
	if root.Type != "Sequence" {
		nodes = []preTokenizerNode{root}
	}
	var regexes []string
	for index, node := range nodes {
		last := index == len(nodes)-1
		switch {
		case !last && node.Type == "Split" && node.Behavior == "Isolated" && node.Invert != nil && !*node.Invert:
			regexes = append(regexes, node.Pattern.Regex)
		case last && node.Type == "ByteLevel" && node.AddPrefixSpace != nil && !*node.AddPrefixSpace:
			if node.UseRegex == nil || *node.UseRegex {
				regexes = append(regexes, tokenizer.BPEPatternGPT2)
			}
		default:
			return "", fmt.Errorf("HF converter: pre-tokenizer step %d (%s) is not supported: each step before the last must be a Split that declares behavior Isolated and invert false, and the last a ByteLevel that declares add_prefix_space false", index, node.Type)
		}
	}
	pre, ok := splitRegexPre[strings.Join(regexes, "\n")]
	if !ok {
		return "", fmt.Errorf("HF converter: unsupported pre-tokenizer split sequence %q", regexes)
	}
	// The split alone is shared. Inkling 2 checks a whole-piece token
	// before trying ordinary BPE merges (llama.cpp b13584, llama-vocab.cpp).
	if pre == "gpt-4o" && ignoreMerges {
		return "inkling2", nil
	}
	return pre, nil
}

type postProcessorNode struct {
	Type       string              `json:"type"`
	Single     []json.RawMessage   `json:"single"`
	Processors []postProcessorNode `json:"processors"`
}

// postProcessorAddsBOS: TemplateProcessing with a leading special token prepends BOS. A post-processor that does not
// decode is an error: whether the tokenizer prepends BOS is unknown, never no.
func postProcessorAddsBOS(raw json.RawMessage) (bool, error) {
	if !strictjson.HasValue(raw) {
		return false, nil
	}
	var root postProcessorNode
	if err := json.Unmarshal(raw, &root); err != nil {
		return false, fmt.Errorf("hfconvert: tokenizer post_processor does not decode, so whether it prepends BOS is unknown: %w", err)
	}
	return templateAddsSpecialPrefix(root)
}

// templateAddsSpecialPrefix says a post-processor, or one it holds, is a template whose single sequence begins with a
// special token; a template piece that does not decode is an error.
func templateAddsSpecialPrefix(node postProcessorNode) (bool, error) {
	if node.Type == "TemplateProcessing" && len(node.Single) > 0 {
		var first struct {
			SpecialToken *struct{} `json:"SpecialToken"`
		}
		if err := json.Unmarshal(node.Single[0], &first); err != nil {
			return false, fmt.Errorf("hfconvert: a template's first piece: %w", err)
		}
		if first.SpecialToken != nil {
			return true, nil
		}
	}
	for _, processor := range node.Processors {
		if adds, err := templateAddsSpecialPrefix(processor); adds || err != nil {
			return adds, err
		}
	}
	return false, nil
}

func mergeStrings(raw []json.RawMessage) ([]string, error) {
	merges := make([]string, len(raw))
	for index, entry := range raw {
		joined, isText, err := strictjson.String(entry)
		if err != nil {
			return nil, fmt.Errorf("HF converter: merge %d: %w", index, err)
		}
		if isText {
			if strings.Count(joined, " ") == 0 {
				return nil, fmt.Errorf("HF converter: merge %d is invalid", index)
			}
			merges[index] = joined
			continue
		}
		var pair []string
		if err := json.Unmarshal(entry, &pair); err != nil || len(pair) != 2 || pair[0] == "" || pair[1] == "" {
			return nil, errors.Join(err, fmt.Errorf("HF converter: merge %d is invalid", index))
		}
		merges[index] = pair[0] + " " + pair[1]
	}
	return merges, nil
}

type specialTokenIDs struct {
	bos, eos, unknown, padding int
	eog                        []uint32
}

type generationConfig struct {
	BOS json.RawMessage `json:"bos_token_id"`
	EOS json.RawMessage `json:"eos_token_id"`
	PAD json.RawMessage `json:"pad_token_id"`
}

type specialTokensMap struct {
	BOS json.RawMessage `json:"bos_token"`
	EOS json.RawMessage `json:"eos_token"`
	UNK json.RawMessage `json:"unk_token"`
	PAD json.RawMessage `json:"pad_token"`
}

// resolveSpecialTokens: generation_config IDs win; EOS also falls back to its
// model declaration. Token-content declarations resolve remaining IDs.
func resolveSpecialTokens(directory string, file tokenizerFile, tokens []string, configuredEOS json.RawMessage) (specialTokenIDs, error) {
	result := noSpecialTokens()
	tokenID := make(map[string]int, len(tokens))
	for id, token := range tokens {
		tokenID[token] = id
	}
	var generation generationConfig
	if err := readOptionalJSON(filepath.Join(directory, "generation_config.json"), &generation); err != nil {
		return result, err
	}
	var special specialTokensMap
	if err := readOptionalJSON(filepath.Join(directory, "special_tokens_map.json"), &special); err != nil {
		return result, err
	}
	entries := []struct {
		destination *int
		id          json.RawMessage
		content     json.RawMessage
		fallback    *string
	}{
		{&result.bos, generation.BOS, special.BOS, nil},
		{&result.unknown, nil, special.UNK, file.Model.UnknownToken},
		{&result.padding, generation.PAD, special.PAD, nil},
	}
	for _, entry := range entries {
		id, err := firstTokenID(entry.id, entry.content, entry.fallback, tokenID)
		if err != nil {
			return result, err
		}
		if id >= 0 && id < len(tokens) {
			*entry.destination = id
		} else if id >= len(tokens) {
			return result, fmt.Errorf("HF converter: special token ID %d is out of range", id)
		}
	}
	eos := generation.EOS
	if !strictjson.HasValue(eos) {
		eos = configuredEOS
	}
	ids, err := declaredEOGTokens(eos, len(tokens))
	if err != nil {
		return result, err
	}
	if len(ids) > 0 {
		result.eos, result.eog = int(ids[0]), ids
	} else {
		result.eos, err = firstTokenID(nil, special.EOS, nil, tokenID)
		if err != nil {
			return result, err
		}
	}
	return result, nil
}

func declaredEOGTokens(raw json.RawMessage, vocabulary int) ([]uint32, error) {
	if !strictjson.HasValue(raw) {
		return nil, nil
	}
	entries := []json.RawMessage{raw}
	if bytes.HasPrefix(bytes.TrimSpace(raw), []byte("[")) {
		if err := json.Unmarshal(raw, &entries); err != nil {
			return nil, fmt.Errorf("HF converter: eos_token_id must be an integer or integer array: %w", err)
		}
	}
	var result []uint32
	seen := make(map[uint32]bool)
	for index, entry := range entries {
		var id int
		if !strictjson.HasValue(entry) {
			return nil, fmt.Errorf("HF converter: EOS token ID at index %d is null", index)
		}
		if err := json.Unmarshal(entry, &id); err != nil {
			return nil, fmt.Errorf("HF converter: EOS token ID at index %d must be an integer: %w", index, err)
		}
		if id < 0 || id >= vocabulary {
			return nil, fmt.Errorf("HF converter: EOS token ID %d is out of range for vocabulary %d", id, vocabulary)
		}
		if !seen[uint32(id)] {
			result = append(result, uint32(id))
			seen[uint32(id)] = true
		}
	}
	return result, nil
}

func firstTokenID(rawID, rawContent json.RawMessage, fallback *string, tokenID map[string]int) (int, error) {
	id, ok, err := decodeTokenID(rawID)
	if err != nil || ok {
		return id, err
	}
	content, ok, err := decodeTokenContent(rawContent)
	if err != nil {
		return -1, err
	}
	if !ok && fallback != nil {
		content, ok = *fallback, true
	}
	if !ok {
		return -1, nil
	}
	id, found := tokenID[content]
	if !found {
		return -1, fmt.Errorf("HF converter: special token %q is missing from the vocabulary", content)
	}
	return id, nil
}

// decodeTokenID: accepts an integer or the first element of an integer array.
func decodeTokenID(raw json.RawMessage) (int, bool, error) {
	switch strictjson.Kind(raw) {
	case strictjson.KindNumber:
		var id int
		if err := json.Unmarshal(raw, &id); err != nil {
			return -1, false, fmt.Errorf("HF converter: token ID: %w", err)
		}
		return id, true, nil
	case strictjson.KindArray:
		var ids []int
		if err := json.Unmarshal(raw, &ids); err != nil {
			return -1, false, fmt.Errorf("HF converter: token IDs: %w", err)
		}
		if len(ids) > 0 {
			return ids[0], true, nil
		}
	}
	return -1, false, nil
}

func decodeTokenContent(raw json.RawMessage) (string, bool, error) {
	switch strictjson.Kind(raw) {
	case strictjson.KindString:
		content, _, err := strictjson.String(raw)
		return content, err == nil, err
	case strictjson.KindObject:
		var object struct {
			Content string `json:"content"`
		}
		if err := json.Unmarshal(raw, &object); err != nil {
			return "", false, fmt.Errorf("HF converter: token content: %w", err)
		}
		return object.Content, object.Content != "", nil
	}
	return "", false, nil
}

func readOptionalJSON(path string, destination any) error {
	encoded, err := os.ReadFile(readnotes.Path(path))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("HF converter: read %s: %w", filepath.Base(path), err)
	}
	if err := json.Unmarshal(encoded, destination); err != nil {
		return fmt.Errorf("HF converter: parse %s: %w", filepath.Base(path), err)
	}
	return nil
}

// layerNamePrefix begins a repeated layer's tensor name.
const layerNamePrefix = "model.layers."

func modelTensors(source *safetensors.Source, profile archProfile, config modelConfig) ([]gguf.TensorData, error) {
	mapped, err := profileTensors(source, profile, config)
	if err != nil {
		return nil, err
	}
	tensors := make([]gguf.TensorData, len(mapped))
	for index, tensor := range mapped {
		reader, err := tensor.open()
		if err != nil {
			return nil, fmt.Errorf("HF converter: tensor %q: %w", tensor.view.Name, err)
		}
		tensors[index] = gguf.TensorData{Name: tensor.view.Name, Shape: tensor.view.Shape, Type: tensor.view.Type, Data: reader}
	}
	return tensors, nil
}

// profileTensor is one tensor of a checkpoint converted by its profile (archProfiles), as the conversion stores it:
// what a view of the checkpoint reads (gguf.ViewTensor), in place where the checkpoint stores it so, and a fresh
// reader of its stored bytes, which the conversion writes.
type profileTensor struct {
	view gguf.ViewTensor
	open func() (io.Reader, error)
}

// profileTensors are a profile checkpoint's tensors as its conversion stores them, ordered by name: each named as
// GGUF names it, a bias promoted to F32, and the q and k rows of an interleaved-RoPE architecture permuted from
// rotate-half, the others read as the checkpoint stores them.
func profileTensors(source *safetensors.Source, profile archProfile, config modelConfig) ([]profileTensor, error) {
	tensors := make([]profileTensor, 0, len(source.Tensors))
	sawOutput := false
	for sourceName, tensor := range source.Tensors {
		destinationName, ok := modelTensorName(sourceName, profile)
		if !ok {
			return nil, fmt.Errorf("HF converter: tensor %q has no mapping", sourceName)
		}
		if destinationName == "output.weight" {
			sawOutput = true
		}
		dataType, _, err := modelTensorReader(tensor, destinationName)
		if err != nil {
			return nil, fmt.Errorf("HF converter: tensor %q: %w", sourceName, err)
		}
		heads := ropePermuteHeads(destinationName, profile, config)
		open := func() (io.Reader, error) {
			_, reader, err := modelTensorReader(tensor, destinationName)
			if err != nil || heads == 0 {
				return reader, err
			}
			return permuteRopeRows(reader, tensor.Shape, dataType, heads)
		}
		view := gguf.ViewTensor{Name: destinationName, Shape: gguf.ReverseShape(tensor.Shape), Type: dataType}
		if heads == 0 && !strings.HasSuffix(destinationName, ".bias") {
			view.Payload = tensor
		} else {
			view.Open = open
		}
		tensors = append(tensors, profileTensor{view: view, open: open})
	}
	// Tied embeddings: runtime output head falls back to token_embd; no duplicate tensor.
	if !sawOutput && !config.TiedEmbeddings {
		return nil, errors.New("HF converter: lm_head.weight is missing and embeddings are untied")
	}
	slices.SortFunc(tensors, func(left, right profileTensor) int { return strings.Compare(left.view.Name, right.view.Name) })
	if len(tensors) == 0 {
		return nil, errors.New("HF converter: no tensors found")
	}
	return tensors, nil
}

// viewProfile serves a checkpoint its profile converts (archProfiles) as the GGUF its conversion would write, without
// writing it: the conversion's metadata and tensors, each read in place where the checkpoint stores it as the
// conversion does, so a model served from its own files reads the bytes its conversion holds.
func viewProfile(directory, name string, config modelConfig) (*gguf.File, error) {
	if err := validateConfig(config); err != nil {
		return nil, err
	}
	source, err := safetensors.OpenSource(directory)
	if err != nil {
		return nil, err
	}
	profile := archProfiles[config.ModelType]
	metadata, err := modelMetadata(directory, cmp.Or(strings.TrimSpace(name), filepath.Base(directory)), profile, config)
	mapped, mappedErr := profileTensors(source, profile, config)
	var file *gguf.File
	if err = errors.Join(err, mappedErr); err == nil {
		tensors := make([]gguf.ViewTensor, len(mapped))
		for index, tensor := range mapped {
			tensors[index] = tensor.view
		}
		file, err = viewed(directory, metadata, tensors, source)
	}
	if err != nil {
		return nil, errors.Join(err, source.Close())
	}
	return file, nil
}

var layerTensorMapping = map[string]string{
	"self_attn.q_proj.weight":         "attn_q.weight",
	"self_attn.k_proj.weight":         "attn_k.weight",
	"self_attn.v_proj.weight":         "attn_v.weight",
	"self_attn.o_proj.weight":         "attn_output.weight",
	"mlp.gate_proj.weight":            "ffn_gate.weight",
	"mlp.up_proj.weight":              "ffn_up.weight",
	"mlp.down_proj.weight":            "ffn_down.weight",
	"input_layernorm.weight":          "attn_norm.weight",
	"post_attention_layernorm.weight": "ffn_norm.weight",
}

var attentionBiasMapping = map[string]string{
	"self_attn.q_proj.bias": "attn_q.bias",
	"self_attn.k_proj.bias": "attn_k.bias",
	"self_attn.v_proj.bias": "attn_v.bias",
}

func modelTensorName(name string, profile archProfile) (string, bool) {
	switch name {
	case "model.embed_tokens.weight":
		return "token_embd.weight", true
	case "model.norm.weight":
		return "output_norm.weight", true
	case "lm_head.weight":
		return "output.weight", true
	}
	layer, rest, named := safetensors.LayerName(name, layerNamePrefix)
	if !named {
		return "", false
	}
	suffix, ok := layerTensorMapping[rest]
	if !ok && profile.attentionBias {
		suffix, ok = attentionBiasMapping[rest]
	}
	if !ok {
		return "", false
	}
	return "blk." + layer + "." + suffix, true
}

func ropePermuteHeads(destinationName string, profile archProfile, config modelConfig) uint32 {
	if !profile.ropePermute {
		return 0
	}
	switch {
	case strings.HasSuffix(destinationName, ".attn_q.weight"),
		strings.HasSuffix(destinationName, ".attn_q.bias"):
		return config.AttentionHeads
	case strings.HasSuffix(destinationName, ".attn_k.weight"),
		strings.HasSuffix(destinationName, ".attn_k.bias"):
		return config.KVHeads
	}
	return 0
}

// permuteRopeRows: llama.cpp q/k permutation; per head, row (s, i) of the
// (2, d/2) split moves to interleaved row 2i+s. Rank 1 = bias, one element per row.
func permuteRopeRows(reader io.Reader, shape []uint64, dataType gguf.DType, heads uint32) (io.Reader, error) {
	if len(shape) < 1 || len(shape) > 2 || heads == 0 {
		return nil, errors.New("rank-1 or rank-2 tensor with head count required")
	}
	elementSize := uint64(0)
	switch dataType {
	case gguf.DTypeBF16, gguf.DTypeF16:
		elementSize = 2
	case gguf.DTypeF32:
		elementSize = 4
	default:
		return nil, fmt.Errorf("unsupported dtype %d", dataType)
	}
	outRows, rowBytes := shape[0], elementSize
	if len(shape) == 2 {
		rowBytes = shape[1] * elementSize
	}
	if outRows%uint64(heads) != 0 {
		return nil, errors.New("rows are not divisible by head count")
	}
	headDim := outRows / uint64(heads)
	if headDim%2 != 0 {
		return nil, errors.New("head dimension is odd")
	}
	source, err := io.ReadAll(reader)
	if err != nil {
		return nil, err
	}
	if uint64(len(source)) != outRows*rowBytes {
		return nil, errors.New("tensor byte size disagrees with its shape")
	}
	destination := make([]byte, len(source))
	half := headDim / 2
	for head := uint64(0); head < uint64(heads); head++ {
		base := head * headDim
		for pair := range half {
			for split := range uint64(2) {
				sourceRow := base + split*half + pair
				destinationRow := base + pair*2 + split
				copy(
					destination[destinationRow*rowBytes:(destinationRow+1)*rowBytes],
					source[sourceRow*rowBytes:(sourceRow+1)*rowBytes],
				)
			}
		}
	}
	return bytes.NewReader(destination), nil
}

// modelTensorReader: weights pass through unconverted; biases promote to F32
// (the tensor catalog requires F32 bias storage).
func modelTensorReader(tensor safetensors.Tensor, destinationName string) (gguf.DType, io.Reader, error) {
	if strings.HasSuffix(destinationName, ".bias") {
		reader, err := safetensors.F32Reader(tensor)
		if err != nil {
			return 0, nil, err
		}
		return gguf.DTypeF32, reader, nil
	}
	switch tensor.DType {
	case "BF16":
		return gguf.DTypeBF16, tensor.Reader(), nil
	case "F16":
		return gguf.DTypeF16, tensor.Reader(), nil
	case "F32":
		return gguf.DTypeF32, tensor.Reader(), nil
	default:
		return 0, nil, fmt.Errorf("unsupported dtype %q", tensor.DType)
	}
}
