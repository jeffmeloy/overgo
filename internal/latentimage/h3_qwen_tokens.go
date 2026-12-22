package latentimage

import (
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/tensor"
	tokens "overgo/internal/tokenizer"
	"overgo/internal/unicodenorm"
)

const (
	h3QwenPad     = 151643
	h3VisionStart = 151652
	h3VisionEnd   = 151653
	h3ImagePad    = 151655
)

// h3QwenVocab gives the shared Qwen2 BPE scanner the split Hugging Face vocabulary.
func h3QwenVocab(dir string) (*tokens.Vocab, error) {
	var base map[string]int
	if err := jsonfile.Decode(filepath.Join(dir, "vocab.json"), &base); err != nil {
		return nil, err
	}
	var config struct {
		Added map[int]struct {
			Content string `json:"content"`
		} `json:"added_tokens_decoder"`
	}
	if err := jsonfile.Decode(filepath.Join(dir, "tokenizer_config.json"), &config); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(readnotes.Path(filepath.Join(dir, "merges.txt")))
	if err != nil {
		return nil, err
	}
	merges := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(raw), "\r\n", "\n")), "\n")
	if strings.HasPrefix(merges[0], "#version:") {
		merges = merges[1:]
	}
	const extraStart = 151669
	extra := [...]string{"<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>"}
	words := make([]string, extraStart+len(extra))
	types := make([]int32, len(words))
	for word, id := range base {
		if id < 0 || id >= h3QwenPad || words[id] != "" {
			return nil, fmt.Errorf("H3: invalid base token %d", id)
		}
		words[id], types[id] = word, int32(tokens.TokenNormal)
	}
	for id, token := range config.Added {
		if id < h3QwenPad || id >= extraStart || token.Content == "" {
			return nil, fmt.Errorf("H3: invalid added token %d", id)
		}
		words[id] = token.Content
	}
	copy(words[extraStart:], extra[:])
	for id := h3QwenPad; id < len(words); id++ {
		types[id] = int32(tokens.TokenControl)
	}
	if len(base) != h3QwenPad || words[h3QwenPad] != "<|endoftext|>" || words[h3VisionStart] != "<|vision_start|>" || words[h3VisionEnd] != "<|vision_end|>" || words[h3ImagePad] != "<|image_pad|>" {
		return nil, errors.New("H3: expected Qwen2.5 vocabulary and vision tokens")
	}
	return tokens.Load(&gguf.File{Metadata: []gguf.Metadata{
		gguf.StringMetadata("tokenizer.ggml.model", "gpt2"),
		gguf.StringMetadata("tokenizer.ggml.pre", "qwen2"),
		gguf.ArrayMetadata("tokenizer.ggml.tokens", gguf.ValueTypeString, words),
		gguf.ArrayMetadata("tokenizer.ggml.token_type", gguf.ValueTypeInt32, types),
		gguf.ArrayMetadata("tokenizer.ggml.merges", gguf.ValueTypeString, merges),
	}})
}

type h3QwenSpan struct {
	start, height, width int // Merged patch grid, excluding both vision delimiters.
}

type h3QwenPrompt struct {
	ids, tags []int32
	images    []h3QwenSpan
	positions [tensor.MaxDimensions][]uint32
}

func h3QwenTokens(vocab *tokens.Vocab, prompt string, pictures []image.Image) (*h3QwenPrompt, error) {
	if !utf8.ValidString(prompt) {
		return nil, errors.New("H3: invalid UTF-8 prompt")
	}
	p := &h3QwenPrompt{}
	position := uint32(0)
	appendRow := func(id, tag int32, y, x int) {
		p.ids = append(p.ids, id)
		p.tags = append(p.tags, tag)
		p.positions[0] = append(p.positions[0], position)
		p.positions[1] = append(p.positions[1], position+uint32(y))
		p.positions[2] = append(p.positions[2], position+uint32(x))
	}
	text := func(s string) error {
		ids, err := vocab.Encode(unicodenorm.NFC(s), tokens.EncodeOptions{ParseSpecial: true})
		if err != nil {
			return err
		}
		for _, id := range ids {
			appendRow(int32(id), 1, 0, 0)
			position++
		}
		return nil
	}
	for i, pic := range pictures {
		if pic == nil {
			return nil, errors.New("H3: missing picture")
		}
		size := pic.Bounds().Size()
		h, w, err := media.ResizeAligned(size.Y, size.X, 32, 3136, 12845056)
		if err != nil {
			return nil, err
		}
		if err := text(fmt.Sprintf("Picture %d: ", i+1)); err != nil {
			return nil, err
		}
		appendRow(h3VisionStart, 0, 0, 0)
		position++
		span := h3QwenSpan{len(p.ids), h / 32, w / 32}
		p.images = append(p.images, span)
		for y := range span.height {
			for x := range span.width {
				appendRow(h3ImagePad, 0, y, x)
			}
		}
		position += uint32(max(span.height, span.width))
		appendRow(h3VisionEnd, 0, 0, 0)
		position++
	}
	if err := text(strings.NewReplacer(`\(`, "(", `\)`, ")").Replace(prompt)); err != nil {
		return nil, err
	}
	if len(p.ids) == 0 {
		appendRow(h3QwenPad, 1, 0, 0)
	}
	// The last four pairs of interleaved MRoPE use the time axis.
	p.positions[3] = p.positions[0]
	return p, nil
}
