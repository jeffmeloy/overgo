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
func h3QwenVocab(dir string, video bool) (*tokens.Vocab, error) {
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
	extra := []string{"<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>"}
	if video {
		// The built-in tokenizer in 532d2c15, tokenizers/qwen2_tokenizer.cpp.
		extra = []string{"<|boi_token|>", "<|bor_token|>", "<|eor_token|>", "<|bot_token|>", "<|tms_token|>"}
	}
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

// H3QwenPrompt holds the expanded text and patch rows in decoder order.
type H3QwenPrompt struct {
	IDs, Tags []int32
	images    []h3QwenSpan
	Positions [tensor.MaxDimensions][]uint32
}

// H3KeyframeTokens wraps the first and last frames as pictures in the video prompt.
func H3KeyframeTokens(dir, prompt string, pictures []image.Image) (*H3QwenPrompt, error) {
	var tokenizer H3KeyframeTokenizer
	return tokenizer.Encode(dir, prompt, pictures)
}

// H3KeyframeTokenizer belongs to one component lease. The caller verifies
// the three vocabulary files before each use. Pictures and positions are
// rebuilt for every prompt.
type H3KeyframeTokenizer struct {
	vocab *tokens.Vocab
	dir   string
}

func (t *H3KeyframeTokenizer) Encode(dir, prompt string, pictures []image.Image) (*H3QwenPrompt, error) {
	if t.vocab == nil || t.dir != dir {
		vocab, err := h3QwenVocab(dir, true)
		if err != nil {
			return nil, err
		}
		t.dir, t.vocab = dir, vocab
	}
	return h3QwenTokens(t.vocab, prompt, pictures, h3Presentation{keyframes: true})
}

// The GGML keyframe model and ComfyUI Ref2VA both use bracketed
// picture labels. Only the former uses the GGML vocabulary and positions.
type h3Presentation struct {
	keyframes, ref2va bool
	audio             int
}

func h3QwenTokens(vocab *tokens.Vocab, prompt string, pictures []image.Image, format h3Presentation) (*H3QwenPrompt, error) {
	if !utf8.ValidString(prompt) {
		return nil, errors.New("H3: invalid UTF-8 prompt")
	}
	p := &H3QwenPrompt{}
	position := uint32(0)
	appendRow := func(id, tag int32, y, x int) {
		p.IDs = append(p.IDs, id)
		p.Tags = append(p.Tags, tag)
		p.Positions[0] = append(p.Positions[0], position)
		p.Positions[1] = append(p.Positions[1], position+uint32(y))
		p.Positions[2] = append(p.Positions[2], position+uint32(x))
	}
	text := func(s string) error {
		if !format.keyframes {
			s = unicodenorm.NFC(s)
		}
		ids, err := vocab.Encode(s, tokens.EncodeOptions{ParseSpecial: true})
		if err != nil {
			return err
		}
		for _, id := range ids {
			appendRow(int32(id), 1, 0, 0)
			position++
		}
		return nil
	}
	label := "Picture %d: "
	if format.keyframes || format.ref2va {
		label = "<Picture %d>: "
	}
	if !format.keyframes {
		prompt = strings.NewReplacer(`\(`, "(", `\)`, ")").Replace(prompt)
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
		if err := text(fmt.Sprintf(label, i+1)); err != nil {
			return nil, err
		}
		appendRow(h3VisionStart, 0, 0, 0)
		position++
		span := h3QwenSpan{len(p.IDs), h / 32, w / 32}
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
	for i := range format.audio {
		if err := text(fmt.Sprintf("<Audio %d>: ", i+1)); err != nil {
			return nil, err
		}
	}
	if err := text(prompt); err != nil {
		return nil, err
	}
	if len(p.IDs) == 0 {
		appendRow(h3QwenPad, 1, 0, 0)
	}
	// GGML's build_position_ids leaves the fourth axis zero.
	// ComfyUI reuses time when an interleaved spatial section runs out.
	if format.keyframes {
		p.Positions[3] = make([]uint32, len(p.IDs))
	} else {
		p.Positions[3] = p.Positions[0]
	}
	return p, nil
}
