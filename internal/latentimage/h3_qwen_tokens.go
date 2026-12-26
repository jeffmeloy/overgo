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
	"overgo/internal/hfbpe"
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

// h3QwenVocab gives the shared Qwen2 BPE scanner the split Hugging Face vocabulary, extra control tokens following
// its added ones.
func h3QwenVocab(dir string, extra []string) (*tokens.Vocab, error) {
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
	start, height, width int         // Merged patch grid, excluding both vision delimiters.
	first, second        image.Image // A nil second frame repeats the first.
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
		// The built-in tokenizer in 532d2c15, tokenizers/qwen2_tokenizer.cpp.
		vocab, err := h3QwenVocab(dir, []string{"<|boi_token|>", "<|bor_token|>", "<|eor_token|>", "<|bot_token|>", "<|tms_token|>"})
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
	realita           bool // literal prompt text, without ComfyUI's escape processing
	audio             int
	videos            []H3QwenVideo
	// donor, where set, presents the prompt as ComfyUI-H3-Text-Encoders' Plato's Key loader presents it to Qwen3.5-4B
	// (H3PlatosKey.Encode): the donor's tokenizer reads each text between two pictures' marks whole, so the audio labels
	// and the prompt are one text read as written, its own ids mark the pictures and its processor's pixel bounds size
	// them.
	donor *hfbpe.Tokenizer
}

// The least and most pixels Qwen3.5-4B's processor sizes a picture to: its preprocessor_config.json's
// size.shortest_edge and size.longest_edge.
const (
	h3DonorLeastPixels = 65536
	h3DonorMostPixels  = 16777216
)

func h3QwenTokens(vocab *tokens.Vocab, prompt string, pictures []image.Image, format h3Presentation) (*H3QwenPrompt, error) {
	if !utf8.ValidString(prompt) {
		return nil, errors.New("H3: invalid UTF-8 prompt")
	}
	if format.audio < 0 || format.audio > H3Ref2VASounds {
		return nil, fmt.Errorf("H3 Ref2VA: %d audio labels, not 0 to %d", format.audio, H3Ref2VASounds)
	}
	if len(format.videos) > 3 {
		return nil, errors.New("H3 Ref2VA: at most three reference videos")
	}
	p := &H3QwenPrompt{}
	encode := func(s string) ([]tokens.TokenID, error) {
		return vocab.Encode(s, tokens.EncodeOptions{ParseSpecial: true})
	}
	marks, least, most := [3]int32{h3VisionStart, h3ImagePad, h3VisionEnd}, 3136, 12845056
	if format.donor != nil {
		least, most = h3DonorLeastPixels, h3DonorMostPixels
		encode = func(s string) ([]tokens.TokenID, error) {
			ids, err := format.donor.Encode(s)
			read := make([]tokens.TokenID, len(ids))
			for i, id := range ids {
				read[i] = tokens.TokenID(id)
			}
			return read, err
		}
		for i, mark := range []string{"<|vision_start|>", "<|image_pad|>", "<|vision_end|>"} {
			id, held := format.donor.SpecialID(mark)
			if !held {
				return nil, fmt.Errorf("H3: the donor's tokenizer holds no %s", mark)
			}
			marks[i] = int32(id)
		}
	}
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
		ids, err := encode(s)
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
	if !format.keyframes && format.donor == nil && !format.realita {
		prompt = strings.NewReplacer(`\(`, "(", `\)`, ")").Replace(prompt)
	}
	vision := func(first, second image.Image) error {
		if first == nil {
			return errors.New("H3: missing picture")
		}
		size := first.Bounds().Size()
		h, w, err := media.ResizeAligned(size.Y, size.X, 32, least, most)
		if err != nil {
			return err
		}
		appendRow(marks[0], 0, 0, 0)
		position++
		span := h3QwenSpan{len(p.IDs), h / 32, w / 32, first, second}
		p.images = append(p.images, span)
		for y := range span.height {
			for x := range span.width {
				appendRow(marks[1], 0, y, x)
			}
		}
		position += uint32(max(span.height, span.width))
		appendRow(marks[2], 0, 0, 0)
		position++
		return nil
	}
	for i, pic := range pictures {
		if err := text(fmt.Sprintf(label, i+1)); err != nil {
			return nil, err
		}
		if err := vision(pic, nil); err != nil {
			return nil, err
		}
	}
	// ComfyUI 892d255e7, MiniMaxH3ReferenceToVideo and MiniMaxH3Tokenizer:
	// each temporal pair has a separate t=1 grid and midpoint in seconds.
	// An unpaired sample repeats at its own time. Each video starts at zero.
	audio := 0
	for i, video := range format.videos {
		if len(video.Frames) == 0 {
			return nil, fmt.Errorf("H3 Ref2VA: video %d has no frames", i+1)
		}
		for j, frame := range video.Frames {
			if frame == nil || frame.Bounds().Empty() || frame.Bounds().Size() != video.Frames[0].Bounds().Size() {
				return nil, fmt.Errorf("H3 Ref2VA: video %d frame %d is empty or changes size", i+1, j+1)
			}
		}
		if video.Audio {
			audio++
			if err := text(fmt.Sprintf("<Audio %d>: ", audio)); err != nil {
				return nil, err
			}
		}
		if err := text(fmt.Sprintf("<Video %d>: ", i+1)); err != nil {
			return nil, err
		}
		for j := 0; j < len(video.Frames); j += 2 {
			next := min(j+1, len(video.Frames)-1)
			if err := text(fmt.Sprintf("<%.1f seconds>", float64(j+next)/4)); err != nil {
				return nil, err
			}
			var second image.Image
			if next != j {
				second = video.Frames[next]
			}
			if err := vision(video.Frames[j], second); err != nil {
				return nil, err
			}
		}
	}
	labels := ""
	for i := range format.audio {
		labels += fmt.Sprintf("<Audio %d>: ", audio+i+1)
		if format.donor != nil {
			continue
		}
		if err := text(labels); err != nil {
			return nil, err
		}
		labels = ""
	}
	prompt = labels + prompt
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
