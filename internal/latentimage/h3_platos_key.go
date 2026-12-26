package latentimage

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/graphruntime"
	"overgo/internal/hfbpe"
	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	tokens "overgo/internal/tokenizer"
	"overgo/internal/unicodenorm"
)

// H3PlatosKeyFiles names what the Plato's Key encoder reads: the donor, Qwen3.5-4B's Hugging Face folder; the key,
// its adapter (a text LoRA, a vision LoRA and two ridge maps into the 32B's 5120 states); the 5120 values row 0
// takes; and the 32B's own tokenizer folder, whose tokens are the conditioning's rows.
type H3PlatosKeyFiles struct {
	Donor, Key, Sink, Tokenizer string
}

// H3PlatosKeyFileset is where a fileset under root keeps the encoder's files: the donor and the key among its text
// encoders, the sink in ComfyUI-H3-Text-Encoders' checkout among its nodes, the 32B's tokenizer among its tokenizers.
func H3PlatosKeyFileset(root string) H3PlatosKeyFiles {
	return H3PlatosKeyFiles{
		Donor:     filepath.Join(root, "text_encoders", "Qwen3.5-4B"),
		Key:       filepath.Join(root, "text_encoders", "minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"),
		Sink:      filepath.Join(root, "nodes", "ComfyUI-H3-Text-Encoders", "keys", "h3_qwen32b_token0_sink.safetensors"),
		Tokenizer: filepath.Join(root, "tokenizers", "qwen25_tokenizer"),
	}
}

// h3SinkRMS is the root mean square under which row 0 takes the sink's values: ComfyUI-H3-Text-Encoders 8a38d362 keeps
// a mapped row 0 at or above it, and the 32B's own row 0 sits near 230.
const h3SinkRMS = 50

// h3PieceTokens is how many of the 32B's tokens one donor piece joins at most while their text still ends inside a
// character: past it the piece is encoded with the replacement character it decodes to.
const h3PieceTokens = 4

// H3PlatosKey is the donor with the key's LoRA added to the projections of its language model and of its vision tower,
// the hidden states the key reads and its two maps, opened to encode prompts.
type H3PlatosKey struct {
	donor modelConditioner
	rows  *tokens.Vocab
	// taps are the donor blocks whose outputs the map reads, in increasing order, and order where each of the map's
	// inputs comes from: -1 for the embedding, else its index in taps.
	taps, order []int
	// project maps text rows and vision the rows of pictures.
	project, vision representation.CenteredProjection
	sink            []float32
}

// H3PlatosKeyText is one prompt through the encoder: its rows' tokens (Rows: the 32B's tokens of a text prompt, the
// donor's own of a prompt with pictures), the donor's tokens (for a text prompt each row's text encoded alone and
// joined) and which of them each row reads (Last), the map's inputs over every donor token in the key's order (Taps, the
// embedding first, the vision tower's rows in it where pictures are), the map's rows (Mapped), the conditioning
// (Hidden: Mapped with row 0 replaced), each row's tag, 0 for a picture's, 1 for text, and with pictures each row's
// rotary position on each axis (Positions). CardPeak is the card's peak while the donor ran.
type H3PlatosKeyText struct {
	Rows, Donor, Tags []int32
	Last              []int
	Positions         [tensor.MaxDimensions][]uint32
	Taps              [][]float32
	Mapped, Hidden    []float32
	CardPeak          uint64
}

// OpenH3PlatosKey opens the donor's language model at Transformers' BF16 arithmetic and its vision tower with the key's
// two LoRAs, the key's two maps and the sink. It refuses a key that reads other states than the donor's residual
// stream, aligns its rows otherwise than on the 32B's tokens, lacks a LoRA or a map for either side, holds a LoRA pair
// the donor has no projection for, or scales its maps.
func OpenH3PlatosKey(files H3PlatosKeyFiles) (_ *H3PlatosKey, err error) {
	source, err := hfrepo.Open(files.Donor)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, source.Close())
		}
	}()
	catalog, err := hfgguf.InspectLanguageModel(source, hfgguf.LanguageHidden)
	if err != nil {
		return nil, err
	}
	donorTokens, err := hfbpe.Load(files.Donor)
	if err != nil {
		return nil, err
	}
	rows, err := h3QwenVocab(files.Tokenizer, nil)
	if err != nil {
		return nil, err
	}
	key, err := safetensors.OpenFile(files.Key)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, key.Close()) }()
	k := &H3PlatosKey{donor: modelConditioner{source: source, catalog: catalog, root: files.Donor, tokenizer: donorTokens}, rows: rows}
	meta := map[string]string{}
	for _, m := range key.Metadata {
		meta = m
	}
	if meta["alignment"] != "forced_qwen_seg" || meta["has_te_lora"] != "true" || meta["has_vis_lora"] != "true" || meta["has_vision_proj"] != "true" {
		return nil, fmt.Errorf("H3 Plato's Key: the key aligns %q with text LoRA %q, vision LoRA %q and vision map %q, not the 32B's tokens with all three", meta["alignment"], meta["has_te_lora"], meta["has_vis_lora"], meta["has_vision_proj"])
	}
	if err := k.readTaps(meta["donor_layers"]); err != nil {
		return nil, err
	}
	if err := k.readLoRA(key, meta); err != nil {
		return nil, err
	}
	if k.project, err = k.readMap(key, ""); err != nil {
		return nil, err
	}
	if k.vision, err = k.readMap(key, "vision_"); err != nil {
		return nil, err
	}
	sink, err := safetensors.OpenFile(files.Sink)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, sink.Close()) }()
	vector, held := sink.Tensors["token0_sink"]
	if !held || !slices.Equal(vector.Shape, []uint64{h3QwenWidth}) {
		return nil, errors.New("H3 Plato's Key: the sink holds no 5120 token0_sink")
	}
	if k.sink, err = safetensors.ReadF32(vector); err != nil {
		return nil, err
	}
	return k, nil
}

// readTaps reads the key's donor layers, indices into the 33 states Transformers returns of a 32-layer donor: the
// embedding at 0, layer i's output at i+1, counted from the end where negative. The last state is the final norm's,
// which the encoder does not compute, so a key reading it is refused.
func (k *H3PlatosKey) readTaps(text string) error {
	var layers []int
	if err := json.Unmarshal([]byte(text), &layers); err != nil || len(layers) == 0 {
		return errors.Join(err, fmt.Errorf("H3 Plato's Key: unreadable donor layers %q", text))
	}
	states := int(k.donor.catalog.Spec.BlockCount) + 1
	for _, layer := range layers {
		if layer < 0 {
			layer += states
		}
		if layer < 0 || layer >= states-1 {
			return fmt.Errorf("H3 Plato's Key: donor layers %q read past the residual stream", text)
		}
		k.order = append(k.order, layer-1)
		if layer > 0 && !slices.Contains(k.taps, layer-1) {
			k.taps = append(k.taps, layer-1)
		}
	}
	slices.Sort(k.taps)
	for i, block := range k.order {
		if block >= 0 {
			k.order[i] = slices.Index(k.taps, block)
		}
	}
	return nil
}

// readLoRA reads the key's two LoRAs as the donor's adapters: each te_lora.<module> pair adds scale·B(A·x) to the
// projection of the language model's <module> at run time, each vis_lora.visual.<module> pair to that of the vision
// tower's, their F16 factors bound at BF16, the precision the hook casts them to, scale each side's alpha over its rank.
func (k *H3PlatosKey) readLoRA(key *safetensors.Source, meta map[string]string) error {
	scales := map[string]float32{}
	for side, field := range map[string]string{"te_lora.": "", "vis_lora.": "vis_"} {
		rank, rankErr := strconv.ParseFloat(meta[field+"lora_rank"], 64)
		alpha, alphaErr := strconv.ParseFloat(meta[field+"lora_alpha"], 64)
		if err := errors.Join(rankErr, alphaErr); err != nil || !(rank >= 1) || !(math.Abs(alpha) <= math.MaxFloat64) {
			return errors.Join(err, fmt.Errorf("H3 Plato's Key: unreadable %sLoRA rank or alpha", field))
		}
		scales[side] = float32(alpha / rank)
	}
	targets := map[string]string{}
	for _, binding := range k.donor.catalog.Bindings() {
		if module, held := strings.CutPrefix(binding.Source, "model.language_model."); held && len(binding.Transforms) == 0 {
			targets["te_lora."+strings.TrimSuffix(module, ".weight")] = binding.Target
		}
	}
	for name := range k.donor.source.Tensors.Tensors {
		if module, held := strings.CutPrefix(name, "model."); held && strings.HasPrefix(module, "visual.") {
			targets["vis_lora."+strings.TrimSuffix(module, ".weight")] = name
		}
	}
	k.donor.adapters, k.donor.factors = map[string]encoderAdapter{}, map[string][]byte{}
	for name := range key.Tensors {
		module, held := strings.CutSuffix(name, ".lora_A")
		side, _, _ := strings.Cut(module, ".")
		scale, sided := scales[side+"."]
		if !held || !sided {
			continue
		}
		target, bound := targets[module]
		up := module + ".lora_B"
		a, b := key.Tensors[name], key.Tensors[up]
		if !bound || len(a.Shape) != 2 || len(b.Shape) != 2 || a.Shape[0] != b.Shape[1] {
			return fmt.Errorf("H3 Plato's Key: LoRA %s binds no donor projection", module)
		}
		for _, factor := range []safetensors.Tensor{a, b} {
			values, err := safetensors.ReadF32(factor)
			if err != nil {
				return err
			}
			stored := make([]byte, 2*len(values))
			for i, v := range values {
				binary.LittleEndian.PutUint16(stored[2*i:], dtype.Float32ToBF16(v))
			}
			k.donor.factors[factor.Name] = stored
		}
		k.donor.adapters[target] = encoderAdapter{down: name, up: up, scale: scale,
			downShape: tensor.MustShape(a.Shape[1], a.Shape[0]), upShape: tensor.MustShape(b.Shape[1], b.Shape[0])}
	}
	if len(k.donor.adapters) == 0 {
		return errors.New("H3 Plato's Key: the key holds no LoRA")
	}
	return nil
}

// readMap reads the key's map named by prefix, y = (x - <prefix>donor_mean)·<prefix>R·scale + <prefix>target_mean,
// R stored inputs by outputs, into a centered projection's outputs-by-inputs weight: the text map with no prefix, the
// vision map with vision_. The projection has no scale, so a key whose scale is not 1 is refused.
func (k *H3PlatosKey) readMap(key *safetensors.Source, prefix string) (project representation.CenteredProjection, err error) {
	width := int(k.donor.catalog.Spec.EmbeddingLength)
	inputs := len(k.order) * width
	r, mean, target, scale := key.Tensors[prefix+"R"], key.Tensors[prefix+"donor_mean"], key.Tensors[prefix+"target_mean"], key.Tensors["scale"]
	if !slices.Equal(r.Shape, []uint64{uint64(inputs), h3QwenWidth}) || !slices.Equal(mean.Shape, []uint64{uint64(inputs)}) || !slices.Equal(target.Shape, []uint64{h3QwenWidth}) {
		return project, fmt.Errorf("H3 Plato's Key: the %smap is not %d by %d", prefix, inputs, h3QwenWidth)
	}
	factor, err := safetensors.ReadF32(scale)
	if err != nil || len(factor) != 1 || factor[0] != 1 {
		return project, errors.Join(err, errors.New("H3 Plato's Key: the map's scale is not 1"))
	}
	stored, err := safetensors.ReadF32(r)
	if err != nil {
		return project, err
	}
	project.Weight = make([]float32, len(stored))
	for in := range inputs {
		for out, v := range stored[in*h3QwenWidth : (in+1)*h3QwenWidth] {
			project.Weight[out*inputs+in] = v
		}
	}
	if project.Source, err = safetensors.ReadF32(mean); err != nil {
		return project, err
	}
	project.Target, err = safetensors.ReadF32(target)
	return project, err
}

// Close closes the donor's files.
func (k *H3PlatosKey) Close() error { return k.donor.close() }

// Encode encodes a prompt as ComfyUI-H3-Text-Encoders' Plato's Key loader does. Without pictures the donor reads the
// 32B's tokens of the prompt, each encoded alone, the conditioning has one row per 32B token, the map of the donor's
// states at the last donor token of its text, and audio labels are not read. With pictures, each matched to r's canvas
// (h3MatchPictures), the donor reads its own tokens of the H3 presentation (h3QwenTokens), each picture's rows the
// vision tower's at its grid's positions, and every row is mapped, a picture's from its vision start to its vision end
// by the vision map. Row 0 is replaced by the sink where its root mean square is under h3SinkRMS. The prompt is read
// as it is: no weighting syntax, no escapes.
func (k *H3PlatosKey) Encode(ctx context.Context, r Request, pictures []image.Image, audio int) (H3PlatosKeyText, error) {
	encoded, err := k.EncodeCanvases(ctx, []Request{r}, pictures, audio)
	if err != nil {
		return H3PlatosKeyText{}, err
	}
	return encoded[0], nil
}

// EncodeCanvases runs each canvas's own tokens and rotary positions through each donor block before releasing
// its weights. The prompts do not attend to one another. Only their hidden rows survive between blocks.
func (k *H3PlatosKey) EncodeCanvases(ctx context.Context, requests []Request, pictures []image.Image, audio int) ([]H3PlatosKeyText, error) {
	out := make([]H3PlatosKeyText, len(requests))
	texts := make([]textInput, len(requests))
	embeddings := make([][]float32, len(requests))
	session, err := graphruntime.NewResidentSession(tensor.FirstOffset)
	if err != nil {
		return nil, err
	}
	for i, r := range requests {
		out[i], texts[i], embeddings[i], err = k.input(ctx, session, r, pictures, audio)
		if err != nil {
			return nil, errors.Join(err, session.Close())
		}
	}
	tapped, err := k.donor.encodeEach(ctx, session, texts, embeddings, k.taps)
	stats, statsErr := session.Stats()
	if err = errors.Join(err, statsErr, session.Close()); err != nil {
		return nil, err
	}
	for i := range out {
		out[i].CardPeak = stats.Device.PeakBytes
		if err := k.mapRows(&out[i], embeddings[i], tapped[i]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (k *H3PlatosKey) input(ctx context.Context, session *graphruntime.ResidentSession, r Request, pictures []image.Image, audio int) (H3PlatosKeyText, textInput, []float32, error) {
	var out H3PlatosKeyText
	var donor []int
	var matched []image.Image
	var prompt *H3QwenPrompt
	var err error
	if len(pictures) == 0 {
		donor, err = k.present(r.Prompt, &out)
	} else if matched, err = h3MatchPictures(r, pictures); err == nil {
		prompt, err = h3QwenTokens(nil, r.Prompt, matched, h3Presentation{ref2va: true, audio: audio, donor: k.donor.tokenizer})
	}
	if err != nil {
		return out, textInput{}, nil, err
	}
	text := textInput{IDs: donor, PromptRows: len(donor)}
	if prompt != nil {
		out.Rows, out.Donor, out.Tags, out.Positions, text.Positions = prompt.IDs, prompt.IDs, prompt.Tags, prompt.Positions, &prompt.Positions
		for i, id := range prompt.IDs {
			text.IDs, out.Last = append(text.IDs, int(id)), append(out.Last, i)
		}
		text.PromptRows = len(text.IDs)
	}
	text.Mask = make([]bool, len(text.IDs))
	for i := range text.Mask {
		text.Mask[i] = true
	}
	embedding, err := k.donor.embedding(text)
	if err != nil {
		return out, textInput{}, nil, err
	}
	if prompt != nil {
		stream := h3QwenStream{session: session, source: k.donor.source.Tensors, path: k.donor.root, adapters: k.donor.adapters, factors: k.donor.factors}
		err = stream.vision(ctx, matched, prompt.images, embedding, nil, h3DonorVision)
		// The language model reads the tower's rows at BF16, as Transformers hands them on; the token rows are BF16.
		for i, v := range embedding {
			embedding[i] = dtype.RoundBF16(v)
		}
	}
	return out, text, embedding, err
}

func (k *H3PlatosKey) mapRows(out *H3PlatosKeyText, embedding []float32, tapped [][]float32) error {
	for _, from := range k.order {
		if from < 0 {
			out.Taps = append(out.Taps, embedding)
		} else {
			out.Taps = append(out.Taps, tapped[from])
		}
	}
	if out.Tags == nil {
		out.Tags = make([]int32, len(out.Rows))
		for i := range out.Tags {
			out.Tags[i] = 1
		}
	}
	var err error
	if out.Mapped, err = k.Map(out.Taps, out.Last, out.Tags); err != nil {
		return err
	}
	out.Hidden = slices.Clone(out.Mapped)
	var energy float64
	for _, v := range out.Hidden[:h3QwenWidth] {
		energy += float64(v) * float64(v)
	}
	if len(out.Rows) > 1 && math.Sqrt(energy/h3QwenWidth) < h3SinkRMS {
		copy(out.Hidden, k.sink)
	}
	return nil
}

// present tokenizes the prompt with the 32B's tokenizer into out.Rows, and returns the donor's tokens: each 32B token's
// text encoded alone by the donor's tokenizer, a token whose text ends inside a character joined with those after it up
// to h3PieceTokens, a text the donor encodes to nothing read as one space. out.Last is the index of each row's last
// donor token.
func (k *H3PlatosKey) present(prompt string, out *H3PlatosKeyText) ([]int, error) {
	if !utf8.ValidString(prompt) || prompt == "" {
		return nil, errors.New("H3 Plato's Key: the prompt is empty or not UTF-8")
	}
	ids, err := k.rows.Encode(unicodenorm.NFC(prompt), tokens.EncodeOptions{ParseSpecial: true})
	if err != nil {
		return nil, err
	}
	space, err := k.donor.tokenizer.Encode(" ")
	if err != nil {
		return nil, err
	}
	var donor []int
	var pending []byte
	joined := 0
	flush := func() error {
		piece, err := k.donor.tokenizer.Encode(h3LossyText(pending))
		if err != nil {
			return err
		}
		if len(piece) == 0 {
			piece = space
		}
		donor = append(donor, piece...)
		for range joined {
			out.Last = append(out.Last, len(donor)-1)
		}
		pending, joined = pending[:0], 0
		return nil
	}
	for _, id := range ids {
		piece, err := k.rows.DecodePiece(id, true)
		if err != nil {
			return nil, err
		}
		out.Rows = append(out.Rows, int32(id))
		pending, joined = append(pending, piece...), joined+1
		if strings.ContainsRune(h3LossyText(pending), utf8.RuneError) && joined < h3PieceTokens {
			continue
		}
		if err := flush(); err != nil {
			return nil, err
		}
	}
	if joined > 0 {
		if err := flush(); err != nil {
			return nil, err
		}
	}
	out.Donor = make([]int32, len(donor))
	for i, id := range donor {
		out.Donor[i] = int32(id)
	}
	return donor, nil
}

// h3LossyText is bytes as text with each maximal ill-formed subsequence replaced by one U+FFFD, the replacement
// Hugging Face's byte-level decoder makes (Rust's from_utf8_lossy, Unicode's maximal subparts): a lead byte and the
// continuation bytes it admits before its sequence breaks off are one replacement, any other byte one of its own.
func h3LossyText(b []byte) string {
	var text strings.Builder
	for len(b) > 0 {
		if r, size := utf8.DecodeRune(b); r != utf8.RuneError || size > 1 {
			text.WriteRune(r)
			b = b[size:]
			continue
		}
		// Unicode's table of well-formed sequences: a lead byte's length and the range of the byte after it.
		length, low, high := 0, byte(0x80), byte(0xbf)
		switch lead := b[0]; {
		case lead >= 0xc2 && lead <= 0xdf:
			length = 2
		case lead == 0xe0:
			length, low = 3, 0xa0
		case lead == 0xed:
			length, high = 3, 0x9f
		case lead >= 0xe1 && lead <= 0xef:
			length = 3
		case lead == 0xf0:
			length, low = 4, 0x90
		case lead == 0xf4:
			length, high = 4, 0x8f
		case lead >= 0xf1 && lead <= 0xf3:
			length = 4
		}
		size := 1
		for size < length && size < len(b) && b[size] >= low && b[size] <= high {
			size, low, high = size+1, 0x80, 0xbf
		}
		text.WriteRune(utf8.RuneError)
		b = b[size:]
	}
	return text.String()
}

// Map is the key's maps of each row's inputs: for row i, the taps' values at donor token last[i], joined in the key's
// order, centered on the map's donor mean, projected in F64 and rounded once to F32 with its target mean added; the
// vision map for a row tagged 0, the text map for any other.
func (k *H3PlatosKey) Map(taps [][]float32, last []int, tags []int32) ([]float32, error) {
	width := int(k.donor.catalog.Spec.EmbeddingLength)
	if len(taps) != len(k.order) || len(tags) != len(last) {
		return nil, fmt.Errorf("H3 Plato's Key: %d taps and %d tags for a map of %d and %d rows", len(taps), len(tags), len(k.order), len(last))
	}
	sides := make([]int, len(last))
	var inputs, mapped [2][]float32
	for i, token := range last {
		if tags[i] != 0 {
			sides[i] = 1
		}
		for _, tap := range taps {
			if token < 0 || (token+1)*width > len(tap) {
				return nil, errors.New("H3 Plato's Key: a row reads past the donor's tokens")
			}
			inputs[sides[i]] = append(inputs[sides[i]], tap[token*width:(token+1)*width]...)
		}
	}
	for side, project := range []representation.CenteredProjection{k.vision, k.project} {
		if len(inputs[side]) == 0 {
			continue
		}
		var err error
		if mapped[side], err = project.Project(inputs[side]); err != nil {
			return nil, err
		}
	}
	out := make([]float32, 0, len(last)*h3QwenWidth)
	for _, side := range sides {
		out, mapped[side] = append(out, mapped[side][:h3QwenWidth]...), mapped[side][h3QwenWidth:]
	}
	return out, nil
}
