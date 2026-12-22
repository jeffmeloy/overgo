package latentvideo

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/heldfile"
	"overgo/internal/processmeasure"
)

// keptPrompts bounds the prompts whose rows one encoder keeps. A prompt's
// rows are sixteen kilobytes a token, so the rows kept of this many prompts
// of thirty tokens are thirty megabytes.
const keptPrompts = 64

// promptEncoder is what encoding prompts with one text encoder needs, kept
// once it has been read: the tokenizer, the checkpoint's plan, and the rows of
// the prompts it encoded last. The encoder's rows of a prompt depend on the
// prompt and the encoder alone, so an instruction given again with another
// seed, or the negative prompt every clip of a model shares, is encoded once
// by a process and not once a request.
type promptEncoder struct {
	mu         sync.Mutex
	key        promptEncoderKey
	checkpoint string
	tokenizer  *fixedUnigramTokenizer
	plan       encoderPlan
	rows       map[string][]float32
	// recent is the kept prompts, the one encoded longest ago first.
	recent []string
	// passes counts the passes made over the checkpoint.
	passes int
	// card is the encoder resident on the card, opened the first time a spec asks for it and held.
	card cardEncoder
}

// cardEncoder encodes one sequence of attended tokens on the card into its final rows, as the host pass encodes them,
// and gives its weights and its context back to the card when it closes.
type cardEncoder interface {
	encode(ctx context.Context, tokens []int) ([]float32, error)
	Close(ctx context.Context) error
}

// ReleaseCardEncoders closes every text encoder this process keeps on the card, each between two of its encodes, and
// says how many it closed. The encoder is kept for the process, beside the sessions of every model that reads it, so
// closing a Wan model's sessions left its 11 GB and its context on the card, and with them the card's turn a waiting
// process asked for (card-turn/honest-handover); the next prompt that needs it opens it again.
func ReleaseCardEncoders(ctx context.Context) (int, error) {
	promptEncoders.Lock()
	encoders := make([]*promptEncoder, 0, len(promptEncoders.byKey))
	for _, encoder := range promptEncoders.byKey {
		encoders = append(encoders, encoder)
	}
	promptEncoders.Unlock()
	closed := 0
	var result error
	for _, encoder := range encoders {
		encoder.mu.Lock()
		if encoder.card != nil {
			result = errors.Join(result, encoder.card.Close(ctx))
			encoder.card = nil
			closed++
		}
		encoder.mu.Unlock()
	}
	return closed, result
}

// releasesCardEncoders gives the card encoders back with the idle sessions (capabilityruntime.ReleasesIdle), registered
// once, before the first encoder opens on the card: a process that opens none registers nothing, and none runs it at
// startup.
var releasesCardEncoders = sync.OnceFunc(func() { capabilityruntime.ReleasesIdle(ReleaseCardEncoders) })

// onCard encodes sequences on the card, the rows up to the last token each mask keeps, as encodeSequencesStreamed
// encodes them on the host; a mask that leaves a token out before its last is refused, since the card attends to every
// token it is given.
func (e *promptEncoder) onCard(ctx context.Context, sequences []encoderSequence) ([][]float32, encoderStats, error) {
	stats := encoderStats{Engine: "card", Layers: e.plan.Config.Layers, OutputDim: e.plan.Config.Dim}
	placing := false
	if e.card == nil {
		releasesCardEncoders()
		card, err := openUMT5Device(ctx, e.checkpoint, e.plan, 0)
		if err != nil {
			return nil, stats, err
		}
		e.card = card
		placing = card.budget != 0
	}
	// Place the stack after preparing the largest prompt's scratch and leases.
	// Keep results in request order even when the negative prompt is longer.
	lengths := make([]int, len(sequences))
	longest := 0
	for index, sequence := range sequences {
		kept := slices.Index(sequence.mask, 0)
		if kept < 0 {
			kept = len(sequence.mask)
		}
		if kept == 0 || slices.Contains(sequence.mask[kept:], 1) {
			return nil, stats, errors.New("latent video: the card encodes a sequence of attended tokens and no other")
		}
		lengths[index] = kept
		if placing && kept > lengths[longest] {
			longest = index
		}
	}
	encoded := make([][]float32, len(sequences))
	for i := range sequences {
		index := (longest + i) % len(sequences)
		kept := lengths[index]
		rows, err := e.card.encode(ctx, sequences[index].tokens[:kept])
		if err != nil {
			return nil, stats, err
		}
		encoded[index], stats.TokenRows = rows, stats.TokenRows+kept
	}
	stats.OutputRows = stats.TokenRows
	return encoded, stats, nil
}

// promptEncoderKey names a text encoder by what a prompt's rows depend on:
// the bytes they are made from, and the policy the checkpoint does not carry.
type promptEncoderKey struct {
	content                     string
	sequenceLength, maxDistance int
	normEps                     float64
}

// files lists the files a text pipeline reads beside its model's inventory: the
// encoder checkpoint and, when an external tokenizer directory is given, the
// tokenizer's table and special-token map. A repackaged safetensors checkpoint
// with an embedded spiece_model leaves TokenizerDir empty.
func (spec TextConditioningSpec) files() []string {
	if spec.TokenizerDir == "" || spec.TokenizerDir == spec.EncoderCheckpoint {
		return []string{spec.EncoderCheckpoint}
	}
	return []string{
		spec.EncoderCheckpoint,
		filepath.Join(spec.TokenizerDir, tokenizerTable),
		filepath.Join(spec.TokenizerDir, tokenizerRoles),
	}
}

// content names the encoder checkpoint and the tokenizer's two files by their
// bytes through held (heldfile.Session where nil). A file held by an active
// owner (heldfile.Set.Own) is opened and hashed once and read from its held
// identity thereafter; an unowned file is opened, hashed and closed.
func (spec TextConditioningSpec) content(held *heldfile.Set, admitAbsent bool) (identity, checkpoint string, err error) {
	if held == nil {
		held = heldfile.Session
	}
	named := sha256.New()
	for index, path := range spec.files() {
		id, err := held.Identity(path)
		if admitAbsent && errors.Is(err, fs.ErrNotExist) {
			fmt.Fprintln(named, "absent")
			continue
		}
		if err != nil {
			return "", "", err
		}
		fmt.Fprintln(named, id)
		if index == 0 {
			checkpoint = path
		}
	}
	return hex.EncodeToString(named.Sum(nil)), checkpoint, nil
}

var promptEncoders = struct {
	sync.Mutex
	byKey map[promptEncoderKey]*promptEncoder
}{byKey: map[promptEncoderKey]*promptEncoder{}}

// promptEncoderFor gives the encoder of a text pipeline, reading its
// tokenizer and compiling its checkpoint's plan the first time it is asked
// for.
func promptEncoderFor(spec TextConditioningSpec) (*promptEncoder, error) {
	if !checked.PositiveInts(spec.SequenceLength) {
		return nil, fmt.Errorf("text conditioning: positive sequence length required")
	}
	content, checkpoint, err := spec.content(nil, false)
	if err != nil {
		return nil, err
	}
	key := promptEncoderKey{
		content:        content,
		sequenceLength: spec.SequenceLength, maxDistance: spec.RelativeMaxDistance, normEps: spec.NormEps,
	}
	promptEncoders.Lock()
	defer promptEncoders.Unlock()
	if encoder, ok := promptEncoders.byKey[key]; ok {
		return encoder, nil
	}
	var table *fixedUnigramTokenizer
	if spec.TokenizerDir == "" || spec.TokenizerDir == checkpoint {
		table, err = loadEmbeddedSentencePieceTokenizer(checkpoint, spec.SequenceLength)
	} else {
		table, err = loadFixedUnigramTokenizer(spec.TokenizerDir, spec.SequenceLength)
	}
	if err != nil {
		return nil, err
	}
	metas, err := readWanCatalog(checkpoint)
	if err != nil {
		return nil, err
	}
	plan, err := CompileEncoderPlan(metas, encoderConfig{RelativeMaxDistance: spec.RelativeMaxDistance, NormEps: spec.NormEps})
	if err != nil {
		return nil, err
	}
	if !plan.OK {
		return nil, fmt.Errorf("text conditioning encoder contract: missing=%v unexpected=%v dtype=%v shape=%v", plan.Missing, plan.Unexpected, plan.DTypeMismatches, plan.ShapeMismatches)
	}
	encoder := &promptEncoder{key: key, checkpoint: checkpoint, tokenizer: table, plan: plan, rows: map[string][]float32{}}
	promptEncoders.byKey[key] = encoder
	return encoder, nil
}

// encodePrompts gives the text encoder's rows of each prompt, the rows of its
// tokens before any projection, with their width. A prompt this process has
// encoded with this encoder is given the rows kept of it; the others are
// encoded together in one pass over the checkpoint, whose measures it
// returns, zero when no pass was made. The rows are the encoder's to keep: a
// caller reads them.
func encodePrompts(ctx context.Context, spec TextConditioningSpec, prompts ...string) ([][]float32, int, encoderStats, error) {
	var stats encoderStats
	if err := ctx.Err(); err != nil {
		return nil, 0, stats, err
	}
	encoder, err := promptEncoderFor(spec)
	if err != nil {
		return nil, 0, stats, err
	}
	awaited := processmeasure.Stage(ctx, "prompt rows awaited")
	encoder.mu.Lock()
	awaited()
	defer encoder.mu.Unlock()
	shared := spec.Kept != nil && spec.KeptUnder != ""
	var missing []string
	var sequences []encoderSequence
	for _, prompt := range prompts {
		if _, kept := encoder.rows[prompt]; !kept && shared && prompt == spec.Common {
			rows, err := encoder.keptCommon(ctx, spec)
			if err != nil {
				return nil, 0, stats, err
			}
			if rows != nil {
				encoder.rows[prompt] = rows
			}
		}
		if _, kept := encoder.rows[prompt]; kept || slices.Contains(missing, prompt) {
			continue
		}
		tokens, mask, err := encoder.tokenizer.EncodeWithMask(prompt)
		if err != nil {
			return nil, 0, stats, err
		}
		missing, sequences = append(missing, prompt), append(sequences, encoderSequence{tokens: tokens, mask: mask})
	}
	if len(missing) > 0 {
		run := processmeasure.Stage(ctx, "text encoder run")
		encode := func() ([][]float32, encoderStats, error) {
			encoder.passes++
			return encodeSequencesStreamed(ctx, encoder.checkpoint, encoder.plan, sequences)
		}
		if spec.Card {
			encode = func() ([][]float32, encoderStats, error) { return encoder.onCard(ctx, sequences) }
		}
		encoded, passed, err := encode()
		run()
		if err != nil {
			return nil, 0, passed, err
		}
		stats = passed
		for index, prompt := range missing {
			encoder.rows[prompt] = encoded[index]
			if shared && prompt == spec.Common {
				if err := encoder.keepCommon(ctx, spec, encoded[index]); err != nil {
					return nil, 0, passed, err
				}
			}
		}
	}
	rows := make([][]float32, len(prompts))
	for index, prompt := range prompts {
		rows[index] = encoder.rows[prompt]
		// A prompt asked for is the most recent, kept before or not.
		encoder.recent = append(slices.DeleteFunc(encoder.recent, func(held string) bool { return held == prompt }), prompt)
	}
	for len(encoder.recent) > keptPrompts {
		delete(encoder.rows, encoder.recent[0])
		encoder.recent = encoder.recent[1:]
	}
	return rows, encoder.plan.Config.Dim, stats, nil
}

// commonRowsContract is the encoder's rows of a prompt as a store keeps them:
// each value's four bytes, the low byte first.
var commonRowsContract = artifact.DocumentContract{
	Kind: artifact.KindOutput, MediaType: "application/vnd.overgo.prompt-rows", Schema: "overgo/prompt-rows/v1",
}

// commonRowsName names the kept rows of a spec's common prompt by everything
// they depend on: the code that computes them, the bytes they are made from,
// the policy the encoder's checkpoint does not carry, and the prompt.
func (e *promptEncoder) commonRowsName(spec TextConditioningSpec) string {
	named := sha256.New()
	fmt.Fprintln(named, e.key.content, e.key.sequenceLength, e.key.maxDistance, e.key.normEps)
	fmt.Fprint(named, spec.Common)
	return "latentvideo/prompt-rows/" + spec.KeptUnder + "/" + hex.EncodeToString(named.Sum(nil))
}

// keptCommon reads the common prompt's rows from the spec's store, and gives
// none when the store holds none under their name.
func (e *promptEncoder) keptCommon(ctx context.Context, spec TextConditioningSpec) ([]float32, error) {
	defer processmeasure.Stage(ctx, "common prompt rows read")()
	id, bound, err := artifact.ResolveAlias(ctx, spec.Kept, e.commonRowsName(spec))
	if err != nil || !bound {
		return nil, err
	}
	content, found, err := artifact.ReadContent(ctx, spec.Kept, id)
	if err != nil || !found {
		return nil, err
	}
	if len(content.Data) == 0 || len(content.Data)%(binaryschema.Uint32Bytes*e.plan.Config.Dim) != 0 {
		return nil, fmt.Errorf("text conditioning: the store keeps %d bytes as the common prompt's rows, which are no rows of %d values", len(content.Data), e.plan.Config.Dim)
	}
	rows := make([]float32, len(content.Data)/binaryschema.Uint32Bytes)
	for index := range rows {
		rows[index] = binaryschema.LittleEndian.Float32(content.Data[index*binaryschema.Uint32Bytes:])
	}
	return rows, nil
}

// keepCommon writes the common prompt's rows to the spec's store under their
// name. It is not stopped by a cancellation: the rows are computed, and the
// next process reads them.
func (e *promptEncoder) keepCommon(ctx context.Context, spec TextConditioningSpec, rows []float32) error {
	content, err := commonRowsContract.OwnedContentBytes(binaryschema.LittleEndian.Float32s(rows))
	if err != nil {
		return err
	}
	name := e.commonRowsName(spec)
	_, err = artifact.Publish(context.WithoutCancel(ctx), spec.Kept, artifact.Batch{
		Key: name, Contents: []artifact.Content{content},
		Aliases: []artifact.AliasBinding{{Name: name, Target: content.Descriptor.ID}},
	})
	return err
}
