package modelapi

import (
	"errors"
	"strings"

	"overgo/internal/tokenizer"
)

// reasoningLimit belongs to one decode. Every committed token advances it once,
// including a control with an empty text rendering. Draft proposals never do.
type reasoningLimit struct {
	remaining int
	close     string
	ids       []tokenizer.TokenID
	offsets   []int
	pending   string
}

// PrepareReasoning binds the request's limit to its own template and vocabulary.
// Reserve one answer token even when the caller left only one beyond its budget.
func (o *GenerateOptions) PrepareReasoning(template string, vocab *tokenizer.Vocab) error {
	if o.ReasoningBudget <= 0 || o.ReasoningBudget >= o.MaxNewTokens {
		return errors.New("reasoning budget must be positive and below the generation limit")
	}
	config := o.Sampler.Config()
	if config.Grammar != nil || config.GBNF != nil || config.Infill != nil || o.PostSamplingProbabilities != 0 || o.TokenEventDecoder != nil {
		return errors.New("reasoning budget cannot be combined with constrained output, token probabilities or custom rendering")
	}
	markers, err := chatReasoningMarkers(template)
	if err != nil {
		return err
	}
	if !strings.Contains(template, markers.open) || !strings.Contains(template, markers.close) {
		return errors.New("reasoning budget requires declared reasoning markers")
	}
	ids, err := vocab.Encode(markers.close, tokenizer.EncodeOptions{ParseSpecial: true})
	if err != nil {
		return err
	}
	remaining := min(o.ReasoningBudget, o.MaxNewTokens-len(ids)-1)
	if remaining < 1 {
		return errors.New("reasoning budget leaves no space for the closing marker and answer")
	}
	decode := chatTokenDecoder(vocab, []string{markers.open, markers.close})
	limit := &reasoningLimit{remaining: remaining, close: markers.close, ids: ids}
	var rendered strings.Builder
	for _, id := range ids {
		limit.offsets = append(limit.offsets, rendered.Len())
		piece, err := decode(id)
		if err != nil {
			return err
		}
		if piece == "" || vocab.IsEOG(id) {
			return errors.New("reasoning budget requires a nonterminal closing marker")
		}
		rendered.WriteString(piece)
	}
	if rendered.String() != markers.close {
		return errors.New("reasoning budget cannot render the exact closing marker")
	}
	o.reasoning = limit
	o.TokenEventDecoder = func(id tokenizer.TokenID) (string, error) {
		piece, err := decode(id)
		if err == nil && limit.ids != nil {
			text := limit.pending + piece
			if strings.Contains(text, limit.close) {
				limit.ids = nil
			} else {
				limit.pending = text[settledPrefix(text, limit.close):]
				limit.remaining--
			}
		}
		return piece, err
	}
	return nil
}

// ForcedReasoningToken completes a close already in progress at the limit,
// or starts one. A naturally closed thought never forces an answer token.
func (o *GenerateOptions) ForcedReasoningToken() (tokenizer.TokenID, bool) {
	l := o.reasoning
	if l == nil || l.ids == nil || l.remaining > 0 {
		return 0, false
	}
	for i := len(l.offsets) - 1; i > 0; i-- {
		if strings.HasSuffix(l.pending, l.close[:l.offsets[i]]) {
			return l.ids[i], true
		}
	}
	return l.ids[0], true
}

// ReasoningDrafts keeps a verify window (drafts plus its correction) within
// the free draws. Forced marker tokens each run as a single pending step.
func (o *GenerateOptions) ReasoningDrafts(want int) int {
	if l := o.reasoning; l != nil && l.ids != nil {
		return min(want, max(0, l.remaining-1))
	}
	return want
}
