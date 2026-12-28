package server

import (
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/modelapi"
)

// OpenAI's text completions accept logprobs up to five. Chat and
// Responses use top_logprobs up to twenty. Zero still asks for the draw.
const (
	maxCompletionLogprobs = 5
	maxTopLogprobs        = 20
)

func (h *Handler) resolveLogprobs(response http.ResponseWriter, enabled bool, count *int, limit int) (*sampledLogprobs, bool) {
	switch {
	case !enabled && count != nil:
		writeInvalidRequestMessage(response, "top_logprobs requires logprobs=true")
	case !enabled:
		return nil, true
	case count != nil && (*count < 0 || *count > limit):
		writeInvalidRequestMessage(response, fmt.Sprintf("logprobs count must be in [0,%d]", limit))
	case h.host.tokenPiece == nil:
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "token logprobs are unavailable")
	default:
		if count == nil {
			count = new(0)
		}
		return &sampledLogprobs{top: *count}, true
	}
	return nil, false
}

type logprobAlternative struct {
	Token   string  `json:"token"`
	Bytes   []int   `json:"bytes"`
	Logprob float64 `json:"logprob"`
}

type outputLogprob struct {
	logprobAlternative
	Top []logprobAlternative `json:"top_logprobs"`
}

type chatLogprobs struct {
	Content []outputLogprob `json:"content"`
}

type completionLogprobs struct {
	Tokens        []string             `json:"tokens"`
	TokenLogprobs []float64            `json:"token_logprobs"`
	TopLogprobs   []map[string]float64 `json:"top_logprobs"`
	TextOffset    []int                `json:"text_offset"`
}

// Each choice starts a new queue. Sampled rows arrive before stop filtering,
// UTF-8 assembly and channel parsing decide which bytes reach the client.
type sampledLogprobs struct {
	top                        int
	pump                       *generationPump
	pending                    []outputLogprob
	consumed, sent, characters int
}

func (p *sampledLogprobs) capture(h *Handler, options *modelapi.GenerateOptions, pump *generationPump) {
	*p = sampledLogprobs{top: p.top, pump: pump}
	// A zero instrumentation limit disables even the selected probability.
	requestProbabilities(options, max(1, p.top), true)
	options.OnToken = func(event modelapi.TokenEvent) error {
		if event.Piece == "" || pump.stopped() {
			return nil
		}
		if p.top > 0 && len(event.TopProbabilities) == 0 {
			return errors.New("sampled alternatives are unavailable")
		}
		event.TopProbabilities = event.TopProbabilities[:min(p.top, len(event.TopProbabilities))]
		item, err := h.sampledProbability(event, event.Piece)
		if err != nil {
			return err
		}
		row := outputLogprob{
			logprobAlternative: logprobAlternative{Token: item.Token, Bytes: item.Bytes, Logprob: math.Log(*item.Prob)},
			Top:                make([]logprobAlternative, len(item.TopProbs)),
		}
		for i, candidate := range item.TopProbs {
			row.Top[i] = logprobAlternative{Token: candidate.Token, Bytes: candidate.Bytes, Logprob: math.Log(candidate.Prob)}
		}
		p.pending = append(p.pending, row)
		return nil
	}
	if emit := pump.emit; emit != nil {
		pump.emit = func(string) error {
			// A stop prefix can withhold only part of a sampled token.
			// Release up to the last whole token and UTF-8 character.
			end := len(pump.text())
			held := len(pump.held())
			for i := len(p.pending) - 1; held > 0 && i >= 0; i-- {
				held -= len(p.pending[i].Token)
			}
			if held < 0 {
				end += held
			}
			if end <= p.sent || !utf8.ValidString(pump.text()[p.sent:end]) {
				return nil
			}
			text := pump.text()[p.sent:end]
			p.sent = end
			return emit(text)
		}
	}
}

// take consumes exactly the sampled tokens of one visible delta, skipping
// hidden reasoning and delimiters. A transformed or partial token has no
// probability of its own.
func (p *sampledLogprobs) take(text string) ([]outputLogprob, error) {
	if p == nil || text == "" {
		return []outputLogprob{}, nil
	}
	end := len(p.pump.text())
	if p.pump.emit != nil {
		end = p.sent
	}
	// Visible text normally ends at the current byte. A tool parser may
	// also be holding a trailing call. Never guess between repeated spans.
	released := p.pump.text()[p.consumed:end]
	start := len(released) - len(text)
	if !strings.HasSuffix(released, text) {
		start = strings.Index(released, text)
		if start >= 0 && strings.Contains(released[start+1:], text) {
			start = -1
		}
	}
	through := p.consumed + start + len(text)
	first := 0
	for start > 0 && first < len(p.pending) {
		start -= len(p.pending[first].Token)
		first++
	}
	last := first
	for start == 0 && text != "" && last < len(p.pending) {
		token := p.pending[last].Token
		if !strings.HasPrefix(text, token) {
			break
		}
		text = text[len(token):]
		last++
	}
	if text != "" {
		return nil, errors.New("logprobs unavailable for text that does not match sampled tokens")
	}
	rows := p.pending[first:last]
	p.consumed = through
	p.pending = p.pending[last:]
	return rows, nil
}

func (p *sampledLogprobs) chat(text string) (*chatLogprobs, error) {
	if p == nil {
		return nil, nil
	}
	rows, err := p.take(text)
	return &chatLogprobs{Content: rows}, err
}

// Text completions have no bytes field. Give byte fragments distinct
// spellings so several alternatives cannot collapse into one JSON map key.
func completionToken(token string) string {
	if utf8.ValidString(token) {
		return token
	}
	quoted := strconv.Quote(token)
	return "bytes:" + quoted[1:len(quoted)-1]
}

func (p *sampledLogprobs) completion(text string) (*completionLogprobs, error) {
	if p == nil {
		return nil, nil
	}
	rows, err := p.take(text)
	if err != nil {
		return nil, err
	}
	result := &completionLogprobs{
		Tokens: make([]string, len(rows)), TokenLogprobs: make([]float64, len(rows)),
		TopLogprobs: make([]map[string]float64, len(rows)), TextOffset: make([]int, len(rows)),
	}
	// Offsets count characters across the choice. All fragments of a
	// split character start at the same offset until the rune completes.
	byteEnd, runeEnd := 0, 0
	for i, row := range rows {
		label := completionToken(row.Token)
		result.Tokens[i], result.TokenLogprobs[i] = label, row.Logprob
		// The sampled token is always present, even outside the top N.
		top := map[string]float64{label: row.Logprob}
		for _, candidate := range row.Top {
			top[completionToken(candidate.Token)] = candidate.Logprob
		}
		result.TopLogprobs[i] = top
		result.TextOffset[i] = p.characters
		byteEnd += len(row.Token)
		for runeEnd < byteEnd {
			_, size := utf8.DecodeRuneInString(text[runeEnd:])
			if runeEnd+size > byteEnd {
				break
			}
			runeEnd += size
			p.characters++
		}
	}
	return result, nil
}
