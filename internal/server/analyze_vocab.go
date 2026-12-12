package server

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"overgo/internal/tokenizer"
)

// vocabularyInspectionAPI: read-only enumeration of the loaded vocabulary for
// the analysis workbench. Implemented by the inference Runner.
type vocabularyInspectionAPI interface {
	VocabularyLen() int
	VocabularyToken(tokenizer.TokenID) (tokenizer.Token, bool)
}

const (
	analyzeVocabDefaultLimit = 128
	analyzeVocabMaxLimit     = 1000
)

type analyzeVocabResponse struct {
	Size    int                 `json:"size"`    // total vocabulary entries
	Matched int                 `json:"matched"` // entries matching the query
	Offset  int                 `json:"offset"`
	Limit   int                 `json:"limit"`
	Query   string              `json:"query"`
	Tokens  []analyzeVocabToken `json:"tokens"`
}

type analyzeVocabToken struct {
	ID    int32   `json:"id"`
	Text  string  `json:"text"`
	Type  string  `json:"type"`
	Score float32 `json:"score"`
}

// analyzeVocab: a paged, optionally substring-filtered listing of the
// vocabulary. Pure enumeration of raw GGUF facts (id, text, type, score) — no
// statistics, nothing assumed about the data.
func (h *Handler) analyzeVocab(response http.ResponseWriter, request *http.Request) {
	api := h.host.vocabulary
	if api == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "vocabulary inspection is unavailable")
		return
	}
	size := api.length()
	query := request.URL.Query()
	offset, err := queryInt("offset", query.Get("offset"), 0)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	offset = clampNonNegative(offset)
	limit, err := queryInt("limit", query.Get("limit"), analyzeVocabDefaultLimit)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	if limit <= 0 {
		limit = analyzeVocabDefaultLimit
	}
	limit = min(limit, analyzeVocabMaxLimit)
	needle := strings.ToLower(strings.TrimSpace(query.Get("query")))

	// One linear pass over the vocabulary: count matches and collect the page
	// window. The analysis surface is not on any hot path, so an O(size) scan
	// per request is fine and keeps the endpoint stateless.
	matched := 0
	tokens := make([]analyzeVocabToken, 0, limit)
	for id := range size {
		token, present := api.token(tokenizer.TokenID(id))
		if !present {
			continue
		}
		if needle != "" && !strings.Contains(strings.ToLower(token.Text), needle) {
			continue
		}
		if matched >= offset && len(tokens) < limit {
			tokens = append(tokens, analyzeVocabToken{
				ID:    int32(id),
				Text:  token.Text,
				Type:  tokenTypeName(token.Type),
				Score: token.Score,
			})
		}
		matched++
	}

	writeJSON(response, http.StatusOK, analyzeVocabResponse{
		Size:    size,
		Matched: matched,
		Offset:  offset,
		Limit:   limit,
		Query:   query.Get("query"),
		Tokens:  tokens,
	})
}

// tokenTypeName: the GGUF token-type flag as a stable lowercase label.
func tokenTypeName(kind tokenizer.TokenType) string {
	switch kind {
	case tokenizer.TokenNormal:
		return "normal"
	case tokenizer.TokenUnknown:
		return "unknown"
	case tokenizer.TokenControl:
		return "control"
	case tokenizer.TokenUserDefined:
		return "user_defined"
	case tokenizer.TokenUnused:
		return "unused"
	case tokenizer.TokenByte:
		return "byte"
	default:
		return "undefined"
	}
}

// queryInt reads a whole number a request's query gives, fallback where it gives none; one that is no whole number is
// the request's fault, refused rather than read as the fallback.
func queryInt(name, raw string, fallback int) (int, error) {
	if raw == "" {
		return fallback, nil
	}
	value, err := strconv.Atoi(raw)
	if err != nil {
		return 0, fmt.Errorf("%s must be a whole number: %w", name, err)
	}
	return value, nil
}

func clampNonNegative(value int) int {
	if value < 0 {
		return 0
	}
	return value
}
