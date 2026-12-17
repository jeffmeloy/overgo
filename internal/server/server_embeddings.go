package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"overgo/internal/binaryschema"
	"overgo/internal/modelapi"
	"overgo/internal/tokenizer"
)

type embeddingRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format"`
}

func (body *embeddingRequest) promptJSON() json.RawMessage { return body.Input }

type embeddingItem struct {
	Object         string `json:"object"`
	Embedding      any    `json:"embedding"`
	Index          int    `json:"index"`
	EncodingFormat string `json:"encoding_format,omitzero"`
}

type embeddingResponse struct {
	Object string          `json:"object"`
	Data   []embeddingItem `json:"data"`
	Model  string          `json:"model"`
	Usage  embeddingUsage  `json:"usage"`
}

type embeddingUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

type rerankRequest struct {
	Model      string   `json:"model"`
	Query      *string  `json:"query"`
	Documents  []string `json:"documents"`
	Texts      []string `json:"texts"`
	TopN       *int     `json:"top_n"`
	ReturnText bool     `json:"return_text"`
}

type rerankItem struct {
	Index          int      `json:"index"`
	RelevanceScore *float32 `json:"relevance_score,omitempty"`
	Score          *float32 `json:"score,omitempty"`
	Text           *string  `json:"text,omitempty"`
}

type rerankResponse struct {
	Model   string         `json:"model"`
	Object  string         `json:"object"`
	Usage   embeddingUsage `json:"usage"`
	Results []rerankItem   `json:"results"`
}

func (h *Handler) rerank(response http.ResponseWriter, request *http.Request) {
	session, acquired := h.acquireRequestSession(request.Context(), response, -1)
	if !acquired {
		return
	}
	defer h.releaseSession(session)
	ranker, ok := session.Model().model.(Ranker)
	if !ok {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "reranking is unavailable")
		return
	}
	if h.host.declinesRank {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "reranking is unavailable")
		return
	}
	var body rerankRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if !h.requireModel(response, body.Model) {
		return
	}
	if body.Query == nil {
		writeInvalidRequestMessage(response, "query must be provided")
		return
	}
	tei := body.Texts != nil
	documents := body.Documents
	if documents == nil {
		documents = body.Texts
	}
	if len(documents) == 0 {
		writeInvalidRequestMessage(response, "documents must be a non-empty string array")
		return
	}
	if len(documents) > h.config.MaxEmbeddingInputs {
		writeInvalidRequestMessage(
			response, fmt.Sprintf("rerank document count exceeds %d", h.config.MaxEmbeddingInputs),
		)
		return
	}
	topN := len(documents)
	if body.TopN != nil {
		if *body.TopN < 0 {
			writeInvalidRequestMessage(response, "top_n must be non-negative")
			return
		}
		topN = min(*body.TopN, len(documents))
	}
	items := make([]rerankItem, len(documents))
	usage := embeddingUsage{}
	for index, document := range documents {
		result, err := ranker.RankPair(request.Context(), *body.Query, document)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		if len(result.Scores) == 0 {
			writeGenerationError(response, errors.New("server: rerank result has no scores"))
			return
		}
		score := result.Scores[0]
		item := rerankItem{Index: index}
		if tei {
			item.Score = &score
			if body.ReturnText {
				text := document
				item.Text = &text
			}
		} else {
			item.RelevanceScore = &score
		}
		items[index] = item
		usage.PromptTokens += result.Tokens
		usage.TotalTokens += result.Tokens
	}
	sort.SliceStable(items, func(left, right int) bool {
		leftScore, rightScore := items[left].RelevanceScore, items[right].RelevanceScore
		if tei {
			leftScore, rightScore = items[left].Score, items[right].Score
		}
		return *leftScore > *rightScore
	})
	items = items[:topN]
	if tei {
		writeJSON(response, http.StatusOK, items)
		return
	}
	writeJSON(response, http.StatusOK, rerankResponse{
		Model: h.config.ModelID, Object: "list", Usage: usage, Results: items,
	})
}

func (h *Handler) embeddings(response http.ResponseWriter, request *http.Request) {
	session, acquired := h.acquireRequestSession(request.Context(), response, -1)
	if !acquired {
		return
	}
	defer h.releaseSession(session)
	embedder, ok := session.Model().model.(Embedder)
	if !ok {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "embeddings are unavailable")
		return
	}
	var body embeddingRequest
	if !h.decodeMultimodalJSON(response, request, &body) {
		return
	}
	if !h.requireModel(response, body.Model) {
		return
	}
	if body.EncodingFormat != "" &&
		body.EncodingFormat != "float" &&
		body.EncodingFormat != "base64" {
		writeInvalidRequestMessage(response, "encoding_format must be float or base64")
		return
	}
	inputs := h.embedInputs(response, request, embedder, body.Input, nil)
	if inputs == nil {
		return
	}
	result := embeddingResponse{
		Object: "list",
		Data:   make([]embeddingItem, len(inputs)),
		Model:  h.config.ModelID,
	}
	for index, input := range inputs {
		if len(input.Vectors) != 1 {
			writeGenerationError(response, errors.New("server: expected one pooled embedding per input"))
			return
		}
		vector := input.Vectors[0]
		var encoded any = vector
		format := ""
		if body.EncodingFormat == "base64" {
			encoded = encodeFloat32Base64(vector)
			format = "base64"
		}
		result.Data[index] = embeddingItem{
			Object:         "embedding",
			Embedding:      encoded,
			Index:          index,
			EncodingFormat: format,
		}
		result.Usage.PromptTokens += input.Tokens
		result.Usage.TotalTokens += input.Tokens
	}
	writeJSON(response, http.StatusOK, result)
}

type nativeEmbeddingRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	Content        json.RawMessage `json:"content"`
	EmbdNormalize  *int            `json:"embd_normalize"`
	EncodingFormat string          `json:"encoding_format"`
	Pooling        string          `json:"pooling"`
}

func (body *nativeEmbeddingRequest) promptJSON() json.RawMessage {
	if len(body.Input) == 0 {
		return body.Content
	}
	return body.Input
}

type nativeEmbeddingItem struct {
	Index     int         `json:"index"`
	Embedding [][]float32 `json:"embedding"`
}

func (h *Handler) nativeEmbeddings(response http.ResponseWriter, request *http.Request) {
	session, acquired := h.acquireRequestSession(request.Context(), response, -1)
	if !acquired {
		return
	}
	defer h.releaseSession(session)
	embedder, ok := session.Model().model.(Embedder)
	if !ok {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "embeddings are unavailable")
		return
	}
	var body nativeEmbeddingRequest
	if !h.decodeMultimodalJSON(response, request, &body) {
		return
	}
	if !h.requireModel(response, body.Model) {
		return
	}
	if body.EncodingFormat != "" && body.EncodingFormat != "float" {
		writeInvalidRequestMessage(response, "encoding_format must be float for native embeddings")
		return
	}
	pooling := modelapi.EmbeddingPooling(body.Pooling)
	if pooling != "" && pooling != modelapi.EmbeddingPoolingMean &&
		pooling != modelapi.EmbeddingPoolingLast &&
		pooling != modelapi.EmbeddingPoolingNone {
		writeInvalidRequestMessage(response, "pooling must be mean, last, or none")
		return
	}
	normalize := 2
	if body.EmbdNormalize != nil {
		normalize = *body.EmbdNormalize
	}
	inputs := h.embedInputs(response, request, embedder, body.promptJSON(), &modelapi.EmbeddingOptions{Pooling: pooling, Normalize: normalize})
	if inputs == nil {
		return
	}
	result := make([]nativeEmbeddingItem, len(inputs))
	for index, input := range inputs {
		result[index] = nativeEmbeddingItem{Index: index, Embedding: input.Vectors}
	}
	writeJSON(response, http.StatusOK, result)
}

type projectedEmbedder interface {
	EmbedTokensWithProjectedInputs(context.Context, []tokenizer.TokenID, *modelapi.ProjectedInputs, modelapi.EmbeddingOptions) (modelapi.EmbeddingResult, error)
}

type embeddingPrompter interface {
	EmbeddingPrompt(string, []tokenizer.TokenID) (string, bool, error)
}

// embedInputs uses the generation projector for media and keeps the original text and exact-token APIs for plain inputs.
func (h *Handler) embedInputs(response http.ResponseWriter, request *http.Request, embedder Embedder, raw json.RawMessage, options *modelapi.EmbeddingOptions) []modelapi.EmbeddingResult {
	ctx := request.Context()
	inputs, err := h.parseNativePrompts(ctx, raw)
	if err != nil {
		writeInvalidRequestMessage(response, "embedding input: "+err.Error())
		return nil
	}
	if len(inputs) > h.config.MaxEmbeddingInputs {
		writeInvalidRequestMessage(
			response, fmt.Sprintf("embedding input count exceeds %d", h.config.MaxEmbeddingInputs),
		)
		return nil
	}
	result := make([]modelapi.EmbeddingResult, len(inputs))
	for index, input := range inputs {
		pooling := modelapi.EmbeddingOptions{Normalize: 2}
		if options != nil {
			pooling = *options
		}
		rendered := false
		if formatter, ok := embedder.(embeddingPrompter); ok {
			input.Text, rendered, err = formatter.EmbeddingPrompt(input.Text, input.TokenIDs)
			if err != nil {
				writeInvalidRequestMessage(response, err.Error())
				return nil
			}
		}
		if rendered {
			if pooling.Pooling == "" {
				pooling.Pooling = modelapi.EmbeddingPoolingLast
			}
			parts := strings.Split(input.Text, nativeMediaMarker)
			if len(input.Images) > 1 || len(parts) != len(input.Images)+1 || len(input.Audio)+len(input.Video)+len(input.Media) > 0 {
				writeInvalidRequestMessage(response, "embedding requires text or a single projected image")
				return nil
			}
			if len(input.Images) > 0 {
				input.MediaHistory = true
				input.MediaText = parts
			}
		}
		if pooling.Pooling == "" {
			pooling.Pooling = modelapi.EmbeddingPoolingMean
		}
		switch {
		case rendered || nativePromptHasMedia(input):
			projected, ok := embedder.(projectedEmbedder)
			if !ok {
				writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "projected embeddings are unavailable")
				return nil
			}
			prompt, projectionErr := h.preparePrompt(ctx, input, rendered)
			if projectionErr != nil {
				writeInvalidRequestMessage(response, "embedding input: "+projectionErr.Error())
				return nil
			}
			result[index], err = projected.EmbedTokensWithProjectedInputs(ctx, prompt.TokenIDs, prompt.ProjectedInputs, pooling)
		case options != nil:
			result[index], err = h.embedPromptAdvanced(ctx, embedder, input, pooling)
		default:
			var vector []float32
			vector, result[index].Tokens, err = h.embedPrompt(ctx, embedder, input)
			result[index].Vectors = [][]float32{vector}
		}
		if err != nil {
			writeGenerationError(response, err)
			return nil
		}
	}
	return result
}

func (h *Handler) embedPromptAdvanced(
	ctx context.Context,
	embedder Embedder,
	prompt nativePrompt,
	options modelapi.EmbeddingOptions,
) (modelapi.EmbeddingResult, error) {
	if advanced, ok := embedder.(advancedEmbedder); ok {
		if prompt.TokenIDs == nil {
			return advanced.EmbedAdvanced(ctx, prompt.Text, options)
		}
		return advanced.EmbedTokensAdvanced(ctx, prompt.TokenIDs, options)
	}
	if options.Pooling != modelapi.EmbeddingPoolingMean || options.Normalize != 2 {
		return modelapi.EmbeddingResult{}, errors.New(
			"generator does not expose advanced embedding modes",
		)
	}
	vector, tokens, err := h.embedPrompt(ctx, embedder, prompt)
	if err != nil {
		return modelapi.EmbeddingResult{}, err
	}
	return modelapi.EmbeddingResult{Vectors: [][]float32{vector}, Tokens: tokens}, nil
}

func encodeFloat32Base64(values []float32) string {
	return base64.StdEncoding.EncodeToString(binaryschema.LittleEndian.Float32s(values))
}

func (h *Handler) embedPrompt(
	ctx context.Context,
	embedder Embedder,
	prompt nativePrompt,
) ([]float32, int, error) {
	if prompt.TokenIDs == nil {
		return embedder.Embed(ctx, prompt.Text)
	}
	tokenEmbedder, ok := embedder.(tokenEmbedder)
	if !ok {
		return nil, 0, errors.New("server: exact-token embeddings are unavailable")
	}
	return tokenEmbedder.EmbedTokens(ctx, prompt.TokenIDs)
}
