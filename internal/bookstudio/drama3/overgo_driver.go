package drama3

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var semanticTagRe = regexp.MustCompile(`<\|semantic:(\d+)\|>`)

// ParseSemanticTokensText extracts codebook-0 semantic token IDs from decoded text containing
// <|semantic:N|> tokens emitted by a Fish Audio Drama 3 qwen35moe completion.
func ParseSemanticTokensText(text string) []int {
	matches := semanticTagRe.FindAllStringSubmatch(text, -1)
	if len(matches) == 0 {
		return nil
	}
	out := make([]int, 0, len(matches))
	for _, m := range matches {
		if id, err := strconv.Atoi(m[1]); err == nil && id >= 0 {
			out = append(out, id)
		}
	}
	return out
}

// OvergoBackboneDriver drives a live Overgo server running a Fish Audio Drama 3
// qwen35moe GGUF backbone (drama3-4bpw-k256 / 3bpw-k192 / 2bpw-k192) to emit
// semantic audio token IDs (<|semantic:N|>) for Codebook-MTP + ModifiedDAC 44.1 kHz vocoding.
type OvergoBackboneDriver struct {
	BaseURL  string
	APIKey   string
	Model    string
	Client   *http.Client
	Fallback BackboneDriver
}

// NewOvergoBackboneDriver constructs a live Overgo Drama 3 qwen35moe backbone driver.
func NewOvergoBackboneDriver(baseURL, apiKey, model string) *OvergoBackboneDriver {
	if strings.TrimSpace(model) == "" {
		model = "drama3-4bpw-k256.gguf"
	}
	return &OvergoBackboneDriver{
		BaseURL:  strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		APIKey:   strings.TrimSpace(apiKey),
		Model:    model,
		Client:   &http.Client{Timeout: 5 * time.Minute},
		Fallback: ProsodyBackboneDriver{},
	}
}

// GenerateSemanticFrames sends the Drama 3 formatted scene prompt (<|speaker:N|> [direction] ...)
// to Overgo's /v1/completions endpoint, parses emitted <|semantic:N|> codebook-0 tokens,
// and projects them into hidden-state conditioning vectors for CodebookMTPDecoder.
func (d *OvergoBackboneDriver) GenerateSemanticFrames(ctx context.Context, prompt string, dim, vocab, maxFrames int) ([]SemanticFrame, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.BaseURL == "" {
		if d.Fallback != nil {
			return d.Fallback.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
		}
		return nil, fmt.Errorf("drama3 overgo driver: base URL is empty")
	}
	client := d.Client
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Minute}
	}

	reqBody, err := json.Marshal(map[string]any{
		"model":       d.Model,
		"prompt":      prompt + "\n<|audio_start|>",
		"max_tokens":  maxFrames,
		"temperature": 0.7,
		"top_p":       0.8,
		"stop":        []string{"<|im_end|>", "<|audio_end|>"},
	})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, d.BaseURL+"/v1/completions", bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if d.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+d.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		if d.Fallback != nil {
			return d.Fallback.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
		}
		return nil, fmt.Errorf("drama3 overgo completion: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		if d.Fallback != nil {
			return d.Fallback.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
		}
		return nil, fmt.Errorf("drama3 overgo HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var parsed struct {
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Choices) == 0 {
		if d.Fallback != nil {
			return d.Fallback.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
		}
		return nil, fmt.Errorf("drama3 overgo: empty completion choices")
	}

	codes := ParseSemanticTokensText(parsed.Choices[0].Text)
	if len(codes) == 0 {
		if d.Fallback != nil {
			return d.Fallback.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
		}
		return nil, fmt.Errorf("drama3 overgo: completion emitted 0 <|semantic:N|> tokens")
	}
	if maxFrames > 0 && len(codes) > maxFrames {
		codes = codes[:maxFrames]
	}

	frames := make([]SemanticFrame, len(codes))
	for i, code := range codes {
		if vocab > 0 {
			code = ((code % vocab) + vocab) % vocab
		}
		h := make([]float32, dim)
		// Smooth sinusoidal + code-conditioned trajectory carrying semantic token identity
		// and temporal phase until direct hidden-state tensor streaming is exposed by Overgo.
		phase := float64(i) * 0.21
		codeAngle := float64(code) * 0.017
		for k := 0; k < dim; k++ {
			kf := float64(k+1) * 0.013
			h[k] = float32(0.06*math.Sin(phase+codeAngle+kf) + 0.03*math.Cos(codeAngle*2.0-kf))
		}
		frames[i] = SemanticFrame{
			SemanticCode:   code,
			BackboneHidden: h,
		}
	}
	return frames, nil
}
