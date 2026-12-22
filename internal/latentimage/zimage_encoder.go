package latentimage

import (
	"context"
	"errors"
	"strconv"
	"strings"

	"overgo/internal/checked"
)

// ZImageEncode returns the unpadded chat tokens and one 2560-wide residual per token.
func ZImageEncode(ctx context.Context, ggufPath, prompt string) ([]int32, []float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	return zImageConditioning(prompt).encode(ctx, ggufPath)
}

// zImageConditioning follows stable-diffusion.cpp 532d2c15c4 conditioner.hpp
// and llm.hpp. Qwen3 uses a fixed RoPE base of 1e6 there, even for the
// Instruct-2507 GGUF declaring 5e6. Layer 35 is the raw penultimate residual.
func zImageConditioning(prompt string) qwen3Conditioning {
	parts := []weightedSpan{{"<|im_start|>user\n", unweighted}}
	parts = append(parts, zImageSpans(prompt)...)
	parts = append(parts, weightedSpan{"<|im_end|>\n<|im_start|>assistant\n", unweighted})
	return qwen3Conditioning{parts: parts, parseSpecial: true, width: 2560, blocks: []int{35}, ropeBase: 1e6}
}

// zImageSpans follows parse_prompt_attention in stable-diffusion.cpp
// 532d2c15c4 core/util.cpp. Each equal-weight run gets its own BPE pass.
func zImageSpans(prompt string) []weightedSpan {
	var spans []weightedSpan
	var round, square []int
	multiply := func(start int, weight float32) {
		for i := start; i < len(spans); i++ {
			spans[i].weight *= weight
		}
	}
	const up = float32(1.1)
	const down = 1 / up
	for tail := prompt; tail != ""; {
		n := strings.IndexAny(tail, `\()[]:B`)
		if n == -1 {
			n = len(tail)
		}
		if n > 0 {
			spans = append(spans, weightedSpan{tail[:n], unweighted})
			tail = tail[n:]
			continue
		}
		part := weightedSpan{tail[:1], unweighted}
		tail = tail[1:]
		switch part.text {
		case "(":
			round = append(round, len(spans))
			continue
		case "[":
			square = append(square, len(spans))
			continue
		case ")":
			if len(round) > 0 {
				multiply(round[len(round)-1], up)
				round = round[:len(round)-1]
				continue
			}
		case "]":
			if len(square) > 0 {
				multiply(square[len(square)-1], down)
				square = square[:len(square)-1]
				continue
			}
		case ":":
			if size, factor := zImageWeight(tail); size > 0 {
				if len(round) > 0 {
					multiply(round[len(round)-1], factor)
					round = round[:len(round)-1]
				}
				tail = tail[size:]
				continue
			}
		case `\`:
			if tail != "" && strings.ContainsAny(tail[:1], `\()[]`) {
				// The reference strips the escape only from an opening parenthesis.
				part.text += tail[:1]
				if tail[0] == '(' {
					part.text = "("
				}
				tail = tail[1:]
			}
		case "B":
			start := len(prompt) - len(tail) - 1
			if strings.HasPrefix(tail, "REAK") && (start == 0 || !isWordByte(prompt[start-1])) && (len(tail) == 4 || !isWordByte(tail[4])) {
				part = weightedSpan{"BREAK", -1}
				tail = tail[4:]
			}
		}
		spans = append(spans, part)
	}
	for _, start := range round {
		multiply(start, up)
	}
	for _, start := range square {
		multiply(start, down)
	}
	merged := spans[:0]
	for i := 0; i < len(spans); {
		var text strings.Builder
		weight := spans[i].weight
		text.WriteString(spans[i].text)
		i++
		for i < len(spans) && spans[i].weight == weight {
			text.WriteString(spans[i].text)
			i++
		}
		merged = append(merged, weightedSpan{text.String(), weight})
	}
	return merged
}

func isWordByte(b byte) bool {
	return b == '_' || b >= '0' && b <= '9' || b >= 'A' && b <= 'Z' || b >= 'a' && b <= 'z'
}

func zImageWeight(tail string) (int, float32) {
	end := 0
	if tail != "" && (tail[0] == '+' || tail[0] == '-') {
		end++
	}
	for end < len(tail) && (tail[end] == '.' || tail[end] >= '0' && tail[end] <= '9') {
		end++
	}
	if end < len(tail) && tail[end] == ')' {
		factor, err := strconv.ParseFloat(tail[:end], weightBits)
		if errors.Is(err, strconv.ErrSyntax) || errors.Is(err, strconv.ErrRange) {
			return 0, 0
		}
		return end + 1, float32(factor)
	}
	return 0, 0
}

// weightQwen3Rows restores the global mean after scaling token rows, as in
// apply_token_weights and Tensor<float>::mean at 532d2c15c4.
func weightQwen3Rows(hidden, weights []float32, width int) error {
	var before, after float64
	for i, x := range hidden {
		before += float64(x)
		hidden[i] *= weights[i/width]
		after += float64(hidden[i])
	}
	a, b := float32(before/float64(len(hidden))), float32(after/float64(len(hidden)))
	if !checked.Finite32(a) || !checked.Finite32(b) {
		return errors.New("latent image: nonfinite prompt weighting")
	}
	if b != 0 {
		scale := a / b
		for i := range hidden {
			hidden[i] *= scale
		}
	}
	return nil
}
