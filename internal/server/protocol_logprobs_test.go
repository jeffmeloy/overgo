package server

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The draw is outside the requested top one. Its probability differs from
// the raw model softmax, and two consecutive draws spell one character.
type probabilityGenerator struct {
	*fakeGenerator
	runs    []modelapi.GenerateOptions
	missing bool
}

func (g *probabilityGenerator) TokenPiece(id tokenizer.TokenID) (string, error) {
	if id == 0 {
		return "x", nil
	}
	return g.fakeGenerator.TokenPiece(id)
}

func (g *probabilityGenerator) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	g.runs = append(g.runs, options)
	emit := options.OnToken
	options.OnToken = func(event modelapi.TokenEvent) error {
		if options.PostSamplingProbabilities > 0 && !g.missing {
			event.SelectedProbability = 0.25
			event.TopProbabilities = []sampling.TokenProbability{{ID: 0, Probability: 0.75}}
		} else {
			event.SelectedProbability, event.TopProbabilities = 0, nil
		}
		return emit(event)
	}
	return g.fakeGenerator.Generate(ctx, prompt, options)
}

func TestOpenAITokenProbabilitiesAcrossRoutes(t *testing.T) {
	t.Parallel()
	type object = map[string]any
	parts := []string{"A", "\xc3", "\xa9", "!"}
	selected, other := math.Log(0.25), math.Log(0.75)
	var tokens []any
	for _, part := range parts {
		tokens = append(tokens, object{
			"token": string([]rune(part)), "bytes": []any{float64(part[0])}, "logprob": selected,
			"top_logprobs": []any{object{"token": "x", "bytes": []any{float64('x')}, "logprob": other}},
		})
	}
	legacy := func(start, end int) object {
		result := object{}
		for i, label := range []string{"A", `bytes:\xc3`, `bytes:\xa9`, "!"}[start:end] {
			for name, value := range (object{
				"tokens": label, "token_logprobs": selected, "top_logprobs": object{"x": other, label: selected},
				"text_offset": []float64{0, 1, 1, 2}[start+i],
			}) {
				items, _ := result[name].([]any)
				result[name] = append(items, value)
			}
		}
		return result
	}
	for _, route := range []struct {
		path, input, fields, zero string
		invalid                   []string
	}{
		{"chat/completions", `"max_tokens":6,"messages":[{"role":"user","content":"hi"}]`, `"logprobs":true,"top_logprobs":1`, `"logprobs":true`,
			[]string{`"top_logprobs":1`, `"logprobs":false,"top_logprobs":0`, `"logprobs":true,"top_logprobs":-1`, `"logprobs":true,"top_logprobs":21`}},
		{"completions", `"max_tokens":6,"prompt":"hi"`, `"logprobs":1`, `"logprobs":0`, []string{`"logprobs":-1`, `"logprobs":6`}},
		{"responses", `"max_output_tokens":6,"input":"hi","store":false`, `"top_logprobs":1`, `"include":["message.output_text.logprobs"]`,
			[]string{`"top_logprobs":-1`, `"top_logprobs":21`, `"include":["bogus"]`}},
	} {
		t.Run(route.path, func(t *testing.T) {
			gen := &probabilityGenerator{fakeGenerator: &fakeGenerator{pieces: parts}}
			handler := newTestHandler(t, gen)
			request := func(fields string, stream bool, status int) string {
				t.Helper()
				body := fmt.Sprintf(`{%s,"stream":%t%s}`, route.input, stream, fields)
				reply := serveTestRequest(handler, http.MethodPost, "/v1/"+route.path, body)
				requireStatus(t, reply, status)
				return reply.Body.String()
			}
			for _, bad := range route.invalid {
				request(","+bad, true, http.StatusBadRequest)
			}
			if len(gen.runs) != 0 {
				t.Fatal("invalid count reached generation")
			}
			request("", false, http.StatusOK)
			if run := gen.runs[0]; !run.DeviceGreedy || !run.DeviceTopK || run.PostSamplingProbabilities != 0 {
				t.Fatal("unrequested probabilities changed device selection")
			}
			decode := func(data string) object {
				var value object
				testcheck.NoError(t, json.Unmarshal([]byte(data), &value))
				return value
			}
			part := func(reply object) object { return reply["output"].([]any)[0].(object)["content"].([]any)[0].(object) }
			check := func(reply object, streaming bool, start, end int) {
				t.Helper()
				want := strings.Join(parts[start:end], "")
				var text, got, expected any
				switch route.path {
				case "responses":
					text, got, expected = reply["delta"], reply["logprobs"], tokens[start:end]
					if !streaming {
						text, got = part(reply)["text"], part(reply)["logprobs"]
					}
				case "chat/completions":
					choice := reply["choices"].([]any)[0].(object)
					field := "message"
					if streaming {
						field = "delta"
					}
					text, got, expected = choice[field].(object)["content"], choice["logprobs"].(object)["content"], tokens[start:end]
				case "completions":
					choice := reply["choices"].([]any)[0].(object)
					text, got, expected = choice["text"], choice["logprobs"], legacy(start, end)
				}
				if text != want || !reflect.DeepEqual(got, expected) {
					t.Fatalf("text=%q evidence=%+v, want %q %+v", text, got, want, expected)
				}
			}
			check(decode(request(","+route.fields, false, http.StatusOK)), false, 0, len(parts))
			stream := request(","+route.fields, true, http.StatusOK)
			start, final := 0, false
			for line := range strings.SplitSeq(stream, "\n") {
				data, ok := strings.CutPrefix(line, "data: ")
				if !ok || data == "[DONE]" {
					continue
				}
				event := decode(data)
				switch route.path {
				case "responses":
					switch event["type"] {
					case "response.completed", "response.incomplete":
						check(event["response"].(object), false, 0, len(parts))
						final = true
						continue
					case "response.output_text.done":
						if !reflect.DeepEqual(event["logprobs"], tokens) {
							t.Fatalf("done=%s", data)
						}
						continue
					case "response.output_text.delta":
					default:
						continue
					}
				default:
					choice := event["choices"].([]any)[0].(object)
					if choice["finish_reason"] != nil {
						final = true
					}
					if choice["logprobs"] == nil {
						continue
					}
				}
				end := start + 1
				if start == 1 {
					end++
				}
				if end > len(parts) {
					t.Fatalf("extra delta %s", data)
				}
				check(event, true, start, end)
				start = end
			}
			if !final || start != len(parts) {
				t.Fatalf("incomplete stream %s", stream)
			}
			for _, run := range gen.runs[1:] {
				if run.DeviceGreedy || run.DeviceTopK || run.PostSamplingProbabilities != 1 {
					t.Fatal("generation did not request sampled alternatives")
				}
			}
			zero := request(","+route.zero, false, http.StatusOK)
			if !strings.Contains(zero, `"logprobs":`) || strings.Contains(zero, `"x"`) || !strings.Contains(zero, fmt.Sprint(selected)) {
				t.Fatalf("selected only: %s", zero)
			}
			gen.missing = true
			request(","+route.zero, false, http.StatusInternalServerError)
			failed := request(","+route.fields, true, http.StatusOK)
			if !strings.Contains(failed, "sampled alternatives are unavailable") ||
				strings.Contains(failed, `"finish_reason":"stop"`) || strings.Contains(failed, "response.completed") {
				t.Fatalf("missing evidence streamed as success: %s", failed)
			}
			calls := len(gen.runs)
			handler.host.tokenPiece = nil
			request(","+route.fields, true, http.StatusNotImplemented)
			if len(gen.runs) != calls {
				t.Fatal("missing tokenizer reached generation")
			}
		})
	}
	t.Run("visible tokens only", func(t *testing.T) {
		gen := &declaredReasoningGenerator{
			fakeGenerator: &fakeGenerator{pieces: []string{"secret", "</think>", "ok", "S", "T", "O", "P"}},
			template:      "<think></think>", prompt: "assistant<think>",
		}
		h := newTestHandler(t, gen)
		for _, stream := range []bool{false, true} {
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"stream":%t,"stop":"STOP","logprobs":true,"top_logprobs":2,"max_tokens":8}`, stream)
			reply := serveTestRequest(h, http.MethodPost, "/v1/chat/completions", body)
			requireStatus(t, reply, http.StatusOK)
			var rows []any
			for line := range strings.SplitSeq(reply.Body.String(), "\n") {
				line = strings.TrimPrefix(line, "data: ")
				if line == "" || line == "[DONE]" {
					continue
				}
				var wire struct {
					Choices []struct{ Logprobs struct{ Content []any } }
				}
				testcheck.NoError(t, json.Unmarshal([]byte(line), &wire))
				for _, choice := range wire.Choices {
					rows = append(rows, choice.Logprobs.Content...)
				}
			}
			if len(rows) != 1 || rows[0].(object)["token"] != "ok" {
				t.Fatalf("hidden or stopped evidence: %s", reply.Body)
			}
			top := rows[0].(object)["top_logprobs"].([]any)
			if len(top) != 2 || top[0].(object)["token"] != "ok" || top[0].(object)["logprob"] != math.Log(0.8) ||
				top[1].(object)["token"] != "<42>" || top[1].(object)["logprob"] != math.Log(0.2) {
				t.Fatalf("ranked candidates: %v", top)
			}
		}
	})
	t.Run("choices reset offsets", func(t *testing.T) {
		h := newTestHandler(t, &fakeGenerator{})
		reply := serveTestRequest(h, http.MethodPost, "/v1/completions", `{"prompt":["a","b"],"max_tokens":2,"n":2,"logprobs":5}`)
		requireStatus(t, reply, http.StatusOK)
		var wire struct {
			Choices []struct {
				Logprobs struct {
					TextOffset []int `json:"text_offset"`
				}
			}
		}
		testcheck.NoError(t, json.Unmarshal(reply.Body.Bytes(), &wire))
		if len(wire.Choices) != 4 {
			t.Fatal(reply.Body)
		}
		for _, choice := range wire.Choices {
			if !reflect.DeepEqual(choice.Logprobs.TextOffset, []int{0, 1}) {
				t.Fatal(reply.Body)
			}
		}
	})
}
