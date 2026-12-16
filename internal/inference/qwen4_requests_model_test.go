//go:build modeltest

package inference

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/projector"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestQwen4OrdinaryRequests checks the installed Q8_0 model and its BF16 projector in one session.
// These are development prompts. Parent logit comparisons and held-out scores need independent evidence.
func TestQwen4OrdinaryRequests(t *testing.T) {
	const name = "Qwen4-35B-A3B"
	pin := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t)
	paths := pin.Paths()
	r := testcheck.Must(openFixtureRunnerWithOptions(t, paths[0], OpenOptions{HoldExperts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	prompt := func(input string, tools []modelapi.ChatTool) string {
		t.Helper()
		return testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: input}}, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true}))(t)
	}

	generate := func(text string, opts modelapi.GenerateOptions, tools []modelapi.ChatTool, cancelAt int) ([]tokenizer.TokenID, modelapi.ChatMessage, modelapi.PromptEvaluation) {
		t.Helper()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		stream := testcheck.Must(r.NewChatOutputStreamForPrompt(text, opts.PromptTokenIDs, tools))(t)
		opts.TokenEventDecoder = stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()
		var evaluation modelapi.PromptEvaluation
		opts.OnPromptEvaluated = func(p modelapi.PromptEvaluation) { evaluation = p }
		var args strings.Builder
		var first time.Time
		var delivered []tokenizer.TokenID
		opts.OnDraftSpan = func(int, int) { t.Error("unexpected draft during ordinary generation") }
		opts.OnToken = func(event modelapi.TokenEvent) error {
			if len(delivered) == 0 {
				first = time.Now()
			}
			delivered = append(delivered, event.ID)
			deltas, err := stream.Accept(event.Piece)
			for _, d := range deltas {
				args.WriteString(d.Arguments)
			}
			if len(delivered) == cancelAt {
				cancel()
			}
			return err
		}
		start := time.Now()
		ids, _, err := r.Generate(ctx, text, opts)
		if cancelAt == 0 {
			testcheck.NoError(t, err)
		} else if !errors.Is(err, context.Canceled) || len(delivered) != cancelAt {
			t.Fatalf("cancel at %d delivered %v, err %v", cancelAt, delivered, err)
		}
		if evaluation.Tokens == 0 || len(delivered) == 0 || len(ids) != evaluation.Tokens+len(delivered) || !slices.Equal(ids[evaluation.Tokens:], delivered) {
			t.Fatalf("prompt %+v, got %d ids for %d emissions", evaluation, len(ids), len(delivered))
		}
		msg := testcheck.Must(stream.Finish())(t)
		if len(tools) != 0 && (len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "get_weather" || msg.ToolCalls[0].Function.Arguments != `{"city":"Oslo"}` || args.String() != msg.ToolCalls[0].Function.Arguments) {
			t.Fatalf("tool calls %+v, streamed arguments %q", msg.ToolCalls, args.String())
		}
		t.Logf("prompt %+v, first-output %s, %d subsequent tokens in %s", evaluation, first.Sub(start), len(delivered)-1, time.Since(first))
		return ids, msg, evaluation
	}
	opts := modelapi.GenerateOptions{MaxNewTokens: 64, ParseSpecial: true, DeviceGreedy: true, PlainDecode: true}
	// Qwen/Qwen4-35B-A3B at c93e56b8, tokenizer-compat chat template with thinking off.
	arithmetic := prompt("What is 2 + 2? Reply with the number only.", nil)
	tokens, answer, read := generate(arithmetic, opts, nil, 0)
	want := []tokenizer.TokenID{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 17308, 440, 279, 1324, 1132, 13, 248046, 198, 248045, 74455, 198, 248068, 248069}
	if read.Tokens != len(want) || !slices.Equal(tokens[:read.Tokens], want) || strings.TrimSpace(answer.Content) != "4" {
		t.Fatalf("arithmetic %q from %v", answer.Content, tokens)
	}

	opts.CachePrompt = true
	text := prompt("Return a JSON object with key x and number 42.", nil)
	reference, whole, _ := generate(text, opts, nil, 0)
	replay, again, read := generate(text, opts, nil, 0)
	var object map[string]int
	body := strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(whole.Content), "```json"), "```")
	testcheck.NoError(t, json.Unmarshal([]byte(body), &object))
	if read.Cached == 0 || !slices.Equal(replay, reference) || again.Content != whole.Content || object["x"] != 42 {
		t.Fatalf("replay %+v gave %q after %q", read, again.Content, whole.Content)
	}
	generate(prompt("Count from 1 to 10.", nil), opts, nil, 2)
	_, fresh, _ := generate(prompt("Respond with just the capital of France.", nil), opts, nil, 0)
	if strings.TrimSpace(fresh.Content) != "Paris" {
		t.Fatalf("post-cancellation response %q", fresh.Content)
	}

	tools := []modelapi.ChatTool{testcheck.Must(modelapi.FunctionTool("get_weather", "Look up current weather.", []byte(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)))(t)}
	generate(prompt("Use the tool to find the weather in Oslo.", tools), opts, tools, 0)

	path := paths[len(paths)-1]
	_, _, profile, err := projector.InspectProjection(t.Context(), path, nil)
	testcheck.NoError(t, err)
	vision := testcheck.Must(projector.OpenSession(t.Context(), path, projector.OpenOptions{CUDA: true, MediaPreprocess: profile}))(t)
	defer func() { testcheck.NoError(t, vision.Close()) }()
	text = prompt("<image>What color is this image? Answer with one word.", nil)
	before, after, found := strings.Cut(text, "<image>")
	if !found {
		t.Fatal("no image slot in the chat prompt")
	}
	for _, example := range []struct {
		fill   color.RGBA
		answer string
	}{{color.RGBA{255, 0, 0, 255}, "red"}, {color.RGBA{0, 0, 255, 255}, "blue"}} {
		im := image.NewRGBA(image.Rect(0, 0, 256, 256))
		draw.Draw(im, im.Bounds(), image.NewUniform(example.fill), image.Point{}, draw.Src)
		encoded := testcheck.Must(vision.BuildImagesPrompt(t.Context(), r, []image.Image{im}, []string{before, after}, modelapi.PromptOptions{History: true}))(t)
		ids, projection, err := modelapi.CompileProjectedInputs(encoded, r.Spec().EmbeddingLength)
		testcheck.NoError(t, err)
		opts.PromptTokenIDs, opts.ProjectedInputs = ids, &projection
		_, reply, read := generate(text, opts, nil, 0)
		if read.Cached != 0 || strings.TrimSpace(strings.ToLower(reply.Content)) != example.answer {
			t.Fatalf("image %s, prompt %+v, got %q", example.answer, read, reply.Content)
		}
	}
	t.Logf("runner peak-device-memory %d bytes", testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes)
}
