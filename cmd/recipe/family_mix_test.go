package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/gguftest"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

const mixTemplate = `{% if messages[0].role == 'user' %}Q: {{ messages[0].content }}{% endif %}{% if add_generation_prompt and not enable_thinking %} A:{% endif %}`

type familyFixture struct {
	*servedFixture
	reader *inference.PromptReader
	turns  []string
}

func (f *familyFixture) ModelProperties() modelapi.ModelProperties {
	return modelapi.ModelProperties{ChatTemplate: mixTemplate, ContextLength: 512}
}

func (*familyFixture) RealizedResidency() recipe.RealizedResidency {
	return recipe.RealizedHostReference
}

func (f *familyFixture) FormatChatWithOptions(messages []modelapi.ChatMessage, options modelapi.ChatFormatOptions) (string, error) {
	return f.reader.FormatChatWithOptions(messages, options)
}

func (f *familyFixture) TokenizeText(text string, add, special bool) ([]tokenizer.TokenID, error) {
	if !add || !special {
		f.t.Fatal("family turn lost special tokens")
	}
	return f.reader.GenerationTokens(text, special)
}

func (f *familyFixture) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if !options.ParseSpecial {
		return f.servedFixture.Generate(ctx, prompt, options)
	}
	f.turns = append(f.turns, prompt)
	ids := testcheck.Must(f.reader.GenerationTokens(prompt, true))(f.t)
	if !slices.Equal(ids, options.PromptTokenIDs) || !options.ContinueAfterEOG || !options.CachePrompt || !options.DeviceGreedy ||
		!options.Sampler.IsRawGreedy() || options.MaxNewTokens != 128 {
		f.t.Fatalf("different token or sampling contract for %q", prompt)
	}
	options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: len(ids), Cached: len(ids) - 1})
	for range options.MaxNewTokens {
		ids = append(ids, 4)
		testcheck.NoError(f.t, options.OnToken(modelapi.TokenEvent{ID: 4}))
	}
	return ids, "", nil
}

func TestRecipeThroughputUsesRenderedMix(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	directory, path, model, _, _ := measuredFixture(t)
	root := t.TempDir()
	input := filepath.Join(root, "questions.jsonl")
	var bbh struct{ Cases []json.RawMessage }
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/evaluation/bbh_native.json")))(t), &bbh))
	testcheck.NoError(t, os.WriteFile(input, bbh.Cases[0], 0600))
	manifest := filepath.Join(root, "catalog.json")
	testcheck.NoError(t, os.WriteFile(manifest, fmt.Appendf(nil, `{"datasets":[{"name":"bbh/task/test","path":"questions.jsonl",
	"spec":{"source":"fixture","revision":"1","sha256":"%s","split":"test","format":"jsonl","conversion":"lm-eval/bbh/v1",
	"fields":[{"source":"input","target":"input"},{"source":"target","target":"target"}]}}]}`, testcheck.Must(dataset.HashFile(input))(t)), 0600))
	store := testcheck.Must(overgodb.Open(directory))(t)
	testcheck.Must(evaluation.CatalogLocalBenchmarks(ctx, store, manifest))(t)
	testcheck.NoError(t, store.Close())
	tokens := []string{"<unk>", "<s>", "</s>", "▁", "Q", ":", "(", ")", "n", "o", "t", "T", "r", "u", "e", "i", "s", "A"}
	file := gguftest.TempGGUF(t, "question.gguf", gguftest.Entries("llama",
		"tokenizer.chat_template", mixTemplate, "tokenizer.ggml.model", "llama", "tokenizer.ggml.tokens", tokens,
		"tokenizer.ggml.scores", make([]float32, len(tokens)), "tokenizer.ggml.bos_token_id", 1, "tokenizer.ggml.eos_token_id", 2), nil)
	reader := testcheck.Must(inference.OpenPromptReader(file, nil))(t)
	defer reader.Close()
	fixture := &familyFixture{servedFixture: model, reader: reader}
	_, attempts, err := measureInference(ctx, directory, path, func(context.Context) (servedModel, error) { return fixture, nil })
	testcheck.NoError(t, err)
	const want = "Q: ( ( not True ) or True ) is A:"
	if !slices.Equal(fixture.turns, []string{want, want}) {
		t.Fatalf("recipe timed %q, want the registered BBH case rendered twice, without the target", fixture.turns)
	}
	facts := servingAttempts(t, directory)
	if len(attempts) != 3 || len(facts) != 3 || attempts[2] != facts[0].ID || !facts[0].SessionReused || facts[0].Usage.OutputTokens != 128 {
		t.Fatalf("want the verified, historical and rendered requests handed off, got %v", attempts)
	}
	var recorded []struct {
		Request *struct {
			Family string
			Mix    string
		} `json:"family_request"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(facts))(t), &recorded))
	if recorded[0].Request == nil || recorded[0].Request.Family != "bbh" || recorded[0].Request.Mix == "" || recorded[1].Request != nil || recorded[2].Request != nil {
		t.Fatalf("family identity lost or attached to historical readings: %+v", recorded)
	}
}
