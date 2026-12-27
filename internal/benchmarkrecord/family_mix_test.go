package benchmarkrecord_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/gguftest"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// Only generation is scripted. The GGUF reader and active catalog supply the
// template, tokens and questions, including an ineligible demonstration.
type familyReader struct {
	*inference.PromptReader
	template string
	turns    []string
	fail     error
}

func (r *familyReader) ModelProperties() modelapi.ModelProperties {
	return modelapi.ModelProperties{ChatTemplate: r.template, ContextLength: 512}
}

func (*familyReader) RealizedResidency() recipe.RealizedResidency {
	return recipe.RealizedHostReference
}

func (r *familyReader) TokenizeText(text string, add, special bool) ([]tokenizer.TokenID, error) {
	if !add || !special {
		return nil, errors.New("missing template markers")
	}
	return r.GenerationTokens(text, true)
}

func (r *familyReader) Generate(_ context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	r.turns = append(r.turns, prompt)
	if r.fail != nil {
		return nil, "", r.fail
	}
	if !options.ParseSpecial || !options.DeviceGreedy || !options.CachePrompt || !options.ContinueAfterEOG || !options.Sampler.IsRawGreedy() || options.MaxNewTokens != 128 {
		return nil, "", errors.New("unexpected family generation options")
	}
	ids := slices.Clone(options.PromptTokenIDs)
	options.OnPromptEvaluated(modelapi.PromptEvaluation{Tokens: len(ids), Cached: len(ids) - 1})
	for range options.MaxNewTokens {
		ids = append(ids, 4)
		if err := options.OnToken(modelapi.TokenEvent{ID: 4}); err != nil {
			return nil, "", err
		}
	}
	return ids, "", nil
}

func TestBenchmarkAndRecipeUseRegisteredFamilyMix(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root, repository := t.TempDir(), t.TempDir()
	data := filepath.Join(root, "cases.jsonl")
	var bbh, instructions struct {
		Cases []struct{ Input, Prompt string }
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/evaluation/bbh_native.json")))(t), &bbh))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/evaluation/ifeval_native_verdicts.json")))(t), &instructions))
	var lines []byte
	for i := range 2 {
		row := map[string]string{"input": bbh.Cases[i].Input, "prompt": instructions.Cases[i].Prompt}
		lines = append(lines, testcheck.Must(json.Marshal(row))(t)...)
		lines = append(lines, '\n')
	}
	testcheck.NoError(t, os.WriteFile(data, lines, 0600))
	manifest := filepath.Join(root, "catalog.json")
	testcheck.NoError(t, os.WriteFile(manifest, fmt.Appendf(nil, `{"datasets":[
	{"name":"ifeval/train","path":"cases.jsonl","spec":{"source":"fixture","revision":"1","sha256":"%[1]s","split":"train","format":"jsonl","conversion":"lm-eval/ifeval/v1","fields":[{"source":"prompt","target":"prompt"}]}},
	{"name":"mmlu-pro/validation","path":"cases.jsonl","spec":{"source":"fixture","revision":"1","sha256":"%[1]s","split":"validation","format":"jsonl","conversion":"lm-eval/mmlu-pro/v1","fields":[{"source":"input","target":"question"}]}},
	{"name":"bbh/task/test","path":"cases.jsonl","spec":{"source":"fixture","revision":"1","sha256":"%[1]s","split":"test","format":"jsonl","conversion":"lm-eval/bbh/v1","fields":[{"source":"input","target":"input"}]}}
	]}`, testcheck.Must(dataset.HashFile(data))(t)), 0600))
	store := testcheck.Must(overgodb.Open(repository))(t)
	testcheck.Must(evaluation.CatalogLocalBenchmarks(ctx, store, manifest))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "model")
	active := testutil.ArtifactID(t, artifact.KindRecipe, "active")
	env := testutil.ArtifactID(t, artifact.KindEvidence, "environment")
	policy := testutil.ArtifactID(t, artifact.KindProfile, "policy")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: active}, {ID: env}, {ID: policy}}}))(t)
	testcheck.NoError(t, store.Close())

	const source = `{{ messages[0].role }}: {{ messages[0].content }}{% if add_generation_prompt and not enable_thinking %} Assistant:{% endif %}`
	tokens := []string{"<unk>", "<s>", "</s>", "▁"}
	for c := '!'; c <= '~'; c++ {
		tokens = append(tokens, string(c))
	}
	open := func(template string) *familyReader {
		path := gguftest.TempGGUF(t, "turn.gguf", gguftest.Entries("llama",
			"tokenizer.chat_template", template, "tokenizer.ggml.model", "llama", "tokenizer.ggml.tokens", tokens,
			"tokenizer.ggml.scores", make([]float32, len(tokens)), "tokenizer.ggml.bos_token_id", 1, "tokenizer.ggml.eos_token_id", 2), nil)
		reader := testcheck.Must(inference.OpenPromptReader(path, nil))(t)
		t.Cleanup(func() { testcheck.NoError(t, reader.Close()) })
		return &familyReader{PromptReader: reader, template: template}
	}
	read := func(template string) []runrecord.ServingObservation {
		reader := open(template)
		attempts := testcheck.Must(evaluation.MeasureFamilyMix(ctx, repository, reader, io.Discard))(t)
		a, b := "user: "+bbh.Cases[0].Input+" Assistant:", "user: "+instructions.Cases[0].Prompt+" Assistant:"
		if len(attempts) != 2 || !slices.Equal(reader.turns, []string{a, a, b, b}) {
			t.Fatalf("registered family requests = %q, want BBH and IFEval primed then measured", reader.turns)
		}
		for i := range attempts {
			o := &attempts[i]
			o.Model, o.Recipe, o.Environment, o.Policy = model, active, env, policy
			r := o.FamilyRequest
			ids := testcheck.Must(reader.GenerationTokens(reader.turns[2*i], true))(t)
			if r == nil || r.Family != []string{"bbh", "ifeval"}[i] || r.Case.Kind() != artifact.KindDatasetShard || r.Tokens != testcheck.Must(artifact.JSONID(artifact.KindEvidence, ids))(t) ||
				r.Mix != attempts[0].FamilyRequest.Mix || !o.SessionReused || o.Usage.OutputTokens != 128 {
				t.Fatalf("request %d was not bound to its registered tokens: %+v", i, o)
			}
		}
		return attempts
	}
	baseline := read(source)
	current := read(source)
	changed := read(source + "{# equivalent output, different template #}")
	broken := open(source)
	broken.fail = errors.New("prime failed")
	failed, err := evaluation.MeasureFamilyMix(ctx, repository, broken, io.Discard)
	if !errors.Is(err, broken.fail) || len(failed) != 1 || len(broken.turns) != 1 || failed[0].SessionReused || failed[0].Outcome != runrecord.OutcomeFailed {
		t.Fatalf("failed prime was retried or lost: %+v, %v", failed, err)
	}
	store = testcheck.Must(overgodb.Open(repository))(t)
	defer store.Close()
	for i, o := range baseline {
		if *o.FamilyRequest != *current[i].FamilyRequest || o.FamilyRequest.Mix == changed[i].FamilyRequest.Mix || o.FamilyRequest.Tokens != changed[i].FamilyRequest.Tokens {
			t.Fatal("the same request missed or a different template matched")
		}
		o.FirstTokenNS = uint64(time.Millisecond) * (uint64(i) + 1)
		o.MeasuredNS = o.FirstTokenNS + uint64(time.Second)
		for range 2 {
			o.StartedUnixNS++
			testcheck.Must(runrecord.PublishServingObservation(ctx, store, o))(t)
		}
	}
	rows := testcheck.Must(scorecard.CompareFamilyMix(ctx, store, current))(t)
	testcheck.Must(json.Marshal(rows))(t)
	misses := testcheck.Must(scorecard.CompareFamilyMix(ctx, store, changed))(t)
	if len(rows) != 2 || len(misses) != 2 {
		t.Fatal("missing per-family measurements")
	}
	for i, row := range rows {
		if len(row.Measured) != 2 || len(row.Baseline) != 2 || row.Baseline["first-output"].Value != float64(i+1) || row.Baseline["throughput"].Value != 127 ||
			row.Measured["first-output"].RunRepeats != 1 || row.Baseline["first-output"].RunRepeats != 2 || row.Baseline["throughput"].RunRepeats != 2 ||
			row.Measured["throughput"].Contract != row.Baseline["throughput"].Contract || misses[i].Baseline != nil {
			t.Fatalf("family %d did not match its own two readings alone: %+v", i, row)
		}
	}
	// Even with the same claimed mix, the request and its execution facts
	// must match independently. A word-list attempt has no such contract.
	for name, change := range map[string]func(*runrecord.ServingObservation){
		"sampling":  func(o *runrecord.ServingObservation) { o.FamilyRequest.TopK++ },
		"case":      func(o *runrecord.ServingObservation) { o.FamilyRequest.Case = current[1].FamilyRequest.Case },
		"tokens":    func(o *runrecord.ServingObservation) { o.FamilyRequest.Tokens = current[1].FamilyRequest.Tokens },
		"cache":     func(o *runrecord.ServingObservation) { o.Usage.CachedTokens-- },
		"residency": func(o *runrecord.ServingObservation) { o.RealizedResidency = recipe.RealizedStream },
		"model":     func(o *runrecord.ServingObservation) { o.Model = testutil.ArtifactID(t, artifact.KindModel, "another") },
	} {
		other, request := current[0], *current[0].FamilyRequest
		other.FamilyRequest = &request
		change(&other)
		result := testcheck.Must(scorecard.CompareFamilyMix(ctx, store, []runrecord.ServingObservation{other}))(t)
		if len(result) != 1 || result[0].Baseline != nil || result[0].Measured["throughput"].Contract == rows[0].Measured["throughput"].Contract {
			t.Errorf("changed %s retained the baseline or measurement identity", name)
		}
	}
}
