package modelrecipe

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
)

// ResolveModelConfig finds the latest committed model-config declaration
// for a model identity; absent means the model ships no declaration and
// the runtime policy stands unchanged.
func ResolveModelConfig(ctx context.Context, store overgodb.DocumentReader, model artifact.ID) (modelartifact.ModelConfigDocument, bool, error) {
	if ctx == nil || store == nil || model.Kind() != artifact.KindModel {
		return modelartifact.ModelConfigDocument{}, false, errors.New("model recipe: incomplete model-config lookup")
	}
	var found modelartifact.ModelConfigDocument
	located := false
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindProfile, MediaType: modelartifact.ModelConfigMediaType, Schema: modelartifact.ModelConfigSchema,
		}},
		Order: overgodb.DocumentNewestFirst,
	}, modelartifact.ParseModelConfigDocument, func(_ overgodb.DocumentView, document modelartifact.ModelConfigDocument) error {
		if located || document.Model != model {
			return nil
		}
		found, located = document, true
		return nil
	})
	if err != nil {
		return modelartifact.ModelConfigDocument{}, false, err
	}
	return found, located, nil
}

// fileDeclaredSampling is the sampling a GGUF file recommends in llama.cpp's general.sampling keys, which its
// converter writes from the checkpoint's generation config (Flash-Next's: temperature 1, top-p 0.95, top-k 20); nil
// where the file names none. A temperature of zero or less asks for greedy decoding, and one that is no number goes on
// to the policy's validation, which refuses it.
func fileDeclaredSampling(file *gguf.File) *modelartifact.GenerationSampling {
	named := false
	number := func(key string) float64 {
		value, ok := file.MetadataValue("general.sampling." + key)
		switch data := value.Data.(type) {
		case float32:
			named = named || ok
			return float64(data)
		case int32:
			named = named || ok
			return float64(data)
		}
		return 0
	}
	declared := &modelartifact.GenerationSampling{
		Origin: "gguf general.sampling", Temperature: number("temp"), TopP: number("top_p"), TopK: int(number("top_k")),
		MinP: number("min_p"), RepetitionPenalty: number("penalty_repeat"),
	}
	if !named {
		return nil
	}
	_, temperature := file.MetadataValue("general.sampling.temp")
	declared.DoSample = !temperature || declared.Temperature > 0 || !checked.Finite64(declared.Temperature)
	return declared
}

// wholeHistory is the penalty window that reads every token generated so far.
const wholeHistory = -1

// BindServingPolicy records on an attempt the policy it ran under and publishes that policy beside it, so that two attempts
// of one recipe under different declarations are two records, and either can be replayed.
func BindServingPolicy(ctx context.Context, store artifact.Repository, observation *runrecord.ServingObservation, policy RuntimePolicy) error {
	content, err := policy.Content()
	if err != nil {
		return err
	}
	batch, err := artifact.NewDocumentBatch("runtime-policy/effective/"+policy.ID.String(), []artifact.Content{content}, nil, nil)
	if err != nil {
		return err
	}
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		return err
	}
	observation.Policy = policy.ID
	return nil
}

// withDeclaredSampling overlays a model's declared sampling onto both
// request policies: a declared field replaces the catalog value, an
// undeclared (zero) field leaves it standing, and a checkpoint that
// declares do_sample=false asks for greedy decoding (temperature zero).
// The declaration is the model's own recommendation; the catalog policy
// is the fallback for models that ship none.
// The derived policy receives its own content identity; the catalog stays intact.
// A model whose maker recommends a set apart with thinking off has it overlaid on the catalog's serving sampling as the
// set a request with thinking off is served (RuntimePolicy.SamplingFor); one set serves both modes.
func withDeclaredSampling(policy RuntimePolicy, declared, thinkingOff *modelartifact.GenerationSampling) (RuntimePolicy, error) {
	if err := policy.ValidateIdentity(); err != nil {
		return RuntimePolicy{}, err
	}
	if declared == nil {
		return policy, nil
	}
	catalog := policy.Serving.Sampling
	for _, target := range []*sampling.Policy{&policy.Interactive.Sampling, &policy.Serving.Sampling} {
		overlaySampling(target, declared)
	}
	if thinkingOff != nil {
		off := catalog
		overlaySampling(&off, thinkingOff)
		policy.Serving.ThinkingOff = &off
	}
	policy.Tasks = slices.Clone(policy.Tasks)
	return runtimePolicyCodec().New(policy)
}

// overlaySampling sets on target each field declared declares, leaving the rest standing.
func overlaySampling(target *sampling.Policy, declared *modelartifact.GenerationSampling) {
	if !declared.DoSample {
		target.Temperature = 0
	} else if declared.Temperature != 0 {
		target.Temperature = float32(declared.Temperature)
	}
	if declared.TopP != 0 {
		target.TopP = float32(declared.TopP)
	}
	if declared.TopK != 0 {
		target.TopK = declared.TopK
	}
	if declared.MinP != 0 {
		target.MinP = float32(declared.MinP)
	}
	if declared.PresencePenalty != 0 {
		target.PresencePenalty = float32(declared.PresencePenalty)
	}
	if declared.RepetitionPenalty != 0 {
		target.RepeatPenalty = float32(declared.RepetitionPenalty)
	}
	// A declared penalty reads the text so far, as its maker's runtime applies it: the catalog's window of 0 idles it.
	if target.RepeatLastN == 0 && (declared.PresencePenalty != 0 || declared.RepetitionPenalty != 0 && declared.RepetitionPenalty != 1) {
		target.RepeatLastN = wholeHistory
	}
}
