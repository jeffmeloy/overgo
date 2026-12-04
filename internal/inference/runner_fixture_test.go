package inference

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/tokenizer"
)

// Forward evaluates all layers and returns final normalized hidden states in
// ggml shape [embedding, tokens].
func (r *Runner) Forward(ctx context.Context, tokenIDs []tokenizer.TokenID) (reference.Value, error) {
	if err := r.lockOpen(); err != nil {
		return reference.Value{}, err
	}
	defer r.mu.Unlock()
	return r.forwardLocked(ctx, tokenIDs)
}

func (r *Runner) ForwardCached(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
) (reference.Value, *KVCache, error) {
	if err := r.lockOpen(); err != nil {
		return reference.Value{}, nil, err
	}
	defer r.mu.Unlock()
	if r.spec.NonCausalAttention {
		return reference.Value{}, nil, errors.New("inference: non-causal models do not support KV caching")
	}
	if r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
		return reference.Value{}, nil, errors.New("inference: use the encoder-decoder session for caching")
	}
	return r.forwardCachedLocked(ctx, tokenIDs, cache)
}

func requireIntegration(t *testing.T) {
	t.Helper()
	testskip.Short(t)
}

// The GGUFs the pinned oracles were recorded on: the validated fixture
// compatibility.json names for each architecture, and the Q6_K sibling of the
// Qwen3 one. A test holding one of them to its oracle resolves it by name
// through the store's registrations; a structural test takes the smallest
// GGUF of its architecture instead.
const (
	qwen3Fixture    = "Qwen3-4B-UD-Q8_K_XL.gguf"
	qwen3Q6KFixture = "Qwen3-4B-UD-Q6_K_XL.gguf"
	qwen35Fixture   = "Qwen3.5-9B-Q8_0.gguf"
	bonsaiFixture   = "Bonsai-27B-Q1_0.gguf"
	gemma3Fixture   = "gemma-3-12b-it-IQ4_XS.gguf"
	umt5Fixture     = "umt5-xxl-encoder-Q5_K_S.gguf"
)

func TestBindResidency(t *testing.T) {
	binding, err := bindResidency(recipe.ResidencyHybridNative)
	if err != nil || !binding.deviceNative || !binding.hostRecovery || binding.hostReference {
		t.Fatalf("bound hybrid residency = %+v err=%v", binding, err)
	}
}

func fixtureProgram(spec model.Spec, weights model.Weights) modelrecipe.Plan {
	plan, err := fixtureModelPlan(spec, weights)
	if err != nil {
		panic(err)
	}
	return modelrecipe.Plan{Model: plan}
}

func fixtureModelPlan(spec model.Spec, weights model.Weights) (model.ModelPlan, error) {
	profile, ok := model.LookupArchitecture(spec.Architecture)
	if !ok {
		return model.ModelPlan{}, &model.UnsupportedArchitectureError{Architecture: spec.Architecture}
	}
	return model.CompileModelPlanWithProfile(spec, weights, profile)
}

func fixtureLayerPlan(spec model.Spec, layer int) model.LayerPlan {
	plan, err := fixtureModelPlan(spec, model.Weights{})
	if err != nil {
		panic(err)
	}
	result, err := plan.Layer(uint32(layer))
	if err != nil {
		panic(err)
	}
	return result
}

func fixtureRunner(spec model.Spec, weights model.Weights) *Runner {
	program := fixtureProgram(spec, weights)
	return &Runner{preparedModel: preparedModel{
		spec: program.Model.Spec(), weights: weights, program: program, runtimePolicy: fixtureRuntimePolicy(),
	}}
}

func attachFixtureProgram(runner *Runner) *Runner {
	runner.program = fixtureProgram(runner.spec, runner.weights)
	runner.spec = runner.program.Model.Spec()
	runner.runtimePolicy = fixtureRuntimePolicy()
	return runner
}

func fixtureRuntimePolicy() modelrecipe.RuntimePolicy {
	policy, found, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	if err != nil || !found {
		panic("inference fixture runtime policy is unavailable")
	}
	return policy
}

func bindFixtureSpec(spec model.Spec) model.Spec {
	return fixtureProgram(spec, model.Weights{}).Model.Spec()
}

func openFixtureRunner(path string, deviceOrdinal int) (*Runner, error) {
	return openFixtureRunnerWithOptions(path, OpenOptions{DeviceOrdinal: deviceOrdinal})
}

func openFixtureRunnerWithOptions(path string, options OpenOptions) (*Runner, error) {
	return openFixtureRunnerWithResidency(path, options, recipe.ResidencyHybridNative)
}

func openFixtureRunnerWithResidency(
	path string, options OpenOptions, residency recipe.ResidencyPolicy,
) (*Runner, error) {
	loaded, err := servingtest.ResolveActiveGGUFWithPolicy(
		path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, residency,
	)
	if err != nil {
		return nil, err
	}
	return OpenWithProgram(context.Background(), &loaded, options)
}

func openNativeFixtureRunner(path string, options OpenOptions) (*Runner, error) {
	return openFixtureRunnerWithResidency(path, options, recipe.ResidencyDeviceNative)
}

func openF32FixtureRunner(path string, options OpenOptions) (*Runner, error) {
	return openFixtureRunnerWithResidency(path, options, recipe.ResidencyDeviceF32)
}

// cacheRunnerOpener opens the fixture at path with an F32 cache or without one, closing each runner when the test ends.
func cacheRunnerOpener(t *testing.T, path string) func(f32 bool) *Runner {
	return func(f32 bool) *Runner {
		t.Helper()
		runner := testcheck.Must(openF32FixtureRunner(path, OpenOptions{F32Cache: f32}))(t)
		t.Cleanup(func() { _ = runner.Close() })
		return runner
	}
}
