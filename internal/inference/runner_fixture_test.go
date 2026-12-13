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
	"overgo/internal/tokenizer"
)

// Forward evaluates all layers and returns final normalized hidden states in
// ggml shape [embedding, tokens].
func (r *Runner) Forward(ctx context.Context, tokenIDs []tokenizer.TokenID) (reference.Value, error) {
	held, err := r.lockOpen()
	if err != nil {
		return reference.Value{}, err
	}
	defer r.mu.Unlock()
	return held.forwardLocked(ctx, tokenIDs)
}

func (r *Runner) ForwardCached(
	ctx context.Context,
	tokenIDs []tokenizer.TokenID,
	cache *KVCache,
) (reference.Value, *KVCache, error) {
	held, err := r.lockOpen()
	if err != nil {
		return reference.Value{}, nil, err
	}
	defer r.mu.Unlock()
	if r.spec.NonCausalAttention {
		return reference.Value{}, nil, errors.New("inference: non-causal models do not support KV caching")
	}
	if r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
		return reference.Value{}, nil, errors.New("inference: use the encoder-decoder session for caching")
	}
	return held.forwardCachedLocked(ctx, tokenIDs, cache)
}

// The GGUFs the pinned oracles were recorded on: the validated fixture
// compatibility.json names for each architecture, and the Q6_K sibling of the
// Qwen3 one. A test holding one of them to its oracle resolves it by its path
// under the models root (modeltest.Directory); a structural test takes the
// GGUF named for its architecture instead (modeltest.GGUF).
const (
	qwen35Fixture = "Qwen3.5-9B-Q8_0.gguf"
	bonsaiFixture = "bonzai/Bonsai-27B-Q1_0.gguf"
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

func openFixtureRunner(t testing.TB, path string, deviceOrdinal int) (*Runner, error) {
	t.Helper()
	return openFixtureRunnerWithOptions(t, path, OpenOptions{DeviceOrdinal: deviceOrdinal})
}

func openFixtureRunnerWithOptions(t testing.TB, path string, options OpenOptions) (*Runner, error) {
	t.Helper()
	return openFixtureRunnerWithResidency(t, path, options, recipe.ResidencyHybridNative)
}

func openFixtureRunnerWithResidency(
	t testing.TB, path string, options OpenOptions, residency recipe.ResidencyPolicy,
) (*Runner, error) {
	t.Helper()
	loaded, err := servingtest.ResolveActiveGGUFWithPolicy(
		t, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, residency,
	)
	if err != nil {
		return nil, err
	}
	return OpenWithProgram(t.Context(), &loaded, options)
}

func openNativeFixtureRunner(t testing.TB, path string, options OpenOptions) (*Runner, error) {
	t.Helper()
	return openFixtureRunnerWithResidency(t, path, options, recipe.ResidencyDeviceNative)
}

func openF32FixtureRunner(t testing.TB, path string, options OpenOptions) (*Runner, error) {
	t.Helper()
	return openFixtureRunnerWithResidency(t, path, options, recipe.ResidencyDeviceF32)
}

// cacheRunnerOpener opens the fixture at path with an F32 cache or without one, closing each runner when the test ends.
func cacheRunnerOpener(t *testing.T, path string) func(f32 bool) *Runner {
	return func(f32 bool) *Runner {
		t.Helper()
		runner := testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{F32Cache: f32}))(t)
		t.Cleanup(func() { _ = runner.Close() })
		return runner
	}
}

// heldForTest holds runner as its lock would (heldRunner), for a check that drives one runner alone.
func heldForTest(runner *Runner) heldRunner {
	return heldRunner{Runner: runner, cardState: &runner.held}
}
