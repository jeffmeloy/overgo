//go:build modeltest

package main

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// TestProjectionExecutionE4B exercises the exact verifier's real generator.
// It is a producer check; the full declared-mode suite must still pass before
// canonical projection promotion. No evidence is published by this test.
// Oracle: native checkpoint ee0ef6023621cff504d758262d4e04895a5af4a2,
// Transformers 5.14.1 / Torch 2.12.0+cu126, SDPA, TF32 disabled, both
// float32 and bfloat16; capture source SHA256
// 44a5922da8725064fe6028c157d53c003b1fbc2147f88b29d0762c5b0dcc556c.
func TestProjectionExecutionE4B(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	converted := filepath.Join(roots.Checkpoints, "overgo-hfconvert")
	paths := []string{filepath.Join(converted, "gemma-4-E4B-it-bf16.gguf"), filepath.Join(converted, "gemma-4-E4B-it-mmproj-bf16.gguf")}
	// The intake's candidates over a store of the test's own, holding the architecture profiles and the model config
	// the converter records from the checkpoint's directory: what the live store records of E4B is no input
	// (store-pins/mixed).
	_, store := overgodbtest.DataRoot(t)
	testcheck.Must(modelrecipetest.PublishArchitectureProfileCatalog(t.Context(), store))(t)
	language := testcheck.Must(modelintake.PrepareInferenceCandidate(t.Context(), store, paths[0], modelintake.SessionOverride{}, recipe.ResidencyHybridNative))(t)
	servingtest.RecordModelConfig(t, store, language.Inventory, filepath.Join(roots.Models, "gemma-4-E4B-it"))
	candidate := testcheck.Must(modelintake.PrepareProjectionCandidate(t.Context(), store, paths[0], paths[1]))(t)
	projection := testcheck.Must(projector.OpenSession(t.Context(), paths[1], projector.OpenOptions{CUDA: true, MediaPreprocess: candidate.Processor}))(t)
	runtime := &deferredExactRuntime{release: projection.Close, open: func(ctx context.Context) (exactRuntime, error) {
		runner, err := openExactCandidate(ctx, store, paths[0], language)
		if err != nil {
			return nil, err
		}
		if err := runner.RuntimePolicy().ValidateIdentity(); err != nil {
			runner.Close()
			return nil, err
		}
		return &projectedExactRuntime{runner: runner, projection: projection}, nil
	}}
	defer func() {
		if err := runtime.Close(); err != nil {
			t.Error(err)
		}
	}()
	file := evaluation.ProjectionFile{Kind: "image", Path: testcheck.FixturePath(t, "fixtures/e4b_vision/gemma4_mm_image.png")}
	file.Artifact = testcheck.Must(artifact.ParseID("file:sha256:996fea5cea787f3abb6d1377fc88642ade6bdb8dc9a7b9e6ad909e58687b776e"))(t)
	input := evaluation.ProjectionInput{Kind: "image", Files: []evaluation.ProjectionFile{file}, Text: []string{"", "What is in this image? One word."}}
	raw := testcheck.Must(json.Marshal(input))(t)
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	var output strings.Builder
	promptTokens := 0
	ids, _, err := runtime.Generate(t.Context(), string(raw), inference.GenerateOptions{MaxNewTokens: 16, Sampler: greedy, DeviceGreedy: true,
		OnToken:           func(event inference.TokenEvent) error { output.WriteString(event.Piece); return nil },
		OnPromptEvaluated: func(result inference.PromptEvaluation) { promptTokens = result.Tokens },
	})
	testcheck.NoError(t, err)
	// Independent native float32 and bfloat16 SDPA agree on all three values.
	if output.String() != "Pattern" || promptTokens != 300 || len(ids)-promptTokens != 2 {
		t.Fatalf("complete image output: %q prompt/generated=%d/%d; want Pattern 300/2", output.String(), promptTokens, len(ids)-promptTokens)
	}
	t.Log("executed E4B projection-to-language: complete native-reference output Pattern, 300 prompt and 2 generated tokens; other declared modes, HTTP, datasets and resources NOT accepted")
}
