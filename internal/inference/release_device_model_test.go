//go:build modeltest

package inference

import (
	"context"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestARunnerReleasesItsCardMemory: on the card, a served runner (its open judging its own drafts) and its continuous
// generator give back every byte they hold: after a release the process holds what it held before the runner's load
// (driver.ProcessCurrentBytes), and after a restore greedy generation, direct and continuous, is what it was before,
// token for token.
func TestARunnerReleasesItsCardMemory(t *testing.T) {
	beforeLoad := driver.ProcessCurrentBytes()
	runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.Directory(t, "Qwen3.5-4B-f16.gguf"), OpenOptions{DeviceOrdinal: 0, JudgeOwnDrafts: true}))(t)
	defer runner.Close()
	generator := testcheck.Must(runner.NewContinuousGenerator(modelapi.ContinuousGeneratorOptions{MaxSequences: 2}))(t).(*ContinuousGenerator)
	defer generator.Close(context.Background())
	greedy := func(generate func(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error)) []tokenizer.TokenID {
		t.Helper()
		sampler := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
		ids, _, err := generate(t.Context(), "The three primary colors are", modelapi.GenerateOptions{
			MaxNewTokens: 32, DeviceGreedy: true, ContinueAfterEOG: true, Sampler: sampler,
		})
		testcheck.NoError(t, err)
		return ids
	}
	direct, continued := greedy(runner.Generate), greedy(generator.Generate)
	loaded := driver.ProcessCurrentBytes()
	restore := testcheck.Must(generator.ReleaseDevice(t.Context()))(t)
	released := driver.ProcessCurrentBytes()
	testcheck.NoError(t, restore(t.Context()))
	t.Logf("the process held %d bytes before the load, %d loaded, %d released and %d restored", beforeLoad, loaded, released, driver.ProcessCurrentBytes())
	if released != beforeLoad {
		t.Fatalf("after a release the process holds %d bytes, before the load %d", released, beforeLoad)
	}
	if after := greedy(runner.Generate); !slices.Equal(after, direct) {
		t.Fatalf("after a restore the runner generated %v, before the release %v", after, direct)
	}
	if after := greedy(generator.Generate); !slices.Equal(after, continued) {
		t.Fatalf("after a restore the continuous generator generated %v, before the release %v", after, continued)
	}
}
