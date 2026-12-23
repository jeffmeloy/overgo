//go:build modeltest

package inference

import (
	"context"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// TestACancelledSwitchOrParkFreesWhatItDetached holds a projection switch (ServeProjections) and a park
// (ReleaseDevice) to the card memory they leave when their request is already cancelled. Each detaches what the
// runner holds on the card before it releases it. While a cache's release refused a cancelled context, the prompt
// cache a cancelled switch detached and the card state a cancelled park detached had no holder left to free them
// (SQA-986, SQA-988). A request that keeps its prompt's cache sets the level. After a cancelled switch and after a
// cancelled park with its restore, the same request may not leave the card holding more than the idle buffers its
// pool keeps.
func TestACancelledSwitchOrParkFreesWhatItDetached(t *testing.T) {
	// Serial: the load occupies most of the card.
	ctx := t.Context()
	r := testcheck.Must(openFixtureRunnerWithOptions(t, qwen4ServingShard(t), OpenOptions{PromptCacheEntries: 1}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	const sentence = "A request keeps the cache of the prompt it read, and the runner gives it back when it leaves the card. "
	once := testcheck.Must(r.TokenizeText(sentence, false, false))(t)
	// A prompt long enough that one cache left behind is past what the pool may keep idle.
	prompt := strings.Repeat(sentence, 24000/len(once))
	ids := testcheck.Must(r.TokenizeText(prompt, true, false))(t)
	request := func() uint64 {
		t.Helper()
		_, _, err := r.Generate(ctx, prompt, modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: 4, CachePrompt: true, DeviceGreedy: true, PlainDecode: true})
		testcheck.NoError(t, err)
		memory := testcheck.Must(r.DeviceMemory(ctx))(t)
		return memory.TotalBytes - memory.FreeBytes
	}
	level, allowed := request(), testcheck.Must(r.DeviceMemory(ctx))(t).TotalBytes/64
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	path := heldForTest(r).realizedProjections()
	switched := r.ServeProjections(cancelled, path)
	if held := request(); held > level+allowed {
		t.Fatalf("after a cancelled switch (%v) a request leaves the card holding %d MiB, %d MiB more than before it, past the %d MiB its pool may keep idle", switched, held>>20, (held-level)>>20, allowed>>20)
	}
	restore, parked := r.ReleaseDevice(cancelled)
	if restore == nil {
		t.Fatalf("the park gave no restore: %v", parked)
	}
	testcheck.NoError(t, restore(ctx))
	testcheck.NoError(t, r.ServeProjections(ctx, path))
	if held := request(); held > level+allowed {
		t.Fatalf("after a cancelled park (%v) and its restore a request leaves the card holding %d MiB, %d MiB more than before it, past the %d MiB its pool may keep idle", parked, held>>20, (held-level)>>20, allowed>>20)
	}
	t.Logf("a request over %d tokens leaves the card holding %d MiB before and after a cancelled switch (%v) and a cancelled park (%v)", len(ids), level>>20, switched, parked)
}
