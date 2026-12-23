//go:build modeltest

package inference

import (
	"context"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestAMeasuredPassCancelledMidDecodeFreesItsCaches holds a measured pass (MeasurePass) to the card memory it leaves
// when its measurement is cancelled while it decodes. Each forced token replaces the pass's cache and releases the
// one before, and a release refuses a cancelled context (deviceKVCache.Release), so the cache a step replaced as the
// cancellation arrived had no holder left (SQA-986, the class 5e09a9af9 closed in the generation loop). A pass that
// runs through sets the level and its timing, each cancelled pass is stopped part way through the decode that
// timing measured, and the card may not hold more after any of them than the idle buffers its pool is allowed to keep.
func TestAMeasuredPassCancelledMidDecodeFreesItsCaches(t *testing.T) {
	// Serial: the load occupies most of the card.
	ctx := t.Context()
	r := testcheck.Must(openFixtureRunnerWithOptions(t, qwen4ServingShard(t), OpenOptions{}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	testcheck.NoError(t, r.ServeProjections(ctx, heldForTest(r).realizedProjections()))
	const sentence = "A measured pass reads its prompt uncached and decodes each forced token as a served step does. "
	once := testcheck.Must(r.TokenizeText(sentence, false, false))(t)
	// A prompt long enough that one cache left behind is past what the pool may keep idle.
	prompt := testcheck.Must(r.TokenizeText(strings.Repeat(sentence, 24000/len(once)), true, false))(t)
	forced := prompt[len(prompt)-256:]
	used := func() uint64 {
		t.Helper()
		memory := testcheck.Must(r.DeviceMemory(ctx))(t)
		return memory.TotalBytes - memory.FreeBytes
	}
	clean := testcheck.Must(r.MeasurePass(ctx, prompt, forced))(t)
	level, allowed := used(), testcheck.Must(r.DeviceMemory(ctx))(t).TotalBytes/64
	t.Logf("a pass over %d tokens and %d forced: first output %v, decode %v, card holds %d MiB", len(prompt), len(forced), clean.FirstOutput, clean.Decode, level>>20)
	for _, part := range []time.Duration{2, 3, 4, 5} {
		bounded, cancel := context.WithCancel(ctx)
		// The cancellation lands inside the decode, at a different point of it each time.
		timer := time.AfterFunc(clean.FirstOutput+clean.Decode/part, cancel)
		_, err := r.MeasurePass(bounded, prompt, forced)
		timer.Stop()
		cancel()
		if err == nil {
			t.Fatalf("the pass ran through before its cancellation at 1/%d of its decode", part)
		}
		held := used()
		t.Logf("cancelled at 1/%d of the decode (%v): card holds %d MiB", part, err, held>>20)
		if held > level+allowed {
			t.Fatalf("after a pass cancelled at 1/%d of its decode the card holds %d MiB, %d MiB more than after one that ran through, past the %d MiB its pool may keep idle", part, held>>20, (held-level)>>20, allowed>>20)
		}
	}
}
