//go:build cudatest

package inference

import (
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestRecurrentCheckpoint proves the draft-boundary contract the MTP loop
// needs on a hybrid model: a device cache holding gated-delta recurrent
// state is a checkpoint — appending a draft span yields a NEW cache and
// leaves the boundary cache intact, so rejection rolls back by releasing
// the speculative cache and decoding again from the boundary.
func TestRecurrentCheckpoint(t *testing.T) {
	path := writeHermeticQwen35GGUF(t)
	runner := testcheck.Must(openF32FixtureRunner(t, path, OpenOptions{}))(t)
	defer runner.Close()
	ctx := t.Context()
	runner.mu.Lock()
	defer runner.mu.Unlock()
	release := func(cache *deviceKVCache) {
		testcheck.NoError(t, cache.Release())
	}

	// Boundary: committed prefix with live recurrent state.
	boundary := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(
		ctx, deviceOutputGreedySpan, []tokenizer.TokenID{1, 4}, nil, nil,
	))(t)
	defer release(boundary)

	// Draft span from the boundary, twice: identical selections prove the
	// append is a pure function of the boundary state.
	first := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(
		ctx, deviceOutputGreedySpan, []tokenizer.TokenID{5, 6}, boundary, nil,
	))(t)
	firstSelected := append([]tokenizer.TokenID(nil), first.SpanSelected...)
	// Reject the draft: roll back by releasing the speculative cache.
	release(first)
	second := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(
		ctx, deviceOutputGreedySpan, []tokenizer.TokenID{5, 6}, boundary, nil,
	))(t)
	defer release(second)
	if len(firstSelected) != 2 || len(second.SpanSelected) != 2 {
		t.Fatalf("span selections = %v/%v", firstSelected, second.SpanSelected)
	}
	for index := range firstSelected {
		if firstSelected[index] != second.SpanSelected[index] {
			t.Fatalf(
				"replay after rollback diverged at %d: %v vs %v",
				index, firstSelected, second.SpanSelected,
			)
		}
	}

	// A different continuation from the same boundary must match a fresh
	// decode of the full history — the boundary state survived both
	// speculative appends unchanged.
	alternative := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(
		ctx, deviceOutputGreedySpan, []tokenizer.TokenID{7}, boundary, nil,
	))(t)
	defer release(alternative)
	fresh := testcheck.Must(heldForTest(runner).forwardDeviceCachedModeLocked(
		ctx, deviceOutputGreedySpan, []tokenizer.TokenID{1, 4, 7}, nil, nil,
	))(t)
	defer release(fresh)
	if len(alternative.SpanSelected) != 1 || len(fresh.SpanSelected) != 3 {
		t.Fatalf("selections = %v/%v", alternative.SpanSelected, fresh.SpanSelected)
	}
	if alternative.SpanSelected[0] != fresh.SpanSelected[2] {
		t.Fatalf(
			"boundary continuation selected %d, fresh history selected %d",
			alternative.SpanSelected[0], fresh.SpanSelected[2],
		)
	}
	if alternative.Tokens != fresh.Tokens || alternative.Position != fresh.Position {
		t.Fatalf(
			"cache tokens/position = %d/%d, fresh = %d/%d",
			alternative.Tokens, alternative.Position, fresh.Tokens, fresh.Position,
		)
	}
}
