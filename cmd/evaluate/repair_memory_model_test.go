//go:build modeltest

package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/inference"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestWorkerCardMemoryHoldsAcrossAttempts drives the repair worker's model through ten sessions in one runner, as a
// panel run does: each session reads its own long prompt in three growing turns behind a shared opening, at the
// worker's context and output limits, with one cached prompt. The longest prompts follow the qualification's first
// stage (receipt f43d72a1), whose tenth session died on a card admission with a 16k-token prompt after nine sessions
// whose prompts reached 49k, three of them cancelled at the wall limit. The same three are cancelled here in the
// middle of a reply. No session may fail, and the card may not hold more after the last session than after
// the first by more than the idle buffers its pool is allowed to keep.
func TestWorkerCardMemoryHoldsAcrossAttempts(t *testing.T) {
	ctx := t.Context()
	pin := testcheck.Must(model.OpenPinnedRecipe(presenceWorker, modeltest.Directory(t, presenceWorker)))(t)
	// The model opens from its own files over a store of the test's own.
	private, _ := overgodbtest.DataRoot(t)
	runner := testcheck.Must(modelcli.OpenRunner(ctx, private.Store, pin.Paths()[0], inference.OpenOptions{DeviceOrdinal: device.DefaultOrdinal(), PromptCacheEntries: 1}))(t)
	defer runner.Close()
	const sentence = "The judge runs every check of the repair and then its neighbor, and reports the first failing name of session %d. "
	perSentence := len(testcheck.Must(runner.TokenizeText(fmt.Sprintf(sentence, 0), false, false))(t))
	stop := errors.New("enough of the reply")
	// The worker's source protocol: an output limit of 32768 tokens in a context of twice that (freezeSourcePresence).
	const output = 1 << 15
	// Every session opens with the same long instructions, as the worker's sessions open with its tools.
	opening := strings.Repeat("Batch independent inspections in one turn, or call the patch tool alone, and never disable a test or a check. ", 2000/perSentence)
	turn := func(session, tokens, rewritten int, limited bool) int {
		t.Helper()
		// An attempt that meets its wall limit is cancelled wherever it stands, mid-reply as often as not.
		bounded, cancel := context.WithCancelCause(ctx)
		defer cancel(nil)

		messages := []modelapi.ChatMessage{
			{Role: "system", Content: opening},
			// A turn that outgrew its window is rewritten from some point on, and shares only what stood before it.
			{Role: "user", Content: strings.Repeat(fmt.Sprintf(sentence, session), (tokens-rewritten)/perSentence) + strings.Repeat(fmt.Sprintf(sentence, -session-1), rewritten/perSentence)},
		}
		prompt := testcheck.Must(runner.FormatChatWithOptions(messages, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
		ids := testcheck.Must(runner.TokenizeText(prompt, true, true))(t)
		said, told := 0, time.Now()
		_, _, err := runner.Generate(bounded, prompt, modelapi.GenerateOptions{
			PromptTokenIDs: ids, MaxNewTokens: min(output, 2*output-len(ids)), CachePrompt: true, DeviceGreedy: true, PlainDecode: true,
			OnToken: func(modelapi.TokenEvent) error {
				said++
				if limited && said == 16 {
					// The limit lands inside a later decode step of a reply still being written, on no boundary of the
					// runner's: one step's measured time from here is past the start of the next.
					time.AfterFunc(time.Since(told), func() { cancel(stop) })
				}
				told = time.Now()
				if !limited && said == 16 {
					return stop
				}
				return nil
			},
		})
		if err != nil && !errors.Is(err, stop) && !(limited && bounded.Err() != nil) {
			t.Fatalf("session %d failed reading %d tokens: %v", session, len(ids), err)
		}
		return len(ids)
	}
	var first, last uint64
	for session, longest := range []int{49000, 23000, 23000, 48000, 48000, 23000, 49000, 29000, 37000, 16000} {
		read := 0
		// Three sessions of the stage ended at the wall limit. The first here runs through, to set the level.
		limited := session == 1 || session == 5 || session == 8
		for _, part := range []int{3, 2, 1} {
			read = turn(session, longest/part, 0, limited && part == 1)
		}
		if !limited {
			read = turn(session, longest, longest/2, false)
			held := testcheck.Must(runner.DeviceMemory(ctx))(t)
			t.Logf("session %d after a rewritten turn: card holds %d MiB", session+1, (held.TotalBytes-held.FreeBytes)>>20)
			read = turn(session, longest/2, longest/4, false)
		}
		memory := testcheck.Must(runner.DeviceMemory(ctx))(t)
		ledger := testcheck.Must(runner.DeviceMemoryStats())(t)
		last = memory.TotalBytes - memory.FreeBytes
		if session == 0 {
			first = last
		}
		t.Logf("session %d (cancelled %t) read %d tokens: card holds %d MiB, ledger %d MiB (peak %d MiB), owners %v", session+1, limited, read, last>>20, ledger.CurrentBytes>>20, ledger.PeakBytes>>20, memory.Owners)
		// The pool keeps idle buffers up to a 64th of the card (deviceBufferPool.idleLimit).
		if allowed := memory.TotalBytes / 64; last > first+allowed {
			t.Fatalf("after session %d the card holds %d MiB, %d MiB more than after the first, past the %d MiB its pool may keep idle", session+1, last>>20, (last-first)>>20, allowed>>20)
		}
	}
}
