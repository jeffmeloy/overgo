//go:build modeltest

package inference

import (
	"encoding/binary"
	"errors"
	"hash/fnv"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// strataRoundModel is Flash-Next's first shard under a model root, and strataRoundOpening the opening tokens the round's
// decoding and Overgo's agree on.
var strataRoundModel = filepath.Join("Qwen3.8-Flash-Next", "unsloth-UD-IQ4_XS", "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")

const (
	strataRoundOpening      = 8
	strataRoundBenchContext = 131072
)

// TestFlashNextDecodeRoundIsStratas holds Strata's decode round, ported as one unit (strata-port/decode), on Flash-Next:
// its plain decoding - one-token windows through the verifier, the host pool serving each layer's experts - gives the
// greedy tokens Overgo's own decoding gives for a chat; its windows of the pending token and up to three drafts, some
// drafts wrong, give its plain decoding's tokens, each window committing the tokens it kept.
func TestFlashNextDecodeRoundIsStratas(t *testing.T) {
	roots, err := dataroot.Resolve()
	testcheck.NoError(t, err)
	model, draftFile := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draftFile)
	// The experts stay where the load placed them and the PCIe share is none, so plain decoding and the windows compute
	// each expert in the same place (a host expert on the CPU, a card expert on the card); the pool plans each token's
	// share as its own window would (TestAStrataRoundPlansByItsRequestAlone).
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{HoldExperts: true, Draft: draftFile, StrataRound: true},
		recipe.ResidencyHybridNative))(t)
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	none := 0.0
	runner.strataTestShare = &none
	// The bench's session: --max-context 131072 (a longer one selects with the wide top-k kernel, as Strata's would).
	runner.qsaStreamedContext = strataRoundBenchContext
	prompt := testcheck.Must(runner.FormatChatWithOptions(
		[]ChatMessage{{Role: ChatRoleUser, Content: "Explain how a refrigerator keeps food cold."}},
		ChatFormatOptions{AddGenerationPrompt: true},
	))(t)
	const generated = 48
	// digest logs a request's tokens and where the experts lie after it, each a short digest, so two runs of the test
	// compare at a glance: the pool plans each route by the experts' places (and the share, none here).
	digest := func(name string, ids []tokenizer.TokenID) {
		t.Helper()
		tokens, places := fnv.New64a(), fnv.New64a()
		for _, id := range ids {
			testcheck.NoError(t, binary.Write(tokens, binary.LittleEndian, int32(id)))
		}
		held := heldForTest(runner)
		for layer := range int(held.spec.BlockCount) {
			blobs, found := held.rawWeights.ExpertBlobLayer(layer)
			if !found {
				continue
			}
			for expert := range blobs.Experts() {
				_, onCard := blobs.Blob(expert)
				testcheck.NoError(t, binary.Write(places, binary.LittleEndian, onCard))
			}
		}
		memory := testcheck.Must(runner.DeviceMemory(t.Context()))(t)
		stats := testcheck.Must(runner.DeviceMemoryStats(t.Context()))(t)
		t.Logf("%s: peak-device-memory %d, experts %+v", name, stats.PeakBytes, memory.Experts)
		t.Logf("digest %s: tokens %016x, experts on the card %016x", name, tokens.Sum64(), places.Sum64())
	}
	decode := func(round, plain bool, drafts strataDraftSource, spans func(int, int)) []tokenizer.TokenID {
		t.Helper()
		greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
		runner.strataTestDrafts = drafts
		var delivered []tokenizer.TokenID
		var first time.Time
		started := time.Now()
		ids, _, err := runner.Generate(t.Context(), prompt, GenerateOptions{
			MaxNewTokens: generated, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true, PlainDecode: plain,
			StrataRound: round, OnDraftSpan: spans,
			OnToken: func(event TokenEvent) error {
				if len(delivered) == 0 {
					first = time.Now()
				}
				delivered = append(delivered, event.ID)
				return nil
			},
		})
		elapsed := time.Since(first)
		runner.strataTestDrafts = nil
		testcheck.NoError(t, err)
		// the tokens reach the callback in order, every one before the request ends
		if !slices.Equal(delivered, ids[len(ids)-generated:]) {
			t.Fatalf("the callback saw %v of the request's %v", delivered, ids[len(ids)-generated:])
		}
		t.Logf("first-output %s, throughput %.2f tokens/s after first", first.Sub(started), float64(len(delivered)-1)/elapsed.Seconds())
		return ids
	}
	runner.strataTestOvergo = true
	ours := decode(false, true, nil, nil)
	digest("ours", ours)
	runner.strataTestOvergo = false
	plain := decode(true, true, nil, nil)
	digest("plain", plain)
	// Overgo's decoding and the round's take different arithmetic (the round's PLE value and conv in Strata's bf16 and
	// f16, the experts computed where Strata's pool puts them), so a near tie may flip between them: they agree on the
	// opening tokens, where a gross error would part them at once.
	common := 0
	for common < min(len(ours), len(plain)) && ours[common] == plain[common] {
		common++
	}
	t.Logf("Overgo's decoding and the round's agree for %d of %d tokens", common, len(ours))
	if prompted := len(ours) - generated; common < prompted+strataRoundOpening {
		t.Fatalf("the round's plain decoding parts from Overgo's at token %d: %v against %v", common, plain[common:], ours[common:])
	}
	// Known drafts: plain decoding's own continuation, every third window's second draft wrong.
	windows, wrong := 0, 0
	known := func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
		windows++
		next := plain[len(ids):min(len(plain), len(ids)+want)]
		drafts := slices.Clone(next)
		if windows%3 == 0 && len(drafts) > 1 {
			drafts[1]++
			wrong++
		}
		return drafts
	}
	speculated := decode(true, false, known, nil)
	digest("known drafts", speculated)
	if !slices.Equal(speculated, plain) {
		t.Fatalf("the round's windows give %v where its plain decoding gives %v", speculated, plain)
	}
	if wrong == 0 {
		t.Fatal("no window took a wrong draft")
	}
	t.Logf("%d windows over %d tokens, %d with a wrong draft", windows, generated, wrong)
	// A callback's failure ends the request with it, no token delivered after it.
	gone, delivered := errors.New("the client left"), 0
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	_, _, err = runner.Generate(t.Context(), prompt, GenerateOptions{
		MaxNewTokens: generated, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true, StrataRound: true,
		OnToken: func(TokenEvent) error {
			if delivered++; delivered == strataRoundOpening {
				return gone
			}
			return nil
		},
	})
	if !errors.Is(err, gone) || delivered != strataRoundOpening {
		t.Fatalf("a callback failing at token %d delivered %d and ended with %v", strataRoundOpening, delivered, err)
	}
	// The draft layer's windows: Strata's drafter drafting each window's chain, each window sized by its drafts' min_p,
	// agree with the round's plain decoding on the opening tokens. A request that drafts reads its prompt keeping its
	// rows' streams for the drafter, a read whose final residual stands up to 0.003 from the plain read's, so a near tie
	// past the opening may fall either way ('cold.' against 'coldness.' at the 25th token in the run of 2026-10-29); the
	// windows themselves are the single-token steps bit for bit (the known drafts above,
	// TestFlashNextWindowRowsAreTheSingleTokenSteps).
	spans, offered, accepted := 0, 0, 0
	drafted := decode(true, false, nil, func(drafts, agreed int) { spans, offered, accepted = spans+1, offered+drafts, accepted+agreed })
	digest("drafted", drafted)
	together := 0
	for together < min(len(drafted), len(plain)) && drafted[together] == plain[together] {
		together++
	}
	if prompted := len(plain) - generated; together < prompted+strataRoundOpening {
		t.Fatalf("the round's drafted windows part from its plain decoding at token %d: %v against %v", together, drafted[together:], plain[together:])
	}
	t.Logf("the drafter: %d windows with drafts, %d drafts offered, %d accepted", spans, offered, accepted)
	if accepted == 0 {
		t.Fatal("no draft of the drafter's was accepted")
	}
	// Sampled windows: each row drawn after the window at its own position (Philox(seed, position)), so a seed's text
	// is the same whatever the drafts were: the drafter's windows give the round's plain sampled decoding's tokens.
	sampled := func(plain bool) []tokenizer.TokenID {
		t.Helper()
		sampler := testcheck.Must(sampling.New(sampling.Config{Temperature: 0.8, TopK: 20, TopP: 0.95, Seed: 7}))(t)
		ids, _, err := runner.Generate(t.Context(), prompt, GenerateOptions{
			MaxNewTokens: generated, Sampler: sampler, ContinueAfterEOG: true, PlainDecode: plain, StrataRound: true,
		})
		testcheck.NoError(t, err)
		return ids
	}
	committedBefore := heldForTest(runner).strata.tier.committed
	plainSampled := sampled(true)
	digest("sampled plain", plainSampled)
	draftedSampled := sampled(false)
	digest("sampled drafted", draftedSampled)
	if !slices.Equal(draftedSampled, plainSampled) {
		t.Fatalf("the round's drafted sampled windows give %v where its plain sampled decoding gives %v", draftedSampled, plainSampled)
	}
	if committed := heldForTest(runner).strata.tier.committed - committedBefore; committed < generated {
		t.Fatalf("the sampled requests committed %d tokens through the round, not its %d tokens' worth", committed, generated)
	}
	// A follow-up turn read through the prompt cache keeps the first turn's cells where they sit, the round's session
	// cells, as Strata's session keeps a request's common prefix: it agrees on its opening tokens with the same prompt
	// read afresh. (The fresh read makes the first turn's cells by the prompt's arithmetic, not the windows', and its own
	// cells move experts off the card to make room, so the two may part later at a near tie.)
	turn := func(prompt string, cache, plain bool) ([]tokenizer.TokenID, string, int) {
		t.Helper()
		greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
		cached := 0
		ids, text, err := runner.Generate(t.Context(), prompt, GenerateOptions{
			MaxNewTokens: generated, Sampler: greedy, DeviceGreedy: true, PlainDecode: plain, StrataRound: true,
			CachePrompt: cache, OnPromptEvaluated: func(read PromptEvaluation) { cached = read.Cached },
		})
		testcheck.NoError(t, err)
		return ids, text, cached
	}
	first, answered, _ := turn(prompt, true, false)
	digest("first turn", first)
	followUp := strings.TrimSuffix(answered, "<|im_end|>") + "<|im_end|>\n<|im_start|>user\nAnd how does a freezer differ?<|im_end|>\n<|im_start|>assistant\n"
	kept, _, cached := turn(followUp, true, false)
	digest("follow-up turn", kept)
	if cached == 0 {
		t.Fatal("the follow-up turn read its whole prompt, none of it from the first turn's cells")
	}
	afresh, _, _ := turn(followUp, false, true)
	digest("follow-up read afresh", afresh)
	agreed := 0
	for agreed < min(len(kept), len(afresh)) && kept[agreed] == afresh[agreed] {
		agreed++
	}
	if prompted := len(afresh) - generated; agreed < prompted+strataRoundOpening {
		t.Fatalf("the follow-up turn from the first's %d cells parts from its prompt read afresh at token %d: %v against %v",
			cached, agreed, kept[agreed:], afresh[agreed:])
	}
	t.Logf("the follow-up turn kept %d of its prompt's cells and agrees with it read afresh for %d of %d tokens", cached, agreed, len(afresh))
}
