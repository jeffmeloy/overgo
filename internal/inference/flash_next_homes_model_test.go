//go:build modeltest

package inference

import (
	"fmt"
	"math/rand/v2"
	"sort"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// flashNextLongestPrompt is the prompt TestFlashNextHomesEveryExpert reads, in tokens: 144 short of the model's context
// of 262,144, which leaves room for its answer.
const flashNextLongestPrompt = 262000

// TestFlashNextHomesEveryExpert opens Flash-Next's round and finds every expert on the card with its copy in host
// memory, closes it, opens it again and finds the same placement, then reads a prompt of 262,000 tokens: the open
// reserves what it allocates with an ordinary commit first, which Windows grows its page file for at once, where the
// driver's own requests fail at the commit limit and leave the card's experts without copies that no promotion or
// adaptive swap may then displace, and it leaves the machine's commit for the longest prompt before it gives the card's
// experts their host copies (HomeExperts), so no read meets an allocation the machine cannot give (flash-next-load).
// The second open meets whatever the first one's close left behind: a close that kept pinned or card memory homes fewer
// experts, or fails the read. A shorter prompt reads through the same prefill on fewer tokens, and Strata's own
// prompts are the round's checks' (TestFlashNextDecodeRoundIsStratas).
func TestFlashNextHomesEveryExpert(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model, draft := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draft)
	open := func() *Runner {
		t.Helper()
		return testcheck.Must(openFixtureRunnerWithOptions(t, model, OpenOptions{Draft: draft, StrataRound: true}))(t)
	}
	placement := func(runner *Runner) devicestats.ExpertPlacement {
		t.Helper()
		memory := testcheck.Must(runner.DeviceMemory(t.Context()))(t)
		if memory.Experts == nil || memory.Experts.CardExperts == 0 || memory.Experts.CardOnlyExperts != 0 {
			t.Fatalf("placed the experts as %+v, want every card expert with its host copy", memory.Experts)
		}
		return *memory.Experts
	}
	first := func() devicestats.ExpertPlacement {
		runner := open()
		defer func() { testcheck.NoError(t, runner.Close()) }()
		checkFlashNextRoundAtOpen(t, runner)
		return placement(runner)
	}()
	runner := open()
	t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
	second := placement(runner)
	if first.CardExperts != second.CardExperts || first.HostExperts != second.HostExperts || first.CardBytes != second.CardBytes || first.HostBytes != second.HostBytes {
		t.Fatalf("the second open placed the experts as %+v, the first as %+v: the first one's close left memory behind", second, first)
	}
	prompt, tokens := flashNextPrompt(t, runner, flashNextLongestPrompt)
	ids, _, err := runner.Generate(t.Context(), prompt, modelapi.GenerateOptions{MaxNewTokens: 16})
	if err != nil || len(ids) <= tokens {
		t.Fatalf("a prompt of %d tokens answered %d tokens: %v", tokens, len(ids)-tokens, err)
	}
}

// checkFlashNextRoundAtOpen checks the reusable session and converted weights before any request.
func checkFlashNextRoundAtOpen(t *testing.T, runner *Runner) {
	t.Helper()
	held := heldForTest(runner)
	session := held.qsaSession
	if session == nil || session.capacity != runner.qsaRopeRows() || session.slots != runner.qsaSlots(session.capacity) || session.holders.Load() != 0 {
		t.Fatal("the open did not leave a reusable session at the model context")
	}
	layout := newQSACellLayout(session.capacity, session.slots, runner.qsaLayerCount())
	allocated := testcheck.Must(session.buffer.Value(tensor.MustShape(layout.total / f32Bytes)))(t)
	stats := testcheck.Must(runner.DeviceMemoryStats())(t)
	if allocated.CapacityBytes != layout.total || stats.CurrentBytes < allocated.CapacityBytes || stats.PinnedHostBytes < layout.hostTotal {
		t.Fatalf("session holds %d of %d device bytes, %d pinned, want %d and %d", allocated.CapacityBytes, stats.CurrentBytes, stats.PinnedHostBytes, layout.total, layout.hostTotal)
	}
	if layout.hostTotal != 0 && (session.host == nil || uint64(len(session.host.Host)) != layout.hostTotal) {
		t.Fatalf("host mapping differs from the %d byte layout", layout.hostTotal)
	}
	if err := held.readyQSASession(t.Context()); err != nil || held.qsaSession != session {
		t.Fatalf("a second preparation replaced or refused the session: %v", err)
	}
	round := held.strata
	if round == nil || round.cpu == nil || round.bf16 == nil || round.f16 == nil {
		t.Fatalf("the runner opened its round as %+v, want its stores, converted weights and CPU pool made", round)
	}
}

// flashNextPrompt is a list of words the runner reads as at most length tokens, as many words as fit, and its tokens.
func flashNextPrompt(t *testing.T, runner *Runner, length int) (string, int) {
	t.Helper()
	vocabulary := strings.Fields("river stone mill harbor lantern orchard copper meadow signal ledger anchor willow " +
		"granite thistle beacon furnace compass marble falcon cedar")
	draws := rand.New(rand.NewPCG(uint64(length), 7))
	words := make([]string, length)
	for index := range words {
		words[index] = vocabulary[draws.IntN(len(vocabulary))]
	}
	text := func(count int) string {
		return fmt.Sprintf("Here is a list of %d words:\n%s\n\nName the three words that appear most often.", count, strings.Join(words[:count], " "))
	}
	var failure error
	count := sort.Search(length, func(count int) bool {
		ids, err := runner.TokenizeSamplingText(text(count + 1))
		if err != nil {
			failure = err
			return true
		}
		return len(ids) > length
	})
	testcheck.NoError(t, failure)
	ids := testcheck.Must(runner.TokenizeSamplingText(text(count)))(t)
	return text(count), len(ids)
}
