//go:build modeltest

package inference

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sort"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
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
	var placements [2]devicestats.ExpertPlacement
	for open := range placements {
		runner := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{Draft: draft, StrataRound: true}, recipe.ResidencyHybridNative))(t)
		memory := testcheck.Must(runner.DeviceMemory(context.Background()))(t)
		if memory.Experts == nil || memory.Experts.CardExperts == 0 || memory.Experts.CardOnlyExperts != 0 {
			testcheck.NoError(t, runner.Close())
			t.Fatalf("open %d placed the experts as %+v, want every card expert with its host copy", open+1, memory.Experts)
		}
		placements[open] = *memory.Experts
		if open == 0 {
			testcheck.NoError(t, runner.Close())
			continue
		}
		t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
		first, second := placements[0], placements[1]
		if first.CardExperts != second.CardExperts || first.HostExperts != second.HostExperts || first.CardBytes != second.CardBytes || first.HostBytes != second.HostBytes {
			t.Fatalf("the second open placed the experts as %+v, the first as %+v: the first one's close left memory behind", second, first)
		}
		prompt, tokens := flashNextPrompt(t, runner, flashNextLongestPrompt)
		ids, _, err := runner.Generate(context.Background(), prompt, modelapi.GenerateOptions{MaxNewTokens: 16})
		if err != nil || len(ids) <= tokens {
			t.Fatalf("a prompt of %d tokens answered %d tokens: %v", tokens, len(ids)-tokens, err)
		}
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
