//go:build modeltest

package inference

import (
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// strataTierTokensRun is one greedy decoding of the chat on a fresh load with the adaptive tier on: its tokens, where
// the experts lay before and after it, and the tier's counts after it.
type strataTierTokensRun struct {
	name          string
	ids           []tokenizer.TokenID
	before, after []bool
	usage         []float32
	committed     int64
}

// TestFlashNextTierMovesItsExpertsAtTokens holds the adaptive tier's swaps on the card to the tokens of the request
// (flash-serving/restore): Flash-Next served as a request meets it, its experts moving, decodes one chat greedily on a
// fresh load plainly, one token a window, through windows of six that keep every draft, and through windows of
// changing sizes whose last draft is wrong every third time. A window is not cut for an adaptation, so the wide ones
// hold tokens on both sides of a swap's moves, each computed where that token finds the expert: decodings whose loads
// placed the experts alike give the same tokens, leave the same experts on the card and the same counts, and the tier
// moved experts in each. A load fills the card by its free memory at that instant, which moves by 64 KiB between loads
// and so by one expert where the fill ends within that of the next one: of three loads two at least agree.
// The host's check holds the places the pool plans (TestStrataAdaptFollowsCommittedTokensAlone); this one holds what
// the card's slots give when a window reads them there.
func TestFlashNextTierMovesItsExpertsAtTokens(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model, draft := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draft)
	const generated = 6 * strataAdaptTokens
	// decode opens the model afresh and decodes the chat through the windows drafts gives, nil for plain decoding.
	decode := func(name string, drafts strataDraftSource) strataTierTokensRun {
		t.Helper()
		runner := testcheck.Must(openFixtureRunnerWithOptions(t, model, OpenOptions{Draft: draft, StrataRound: true, ExpertProfile: model + ".experts.strp"}))(t)
		defer func() { testcheck.NoError(t, runner.Close()) }()
		prompt := testcheck.Must(runner.FormatChatWithOptions(
			[]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "Explain how a refrigerator keeps food cold."}},
			modelapi.ChatFormatOptions{AddGenerationPrompt: true},
		))(t)
		run := strataTierTokensRun{name: name, before: strataPlacement(runner)}
		runner.strataTestDrafts = drafts
		greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
		ids, _, err := runner.Generate(t.Context(), prompt, modelapi.GenerateOptions{
			MaxNewTokens: generated, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true, PlainDecode: drafts == nil,
		})
		testcheck.NoError(t, err)
		tier := heldForTest(runner).strata.tier
		run.ids, run.after, run.usage, run.committed = ids, strataPlacement(runner), slices.Clone(tier.usage), tier.committed
		moved := 0
		for index, onCard := range run.before {
			if onCard != run.after[index] {
				moved++
			}
		}
		t.Logf("%s: %d tokens committed, %d experts moved by the tables, tokens %x, places %x", name, run.committed, moved,
			strataTokensDigest(t, ids), strataPlacementDigest(t, runner))
		if moved == 0 || run.committed < generated {
			t.Fatalf("%s: the tier committed %d tokens and moved %d experts, want the request's %d tokens and experts moved", name, run.committed, moved, generated)
		}
		return run
	}
	plain := decode("plain decoding", nil)
	// the plain decoding's own next tokens, as many as size allows
	known := func(size func(window int) int, wrong func(window int) bool) strataDraftSource {
		window := 0
		return func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
			window++
			drafts := slices.Clone(plain.ids[min(len(plain.ids), len(ids)):min(len(plain.ids), len(ids)+min(want, size(window)-1))])
			if len(drafts) > 0 && wrong(window) {
				drafts[len(drafts)-1]++
			}
			return drafts
		}
	}
	runs := []strataTierTokensRun{
		plain,
		decode("windows of six", known(func(int) int { return strataRoundMaxTokens }, func(int) bool { return false })),
		decode("windows of changing sizes, a draft wrong every third", known(func(window int) int { return 2 + window%(strataRoundMaxTokens-1) },
			func(window int) bool { return window%3 == 0 })),
	}
	compared := 0
	for index, run := range runs {
		for _, other := range runs[:index] {
			if !slices.Equal(run.before, other.before) {
				t.Logf("%s: its load placed the experts otherwise than that of %s", run.name, other.name)
				continue
			}
			compared++
			if !slices.Equal(run.ids, other.ids) {
				at := 0
				for at < min(len(run.ids), len(other.ids)) && run.ids[at] == other.ids[at] {
					at++
				}
				t.Errorf("%s gives other tokens than %s from token %d of %d on", run.name, other.name, at, len(other.ids))
			}
			if !slices.Equal(run.after, other.after) || !slices.Equal(run.usage, other.usage) || run.committed != other.committed {
				t.Errorf("%s leaves other experts on the card (%t), other counts (%t) or other committed tokens (%d against %d) than %s",
					run.name, !slices.Equal(run.after, other.after), !slices.Equal(run.usage, other.usage), run.committed, other.committed, other.name)
			}
		}
	}
	if compared == 0 {
		t.Fatal("the three loads placed the experts three ways, so no two decodings compare")
	}
}
