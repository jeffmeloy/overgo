//go:build modeltest

package inference

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestFlashNextWindowRowsAreTheSingleTokenSteps holds the round's verify windows (strata-port/decode) to Strata's rule
// that each row of a window is bitwise the single-token step: from one prompt read, a chat decoded plainly, one-token
// windows, leaves each position a final residual row, and the same chat decoded through windows of two, three and four,
// each draft the plain decoding's own next token so every window keeps every row, leaves each position the same row,
// bit for bit. Plain decoding twice gives the same rows. Each request reads its prompt afresh: a read that reuses an
// earlier request's cache, or keeps its rows' streams for the drafter, sums otherwise (TestFlashNextDecodeRoundIsStratas).
func TestFlashNextWindowRowsAreTheSingleTokenSteps(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model, draft := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draft)
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{HoldExperts: true, Draft: draft, StrataRound: true}, recipe.ResidencyHybridNative))(t)
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	none := 0.0
	runner.strataTestShare = &none
	runner.qsaStreamedContext = strataRoundBenchContext
	prompt := testcheck.Must(runner.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "Explain how a refrigerator keeps food cold."}},
		modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
	const generated = 48
	width := strataRoundStreams * strataRoundEmbedding
	// decode reads the prompt afresh and decodes it through windows the drafts give, nil for plain decoding, returning
	// the tokens and each position's row.
	decode := func(drafts strataDraftSource, routes *runrecord.StrataRoutes) ([]tokenizer.TokenID, map[int64][]float32) {
		t.Helper()
		rows := map[int64][]float32{}
		runner.strataTestRows = func(position int64, values []float32) {
			for row := range len(values) / width {
				rows[position+int64(row)] = values[row*width : (row+1)*width]
			}
		}
		runner.strataTestDrafts = drafts
		defer func() { runner.strataTestRows, runner.strataTestDrafts = nil, nil }()
		if _, err := heldForTest(runner).yieldPromptCaches(nil); err != nil {
			t.Fatal(err)
		}
		greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
		ids, _, err := runner.GenerateWithRoutes(t.Context(), prompt, modelapi.GenerateOptions{
			MaxNewTokens: generated, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true, PlainDecode: drafts == nil, StrataRound: true,
		}, routes)
		testcheck.NoError(t, err)
		return ids, rows
	}
	plain, plainRows := decode(nil, nil)
	if len(plainRows) != generated {
		t.Fatalf("plain decoding left %d rows for %d tokens", len(plainRows), generated)
	}
	same := func(name string, rows map[int64][]float32) {
		t.Helper()
		for position, want := range plainRows {
			got, ok := rows[position]
			if !ok {
				t.Fatalf("%s left no row at position %d", name, position)
			}
			for index := range want {
				if math.Float32bits(got[index]) != math.Float32bits(want[index]) {
					t.Fatalf("%s: position %d's row parts from plain decoding's at value %d, %g against %g", name, position, index, got[index], want[index])
				}
			}
		}
	}
	var recorded runrecord.StrataRoutes
	ids, again := decode(nil, &recorded)
	same("plain decoding with routes", again)
	first := len(plain) - generated - 1
	if !slices.Equal(ids, plain) || recorded.FirstPosition != int64(first) ||
		!slices.EqualFunc(recorded.TokenIDs, plain[first:len(plain)-1], func(a int32, b tokenizer.TokenID) bool { return a == int32(b) }) ||
		len(recorded.ExpertIDs) != generated*int(runner.spec.BlockCount)*strataPoolRouted {
		t.Fatalf("recording gave %v against plain %v, with %d routes from position %d for %v", ids, plain,
			len(recorded.ExpertIDs), recorded.FirstPosition, recorded.TokenIDs)
	}
	for _, size := range []int{2, 3, 4} {
		known := func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
			return slices.Clone(plain[len(ids):min(len(plain), len(ids)+min(want, size-1))])
		}
		var routes runrecord.StrataRoutes
		ids, rows := decode(known, &routes)
		if !slices.Equal(routes.ExpertIDs, recorded.ExpertIDs) || !slices.Equal(routes.TokenIDs, recorded.TokenIDs) {
			t.Fatalf("windows of %d changed the committed routes", size)
		}
		if !slices.Equal(ids, plain) {
			t.Fatalf("windows of %d give %v where plain decoding gives %v", size, ids, plain)
		}
		same(fmt.Sprintf("windows of %d", size), rows)
	}
}
