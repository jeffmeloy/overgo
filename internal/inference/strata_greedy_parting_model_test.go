//go:build modeltest

package inference

import (
	"cmp"
	"encoding/binary"
	"hash/fnv"
	"math"
	"slices"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// strataTokensDigest is a short digest of a request's tokens, so two runs of the round's checks compare at a glance.
func strataTokensDigest(t *testing.T, ids []tokenizer.TokenID) uint64 {
	t.Helper()
	tokens := fnv.New64a()
	for _, id := range ids {
		testcheck.NoError(t, binary.Write(tokens, binary.LittleEndian, int32(id)))
	}
	return tokens.Sum64()
}

// strataPlacement is where a runner's experts lie, each routed layer's in index order, true for one on the card: the
// pool plans each route by its expert's place.
func strataPlacement(runner *Runner) []bool {
	var places []bool
	held := heldForTest(runner)
	for layer := range int(held.spec.BlockCount) {
		blobs, found := held.rawWeights.ExpertBlobLayer(layer)
		if !found {
			continue
		}
		for expert := range blobs.Experts() {
			_, onCard := blobs.Blob(expert)
			places = append(places, onCard)
		}
	}
	return places
}

// strataPlacementDigest is a short digest of strataPlacement, so two runs of the round's checks compare at a glance.
func strataPlacementDigest(t *testing.T, runner *Runner) uint64 {
	t.Helper()
	places := fnv.New64a()
	testcheck.NoError(t, binary.Write(places, binary.LittleEndian, strataPlacement(runner)))
	return places.Sum64()
}

// strataGreedyRun is one greedy decoding of the chat: its tokens and the logits rows they were chosen from, the card's
// where it read its rows back (Runner.strataTestGreedyRows), nil where neither side read them.
type strataGreedyRun struct {
	name   string
	tokens []tokenizer.TokenID
	rows   [][]float32
}

// TestFlashNextGreedyTokensPartOnlyAtNearTies decodes the round checks' chat Overgo's own way (TestFlashNextDecodeRoundIsStratas's
// "ours") greedily on one held runner, the card choosing each token by its argmax or the host from the rows it reads
// back, over three restores, each of which readies the held decode (readyHeldDecode): under the tier's order the
// card's first request, the host's second and the card's third; with the card's rows read back, the card's first and
// the host's second; under the order before strata-placement-state (OrderTierByRoutes) the same. A held request reads
// its prompt and decodes under one placement and decodes as every other request of its prompt and mode on its load:
// one that moves experts after its prompt read, or parts from another, is a defect. Two decodes that part - by mode at
// one placement, or by order - and read both rows back must part at a near tie: each row's lead over the other's token
// within the logit change the two made to any other token up to there; a wider flip is a defect to reproduce. A load
// that places experts otherwise than the first is reported, never refused. Each request logs the bisect's digests,
// where the experts lay before it, after its prompt read and after it, the card's peak memory and the fallbacks it took.
func TestFlashNextGreedyTokensPartOnlyAtNearTies(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	model, draftFile := roots.ResolveModelPath(strataRoundModel), roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, model, draftFile)
	// TestFlashNextDecodeRoundIsStratas's runner: the experts held where the load and the reservations place them, the
	// PCIe share none, the bench's context.
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{HoldExperts: true, Draft: draftFile, StrataRound: true},
		recipe.ResidencyHybridNative))(t)
	t.Cleanup(func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	})
	none := 0.0
	runner.strataTestShare = &none
	runner.qsaStreamedContext = strataRoundBenchContext
	prompt := testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "Explain how a refrigerator keeps food cold."}},
		modelapi.ChatFormatOptions{AddGenerationPrompt: true},
	))(t)
	const generated = 48
	metrics := func() executor.ExecutionMetrics {
		t.Helper()
		return testcheck.Must(readWorker(runner, func(card cardReading) (executor.ExecutionMetrics, error) {
			return card.cuda.Metrics(t.Context())
		}))(t)
	}
	peak := func() uint64 {
		t.Helper()
		return testcheck.Must(runner.DeviceMemoryStats(t.Context()))(t).PeakBytes
	}
	var first []bool
	// load logs where a load or restore left the experts, how many lie otherwise than the first load left them, and the
	// card's peak memory at it, the held decode's readiness among it.
	load := func(name string) {
		t.Helper()
		memory := testcheck.Must(runner.DeviceMemory(t.Context()))(t)
		places := strataPlacement(runner)
		if first == nil {
			first = places
		}
		moved := 0
		for expert := range min(len(places), len(first)) {
			if places[expert] != first[expert] {
				moved++
			}
		}
		t.Logf("%s, loaded: experts on the card %016x, %d of %d placed otherwise than the first load, peak-device-memory %d, %+v",
			name, strataPlacementDigest(t, runner), moved, len(places), peak(), memory.Experts)
	}
	// restore reloads the card with the checks' settings, which its readiness of the held decode then takes.
	restore := func(name string, settings func()) {
		t.Helper()
		again := testcheck.Must(runner.ReleaseDevice(t.Context()))(t)
		settings()
		testcheck.NoError(t, again(t.Context()))
		load(name)
	}
	// decode decodes the chat greedily, the card choosing each token or the host from the rows it reads back.
	decode := func(name string, card bool) strataGreedyRun {
		t.Helper()
		run := strataGreedyRun{name: name}
		before, placed := metrics(), strataPlacementDigest(t, runner)
		var read uint64
		ids, _, err := runner.Generate(t.Context(), prompt, modelapi.GenerateOptions{
			MaxNewTokens: generated, Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t),
			DeviceGreedy: card, ContinueAfterEOG: true, PlainDecode: true,
			OnPromptEvaluated: func(modelapi.PromptEvaluation) { read = strataPlacementDigest(t, runner) },
			OnToken: func(event modelapi.TokenEvent) error {
				if event.Logits != nil {
					run.rows = append(run.rows, slices.Clone(event.Logits))
				}
				return nil
			},
		})
		testcheck.NoError(t, err)
		after, decoded := metrics(), strataPlacementDigest(t, runner)
		run.tokens = ids
		t.Logf("%s: experts on the card %016x before, %016x after the prompt read, %016x after; peak-device-memory %d; graph update fallbacks %d, graph drops %d, host experts copied ahead %d, residency %s",
			name, placed, read, decoded, peak(), after.GraphUpdateFallbacks-before.GraphUpdateFallbacks,
			after.GraphDrops-before.GraphDrops, after.PrefetchedExperts-before.PrefetchedExperts, runner.RealizedResidency())
		t.Logf("%s, digest ours: tokens %016x, experts on the card %016x", name, strataTokensDigest(t, ids), decoded)
		if read != decoded {
			t.Errorf("%s moved experts after its prompt read: a held request decoded under a placement its prompt was not read under", name)
		}
		if run.rows != nil && len(run.rows) != generated {
			t.Fatalf("%s read back %d rows for its %d tokens", name, len(run.rows), generated)
		}
		return run
	}
	load("the open")
	// Overgo's decoding is the held decode the restores ready.
	restore("the tier's order", func() { runner.strataTestOvergo = true })
	firstCard := decode("the tier's order, the card's first", true)
	secondHost := decode("the tier's order, the host's second", false)
	thirdCard := decode("the tier's order, the card's third", true)
	restore("the tier's order with the card's rows", func() { runner.strataTestGreedyRows = true })
	rowsCard := decode("the tier's order, the card's first with its rows", true)
	rowsHost := decode("the tier's order, the host's second beside the card's rows", false)
	restore("the routes' order with the card's rows", func() { runner.strataTestRouteOrder = true })
	routesCard := decode("the routes' order, the card's first with its rows", true)
	routesHost := decode("the routes' order, the host's second beside the card's rows", false)
	prompted := len(firstCard.tokens) - generated
	// part reports where two decodes part and, where both read their rows back, whether they part at a near tie. A
	// defect named fails the check.
	part := func(x, y strataGreedyRun, defect string) {
		t.Helper()
		at := prompted
		for at < len(x.tokens) && x.tokens[at] == y.tokens[at] {
			at++
		}
		if at == len(x.tokens) {
			t.Logf("%s and %s decode the same %d tokens", x.name, y.name, generated)
			return
		}
		step, theirs, ours := at-prompted, x.tokens[at], y.tokens[at]
		// lead is a row's lead of its own token over the other's, and candidates its tokens down to the other's.
		lead := func(row []float32, own, other tokenizer.TokenID) (float64, []tokenizer.TokenID) {
			var ids []tokenizer.TokenID
			for token, logit := range row {
				if logit >= row[other] {
					ids = append(ids, tokenizer.TokenID(token))
				}
			}
			slices.SortFunc(ids, func(a, b tokenizer.TokenID) int { return cmp.Compare(row[b], row[a]) })
			return float64(row[own]) - float64(row[other]), ids
		}
		for _, side := range []struct {
			run        strataGreedyRun
			own, other tokenizer.TokenID
		}{{x, theirs, ours}, {y, ours, theirs}} {
			if side.run.rows != nil {
				margin, ids := lead(side.run.rows[step], side.own, side.other)
				t.Logf("%s and %s part at generated token %d: %s's row leads %d over %d by %g (candidates %v)",
					x.name, y.name, step, side.run.name, side.own, side.other, margin, ids)
			}
		}
		if defect != "" {
			t.Errorf("%s parts from %s at generated token %d, %d against %d: %s", y.name, x.name, step, ours, theirs, defect)
		}
		if x.rows == nil || y.rows == nil {
			return
		}
		// The largest logit change between the two decodes to any token while they agreed, and at the parting to any
		// token but the two that flip; and the first step whose rows differ at all.
		moved, differs := 0.0, -1
		for index := range step + 1 {
			for token := range x.rows[index] {
				change := math.Abs(float64(x.rows[index][token]) - float64(y.rows[index][token]))
				if math.IsNaN(change) || math.IsInf(change, 0) {
					t.Fatalf("token %d's logit at step %d is %v in %s and %v in %s", token, index, x.rows[index][token], x.name, y.rows[index][token], y.name)
				}
				if change != 0 && differs < 0 {
					differs = index
				}
				if index < step || token != int(ours) && token != int(theirs) {
					moved = max(moved, change)
				}
			}
		}
		xLead, _ := lead(x.rows[step], theirs, ours)
		yLead, _ := lead(y.rows[step], ours, theirs)
		t.Logf("%s and %s: rows first differ at generated token %d; the two leads sum to %g; the decodes moved any other logit up to there by at most %g",
			x.name, y.name, differs, xLead+yLead, moved)
		if xLead+yLead > 2*moved {
			t.Errorf("%s and %s flip wide: their leads sum to %g, more than twice the %g they moved any other logit, a defect to reproduce",
				x.name, y.name, xLead+yLead, moved)
		}
	}
	part(firstCard, thirdCard, "a held runner's two requests of one prompt chose otherwise on the card")
	part(secondHost, thirdCard, "")
	part(firstCard, rowsCard, "")
	part(rowsHost, rowsCard, "")
	part(rowsCard, routesCard, "")
	part(rowsHost, routesHost, "")
}
