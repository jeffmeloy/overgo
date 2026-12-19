//go:build modeltest

package inference

import (
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestQwen2CachedReadsMatchTheFullForward holds the real backend's cached and projected reads to its full forward on
// one load of real weights, which the three checks had each opened again:
//   - incremental: a cache saved after one token and loaded again reads on to the full forward's last row
//   - embedding override: a token's row put in place of another's reads as the prompt naming it, and its cache reads on
//   - projected prompt: a projected prompt generates greedily on the device what the prompt naming that token does
//
// The cache's accounting, its shifts and prompt reuse are held on the hermetic host runner
// (TestCacheResumesFromItsStateAndShiftsPastTheContext, TestPromptCacheReuseAfterDecodeTokensHost).
func TestQwen2CachedReadsMatchTheFullForward(t *testing.T) {
	runner := testcheck.Must(openFixtureRunner(t, modeltest.GGUF(t, "qwen2"), 0))(t)
	defer runner.Close()
	t.Run("incremental", func(t *testing.T) { assertIncrementalCacheMatchesFullForward(t, runner) })
	t.Run("embedding override", func(t *testing.T) { assertEmbeddingOverrideMatchesTokenLookup(t, runner) })
	t.Run("projected prompt", func(t *testing.T) { assertProjectedPromptDecodesOnTheDeviceCache(t, runner) })
}

// assertIncrementalCacheMatchesFullForward: a cache saved after one token and loaded again reads on to the full
// forward's last row.
func assertIncrementalCacheMatchesFullForward(t *testing.T, runner *Runner) {
	ctx := t.Context()
	full := testcheck.Must(runner.Forward(ctx, []tokenizer.TokenID{9707, 27}))(t)
	_, cache, err := runner.ForwardCached(ctx, []tokenizer.TokenID{9707}, nil)
	testcheck.NoError(t, err)
	state := testcheck.Must(runner.SaveCache(cache))(t)
	cache = testcheck.Must(runner.LoadCache(state))(t)
	incremental, cache, err := runner.ForwardCached(ctx, []tokenizer.TokenID{27}, cache)
	testcheck.NoError(t, err)
	if cache.Tokens != 2 {
		t.Fatalf("cache token count = %d, want 2", cache.Tokens)
	}
	width := int(full.Shape.Dims[0])
	assertMaximumDifference(t, "incremental/full", incremental.Data, full.Data[len(full.Data)-width:], 5e-4)
}

func TestPreloadedCachedLayerInputsMatchFullExtraction(t *testing.T) {
	runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.GGUF(t, "qwen2"), OpenOptions{
		DeviceOrdinal: 0,
	}))(t)
	defer runner.Close()
	layers := []int32{0, int32(len(runner.weights.Layers) / 2), int32(len(runner.weights.Layers) - 1)}
	tokens := []tokenizer.TokenID{9707, 27}
	ctx := t.Context()
	full := testcheck.Must(runner.ExtractLayerInputs(ctx, tokens, layers))(t)
	_, cache, first, err := heldForTest(runner).forwardCachedExtractLayerInputsHeld(ctx, tokens[:1], nil, layers, modelapi.ProjectedInputs{})
	testcheck.NoError(t, err)
	_, _, second, err := heldForTest(runner).forwardCachedExtractLayerInputsHeld(ctx, tokens[1:], cache, layers, modelapi.ProjectedInputs{})
	testcheck.NoError(t, err)
	width := int(full.Shape.Dims[0])
	assertMaximumDifference(t, "prefix layer inputs", first.Data, full.Data[:width], 1e-2)
	assertMaximumDifference(t, "incremental layer inputs", second.Data, full.Data[width:], 1e-2)
}

func assertMaximumDifference(t *testing.T, label string, got, want []float32, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length = %d, want %d", label, len(got), len(want))
	}
	var maximum float64
	for index := range got {
		maximum = max(maximum, math.Abs(float64(got[index]-want[index])))
	}
	if maximum > tolerance {
		t.Fatalf("%s max absolute difference = %g, want <= %g", label, maximum, tolerance)
	}
	t.Logf("%s max absolute difference = %g", label, maximum)
}

// assertEmbeddingOverrideMatchesTokenLookup: a token's row put in place of another's reads as the prompt naming that
// token, and the cache it leaves reads on.
func assertEmbeddingOverrideMatchesTokenLookup(t *testing.T, runner *Runner) {
	ctx := t.Context()
	replacement := testcheck.Must(heldForTest(runner).gatherTensor(ctx, runner.weights.TokenEmbedding, []uint32{27}))(t)
	want := testcheck.Must(runner.Forward(ctx, []tokenizer.TokenID{9707, 27}))(t)
	got, cache, err := forwardProjected(
		t,
		runner,
		[]tokenizer.TokenID{9707, 9707},
		modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 1, Embedding: append([]float32(nil), replacement.Data...)}}},
	)
	testcheck.NoError(t, err)
	if cache.Tokens != 2 || cache.Position != 2 {
		t.Fatalf("override cache count/position = %d/%d, want 2/2", cache.Tokens, cache.Position)
	}
	if len(got.Data) != len(want.Data) {
		t.Fatalf("override output length = %d, want %d", len(got.Data), len(want.Data))
	}
	for index := range want.Data {
		if difference := math.Abs(float64(got.Data[index] - want.Data[index])); difference > 5e-4 {
			t.Fatalf("override output[%d] delta = %g", index, difference)
		}
	}
	_, cache, err = runner.ForwardCached(ctx, []tokenizer.TokenID{18}, cache)
	testcheck.NoError(t, err)
	if cache.Tokens != 3 || cache.Position != 3 {
		t.Fatalf("continued cache count/position = %d/%d, want 3/3", cache.Tokens, cache.Position)
	}
}

// assertProjectedPromptDecodesOnTheDeviceCache holds a projected prompt to the path a text prompt takes: with a
// token's row put in place of another's, in the middle of the prompt or at its last token, the prompt generates
// greedily what the prompt naming that token does, read and decoded on the device, each token the device's selection
// with no logits sent to the host.
func assertProjectedPromptDecodesOnTheDeviceCache(t *testing.T, runner *Runner) {
	if !runner.persistentDeviceCache() {
		t.Fatal("the fixture keeps no device cache, so nothing here decodes on the device")
	}
	ctx := t.Context()
	replacement := testcheck.Must(heldForTest(runner).gatherTensor(ctx, runner.weights.TokenEmbedding, []uint32{27}))(t)
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	generate := func(prompt []tokenizer.TokenID, inputs *modelapi.ProjectedInputs) (generated []tokenizer.TokenID, logits bool) {
		t.Helper()
		_, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{
			MaxNewTokens: 8, Sampler: greedy, PromptTokenIDs: prompt, ProjectedInputs: inputs, DeviceGreedy: true,
			OnToken: func(event modelapi.TokenEvent) error {
				generated, logits = append(generated, event.ID), logits || len(event.Logits) > 0
				return nil
			},
		})
		testcheck.NoError(t, err)
		return generated, logits
	}
	row := func(index uint32) *modelapi.ProjectedInputs {
		return &modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: index, Embedding: slices.Clone(replacement.Data)}}}
	}
	named, _ := generate([]tokenizer.TokenID{9707, 27, 18, 13}, nil)
	projected, logits := generate([]tokenizer.TokenID{9707, 9707, 18, 13}, row(1))
	if !slices.Equal(projected, named) || logits {
		t.Fatalf("a projected row generates %v, sending logits to the host %t; want %v, the device selecting each", projected, logits, named)
	}
	last, logits := generate([]tokenizer.TokenID{9707, 18, 13, 9707}, row(3))
	if want, _ := generate([]tokenizer.TokenID{9707, 18, 13, 27}, nil); len(last) == 0 || logits || !slices.Equal(last, want) {
		t.Fatalf("a projected last token generates %v, sending logits to the host %t; want %v, the device selecting each", last, logits, want)
	}
}

func TestNativeQ8DeviceContextShift(t *testing.T) {
	runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.GGUF(t, "qwen2"), OpenOptions{
		DeviceOrdinal: 0,
	}))(t)
	defer runner.Close()
	runner.spec.ContextLength = 2
	sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	before := testcheck.Must(runner.DeviceExecutionStats())(t)
	ids, text, err := runner.Generate(t.Context(), "Hello", modelapi.GenerateOptions{
		MaxNewTokens: 3,
		Sampler:      sampler,
		ContextShift: true,
	})
	testcheck.NoError(t, err)
	after := testcheck.Must(runner.DeviceExecutionStats())(t)
	hostSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	hostIDs, hostText, err := runner.Generate(t.Context(), "Hello", modelapi.GenerateOptions{
		MaxNewTokens: 3,
		Sampler:      hostSampler,
		ContextShift: true,
		CachePrompt:  true,
	})
	testcheck.NoError(t, err)
	if !slices.Equal(ids, hostIDs) ||
		text != hostText ||
		after.StreamSynchronizations-before.StreamSynchronizations != 3 {
		t.Fatalf(
			"shifted device/host generation = %v %q / %v %q stats=%+v/%+v",
			ids,
			text,
			hostIDs,
			hostText,
			before,
			after,
		)
	}
	cachedShiftSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	beforeCachedShift := testcheck.Must(runner.DeviceExecutionStats())(t)
	_, _, err = runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   2,
		Sampler:        cachedShiftSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707, 27},
		ContextShift:   true,
		CachePrompt:    true,
	})
	testcheck.NoError(t, err)
	afterCachedShift := testcheck.Must(runner.DeviceExecutionStats())(t)
	if afterCachedShift.DeviceToDeviceCopies <=
		beforeCachedShift.DeviceToDeviceCopies {
		t.Fatalf(
			"shared prompt context shift performed no preserving device copy: %+v/%+v",
			beforeCachedShift,
			afterCachedShift,
		)
	}
	reuseSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	var cachedShiftEvaluation modelapi.PromptEvaluation
	_, _, err = runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   1,
		Sampler:        reuseSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707, 27},
		CachePrompt:    true,
		MinCacheReuse:  2,
		OnPromptEvaluated: func(evaluation modelapi.PromptEvaluation) {
			cachedShiftEvaluation = evaluation
		},
	})
	testcheck.NoError(t, err)
	if cachedShiftEvaluation.Cached != 2 {
		t.Fatalf("preserved device prompt cached %d tokens, want 2",
			cachedShiftEvaluation.Cached)
	}

	runner.spec.ContextLength = 5
	keepSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	beforeKeep := testcheck.Must(runner.DeviceExecutionStats())(t)
	keptIDs, _, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   6,
		Sampler:        keepSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707},
		ContextShift:   true,
		KeepTokens:     1,
	})
	testcheck.NoError(t, err)
	if len(keptIDs) != 7 {
		t.Fatalf("prefix-preserving context shift returned %d IDs, want 7",
			len(keptIDs))
	}
	afterKeep := testcheck.Must(runner.DeviceExecutionStats())(t)
	if afterKeep.DeviceToDeviceCopies <= beforeKeep.DeviceToDeviceCopies {
		t.Fatalf(
			"prefix-preserving context shift performed no device copies: %+v/%+v",
			beforeKeep,
			afterKeep,
		)
	}

	runner.spec.ContextLength = 16
	firstCacheSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	_, _, err = runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   1,
		Sampler:        firstCacheSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707, 27, 358},
		CachePrompt:    true,
	})
	testcheck.NoError(t, err)
	divergentSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	var divergentEvaluation modelapi.PromptEvaluation
	divergentIDs, _, err := runner.Generate(
		t.Context(),
		"",
		modelapi.GenerateOptions{
			MaxNewTokens:   1,
			Sampler:        divergentSampler,
			PromptTokenIDs: []tokenizer.TokenID{9707, 27, 18},
			CachePrompt:    true,
			MinCacheReuse:  2,
			OnPromptEvaluated: func(evaluation modelapi.PromptEvaluation) {
				divergentEvaluation = evaluation
			},
		},
	)
	testcheck.NoError(t, err)
	fullSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	fullIDs, _, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   1,
		Sampler:        fullSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707, 27, 18},
	})
	testcheck.NoError(t, err)
	if divergentEvaluation.Cached != 2 ||
		divergentIDs[len(divergentIDs)-1] != fullIDs[len(fullIDs)-1] {
		t.Fatalf(
			"divergent device prompt reuse = %+v token %d, full token %d",
			divergentEvaluation,
			divergentIDs[len(divergentIDs)-1],
			fullIDs[len(fullIDs)-1],
		)
	}

	runner.promptCacheCapacity = 2
	for _, prompt := range [][]tokenizer.TokenID{
		{9707, 27, 358},
		{9707, 18, 358},
	} {
		entrySampler, samplerErr := sampling.New(sampling.Config{})
		if samplerErr != nil {
			t.Fatal(samplerErr)
		}
		if _, _, generationErr := runner.Generate(
			t.Context(),
			"",
			modelapi.GenerateOptions{
				MaxNewTokens:   1,
				Sampler:        entrySampler,
				PromptTokenIDs: prompt,
				CachePrompt:    true,
				MinCacheReuse:  3,
			},
		); generationErr != nil {
			t.Fatal(generationErr)
		}
	}
	multiReuseSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	var multiEvaluation modelapi.PromptEvaluation
	_, _, err = runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		MaxNewTokens:   1,
		Sampler:        multiReuseSampler,
		PromptTokenIDs: []tokenizer.TokenID{9707, 27, 358},
		CachePrompt:    true,
		MinCacheReuse:  3,
		OnPromptEvaluated: func(evaluation modelapi.PromptEvaluation) {
			multiEvaluation = evaluation
		},
	})
	testcheck.NoError(t, err)
	if multiEvaluation.Cached != 3 || len(heldForTest(runner).promptCaches) != 2 {
		t.Fatalf("multi-entry prompt reuse = %+v entries=%d, want 3/2",
			multiEvaluation, len(heldForTest(runner).promptCaches))
	}
}

func TestNativeQwen35HybridMatchesOracleAndResumes(t *testing.T) {
	runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.Directory(t, qwen35Fixture), OpenOptions{
		DeviceOrdinal: 0,
	}))(t)
	defer runner.Close()

	ctx := t.Context()
	firstSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	resumedIDs, text := resumeGeneration(t, runner, "Hello", firstSampler)
	wantIDs := []tokenizer.TokenID{9419, 11, 353, 1044}
	if !slices.Equal(resumedIDs, wantIDs) || text != "Hello, I am" {
		t.Fatalf(
			"Qwen3.5 resumed generation = %v %q, want %v %q",
			resumedIDs,
			text,
			wantIDs,
			"Hello, I am",
		)
	}
	gbnf := testcheck.Must(runner.CompileGBNF(`
root ::= "{" ws "\"ok\"" ws ":" ws boolean ws "}"
boolean ::= "true" | "false"
ws ::= [ \t\n\r]*
`, "root"))(t)
	gbnfSampler := testcheck.Must(sampling.New(sampling.Config{GBNF: gbnf}))(t)
	gbnfIDs, gbnfText, err := runner.Generate(
		ctx,
		"Return a boolean object:",
		modelapi.GenerateOptions{MaxNewTokens: 32, Sampler: gbnfSampler},
	)
	testcheck.NoError(t, err)
	wantGBNFIDs := []tokenizer.TokenID{
		5423, 264, 2623, 1576, 25, 4754, 547, 763, 1802, 92, 248046,
	}
	if !slices.Equal(gbnfIDs, wantGBNFIDs) ||
		gbnfText != `Return a boolean object:{"ok":true}` {
		t.Fatalf(
			"Qwen3.5 GBNF generation = %v %q, want %v %q",
			gbnfIDs,
			gbnfText,
			wantGBNFIDs,
			`Return a boolean object:{"ok":true}`,
		)
	}
	tokenGBNF := testcheck.Must(runner.CompileGBNF(
		`root ::= <|im_start|>`,
		"root",
	))(t)
	tokenSampler := testcheck.Must(sampling.New(sampling.Config{GBNF: tokenGBNF}))(t)
	tokenIDs, tokenText, err := runner.Generate(
		ctx,
		"Hello",
		modelapi.GenerateOptions{MaxNewTokens: 4, Sampler: tokenSampler},
	)
	testcheck.NoError(t, err)
	wantTokenIDs := []tokenizer.TokenID{9419, 248045, 248046}
	if !slices.Equal(tokenIDs, wantTokenIDs) || tokenText != "Hello" {
		t.Fatalf(
			"Qwen3.5 named-token GBNF = %v %q, want %v %q",
			tokenIDs,
			tokenText,
			wantTokenIDs,
			"Hello",
		)
	}
	lazyGBNF := testcheck.Must(runner.CompileLazyGBNF(
		`root ::= "," " I am"`,
		"root",
		[]string{`(,)`},
		nil,
	))(t)
	lazySampler := testcheck.Must(sampling.New(sampling.Config{GBNF: lazyGBNF}))(t)
	lazyIDs, lazyText, err := runner.Generate(
		ctx,
		"Hello",
		modelapi.GenerateOptions{MaxNewTokens: 8, Sampler: lazySampler},
	)
	testcheck.NoError(t, err)
	wantLazyIDs := []tokenizer.TokenID{9419, 11, 353, 1044, 248046}
	if !slices.Equal(lazyIDs, wantLazyIDs) || lazyText != "Hello, I am" {
		t.Fatalf(
			"Qwen3.5 lazy GBNF = %v %q, want %v %q",
			lazyIDs,
			lazyText,
			wantLazyIDs,
			"Hello, I am",
		)
	}
	perplexity := testcheck.Must(runner.PerplexityWithOptions(
		ctx,
		strings.Repeat("Hello world. ", 40),
		PerplexityOptions{ContextSize: 32},
	))(t)
	const oraclePerplexity = 1.0785
	if math.Abs(perplexity.Perplexity-oraclePerplexity) > 0.002 {
		t.Fatalf(
			"Qwen3.5 perplexity = %.7f, want oracle %.7f +/- 0.002",
			perplexity.Perplexity,
			oraclePerplexity,
		)
	}
}

func TestNativeQwen35FusedContinuousBatch(t *testing.T) {
	runner, err := openNativeFixtureRunner(t, modeltest.GGUF(t, "qwen35"), OpenOptions{
		DeviceOrdinal: 0,
	})
	testcheck.NoError(t, err)
	defer runner.Close()
	ids := testcheck.Must(runner.TokenizeText("Hello", true, true))(t)
	batch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 2, Device: true,
	}))(t)
	defer batch.Close(t.Context())
	outputs := testcheck.Must(batch.Step(t.Context(), []SequenceBatchInput{
		{ID: 10, Tokens: ids}, {ID: 20, Tokens: ids},
	}))(t)
	if len(outputs) != 2 || !slices.Equal(outputs[0].Logits, outputs[1].Logits) {
		t.Fatal("fused identical branches diverged")
	}
	next := tokenizer.TokenID(0)
	for index := 1; index < len(outputs[0].Logits); index++ {
		if outputs[0].Logits[index] > outputs[0].Logits[next] {
			next = tokenizer.TokenID(index)
		}
	}
	alternate := next + 1
	if int(alternate) >= len(outputs[0].Logits) {
		alternate = next - 1
	}
	greedyBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 2, Device: true,
	}))(t)
	defer greedyBatch.Close(t.Context())
	selected := testcheck.Must(greedyBatch.StepGreedy(t.Context(), []SequenceBatchInput{
		{ID: 30, Tokens: ids}, {ID: 40, Tokens: ids},
	}))(t)
	if len(selected) != 2 || selected[0].Token != next || selected[1].Token != next {
		t.Fatalf("device selections = %+v, want token %d", selected, next)
	}
	selected, err = greedyBatch.StepGreedy(t.Context(), []SequenceBatchInput{
		{ID: 30, Tokens: []tokenizer.TokenID{selected[0].Token}},
		{ID: 40, Tokens: []tokenizer.TokenID{selected[1].Token}},
	})
	if err != nil || len(selected) != 2 || selected[0].Token != selected[1].Token {
		t.Fatalf("device feedback selections = %+v, error %v", selected, err)
	}
	sessionBatch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
		MaxSequences: 1, Device: true,
	}))(t)
	defer sessionBatch.Close(t.Context())
	sessionOutput := testcheck.Must(sessionBatch.StepGreedy(t.Context(), []SequenceBatchInput{{
		ID: 50, Tokens: ids,
	}}))(t)
	// The session is rebuilt each time the sequence outgrows its cache's capacity and replayed between, so the sequence
	// decodes past its first capacity, whichever storage the runner keeps: an int8 cell page holds 64 tokens.
	var session *deviceDecodeSession
	for step := 0; session == nil || session.rebuilds < 2 && step <= tensor.CellPageCells; step++ {
		sessionOutput = testcheck.Must(sessionBatch.StepGreedy(t.Context(), []SequenceBatchInput{{
			ID: 50, Tokens: []tokenizer.TokenID{sessionOutput[0].Token},
		}}))(t)
		sessionBatch.mu.Lock()
		session = sessionBatch.sequences[50].device.session
		sessionBatch.mu.Unlock()
	}
	if session == nil || session.rebuilds < 2 || session.replays < 1 ||
		session.program.identity.capacity < 8 {
		t.Fatalf("parameterized decode session = %+v", session)
	}
	outputs = testcheck.Must(batch.Step(t.Context(), []SequenceBatchInput{
		{ID: 10, Tokens: []tokenizer.TokenID{next}},
		{ID: 20, Tokens: []tokenizer.TokenID{alternate}},
	}))(t)
	singles := make([]*ContinuousBatch, 2)
	for index := range singles {
		singles[index] = testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{
			MaxSequences: 1, Device: true,
		}))(t)
		defer singles[index].Close(t.Context())
		if _, err = singles[index].Step(t.Context(), []SequenceBatchInput{{
			ID: SequenceID(index + 1), Tokens: ids,
		}}); err != nil {
			t.Fatal(err)
		}
	}
	const packedLogitTolerance = 1e-4
	for index, token := range []tokenizer.TokenID{next, alternate} {
		single, singleErr := singles[index].Step(t.Context(), []SequenceBatchInput{{
			ID: SequenceID(index + 1), Tokens: []tokenizer.TokenID{token},
		}})
		if singleErr != nil {
			t.Fatal(singleErr)
		}
		if len(single) != 1 || len(single[0].Logits) != len(outputs[index].Logits) {
			t.Fatal("packed and singleton logit shapes differ")
		}
		for logit := range single[0].Logits {
			if math.Abs(float64(single[0].Logits[logit]-outputs[index].Logits[logit])) > packedLogitTolerance {
				t.Fatalf("packed sequence %d logit %d differs from singleton", index, logit)
			}
		}
	}
	testcheck.NoError(t, batch.Remove(t.Context(), 10))
	states := batch.Snapshot()
	if len(states) != 1 || states[0].ID != 20 {
		t.Fatalf("post-remove states = %+v", states)
	}
}

func TestNativeQ1BonsaiMatchesPinnedOracle(t *testing.T) {
	runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.Directory(t, bonsaiFixture), OpenOptions{
		DeviceOrdinal: 0,
	}))(t)
	defer runner.Close()
	if heldForTest(runner).rawWeights == nil {
		t.Fatal("Bonsai Q1_0 weights did not use native device storage")
	}
	ids, text, err := runner.Generate(t.Context(), "Hello", modelapi.GenerateOptions{MaxNewTokens: 2})
	testcheck.NoError(t, err)
	wantIDs := []tokenizer.TokenID{9419, 11, 353}
	if !slices.Equal(ids, wantIDs) || text != "Hello, I" {
		t.Fatalf(
			"Bonsai Q1_0 generation = %v %q, want %v %q",
			ids,
			text,
			wantIDs,
			"Hello, I",
		)
	}
}

// resumeGeneration generates one token with the prompt cache kept, then
// continues from the returned ids for two more: the continuation must
// recompute only the pending token.
func resumeGeneration(t *testing.T, runner *Runner, prompt string, sampler *sampling.Sampler) ([]tokenizer.TokenID, string) {
	t.Helper()
	first, _, err := runner.Generate(t.Context(), prompt, modelapi.GenerateOptions{MaxNewTokens: 1, Sampler: sampler, CachePrompt: true})
	testcheck.NoError(t, err)
	resumedSampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	var evaluation modelapi.PromptEvaluation
	resumed, text, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		PromptTokenIDs: first, MaxNewTokens: 2, Sampler: resumedSampler, CachePrompt: true,
		OnPromptEvaluated: func(value modelapi.PromptEvaluation) { evaluation = value },
	})
	testcheck.NoError(t, err)
	if evaluation.Cached != len(first)-1 {
		t.Fatalf("resumed generation re-evaluated its context: %+v of %d tokens", evaluation, len(first))
	}
	return resumed, text
}
