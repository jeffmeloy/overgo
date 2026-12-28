//go:build cudatest

package inference

import (
	"slices"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestDraftSourcesShareOneSourceType feeds the NextN verifier the same kind of scripted source as the Strata round.
// Keep a whole chain, reject the first draft, then reject the middle draft. Each correction must seed the next
// window at the plain continuation, including the final short window.
func TestDraftSourcesShareOneSourceType(t *testing.T) {
	runner := testcheck.Must(openF32FixtureRunner(t, writeHermeticQwen35GGUF(t), OpenOptions{}))(t)
	defer runner.Close()
	options := modelapi.GenerateOptions{
		MaxNewTokens: 12, PromptTokenIDs: []tokenizer.TokenID{1, 4, 5}, ContinueAfterEOG: true,
		Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t), DeviceGreedy: true, PlainDecode: true,
	}
	plain, text, err := runner.Generate(t.Context(), "", options)
	testcheck.NoError(t, err)
	if len(plain) != len(options.PromptTokenIDs)+options.MaxNewTokens {
		t.Fatalf("plain decoding ended early at %v", plain)
	}

	type span struct{ offered, accepted int }
	want := []span{{3, 3}, {3, 0}, {3, 1}, {2, 2}}
	calls := 0
	runner.strataTestDrafts = func(ids []tokenizer.TokenID, count int) []tokenizer.TokenID {
		if calls >= len(want) || count != want[calls].offered || len(ids)+count >= len(plain) || !slices.Equal(ids, plain[:len(ids)]) {
			t.Fatalf("window %d requested %d drafts after %v, plain decoding gave %v", calls, count, ids, plain)
		}
		drafts := slices.Clone(plain[len(ids) : len(ids)+count])
		if wrong := want[calls].accepted; wrong < count {
			drafts[wrong] ^= 1
		}
		calls++
		return drafts
	}
	var spans []span
	options.PlainDecode, options.SpeculativeDecode = false, true
	options.OnDraftSpan = func(offered, accepted int) { spans = append(spans, span{offered, accepted}) }
	got, decoded, err := runner.Generate(t.Context(), "", options)
	testcheck.NoError(t, err)
	if calls != len(want) || !slices.Equal(spans, want) {
		t.Fatalf("%d source calls, verified %+v, want %+v", calls, spans, want)
	}
	if !slices.Equal(got, plain) || decoded != text {
		t.Fatalf("scripted drafts gave %v %q, plain decoding gave %v %q", got, decoded, plain, text)
	}
}

// TestNextNMTPDeviceSpeculationLossless proves the composed speculative
// loop on the hermetic hybrid: greedy generation with NextN MTP speculation
// emits token-for-token and byte-for-byte what plain greedy device decode
// emits, by default and, once the layer's drafts are refused, by request -
// speculation changes throughput, never output.
func TestNextNMTPDeviceSpeculationLossless(t *testing.T) {
	// Serial: device fixtures share the one card.
	runner := testcheck.Must(openF32FixtureRunner(t, writeHermeticQwen35GGUF(t), OpenOptions{}))(t)
	defer runner.Close()
	if !runner.SpeculatesByDefault() {
		t.Fatal("the model's own next-token layer does not speculate by default")
	}
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	drafted := 0
	byDefault := modelapi.GenerateOptions{
		MaxNewTokens: 8, Sampler: greedy, DeviceGreedy: true, PromptTokenIDs: []tokenizer.TokenID{1, 4, 5},
		OnDraftSpan: func(drafts, _ int) { drafted += drafts },
	}
	if runner.deviceSpeculationReady(byDefault) {
		t.Fatal("a request that does not ask to speculate is admitted before Generate defaults it")
	}
	speculated, speculatedText, err := runner.Generate(t.Context(), "", byDefault)
	testcheck.NoError(t, err)
	if drafted == 0 {
		t.Fatal("a request that says nothing drafted no token")
	}

	// The oracle: the same generation decoded plainly.
	plainOptions := byDefault
	plainOptions.PlainDecode, plainOptions.OnDraftSpan = true, nil
	plain, plainText, err := runner.Generate(t.Context(), "", plainOptions)
	testcheck.NoError(t, err)
	if !slices.Equal(speculated, plain) || speculatedText != plainText {
		t.Fatalf("the default request emits %v %q, the plain one %v %q", speculated, speculatedText, plain, plainText)
	}

	// A refused layer no longer speculates by default, and a request that asks to still does.
	runner.ownDraftsRefused.Store(true)
	if runner.SpeculatesByDefault() {
		t.Fatal("a refused layer still speculates by default")
	}
	requested := byDefault
	requested.SpeculativeDecode = true
	if !runner.deviceSpeculationReady(requested) {
		t.Fatal("hybrid fixture does not admit NextN device speculation")
	}
	drafted = 0
	speculated, speculatedText, err = runner.Generate(t.Context(), "", requested)
	testcheck.NoError(t, err)
	if drafted == 0 {
		t.Fatal("a request that asked to speculate past the refusal drafted no token")
	}
	if !slices.Equal(speculated, plain) || speculatedText != plainText {
		t.Fatalf("the requested speculation emits %v %q, the plain one %v %q", speculated, speculatedText, plain, plainText)
	}
}
