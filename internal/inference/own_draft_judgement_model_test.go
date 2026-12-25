//go:build modeltest

package inference

import (
	"slices"
	"testing"

	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestAServedModelDraftsOnlyWhereDraftingIsFaster: a runner opened as a served model is (OpenOptions.JudgeOwnDrafts)
// times a plain and a drafted decoding through its model's own next-token layer at open, and drafts by default only
// where drafting is faster. Qwen3.5-4B, whose four-token verify costs about two plain steps, decodes plainly, and a
// request that asks to speculate still drafts, the plain decode's tokens; Qwen3.8-27B, whose window costs about a plain
// step, drafts by default.
func TestAServedModelDraftsOnlyWhereDraftingIsFaster(t *testing.T) {
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	for _, test := range []struct {
		name   string
		drafts bool
	}{
		{"Qwen3.5-4B", false},
		{"Qwen3.8-27B-UD-Q6_K/Qwen3.8-27B-UD-Q6_K.gguf", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			runner := testcheck.Must(openNativeFixtureRunner(t, modeltest.Directory(t, test.name), OpenOptions{JudgeOwnDrafts: true}))(t)
			defer runner.Close()
			if runner.SpeculatesByDefault() != test.drafts {
				t.Fatalf("judged at open, %s drafts by default %t, want %t", test.name, runner.SpeculatesByDefault(), test.drafts)
			}
			drafted := 0
			asked := modelapi.GenerateOptions{
				MaxNewTokens: 32, Sampler: greedy, DeviceGreedy: true, SpeculativeDecode: true,
				OnDraftSpan: func(drafts, _ int) { drafted += drafts },
			}
			const prompt = "Explain, step by step, why the sum of the first n odd numbers is n squared."
			speculated, _, err := runner.Generate(t.Context(), prompt, asked)
			testcheck.NoError(t, err)
			plain := asked
			plain.SpeculativeDecode, plain.PlainDecode, plain.OnDraftSpan = false, true, nil
			decoded, _, err := runner.Generate(t.Context(), prompt, plain)
			testcheck.NoError(t, err)
			if drafted == 0 || !slices.Equal(speculated, decoded) {
				t.Fatalf("a request that asks to speculate drafted %d tokens and emits %v, the plain decode %v", drafted, speculated, decoded)
			}
		})
	}
}

// TestAJudgedRefusalHoldsWhatARecordedRefusalHolds: a model holds the same card memory, at the same recorded maximum,
// after an open that judged its drafting as after one given the recorded verdict, as a served open reaches either
// (modelcli's judgeServedDrafts), and the same again after the same 4096-token request (draft-probe-release), for
// Qwen3.5-4B, whose drafting a judgement refuses, and Qwen3.8-27B, whose drafting it keeps. Qwen3.5-4B's drafted
// probe's speculation, about 149 MB in 9 allocations, had stayed for the judged runner's life, its request's peak
// 9905024640 bytes against 9762234880; Qwen3.8-27B's judged open had kept its plain probe's maximum, a peak of
// 23011299008 bytes after the open against 22742863552 for an open given the verdict (SQA-1022). Each pair of runners
// decodes the request in its served mode, to the same tokens.
func TestAJudgedRefusalHoldsWhatARecordedRefusalHolds(t *testing.T) {
	prompt := make([]tokenizer.TokenID, 4096)
	for index := range prompt {
		prompt[index] = tokenizer.TokenID(1000 + index%5000)
	}
	type reading struct {
		opened, served devicestats.MemoryStats
		capacity       uint64
		decoded        []tokenizer.TokenID
	}
	for _, test := range []struct {
		name    string
		refused bool
	}{
		{"Qwen3.5-4B", true},
		{"Qwen3.8-27B-UD-Q6_K/Qwen3.8-27B-UD-Q6_K.gguf", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			directory := modeltest.Directory(t, test.name)
			read := func(recorded *bool) reading {
				t.Helper()
				ctx := t.Context()
				runner := testcheck.Must(openNativeFixtureRunner(t, directory, OpenOptions{}))(t)
				defer func() { testcheck.NoError(t, runner.Close()) }()
				refused, judged, err := runner.JudgeOwnDrafts(ctx, recorded)
				testcheck.NoError(t, err)
				drafts := !test.refused
				if refused != test.refused || judged != (recorded == nil) || runner.SpeculatesByDefault() != drafts || heldForTest(runner).speculating != drafts {
					t.Fatalf("%s's verdict (recorded %v): refused %t, judged %t, drafts by default %t, speculating %t; want refused %t",
						test.name, recorded, refused, judged, runner.SpeculatesByDefault(), heldForTest(runner).speculating, test.refused)
				}
				var held reading
				held.opened = testcheck.Must(runner.DeviceMemoryStats())(t)
				held.capacity = testcheck.Must(heldForTest(runner).cuda.Metrics(ctx))(t).GraphCacheCapacity
				greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
				ids, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{MaxNewTokens: 8, Sampler: greedy, DeviceGreedy: true, PromptTokenIDs: prompt})
				testcheck.NoError(t, err)
				held.decoded = ids[len(prompt):]
				held.served = testcheck.Must(runner.DeviceMemoryStats())(t)
				return held
			}
			judged := read(nil)
			verdict := test.refused
			recorded := read(&verdict)
			t.Logf("judged: %d bytes in %d allocations at a peak of %d after the open, %d at %d after the request; recorded: %d in %d at %d, %d at %d",
				judged.opened.CurrentBytes, judged.opened.Allocations, judged.opened.PeakBytes, judged.served.CurrentBytes, judged.served.PeakBytes,
				recorded.opened.CurrentBytes, recorded.opened.Allocations, recorded.opened.PeakBytes, recorded.served.CurrentBytes, recorded.served.PeakBytes)
			for _, compared := range []struct {
				when             string
				judged, recorded devicestats.MemoryStats
			}{{"open", judged.opened, recorded.opened}, {"request", judged.served, recorded.served}} {
				if compared.judged.CurrentBytes != compared.recorded.CurrentBytes || compared.judged.Allocations != compared.recorded.Allocations ||
					compared.judged.PeakBytes != compared.recorded.PeakBytes {
					t.Errorf("after the %s, the judged verdict holds %d bytes in %d allocations at a peak of %d, the recorded one %d in %d at %d", compared.when,
						compared.judged.CurrentBytes, compared.judged.Allocations, compared.judged.PeakBytes,
						compared.recorded.CurrentBytes, compared.recorded.Allocations, compared.recorded.PeakBytes)
				}
			}
			if judged.capacity != recorded.capacity {
				t.Errorf("the judged verdict's executor keeps %d captured graphs, the recorded one's %d", judged.capacity, recorded.capacity)
			}
			if !slices.Equal(judged.decoded, recorded.decoded) {
				t.Errorf("the judged verdict decoded %v, the recorded one %v", judged.decoded, recorded.decoded)
			}
		})
	}
}
