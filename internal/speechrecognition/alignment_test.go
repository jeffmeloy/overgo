package speechrecognition

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
)

func testAlignmentLease(t *testing.T, store *overgodb.Store, base recipe.Definition, wave []byte, source recipecontract.AudioReference, policy dataset.AudioInspectionPolicy, binding recipecontract.SpeechRunBinding) {
	t.Helper()
	profile := testcheck.Must(NewAlignmentProfile(AlignmentProfile{FrameMapping: "pooled-hop-cells", WordMapping: "whitespace-token-spans", BlankBoundary: "excluded", Confidence: "geometric-mean-target-probability"}))(t)
	batch := testcheck.Must(profile.Batch("fixture/alignment/profile"))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.AlignmentDefinition(base, profile.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), store, "fixture/alignment/recipe", definition); err != nil {
		t.Fatal(err)
	}
	condition := testcheck.Must(artifact.JSONContent(recipecontract.TranscriptionContract(), recipecontract.Transcription{Source: source, Text: "b", Language: "en"}))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "fixture/alignment/condition", Contents: []artifact.Content{condition}}); err != nil {
		t.Fatal(err)
	}
	session := testcheck.Must(LoadSession(t.Context(), store, definition.ID, 1<<20))(t)
	defer session.Close()
	lease := testcheck.Must(session.Lease(t.Context()))(t)
	defer lease.Release()
	request := speechactivity.AlignmentRequest{Transcription: condition.Descriptor.ID, Span: recipecontract.SampleSpan{Start: 16, End: 112}}
	origin := dataset.AudioPayloadOrigin{Container: source.Audio}
	binding.Key = "fixture/alignment/accepted"
	result, run, err := lease.Align(t.Context(), wave, origin, policy, request, binding)
	testcheck.NoError(t, err)
	if run.Recipe != definition.ID || run.Outcome != runrecord.OutcomeSucceeded || len(result.Items) != 1 || result.Items[0].Text != "b" || result.Items[0].Span.Start < request.Span.Start || result.Items[0].Span.End > request.Span.End {
		t.Fatalf("alignment binding: %+v %+v", result, run)
	}
	persisted, err := speechactivity.RequireAlignment(t.Context(), store, run.Outputs[0])
	if err != nil || !reflect.DeepEqual(persisted, result) {
		t.Fatalf("output: %+v %v", persisted, err)
	}
	assertRequest := func(run runrecord.Run, want speechactivity.AlignmentRequest) {
		t.Helper()
		found := false
		for _, id := range run.Inputs {
			content, present, err := artifact.ReadContent(t.Context(), store, id)
			testcheck.NoError(t, err)
			if !present || content.Descriptor.Schema != "overgo/audio-alignment-request/v1" {
				continue
			}
			var got speechactivity.AlignmentRequest
			if err := json.Unmarshal(content.Data, &got); err != nil || got != want {
				t.Fatalf("request differs: %+v %v", got, err)
			}
			found = true
		}
		if !found {
			t.Fatal("run omitted exact conditioning interval")
		}
	}
	assertRequest(run, request)
	for _, mode := range []string{"heard", "provided", "stored"} {
		t.Run(mode, func(t *testing.T) {
			q := speechactivity.AlignmentRequest{Span: request.Span, Timing: speechactivity.WordTiming{WindowSamples: 48, OverlapSamples: 16}}
			switch mode {
			case "provided":
				q.Timing.Text = "b"
			case "stored":
				q.Transcription = request.Transcription
			}
			key := binding
			key.Key = "fixture/timed/" + mode
			got, record, err := lease.Align(t.Context(), wave, origin, policy, q, key)
			testcheck.NoError(t, err)
			if len(record.Outputs) != 2 || len(got.Items) == 0 || got.Source != source {
				t.Fatalf("missing timing: %+v %+v", got, record)
			}
			condition := testcheck.Must(recipecontract.RequireTranscription(t.Context(), store, got.Transcription))(t)
			if condition.Source != source || mode != "heard" && condition.Text != "b" {
				t.Fatalf("conditioning: %+v", condition)
			}
			exact := testcheck.Must(runrecord.RequireExactRun(t.Context(), store, record.ID))(t)
			report, _, err := speechactivity.ReadTimedWords(t.Context(), store, exact)
			testcheck.NoError(t, err)
			persisted := testcheck.Must(speechactivity.RequireAlignment(t.Context(), store, report.Alignment))(t)
			if !reflect.DeepEqual(persisted, got) || report.Source != source || len(report.Words) != len(got.Items) || report.TextSource != mode || report.Evidence == "" {
				t.Fatalf("report: %+v", report)
			}
			for i, w := range report.Words {
				if w.Word != got.Items[i] || w.Word.Span.Start < q.Span.Start || w.Word.Span.End > q.Span.End || len(w.Speakers) != 0 {
					t.Fatalf("word %d: %+v", i, w)
				}
			}
			assertRequest(record, q)
			if words := testcheck.Must(speechactivity.SavedWordTimes(t.Context(), store, source.Audio, 128, condition.Text))(t); len(words) != 0 {
				t.Fatalf("partial %s alignment supplied take times: %v", mode, words)
			}
		})
	}
	t.Run("take", func(t *testing.T) {
		q := speechactivity.AlignmentRequest{Span: recipecontract.SampleSpan{End: 128}, Timing: speechactivity.WordTiming{WindowSamples: 128}}
		key := binding
		key.Key = "fixture/timed/take"
		got, record, err := lease.Align(t.Context(), wave, origin, policy, q, key)
		testcheck.NoError(t, err)
		condition := testcheck.Must(recipecontract.RequireTranscription(t.Context(), store, got.Transcription))(t)
		if words := testcheck.Must(speechactivity.SavedWordTimes(t.Context(), store, source.Audio, 128, condition.Text))(t); !reflect.DeepEqual(words, got.Items) || len(words) == 0 {
			t.Fatalf("whole take timing %v, want %v", words, got.Items)
		}
		if words := testcheck.Must(speechactivity.SavedWordTimes(t.Context(), store, source.Audio, 128, "different"))(t); len(words) != 0 {
			t.Fatalf("stale transcript supplied times: %v", words)
		}
		if _, err := speechactivity.RequireHeardWords(t.Context(), store, record.ID, source.Audio, 128); err == nil {
			t.Fatal("take timing substituted for speaker-attributed recognition")
		}
	})
	bad := request
	bad.Span.End = 129
	binding.Key = "fixture/alignment/failed"
	_, failed, err := lease.Align(t.Context(), wave, origin, policy, bad, binding)
	if err == nil || failed.Outcome != runrecord.OutcomeFailed || len(failed.Outputs) != 0 {
		t.Fatalf("failure: %+v %v", failed, err)
	}
	assertRequest(failed, bad)
	if _, err := runrecord.RequireExactRun(t.Context(), store, failed.ID); err != nil {
		t.Fatal(err)
	}
	for _, phase := range failed.Phases {
		if phase.DurationNS == 0 {
			t.Fatal("unexecuted stage reported as measurement")
		}
	}
	binding.Key = "fixture/alignment/retry"
	again, _, err := lease.Align(t.Context(), wave, origin, policy, request, binding)
	if err != nil || !reflect.DeepEqual(again, result) {
		t.Fatalf("failed run contaminated workspace: %v", err)
	}
	cancelled, cancel := context.WithCancelCause(t.Context())
	cancel(context.Canceled)
	_, before := store.Head()
	_, cancelledRun, err := lease.Align(cancelled, wave, origin, policy, request, binding)
	_, after := store.Head()
	if !errors.Is(err, context.Canceled) || cancelledRun.ID.Valid() || before != after {
		t.Fatalf("cancellation mutated store: %v %d -> %d", err, before, after)
	}
	if _, _, err := lease.Transcribe(t.Context(), wave, origin, policy, binding); err == nil {
		t.Fatal("alignment lease recognized")
	}
	if _, err := lease.PrepareCTC(t.Context(), testWave(128), 16000, "b"); err == nil {
		t.Fatal("alignment lease trained")
	}
	if _, err := session.OpenStream(t.Context(), StreamRequest{Source: source}); err == nil {
		t.Fatal("alignment session streamed")
	}
	testcheck.NoError(t, lease.Release())
	if _, _, err := lease.Align(t.Context(), wave, origin, policy, request, binding); err == nil {
		t.Fatal("released lease aligned")
	}
	if snapshot := session.director.Snapshot(); snapshot.Active != 0 || snapshot.Waiting != 0 {
		t.Fatalf("residency leaked: %+v", snapshot)
	}
}

func TestAlignmentTargetMapping(t *testing.T) {
	directory, _ := transcriptionFixtureModel(t)
	tokenizer := testcheck.Must(hfbpe.Load(directory))(t)
	words, targets, owners, err := alignmentTargets(tokenizer, "bc")
	if err != nil || !reflect.DeepEqual(words, []string{"bc"}) || !reflect.DeepEqual(targets, []int{1, 2}) || !reflect.DeepEqual(owners, []int{0, 0}) {
		t.Fatalf("mapping: %v %v %v %v", words, targets, owners, err)
	}
	for _, text := range []string{"", " b", "b ", "b  c", "b\tc", "B", "b c"} {
		t.Run(text, func(t *testing.T) {
			if _, _, _, err := alignmentTargets(tokenizer, text); err == nil {
				t.Fatal("unsupported text mapping admitted")
			}
		})
	}
}

func TestAlignmentProfileRefusesUndeclaredMapping(t *testing.T) {
	valid := AlignmentProfile{FrameMapping: "pooled-hop-cells", WordMapping: "whitespace-token-spans", BlankBoundary: "excluded", Confidence: "geometric-mean-target-probability"}
	for _, mutate := range []func(*AlignmentProfile){
		func(p *AlignmentProfile) { p.FrameMapping = "fixed-model-stride" },
		func(p *AlignmentProfile) { p.WordMapping = "language-normalization" },
		func(p *AlignmentProfile) { p.BlankBoundary = "midpoint" },
		func(p *AlignmentProfile) { p.Confidence = "word-correctness" },
	} {
		changed := valid
		mutate(&changed)
		if _, err := NewAlignmentProfile(changed); err == nil {
			t.Fatal("unsupported declaration admitted")
		}
	}
}

func TestAlignedWordSampleCells(t *testing.T) {
	path := CTCAlignment{States: []int{0, 1, 1, 2, 3, 4}}
	emissions := make([]float32, 18)
	emissions[4], emissions[7], emissions[14] = -1, -3, -2
	got := testcheck.Must(alignedWords(path, emissions, []int{1, 2}, []int{0, 1}, []string{"one", "two"}, 3, 4, 100, 19))(t)
	if len(got) != 2 || got[0].Span != (recipecontract.SampleSpan{Start: 104, End: 112}) || got[1].Span != (recipecontract.SampleSpan{Start: 116, End: 119}) || got[0].Confidence != math.Exp(-2) || got[1].Confidence != math.Exp(-2) {
		t.Fatalf("sample cells: %+v", got)
	}
	for _, test := range []struct {
		name            string
		offset, samples uint64
	}{{"padding-only", 0, 16}, {"overflow", math.MaxUint64, 19}} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := alignedWords(path, emissions, []int{1, 2}, []int{0, 1}, []string{"one", "two"}, 3, 4, test.offset, test.samples); err == nil {
				t.Fatal("invalid source extent admitted")
			}
		})
	}
	if _, err := alignedWords(CTCAlignment{States: []int{0}}, emissions, []int{1}, []int{0}, []string{"one"}, 3, 4, 0, 19); err == nil {
		t.Fatal("unsupported word admitted")
	}
}

// A word straddling ten minutes must stay on the recording clock. A
// second occurrence after a blank survives, despite identical text.
func TestTimedWordsRetainRecordingOffsets(t *testing.T) {
	t.Parallel()
	const rate = 16000
	const hop = rate / 50
	const window = 600 * rate
	const overlap = 2 * rate
	const seam = (window - overlap/2) / hop
	const samples = window + 3*rate + hop/2
	const frames = samples / hop
	const width = 2
	logits := make([]float32, frames*width)
	calls := 0
	err := joinEmissions(t.Context(), logits, width, samples, hop, window, overlap, func(left, right int) ([]float32, error) {
		calls++
		if right-left > window || left%hop != 0 {
			t.Fatalf("bad extent %d %d", left, right)
		}
		rows := make([]float32, (right-left)/hop*width)
		for i := range len(rows) / width {
			frame := left/hop + i
			// Deliberately disagree in the discarded half of each overlap.
			active := frame == seam-1 || frame == seam || frame == seam+2
			if (left == 0) != (frame < seam) {
				active = !active
			}
			if active {
				rows[i*width] = -1
			} else {
				rows[i*width+1] = -1
			}
		}
		return rows, nil
	})
	testcheck.NoError(t, err)
	tokens := testcheck.Must(GreedyCTC(t.Context(), make([]int, frames), make([]int, frames), logits, frames, width, 0))(t)
	if calls != 2 || !reflect.DeepEqual(tokens, []int{1, 1}) {
		t.Fatalf("window calls=%d tokens=%v", calls, tokens)
	}
	var work CTCAlignmentWorkspace
	_, _, budget, err := alignmentStorage(frames, len(tokens))
	testcheck.NoError(t, err)
	path := testcheck.Must(work.Align(t.Context(), logits, tokens, frames, width, 0, budget))(t)
	const offset = rate + 7
	words := testcheck.Must(alignedWords(path, logits, tokens, []int{0, 1}, []string{"go", "go"}, width, hop, offset, samples))(t)
	want := []recipecontract.SampleSpan{{Start: offset + (seam-1)*hop, End: offset + (seam+1)*hop}, {Start: offset + (seam+2)*hop, End: offset + (seam+3)*hop}}
	if len(words) != len(want) || words[0].Span != want[0] || words[1].Span != want[1] {
		t.Fatalf("words=%v want %v", words, want)
	}
}
