package speechactivity

import (
	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"testing"
)

func TestHeardWordsRequireTheOriginalRecordingClock(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	audio, run := savedWords(t, store)
	words := testcheck.Must(RequireHeardWords(ctx, store, run, audio, 100))(t)
	if len(words) != 3 || words[1].Word.Text != "budget" || len(words[1].Speakers) != 1 || words[1].Speakers[0] != "private-b" {
		t.Fatal(words)
	}
	if _, err := RequireHeardWords(ctx, store, run, audio, 101); err == nil {
		t.Fatal("changed sample count accepted")
	}
	if _, err := RequireHeardWords(ctx, store, run, testutil.ArtifactID(t, artifact.KindFile, "foreign"), 100); err == nil {
		t.Fatal("foreign audio accepted")
	}
}

// Use a real measured clock and the recognition reader's saved contracts.
// Synthetic alignment and speaker turns exercise composition, not accuracy.
func savedWords(t *testing.T, store artifact.Repository) (artifact.ID, artifact.ID) {
	t.Helper()
	ctx := t.Context()
	data := testcheck.Must(media.EncodeWAVPCM16(make([]float32, 100), 16000))(t)
	audio := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "audio/wav", Schema: "test/audio/v1"}.ContentBytes(data))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "recording", Contents: []artifact.Content{audio}}))(t)
	inspection := testcheck.Must(dataset.InspectAudio(ctx, store, data, dataset.AudioPayloadOrigin{Container: audio.Descriptor.ID}, dataset.AudioInspectionPolicy{
		MaximumEncodedBytes: uint64(len(data)), MaximumSamples: 100, ClipThreshold: 1, Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1},
	}))(t)
	source := inspection.Signal.Source
	alignment := recipecontract.TimestampedAlignment{Source: source, Transcription: testutil.ArtifactID(t, artifact.KindOutput, "transcript"), Items: []recipecontract.AlignedText{
		{Text: "early", Span: recipecontract.SampleSpan{Start: 15, End: 40}}, {Text: "budget", Span: recipecontract.SampleSpan{Start: 40, End: 65}}, {Text: "late", Span: recipecontract.SampleSpan{Start: 70, End: 85}},
	}}
	turns := recipecontract.SpeechTurns{Source: source, Turns: []recipecontract.SpeechTurn{
		{Speaker: "private-a", Span: recipecontract.SampleSpan{Start: 0, End: 40}}, {Speaker: "private-b", Span: recipecontract.SampleSpan{Start: 40, End: 90}},
	}}
	track := testcheck.Must(artifact.JSONContent(SpeechTurnsContract(), turns))(t)
	aligned := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment/v1"}, alignment))(t)
	report := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/timed-words/v1"}, TimedWords{
		Source: source, Alignment: aligned.Descriptor.ID, TextSource: "heard", Speakers: track.Descriptor.ID, Words: testcheck.Must(AttributeWords(ctx, alignment, turns, nil))(t),
	}))(t)
	recipe := testutil.ArtifactID(t, artifact.KindRecipe, "recognizer")
	testutil.PublishArtifact(t, store, recipe)
	request := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment-request/v1"}, AlignmentRequest{
		Span: recipecontract.SampleSpan{End: 100}, Timing: WordTiming{WindowSamples: 40, Diarization: testutil.ArtifactID(t, artifact.KindRecipe, "diarization")},
	}))(t)
	run := testcheck.Must(runrecord.NewRun(recipe, runrecord.OutcomeSucceeded, []artifact.ID{request.Descriptor.ID, inspection.SignalID, track.Descriptor.ID, audio.Descriptor.ID, source.Profile}, []artifact.ID{aligned.Descriptor.ID, report.Descriptor.ID}, ""))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "words", Contents: []artifact.Content{request, track, aligned, report, testcheck.Must(run.Content())(t)}, Lineage: run.Lineage()}))(t)
	return audio.Descriptor.ID, run.ID
}
