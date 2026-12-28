package speechactivity

import (
	"context"
	"errors"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
)

func AlignmentContract() artifact.DocumentContract {
	return artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment/v1"}
}

func AlignmentRequestContract() artifact.DocumentContract {
	return artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment-request/v1"}
}

// AlignmentRequest selects a half-open interval on the recording clock.
// Without Timing an exact stored transcript is required. Timing can also
// align pasted text or recognize the target using the same acoustic pass.
type AlignmentRequest struct {
	Transcription artifact.ID               `json:"transcription,omitzero"`
	Timing        WordTiming                `json:"timing,omitzero"`
	Span          recipecontract.SampleSpan `json:"span"`
}

// WordTiming selects the transcription window separately from admission of
// the full source. Both sizes are samples on the original mono clock.
type WordTiming struct {
	WindowSamples  int         `json:"window_samples"`
	OverlapSamples int         `json:"overlap_samples"`
	Text           string      `json:"text,omitzero"`
	Activity       artifact.ID `json:"activity_recipe,omitzero"`
	Diarization    artifact.ID `json:"diarization_recipe,omitzero"`
}

func TimedWordsContract() artifact.DocumentContract {
	return artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/timed-words/v1"}
}

type TimedWords struct {
	Source       recipecontract.AudioReference `json:"source"`
	Alignment    artifact.ID                   `json:"alignment"`
	Activity     artifact.ID                   `json:"activity,omitzero"`
	Speakers     artifact.ID                   `json:"speakers,omitzero"`
	Words        []AttributedWord              `json:"words"`
	TextSource   string                        `json:"text_source"`
	Evidence     string                        `json:"evidence"`
	SpeakerTerms string                        `json:"speaker_terms,omitzero"`
}

// RequireAlignment loads a canonical persisted source-bound alignment output.
func RequireAlignment(ctx context.Context, reader artifact.Reader, id artifact.ID) (recipecontract.TimestampedAlignment, error) {
	return artifact.RequireCanonicalJSON[recipecontract.TimestampedAlignment](ctx, reader, AlignmentContract(), id)
}

var errNoTimedWords = errors.New("timed words: report missing from run")

// ReadTimedWords resolves a timing result by contract. Run outputs are
// canonicalized by ID so their positions cannot identify the two documents.
func ReadTimedWords(ctx context.Context, reader artifact.Reader, run runrecord.Run) (TimedWords, artifact.ID, error) {
	if len(run.Outputs) != 2 {
		return TimedWords{}, artifact.ID{}, errors.New("timed words: missing alignment or report")
	}
	for i, id := range run.Outputs {
		info, found, err := reader.Artifact(ctx, id)
		if err != nil || !found {
			return TimedWords{}, artifact.ID{}, errors.Join(errors.New("timed words: missing run output"), err)
		}
		if info.Schema != TimedWordsContract().Schema {
			continue
		}
		result, err := artifact.RequireJSON[TimedWords](ctx, reader, TimedWordsContract(), id)
		if err != nil || result.Alignment != run.Outputs[1-i] {
			return TimedWords{}, artifact.ID{}, errors.Join(errors.New("timed words: report and alignment differ"), err)
		}
		return result, id, nil
	}
	return TimedWords{}, artifact.ID{}, errNoTimedWords
}

// SavedWordTimes finds a whole-recording, unprompted alignment of this
// transcript. A different transcript, partial read or conflicting clocks
// cannot supply missing timestamps to a text-only transcription response.
func SavedWordTimes(ctx context.Context, reader artifact.Reader, audio artifact.ID, samples uint64, text string) ([]recipecontract.AlignedText, error) {
	children, err := reader.Children(ctx, audio)
	if err != nil {
		return nil, err
	}
	tokens := strings.Fields(text)
	var times []recipecontract.AlignedText
	for _, edge := range children {
		if edge.Child.Kind() != artifact.KindRun || edge.Relation != artifact.RelationDependsOn {
			continue
		}
		run, err := runrecord.RequireExactRun(ctx, reader, edge.Child)
		if err != nil {
			return nil, err
		}
		if run.Outcome != runrecord.OutcomeSucceeded || len(run.Outputs) != 2 {
			continue
		}
		report, _, err := ReadTimedWords(ctx, reader, run)
		if errors.Is(err, errNoTimedWords) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if report.TextSource != "heard" || !slices.EqualFunc(report.Words, tokens, func(w AttributedWord, s string) bool { return w.Word.Text == s }) {
			continue
		}
		words, err := heardWords(ctx, reader, run, report, audio, samples, false)
		if err != nil {
			return nil, err
		}
		if len(words) == 0 {
			continue
		}
		if times != nil && !slices.EqualFunc(times, words, func(a recipecontract.AlignedText, b AttributedWord) bool { return a.Span == b.Word.Span }) {
			return nil, nil
		}
		times = make([]recipecontract.AlignedText, len(words))
		for i, w := range words {
			times[i] = w.Word
		}
	}
	return times, nil
}

// RequireHeardWords accepts only a successful recognition run for the exact
// recording. A forced alignment of supplied text could expose a reference.
// Recompose the labels from source-bound outputs so a stale report cannot
// substitute words, a different speaker track or a different sample clock.
func RequireHeardWords(ctx context.Context, reader artifact.Reader, id, audio artifact.ID, samples uint64) ([]recipecontract.AttributedWord, error) {
	run, err := runrecord.RequireExactRun(ctx, reader, id)
	if err != nil {
		return nil, err
	}
	report, _, err := ReadTimedWords(ctx, reader, run)
	if err != nil {
		return nil, err
	}
	return heardWords(ctx, reader, run, report, audio, samples, true)
}

func heardWords(ctx context.Context, reader artifact.Reader, run runrecord.Run, report TimedWords, audio artifact.ID, samples uint64, requireSpeakers bool) ([]AttributedWord, error) {
	if run.Outcome != runrecord.OutcomeSucceeded || report.TextSource != "heard" || report.Source.Audio != audio ||
		!slices.Contains(run.Inputs, audio) || !slices.Contains(run.Inputs, report.Source.Profile) ||
		(requireSpeakers || report.Speakers.Valid()) && !slices.Contains(run.Inputs, report.Speakers) || report.Activity.Valid() && !slices.Contains(run.Inputs, report.Activity) {
		return nil, errors.New("listen: require heard words and speaker turns for this recording")
	}
	var measured bool
	var span recipecontract.SampleSpan
	for _, input := range run.Inputs {
		if input.Kind() != artifact.KindEvidence {
			continue
		}
		info, found, err := reader.Artifact(ctx, input)
		if err != nil {
			return nil, err
		}
		if !found {
			return nil, errors.New("listen: missing run evidence")
		}
		switch info.Schema {
		case AlignmentRequestContract().Schema:
			request, err := artifact.RequireJSON[AlignmentRequest](ctx, reader, AlignmentRequestContract(), input)
			if err != nil || span.End != 0 || request.Span.Validate() != nil || request.Span.End > samples ||
				request.Transcription.Valid() || request.Timing.Text != "" || request.Timing.Diarization.Valid() != report.Speakers.Valid() || request.Timing.WindowSamples <= 0 {
				return nil, errors.Join(errors.New("listen: require unconditioned recognition with matching diarization"), err)
			}
			span = request.Span
		case dataset.AudioSignalProfileSchema:
			p, err := dataset.RequireAudioSignalProfile(ctx, reader, input)
			if err != nil || measured || p.Source != report.Source || p.SampleCount != samples || p.Format.Channels != 1 {
				return nil, errors.Join(errors.New("listen: stale recording clock"), err)
			}
			measured = true
		}
	}
	if !measured || span.End == 0 {
		return nil, errors.New("listen: missing recording clock or recognition request")
	}
	if !requireSpeakers && (span.Start != 0 || span.End != samples) {
		return nil, nil
	}
	alignment, err := RequireAlignment(ctx, reader, report.Alignment)
	if err != nil || alignment.Source != report.Source || len(alignment.Items) == 0 ||
		alignment.Items[0].Span.Start < span.Start || alignment.Items[len(alignment.Items)-1].Span.End > span.End {
		return nil, errors.Join(errors.New("listen: stale alignment"), err)
	}
	turns := recipecontract.SpeechTurns{Source: report.Source}
	if report.Speakers.Valid() {
		turns, err = RequireSpeechTurns(ctx, reader, report.Speakers)
		if err != nil || slices.ContainsFunc(turns.Turns, func(turn recipecontract.SpeechTurn) bool { return turn.Span.End > samples }) {
			return nil, errors.Join(errors.New("listen: stale speaker track"), err)
		}
	}
	var activity *recipecontract.ActivitySegments
	if report.Activity.Valid() {
		spans, err := RequireSegments(ctx, reader, report.Activity)
		if err != nil {
			return nil, err
		}
		activity = &spans
	}
	words, err := AttributeWords(ctx, alignment, turns, activity)
	if err != nil || !slices.EqualFunc(words, report.Words, func(a, b AttributedWord) bool {
		return a.Word == b.Word && slices.Equal(a.Speakers, b.Speakers)
	}) {
		return nil, errors.Join(errors.New("listen: stale attributed words"), err)
	}
	return words, nil
}
