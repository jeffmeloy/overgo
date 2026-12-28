package speechrecognition

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/dataset"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
)

// WordTiming selects the transcription window separately from admission of
// the full source. Both sizes are samples on the original mono clock.
type WordTiming struct {
	WindowSamples  int         `json:"window_samples"`
	OverlapSamples int         `json:"overlap_samples"`
	Text           string      `json:"text,omitzero"`
	Activity       artifact.ID `json:"activity_recipe,omitzero"`
	Diarization    artifact.ID `json:"diarization_recipe,omitzero"`
}

// Each overlap is divided once on the pooled frame grid. Retaining one
// emission per instant before CTC collapse also preserves repeated words
// separated by blanks. No text matching or proportional retiming is needed.
func joinEmissions(ctx context.Context, dst []float32, width, samples, hop, window, overlap int, encode func(int, int) ([]float32, error)) error {
	if hop <= 0 || width <= 0 || samples <= 0 || len(dst) == 0 || len(dst)%width != 0 || window < hop || overlap < 0 || overlap >= window || overlap%hop != 0 || window%hop != 0 {
		return errors.New("timed words: invalid window or overlap on the pooled frame grid")
	}
	written := 0
	for left := 0; ; left += window - overlap {
		if err := ctx.Err(); err != nil {
			return err
		}
		right := left + min(samples-left, window)
		rows, err := encode(left, right)
		if err != nil {
			return err
		}
		start := left / hop
		end := start + len(rows)/width
		if right < samples {
			end -= overlap / hop / 2
		}
		if len(rows)%width != 0 || start > written || end <= written || end > len(dst)/width || right == samples && end != len(dst)/width {
			return errors.New("timed words: incomplete window coverage")
		}
		copy(dst[written*width:end*width], rows[(written-start)*width:(end-start)*width])
		written = end
		if right == samples || written == len(dst)/width {
			return ctx.Err()
		}
	}
}

func (m *transcriptionModel) timingLogits(ctx context.Context, samples []float32, rate, hop int, option WordTiming, component *transcriptionComponent, walls *processmeasure.Walls, phases []runrecord.PhaseMetric) ([]float32, error) {
	groups, err := m.frontend.GroupedFrames(uint64(len(samples)), m.profile.Grouping)
	if err != nil {
		return nil, err
	}
	frames, width := m.encoder.outputFrames(groups), m.encoder.VocabularySize()
	count, ok := checked.MulInt(frames, width)
	if !ok || frames <= 0 || uint64(count) > m.memory/binaryschema.Uint32Bytes {
		return nil, errors.New("timed words: recording emissions exceed numeric budget")
	}
	component.alignment.discardExcess(0)
	work := &component.text
	work.Encoder.reservedBytes = uint64(count) * binaryschema.Uint32Bytes
	// Durations need not be exact multiples of a pooled frame. Round
	// both down so no encoder call exceeds the caller's sample ceiling.
	option.WindowSamples -= option.WindowSamples % hop
	option.OverlapSamples -= option.OverlapSamples % hop
	if option.WindowSamples <= option.OverlapSamples {
		return nil, errors.New("timed words: window must exceed the overlap by at least one frame")
	}
	largest, err := m.frontend.GroupedFrames(uint64(min(len(samples), option.WindowSamples)), m.profile.Grouping)
	if err != nil {
		return nil, err
	}
	if err := m.encoder.workspace(&work.Encoder, largest); err != nil {
		return nil, err
	}
	logits := make([]float32, count)
	err = joinEmissions(ctx, logits, width, len(samples), hop, option.WindowSamples, option.OverlapSamples, func(left, right int) ([]float32, error) {
		return m.alignmentLogits(ctx, samples[left:right], rate, component, walls, phases)
	})
	return logits, err
}

// Decode only when text was not supplied. The same emissions then feed
// forced alignment, avoiding a second model pass over the recording.
func (m *transcriptionModel) heard(ctx context.Context, logits []float32, component *transcriptionComponent) (string, error) {
	width := m.encoder.VocabularySize()
	frames := len(logits) / width
	scratch, ok := checked.Mul64(uint64(frames), 2*(strconv.IntSize/8))
	if !ok {
		return "", errors.New("timed words: decoder storage overflows")
	}
	work := &component.text.Encoder
	prior := work.reservedBytes
	work.reservedBytes, ok = checked.Add64(prior, scratch)
	defer func() { work.reservedBytes = prior }()
	if !ok {
		return "", errors.New("timed words: combined storage overflows")
	}
	if err := m.encoder.workspace(work, 1); err != nil {
		return "", err
	}
	ids, err := GreedyCTC(ctx, make([]int, frames), make([]int, frames), logits, frames, width, m.profile.BlankToken)
	if err != nil {
		return "", err
	}
	text, err := m.tokenizer.DecodeStrict(ids)
	return strings.Join(strings.Fields(text), " "), err
}

var timedWordsContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/timed-words/v1"}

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

func (m *transcriptionModel) timedWords(ctx context.Context, request AlignmentRequest, inspection dataset.AudioInspection, data []byte, origin dataset.AudioPayloadOrigin, policy dataset.AudioInspectionPolicy, binding recipecontract.SpeechRunBinding, alignment recipecontract.TimestampedAlignment, id artifact.ID) (TimedWords, error) {
	result := TimedWords{Source: alignment.Source, Alignment: id, Evidence: "Alignment evidence covers 30 words. Singing has not been evaluated."}
	option := request.Timing
	switch {
	case request.Transcription.Valid():
		result.TextSource = "stored"
	case option.Text != "":
		result.TextSource = "provided"
	default:
		result.TextSource = "heard"
	}
	var activity *recipecontract.ActivitySegments
	if option.Activity.Valid() {
		detector, err := speechactivity.LoadDetector(ctx, m.repository, option.Activity, m.memory)
		if err != nil {
			return TimedWords{}, err
		}
		spans, activityID, err := detector.DetectDecoded(ctx, alignment.Source, media.DecodedAudio{Format: inspection.Signal.Format, Samples: inspection.Samples}, &speechactivity.DetectionWorkspace{})
		if err != nil {
			return TimedWords{}, err
		}
		activity, result.Activity = &spans, activityID
	}
	turns := recipecontract.SpeechTurns{Source: alignment.Source}
	if option.Diarization.Valid() {
		session, err := LoadSession(ctx, m.repository, option.Diarization, m.memory)
		if err != nil {
			return TimedWords{}, err
		}
		lease, err := session.Lease(ctx)
		if err != nil {
			return TimedWords{}, errors.Join(err, session.Close())
		}
		binding.Key += "/speakers"
		var run runrecord.Run
		turns, run, err = lease.Diarize(ctx, data, origin, policy, binding)
		if err = errors.Join(err, lease.Release(), session.Close()); err != nil {
			return TimedWords{}, err
		}
		result.Speakers = run.Outputs[0]
		result.SpeakerTerms = "CC-BY-NC-4.0. Up to four anonymous speakers, local to this recording."
	}
	words, err := AttributeWords(ctx, alignment, turns, activity)
	result.Words = words
	return result, err
}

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
		if info.Schema != timedWordsContract.Schema {
			continue
		}
		result, err := artifact.RequireJSON[TimedWords](ctx, reader, timedWordsContract, id)
		if err != nil || result.Alignment != run.Outputs[1-i] {
			return TimedWords{}, artifact.ID{}, errors.Join(errors.New("timed words: report and alignment differ"), err)
		}
		return result, id, nil
	}
	return TimedWords{}, artifact.ID{}, errors.New("timed words: report missing from run")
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
	if run.Outcome != runrecord.OutcomeSucceeded || report.TextSource != "heard" || report.Source.Audio != audio ||
		!slices.Contains(run.Inputs, audio) || !slices.Contains(run.Inputs, report.Source.Profile) ||
		!slices.Contains(run.Inputs, report.Speakers) || report.Activity.Valid() && !slices.Contains(run.Inputs, report.Activity) {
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
		case alignmentRequestContract.Schema:
			request, err := artifact.RequireJSON[AlignmentRequest](ctx, reader, alignmentRequestContract, input)
			if err != nil || span.End != 0 || request.Span.Validate() != nil || request.Span.End > samples ||
				request.Transcription.Valid() || request.Timing.Text != "" || !request.Timing.Diarization.Valid() || request.Timing.WindowSamples <= 0 {
				return nil, errors.Join(errors.New("listen: require unconditioned recognition with diarization"), err)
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
	alignment, err := RequireAlignment(ctx, reader, report.Alignment)
	if err != nil || alignment.Source != report.Source || len(alignment.Items) == 0 ||
		alignment.Items[0].Span.Start < span.Start || alignment.Items[len(alignment.Items)-1].Span.End > span.End {
		return nil, errors.Join(errors.New("listen: stale alignment"), err)
	}
	turns, err := RequireSpeechTurns(ctx, reader, report.Speakers)
	if err != nil || slices.ContainsFunc(turns.Turns, func(turn recipecontract.SpeechTurn) bool { return turn.Span.End > samples }) {
		return nil, errors.Join(errors.New("listen: stale speaker track"), err)
	}
	var activity *recipecontract.ActivitySegments
	if report.Activity.Valid() {
		spans, err := speechactivity.RequireSegments(ctx, reader, report.Activity)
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
