package speechrecognition

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
)

var alignmentContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment/v1"}
var alignmentRequestContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment-request/v1"}

// AlignmentRequest selects a half-open interval on the recording clock.
// Without Timing an exact stored transcript is required. Timing can also
// align pasted text or recognize the target using the same acoustic pass.
type AlignmentRequest struct {
	Transcription artifact.ID               `json:"transcription,omitzero"`
	Timing        WordTiming                `json:"timing,omitzero"`
	Span          recipecontract.SampleSpan `json:"span"`
}

// Align executes forced alignment through this recipe's existing component
// lease. It records the conditioning transcript, source interval, inspection,
// execution recipe and code/environment binding. A timed run also records
// whether text was recognized, supplied or loaded from the store.
func (lease *SpeechLease) Align(ctx context.Context, data []byte, origin dataset.AudioPayloadOrigin, policy dataset.AudioInspectionPolicy, request AlignmentRequest, binding recipecontract.SpeechRunBinding) (recipecontract.TimestampedAlignment, runrecord.Run, error) {
	if lease == nil || ctx == nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: incomplete lease invocation")
	}
	lease.mu.Lock()
	defer lease.mu.Unlock()
	if lease.released || lease.definition.Task != recipe.TaskAlignment || len(lease.components) != 1 {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: an admitted alignment lease is required")
	}
	component := lease.components[0].Model()
	if component == nil || component.transcriber == nil || component.transcriber.transducer != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: standalone CTC component required")
	}
	bound := *component.transcriber
	bound.recipe = lease.definition
	return bound.align(ctx, data, origin, policy, request, binding, component)
}

func (transcriber *transcriptionModel) align(ctx context.Context, data []byte, origin dataset.AudioPayloadOrigin, policy dataset.AudioInspectionPolicy, request AlignmentRequest, binding recipecontract.SpeechRunBinding, component *transcriptionComponent) (recipecontract.TimestampedAlignment, runrecord.Run, error) {
	if binding.Key == "" || binding.Dataset.Valid() != binding.Split.Valid() ||
		binding.Dataset.Valid() && (binding.Dataset.Kind() != artifact.KindDataset || binding.Split.Kind() != artifact.KindDatasetShard) {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: invalid run binding")
	}
	if err := request.Span.Validate(); err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	timed := request.Timing != (WordTiming{})
	if timed && (request.Timing.WindowSamples <= 0 || request.Timing.OverlapSamples < 0 || request.Timing.OverlapSamples >= request.Timing.WindowSamples) {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: require a positive window larger than its nonnegative overlap")
	}
	var transcript recipecontract.Transcription
	if !timed || request.Transcription.Valid() {
		if request.Timing.Text != "" {
			return recipecontract.TimestampedAlignment{}, runrecord.Run{}, errors.New("alignment: choose either stored or provided text")
		}
		var err error
		transcript, err = recipecontract.RequireTranscription(ctx, transcriber.repository, request.Transcription)
		if err != nil {
			return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
		}
	}
	var walls processmeasure.Walls
	started := processmeasure.NewStopwatch()
	inspection, err := dataset.InspectAudio(ctx, transcriber.repository, data, origin, policy)
	if err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	phases := completedTranscriptionPhases(walls.Elapsed(started), 0, 0, 0)
	inputs := uniqueIDs(transcriber.model, request.Transcription, binding.Dataset, binding.Split,
		inspection.Signal.Source.Audio, inspection.Signal.Source.Profile, inspection.SignalID, inspection.PolicyID, inspection.DecisionID)
	fail := func(code string, cause error) (recipecontract.TimestampedAlignment, runrecord.Run, error) {
		run, err := transcriber.failedRun(ctx, binding, inputs, code, started, &walls, phases, cause)
		return recipecontract.TimestampedAlignment{}, run, err
	}
	requestContent, err := artifact.JSONContent(alignmentRequestContract, request)
	if err != nil {
		return fail("alignment-request-invalid", err)
	}
	if _, err := artifact.Publish(ctx, transcriber.repository, artifact.Batch{Key: "alignment/request/" + requestContent.Descriptor.ID.String(),
		Contents: []artifact.Content{requestContent}, Lineage: artifact.DependencyLineage(requestContent.Descriptor.ID, uniqueIDs(request.Transcription, request.Timing.Activity, request.Timing.Diarization)...)}); err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	inputs = uniqueIDs(append(inputs, requestContent.Descriptor.ID)...)
	if inspection.Decision.Outcome != recipecontract.AudioAdmissionAccepted {
		return fail(recipecontract.AudioAdmissionFailure, ErrAudioAdmissionRefused)
	}
	if inspection.Signal.Format != transcriber.contract.Format || request.Transcription.Valid() && transcript.Source != inspection.Signal.Source || request.Span.End > uint64(len(inspection.Samples)) {
		return fail("alignment-source-mismatch", errors.New("alignment: transcript, format or interval differs from admitted audio"))
	}
	samples := inspection.Samples[request.Span.Start:request.Span.End]
	rate := int(inspection.Signal.Format.SampleRate)
	if !request.Transcription.Valid() {
		transcript = recipecontract.Transcription{Source: inspection.Signal.Source, Language: transcriber.profile.Language, Text: strings.Join(strings.Fields(request.Timing.Text), " ")}
		if request.Timing.Text != "" && transcript.Text == "" {
			return fail("alignment-request-invalid", errors.New("alignment: empty provided text"))
		}
	}
	items, err := transcriber.alignWords(ctx, samples, rate, &transcript, request, component, &walls, phases)
	if err != nil {
		return fail("alignment-execution-failed", err)
	}
	var contents []artifact.Content
	var dependencies []artifact.Lineage
	transcription := request.Transcription
	if !transcription.Valid() {
		text, err := artifact.JSONContent(recipecontract.TranscriptionContract(), transcript)
		if err != nil {
			return fail("alignment-output-invalid", err)
		}
		transcription = text.Descriptor.ID
		contents = append(contents, text)
		dependencies = artifact.DependencyLineage(transcription, requestContent.Descriptor.ID, transcript.Source.Audio, transcript.Source.Profile, transcriber.recipe.ID)
	}
	result := recipecontract.TimestampedAlignment{Source: transcript.Source, Transcription: transcription, Items: items}
	if err := result.Validate(); err != nil {
		return fail("alignment-output-invalid", err)
	}
	output, err := artifact.JSONContent(alignmentContract, result)
	if err != nil {
		return fail("alignment-output-invalid", err)
	}
	contents = append(contents, output)
	outputs := []artifact.ID{output.Descriptor.ID}
	if timed {
		report, err := transcriber.timedWords(ctx, request, inspection, data, origin, policy, binding, result, output.Descriptor.ID)
		if err != nil {
			return fail("word-timing-failed", err)
		}
		content, err := artifact.JSONContent(timedWordsContract, report)
		if err != nil {
			return fail("word-timing-invalid", err)
		}
		contents = append(contents, content)
		outputs = append(outputs, content.Descriptor.ID)
		parents := uniqueIDs(output.Descriptor.ID, report.Activity, report.Speakers)
		dependencies = append(dependencies, artifact.DependencyLineage(content.Descriptor.ID, parents...)...)
		inputs = uniqueIDs(append(inputs, report.Activity, report.Speakers)...)
	}
	measured := walls.Elapsed(started)
	if err := walls.Err; err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	run, err := runrecord.NewBoundRun(transcriber.recipe.ID, runrecord.OutcomeSucceeded, inputs, outputs, "", binding.CodeCommit, binding.Environment, measured, phases)
	if err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	runContent, err := run.Content()
	if err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	lineage := append(run.Lineage(), dependencies...)
	lineage = append(lineage, artifact.DependencyLineage(output.Descriptor.ID, transcription, transcriber.recipe.ID, requestContent.Descriptor.ID, transcript.Source.Audio, transcript.Source.Profile)...)
	batch, err := artifact.NewDocumentBatch(binding.Key, append(contents, runContent), lineage, nil)
	if err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	if _, err := artifact.Publish(ctx, transcriber.repository, batch); err != nil {
		return recipecontract.TimestampedAlignment{}, runrecord.Run{}, err
	}
	return result, run, nil
}

func alignmentTargets(tokenizer *hfbpe.Tokenizer, text string) (words []string, targets, owners []int, err error) {
	words = strings.Fields(text)
	if len(words) == 0 || strings.Join(words, " ") != text {
		return nil, nil, nil, errors.New("alignment: nonempty, single-space-separated target required")
	}
	whole, err := tokenizer.Encode(text)
	if err != nil {
		return nil, nil, nil, err
	}
	for index, word := range words {
		piece := word
		if index > 0 {
			piece = " " + piece
		}
		ids, err := tokenizer.Encode(piece)
		if err != nil || len(ids) == 0 {
			return nil, nil, nil, errors.Join(errors.New("alignment: word cannot be tokenized"), err)
		}
		targets = append(targets, ids...)
		for range ids {
			owners = append(owners, index)
		}
	}
	decoded, err := tokenizer.DecodeStrict(targets)
	if err != nil || decoded != text || !slices.Equal(targets, whole) {
		return nil, nil, nil, errors.New("alignment: tokenizer crosses a word boundary or changes target text")
	}
	return words, targets, owners, nil
}

func (transcriber *transcriptionModel) alignmentLogits(ctx context.Context, samples []float32, rate int, component *transcriptionComponent, walls *processmeasure.Walls, phases []runrecord.PhaseMetric) ([]float32, error) {
	prepareStart := processmeasure.NewStopwatch()
	features, frames, _, err := transcriber.frontend.ProcessGrouped(ctx, samples, rate, &component.text.Frontend, transcriber.profile.Grouping)
	phases[1].DurationNS += walls.Elapsed(prepareStart)
	if err != nil {
		return nil, err
	}
	inferStart := processmeasure.NewStopwatch()
	hidden, frames, err := transcriber.encoder.Encode(ctx, features, frames, &component.text.Encoder, nil)
	if err != nil {
		return nil, err
	}
	logits, err := transcriber.encoder.Project(ctx, hidden, frames, &component.text.Encoder)
	phases[2].DurationNS += walls.Elapsed(inferStart)
	if err != nil {
		return nil, err
	}
	return logits, nil
}

func (transcriber *transcriptionModel) alignWords(ctx context.Context, samples []float32, rate int, transcript *recipecontract.Transcription, request AlignmentRequest, component *transcriptionComponent, walls *processmeasure.Walls, phases []runrecord.PhaseMetric) ([]recipecontract.AlignedText, error) {
	hop, ok := checked.Mul64(transcriber.profile.Frontend.Geometry.HopSamples, uint64(transcriber.profile.Grouping.StackFrames))
	for _, block := range transcriber.encoder.blocks {
		if !ok {
			break
		}
		hop, ok = checked.Mul64(hop, uint64(block.convolution.stride))
	}
	if !ok || hop == 0 {
		return nil, errors.New("alignment: frame/sample mapping overflows")
	}
	var logits []float32
	var err error
	timed := request.Timing != (WordTiming{})
	if timed {
		step, ok := checked.Int(hop)
		if !ok {
			return nil, errors.New("alignment: hop outside host extent")
		}
		logits, err = transcriber.timingLogits(ctx, samples, rate, step, request.Timing, component, walls, phases)
		if err != nil {
			return nil, err
		}
		if !request.Transcription.Valid() && transcript.Text == "" {
			transcript.Text, err = transcriber.heard(ctx, logits, component)
			if err != nil {
				return nil, err
			}
		}
	}
	words, targets, owners, err := alignmentTargets(transcriber.tokenizer, transcript.Text)
	if err != nil {
		return nil, err
	}
	groups, err := transcriber.frontend.GroupedFrames(uint64(len(samples)), transcriber.profile.Grouping)
	if err != nil {
		return nil, err
	}
	frames := transcriber.encoder.outputFrames(groups)
	_, _, budget, err := alignmentStorage(frames, len(targets))
	if err != nil {
		return nil, err
	}
	component.alignment.discardExcess(budget)
	work := &component.text.Encoder
	if timed {
		work.reservedBytes, ok = checked.Add64(work.reservedBytes, budget)
		if !ok {
			return nil, errors.New("alignment: combined workspace overflows")
		}
		if err := transcriber.encoder.workspace(work, 1); err != nil {
			return nil, err
		}
	} else {
		work.reservedBytes = budget
		logits, err = transcriber.alignmentLogits(ctx, samples, rate, component, walls, phases)
		if err != nil {
			return nil, err
		}
	}
	postStart := processmeasure.NewStopwatch()
	defer func() { phases[3].DurationNS = walls.Elapsed(postStart) }()
	vocabulary := transcriber.encoder.VocabularySize()
	for frame := range frames {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		row := logits[frame*vocabulary : (frame+1)*vocabulary]
		maximum := float64(slices.Max(row))
		var sum float64
		for _, value := range row {
			sum += math.Exp(float64(value) - maximum)
		}
		normalizer := math.Log(sum)
		for index, value := range row {
			row[index] = float32((float64(value) - maximum) - normalizer)
		}
	}
	path, err := component.alignment.Align(ctx, logits, targets, frames, vocabulary, transcriber.profile.BlankToken, budget)
	if err != nil {
		return nil, err
	}
	return alignedWords(path, logits, targets, owners, words, vocabulary, hop, request.Span.Start, uint64(len(samples)))
}

func alignedWords(path CTCAlignment, emissions []float32, targets, owners []int, words []string, vocabulary int, hop, offset, samples uint64) ([]recipecontract.AlignedText, error) {
	items := make([]recipecontract.AlignedText, len(words))
	counts := make([]int, len(words))
	for frame, state := range path.States {
		if state%2 == 0 {
			continue
		}
		target := state / 2
		word := owners[target]
		start, ok := checked.Mul64(uint64(frame), hop)
		end, endOK := checked.Add64(start, hop)
		if !ok || !endOK || start >= samples {
			return nil, errors.New("alignment: token is outside source samples")
		}
		end = min(end, samples)
		start, ok = checked.Add64(start, offset)
		end, endOK = checked.Add64(end, offset)
		if !ok || !endOK {
			return nil, errors.New("alignment: source interval overflows")
		}
		if counts[word] == 0 {
			items[word].Span.Start = start
			items[word].Text = words[word]
		}
		items[word].Span.End = end
		items[word].Confidence += float64(emissions[frame*vocabulary+targets[target]])
		counts[word]++
	}
	for index := range items {
		if counts[index] == 0 {
			return nil, errors.New("alignment: target word has no frame support")
		}
		items[index].Confidence = math.Exp(items[index].Confidence / float64(counts[index]))
	}
	return items, nil
}

// RequireAlignment loads a canonical persisted source-bound alignment output.
func RequireAlignment(ctx context.Context, reader artifact.Reader, id artifact.ID) (recipecontract.TimestampedAlignment, error) {
	return artifact.RequireCanonicalJSON[recipecontract.TimestampedAlignment](ctx, reader, alignmentContract, id)
}
