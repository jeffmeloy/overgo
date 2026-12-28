package speechactivity

import (
	"context"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
)

// RequireSegments loads canonical activity output for source-bound composition.
func RequireSegments(ctx context.Context, reader artifact.Reader, id artifact.ID) (recipecontract.ActivitySegments, error) {
	return artifact.RequireCanonicalJSON[recipecontract.ActivitySegments](ctx, reader, activityContract, id)
}

// SpeechTurnsContract is shared by the diarizer and consumers of saved
// analysis. Reading source-bound turns requires no recognition runtime.
func SpeechTurnsContract() artifact.DocumentContract {
	return artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/speech-turns/v1"}
}

func RequireSpeechTurns(ctx context.Context, reader artifact.Reader, id artifact.ID) (recipecontract.SpeechTurns, error) {
	return artifact.RequireCanonicalJSON[recipecontract.SpeechTurns](ctx, reader, SpeechTurnsContract(), id)
}

// SavedAnalysis finds only canonical results bound to the exact recording.
// Keep diarization runs separate. Independent classifiers can use the same
// token for different voices and disagree on where a turn begins.
func SavedAnalysis(ctx context.Context, reader artifact.Reader, file artifact.ID, samples int) ([][]recipecontract.SpeechTurn, []recipecontract.ActivitySegment, error) {
	children, err := reader.Children(ctx, file)
	if err != nil {
		return nil, nil, err
	}
	var turns [][]recipecontract.SpeechTurn
	var activity []recipecontract.ActivitySegment
	for _, edge := range children {
		if edge.Child.Kind() != artifact.KindOutput {
			continue
		}
		info, found, err := reader.Artifact(ctx, edge.Child)
		if err != nil {
			return nil, nil, err
		}
		if !found {
			continue
		}
		switch info.Schema {
		case SpeechTurnsContract().Schema:
			result, err := RequireSpeechTurns(ctx, reader, edge.Child)
			if err != nil {
				return nil, nil, err
			}
			if result.Source.Audio == file && len(result.Turns) > 0 {
				turns = append(turns, result.Turns)
			}
		case activityContract.Schema:
			result, err := RequireSegments(ctx, reader, edge.Child)
			if err != nil {
				return nil, nil, err
			}
			if result.Source.Audio == file {
				activity = append(activity, result.Segments...)
			}
		}
	}
	if len(turns) == 0 && len(activity) == 0 && samples <= PageSamples {
		activity, err = savedPageSegments(ctx, reader, file)
	}
	return turns, activity, err
}

// savedPageSegments recovers only detector outputs produced for this exact
// page request. Its output alone carries no source, so a matching file name
// or a run citing the recording as an incidental input is insufficient.
func savedPageSegments(ctx context.Context, reader artifact.Reader, file artifact.ID) ([]recipecontract.ActivitySegment, error) {
	info, found, err := reader.Artifact(ctx, file)
	if err != nil || !found || info.Size > PageMemoryBytes {
		return nil, err
	}
	content, found, err := artifact.ReadContent(ctx, reader, file)
	if err != nil || !found {
		return nil, err
	}
	ids, err := pageOutputs(ctx, reader, content.Data, segmentsContract.Schema)
	if err != nil {
		return nil, err
	}
	var segments []recipecontract.ActivitySegment
	for _, id := range ids {
		spans, err := artifact.RequireJSON[[]recipecontract.ActivitySegment](ctx, reader, segmentsContract, id)
		if err != nil {
			return nil, err
		}
		for _, s := range spans {
			if err := s.Span.Validate(); err != nil {
				return nil, err
			}
			segments = append(segments, s)
		}
	}
	return segments, nil
}

// SavedEvents keeps only unambiguous observations of these exact bytes.
// Runs can repeat a recording. If detectors disagree, do not pick one
// according to store order or combine conflicting timelines.
func SavedEvents(ctx context.Context, reader artifact.Reader, audio []byte) (EventSegments, error) {
	ids, err := pageOutputs(ctx, reader, audio, eventsContract.Schema)
	if err != nil || len(ids) != 1 {
		return nil, err
	}
	return artifact.RequireJSON[EventSegments](ctx, reader, eventsContract, ids[0])
}

func pageOutputs(ctx context.Context, reader artifact.Reader, audio []byte, schema string) ([]artifact.ID, error) {
	request, err := capabilityruntime.RequestContent(string(recipe.TaskActivityDetection), pageDetection(audio))
	if err != nil {
		return nil, err
	}
	children, err := reader.Children(ctx, request.Descriptor.ID)
	if err != nil {
		return nil, err
	}
	var ids []artifact.ID
	for _, edge := range children {
		if edge.Child.Kind() != artifact.KindRun || edge.Relation != artifact.RelationDependsOn {
			continue
		}
		run, err := runrecord.RequireExactRun(ctx, reader, edge.Child)
		if err != nil {
			return nil, err
		}
		if run.Outcome != runrecord.OutcomeSucceeded || run.Request != request.Descriptor.ID {
			continue
		}
		for _, id := range run.Outputs {
			info, ok, err := reader.Artifact(ctx, id)
			if err != nil {
				return nil, err
			}
			if ok && info.Schema == schema && !slices.Contains(ids, id) {
				ids = append(ids, id)
			}
		}
	}
	return ids, nil
}
