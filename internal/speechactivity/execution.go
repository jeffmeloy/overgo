package speechactivity

import (
	"context"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
)

var activityContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-activity/v1"}

// DetectionWorkspace owns reusable numeric scratch for one synchronous caller.
// Its zero value is usable. Separate slots must never share it concurrently.
type DetectionWorkspace struct {
	frontend audiodsp.Workspace
	network  Workspace
}

// DetectDecoded executes the offline detector on caller-admitted PCM.
// The caller binds the decoded samples to source; the detector checks format,
// sample bounds and finite values without reading or copying encoded audio.
func (d *Detector) DetectDecoded(ctx context.Context, source recipecontract.AudioReference, audio media.DecodedAudio, w *DetectionWorkspace) (recipecontract.ActivitySegments, artifact.ID, error) {
	if d == nil || d.frontend == nil || ctx == nil || w == nil || !frontendReads(audio, d.profile.Frontend, d.memoryBytes) {
		return recipecontract.ActivitySegments{}, artifact.ID{}, errors.New("speech activity: invalid decoded input")
	}
	if err := source.Validate(); err != nil {
		return recipecontract.ActivitySegments{}, artifact.ID{}, err
	}
	segments, err := offlineSegments(ctx, d.network, d.frontend, d.profile.Frontend, audio.Samples, *d.profile.Offline, d.memoryBytes, w)
	if err != nil {
		return recipecontract.ActivitySegments{}, artifact.ID{}, err
	}
	result := recipecontract.ActivitySegments{Source: source, Segments: segments}
	if err := result.Validate(); err != nil {
		return recipecontract.ActivitySegments{}, artifact.ID{}, err
	}
	content, err := artifact.JSONContent(activityContract, result)
	if err != nil {
		return recipecontract.ActivitySegments{}, artifact.ID{}, err
	}
	batch, err := artifact.NewDocumentBatch("audio-activity/"+content.Descriptor.ID.String(), []artifact.Content{content}, artifact.DependencyLineage(content.Descriptor.ID, d.definition.ID, source.Audio, source.Profile), nil)
	if err == nil {
		_, err = artifact.Publish(ctx, d.repository, batch)
	}
	if err != nil {
		return recipecontract.ActivitySegments{}, artifact.ID{}, err
	}
	return result, content.Descriptor.ID, nil
}

// frontendReads reports whether decoded audio is what a frontend reads: one
// channel of float samples at its rate, within the sample budget.
func frontendReads(audio media.DecodedAudio, config audiodsp.FrontendConfig, memoryBytes uint64) bool {
	return len(audio.Samples) != 0 && audio.Format.Channels == 1 && audio.Format.SampleRate == uint64(config.SampleRate) &&
		audio.Format.Encoding == "pcm-f32le" && uint64(len(audio.Samples)) <= memoryBytes/4
}
