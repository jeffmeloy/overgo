package mediacapability

import (
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/latentimage"
	"overgo/internal/latentmusic"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/oscillatorimage"
	"overgo/internal/recipecontract"
	"overgo/internal/seriesforecast"
	"overgo/internal/speechactivity"
	"overgo/internal/speechsynth"
	"overgo/internal/tabularicl"
	"overgo/internal/vitencoder"
)

// OutputContent turns what an executor produced into the artifact the
// store publishes and the page renders: encoded images as PNG, video as the
// GIF or MP4 it was written as, speech as WAV, a text answer as plain text
// (the contract the transcription workflow shares), a forecast and a table's predictions as the JSON their stages
// stored. The output's own type decides; a value
// outside the catalog's output vocabulary is refused rather than guessed
// at.
func OutputContent(output any) (artifact.Content, error) {
	switch value := output.(type) {
	case string:
		return modelrecipe.TextAnswerContract.OwnedContentBytes([]byte(value))
	case latentimage.EncodedImage:
		return latentimage.PNGContent(value)
	case latentvideo.EncodedVideo:
		return latentvideo.VideoContent(value)
	case oscillatorimage.EncodedVideo:
		return latentvideo.VideoContent(latentvideo.EncodedVideo{
			Data: value.Data, MediaType: value.MediaType, Frames: value.Frames,
			Channels: value.Channels, Height: value.Height, Width: value.Width, FPS: value.FPS,
		})
	case latentmusic.Audio:
		return value.Content()
	case latentmusic.Song:
		return value.Content()
	case speechsynth.Audio:
		return speechsynth.WAVContent(value)
	// A forecast and a table model's predictions are published as their stages stored them, each under its own
	// contract: a page reads the JSON and draws it.
	case vitencoder.Embedding:
		return value.Content()
	case seriesforecast.Forecast:
		return value.Content()
	case tabularicl.Prediction:
		return value.Content()
	// The spans of speech a detector heard in a recording, as its stage stored them.
	case speechactivity.EventSegments:
		return value.Content()
	case []recipecontract.ActivitySegment:
		return speechactivity.SegmentsContent(value)
	case nil:
		return artifact.Content{}, errors.New("media capability: the executor produced no output")
	default:
		return artifact.Content{}, fmt.Errorf("media capability: output type %T is not a media artifact", output)
	}
}
