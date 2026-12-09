package latentvideo

import (
	"bytes"
	"context"
	"image"
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// movingClip is a clip of smooth colour waves that move a few pixels a frame,
// planar, from 0 to 1: the kind of picture a generator draws, which a palette
// dithers and H.264 keeps.
func movingClip(frames, height, width int) [][]float32 {
	clip := make([][]float32, frames)
	plane := height * width
	for frame := range clip {
		clip[frame] = make([]float32, media.RGBChannels*plane)
		for channel := range media.RGBChannels {
			for at := range plane {
				x, y := float64(at%width+3*frame), float64(at/width)
				wave := math.Sin(2*math.Pi*x/float64(width)+float64(channel)) * math.Cos(math.Pi*y/float64(height)+float64(frame)/8)
				clip[frame][channel*plane+at] = float32(0.5 + 0.4*wave)
			}
		}
	}
	return clip
}

// writeTestClip writes the clip in the format through the encoder a served
// request is written by.
func writeTestClip(t *testing.T, format ClipFormat, fps int, clip [][]float32, height, width int) EncodedVideo {
	t.Helper()
	encoder := testcheck.Must(newServedEncoder(t.Context(), format, ClipFinish{}, fps, UnitPixels))(t)
	video, err := writeClip(t.Context(), encoder, func(sink VideoFrameSink) error {
		for index, frame := range clip {
			if err := sink(index, frame, height, width); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("format %q: %v", format, err)
	}
	return video
}

// readBackRatio is the peak signal-to-noise ratio, in dB, of a written clip's frames read back against the frames it
// was written from, unit-range planar RGB: the higher, the nearer, as a lower mean squared error. A GIF is read by the
// GIF decoder and an MP4 through ffmpeg; a clip that comes back at another count of frames or size fails the test.
func readBackRatio(t *testing.T, video EncodedVideo, ffmpeg string, clip [][]float32) float64 {
	t.Helper()
	height, width := video.Height, video.Width
	var decoded []image.Image
	if video.MediaType == media.GIFMediaType {
		decoded = testcheck.Must(media.DecodeGIF(bytes.NewReader(video.Data), 2*len(clip)))(t)
	} else {
		decoded = testcheck.Must(media.DecodeEncodedVideo(t.Context(), video.Data, ffmpeg, float64(video.FPS), 2*len(clip)))(t)
	}
	if len(decoded) != len(clip) || decoded[0].Bounds().Dx() != width || decoded[0].Bounds().Dy() != height {
		t.Fatalf("the %s comes back as %d frames of %v, written as %d of %dx%d", video.MediaType, len(decoded), decoded[0].Bounds(), len(clip), width, height)
	}
	var squared float64
	for frame, picture := range decoded {
		bounds := picture.Bounds()
		for at := range height * width {
			red, green, blue, _ := picture.At(bounds.Min.X+at%width, bounds.Min.Y+at/width).RGBA()
			for channel, value := range []uint32{red, green, blue} {
				apart := float64(value>>8) - float64(encodeVideoByte(clip[frame][channel*height*width+at], UnitPixels))
				squared += apart * apart
			}
		}
	}
	return 20 * math.Log10(math.MaxUint8/math.Sqrt(squared/float64(len(decoded)*media.RGBChannels*height*width)))
}

// TestRepeatedGIFRequestReplaysAndPublishes holds a repeated video request to
// its first answer. The first is served by a stand-in generator through the
// served stages and published; the second is answered by the store from the
// clip it holds, read back with the frame rate its delays show. That clip
// publishes as the artifact the first did: a clip read back with no rate is
// refused by the publish check, and a repeated request fails where its first
// was served.
func TestRepeatedGIFRequestReplaysAndPublishes(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	defer func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	}()
	profile := testcheck.Must(declaredProfile())(t)
	profileContent := testcheck.Must(profile.Content())(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "wan-gif-replay-fixture")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "test/artifact/" + model.String(), Artifacts: []artifact.Descriptor{{ID: model}}, Contents: []artifact.Content{profileContent},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, model, profile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	const frames, height, width = 5, 16, 32
	request := WanRequest{Prompt: "a fox", Seed: 7, Frames: frames, Width: width, Height: height, Steps: 2}
	content := testcheck.Must(capabilityruntime.InputContent("overgo.video-gen-input.v1", request))(t)
	input := definition.Inputs[0]
	inputs := map[recipe.PortName]workflowruntime.Value{input.Name: workflowruntime.ArtifactValue(input.Data, request, content)}
	key := capabilityruntime.RunKeyOf[WanRequest](definition, content)
	clip := movingClip(frames, height, width)
	served, _, err := capabilityruntime.ExecuteMeasured[EncodedVideo](t.Context(), store, model, program, key, inputs, func(runtime *workflowruntime.Runtime) error {
		return registerWanRuntime(runtime, model, func(ctx context.Context, request WanRequest) (EncodedVideo, error) {
			encoder, err := newServedEncoder(ctx, request.Format, request.ClipFinish, profile.SampleFPS, UnitPixels)
			if err != nil {
				return EncodedVideo{}, err
			}
			return writeClip(ctx, encoder, func(sink VideoFrameSink) error {
				for index, frame := range clip {
					if err := sink(index, frame, height, width); err != nil {
						return err
					}
				}
				return nil
			})
		})
	})
	testcheck.NoError(t, err)
	replayed, _, err := capabilityruntime.ExecuteMeasured[EncodedVideo](t.Context(), store, model, program, key, inputs, nil)
	testcheck.NoError(t, err)
	if replayed.Data == nil {
		t.Fatal("the store holds no answer to the request it served")
	}
	first := testcheck.Must(VideoContent(served))(t)
	again, err := VideoContent(replayed)
	if err != nil {
		t.Fatalf("the repeated request's GIF, read back at %d frames a second, does not publish: %v", replayed.FPS, err)
	}
	if again.Descriptor != first.Descriptor || replayed.FPS != profile.SampleFPS || replayed.Frames != frames {
		t.Fatalf("the repeated request publishes %s from %d frames at %d a second; the first published %s from %d at %d",
			again.Descriptor.ID, replayed.Frames, replayed.FPS, first.Descriptor.ID, served.Frames, served.FPS)
	}
}
