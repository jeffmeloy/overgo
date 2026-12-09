//go:build modeltest

package latentvideo

import (
	"bytes"
	"encoding/json"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMP4ClipContent holds the MP4 a served clip can be written as beside the
// GIF a recorded request that names no format is written as.
//
// A request, an edit condition's record and a session key that name GIF are
// the bytes of ones that name no format, so no answer the store holds for a
// GIF request moves; an MP4 edit's condition record differs, so its answer is
// its own. The same moving frames written both ways come back as the same
// count of frames at the same size, the MP4 nearer the frames and in fewer
// bytes than the GIF. Each clip, read back from what it published as a stored
// answer is, publishes as the same artifact with its frame rate. A frame of an
// odd size, GIF bytes labelled as an MP4, and a format neither GIF nor MP4 are
// refused. An MP4 source clip is cut to the editor's size and to the most
// frames an edit policy admits, and kept whole when the policy admits it all.
func TestMP4ClipContent(t *testing.T) {
	t.Parallel()
	plain := WanRequest{Prompt: "a fox", Seed: 7, Frames: 5, Width: 32, Height: 16}
	named, moving := plain, plain
	named.Format, moving.Format = gifClip, mp4Clip
	plainBytes := testcheck.Must(json.Marshal(plain))(t)
	namedBytes := testcheck.Must(json.Marshal(named))(t)
	if !bytes.Equal(plainBytes, namedBytes) || bytes.Contains(plainBytes, []byte(`"format"`)) {
		t.Fatalf("a request naming GIF is %s, one naming no format %s", namedBytes, plainBytes)
	}
	plainKey, _ := plain.SessionKey()
	movingKey, _ := moving.SessionKey()
	if plainKey != movingKey {
		t.Fatalf("an MP4 request keys session %q, a GIF one %q: one resident generator serves both", movingKey, plainKey)
	}
	condition := ReferenceEditCondition{TextContext: []float32{1}, FramesPerChunk: 3, LocalAttention: 21, Timesteps: []int64{1000}, Sigmas: []float32{1}, Seed: 42}
	namedCondition, mp4Condition := condition, condition
	namedCondition.Format, mp4Condition.Format = gifClip, mp4Clip
	records := make([][]byte, 0, 3)
	for _, each := range []ReferenceEditCondition{condition, namedCondition, mp4Condition} {
		record := testcheck.Must(json.Marshal(each.Record()))(t)
		records = append(records, record)
	}
	if !bytes.Equal(records[0], records[1]) || bytes.Contains(records[0], []byte(`"format"`)) || bytes.Equal(records[0], records[2]) {
		t.Fatalf("edit condition records: none %s, GIF %s, MP4 %s", records[0], records[1], records[2])
	}
	unknown := ClipFormat("webm")
	clipID := testutil.ArtifactID(t, artifact.KindFile, "mp4-clip-content-source")
	if ValidateWanRequestForm(WanRequest{Prompt: "a fox", Format: unknown}) == nil ||
		validateReferenceEditRequestForm(ReferenceEditRequest{Prompt: "a fox", SourceArtifact: clipID, Format: unknown}) == nil {
		t.Fatal("a request for a WebM clip was admitted")
	}
	if _, err := newServedEncoder(t.Context(), unknown, ClipFinish{}, 16, UnitPixels); err == nil {
		t.Fatal("an encoder for a WebM clip was made")
	}

	ffmpeg, err := media.FFmpeg()
	if err != nil {
		t.Fatal("no FFmpeg to write an MP4 with: " + err.Error())
	}
	const frames, height, width, fps = 9, 96, 128, 16
	clip := movingClip(frames, height, width)
	gifVideo, mp4Video := writeTestClip(t, "", fps, clip, height, width), writeTestClip(t, mp4Clip, fps, clip, height, width)
	if gifVideo.MediaType != media.GIFMediaType || mp4Video.MediaType != media.MP4MediaType {
		t.Fatalf("clips written as %q and %q", gifVideo.MediaType, mp4Video.MediaType)
	}
	gifRatio, mp4Ratio := readBackRatio(t, gifVideo, ffmpeg, clip), readBackRatio(t, mp4Video, ffmpeg, clip)
	t.Logf("GIF %d bytes at %.2f dB, MP4 %d bytes at %.2f dB", len(gifVideo.Data), gifRatio, len(mp4Video.Data), mp4Ratio)
	if mp4Ratio <= gifRatio || len(mp4Video.Data) >= len(gifVideo.Data) {
		t.Fatalf("the MP4 is %d bytes at %.2f dB and the GIF %d bytes at %.2f dB; the MP4 is to be nearer the frames in fewer bytes",
			len(mp4Video.Data), mp4Ratio, len(gifVideo.Data), gifRatio)
	}

	for _, video := range []EncodedVideo{gifVideo, mp4Video} {
		published := testcheck.Must(VideoContent(video))(t)
		var replayed EncodedVideo
		testcheck.NoError(t, replayed.DecodeContent(published))
		again, err := VideoContent(replayed)
		if err != nil {
			t.Fatalf("a stored %s answer does not publish: %v", video.MediaType, err)
		}
		if again.Descriptor != published.Descriptor || !bytes.Equal(again.Data, published.Data) ||
			replayed.Frames != frames || replayed.Height != height || replayed.Width != width || replayed.FPS != fps {
			t.Fatalf("a %s read back is %+v as %s", video.MediaType, replayed, again.Descriptor.Schema)
		}
	}

	odd := testcheck.Must(newServedEncoder(t.Context(), mp4Clip, ClipFinish{}, fps, UnitPixels))(t)
	if err := odd.add(t.Context(), 0, make([]float32, media.RGBChannels*15*16), 15, 16); err == nil {
		t.Fatal("an MP4 frame of 16 by 15 pixels was taken")
	}
	testcheck.NoError(t, odd.Close())
	mislabelled := gifVideo
	mislabelled.MediaType = media.MP4MediaType
	if _, err := VideoContent(mislabelled); err == nil {
		t.Fatal("GIF bytes labelled as an MP4 were published")
	}
	var misread EncodedVideo
	if err := misread.DecodeContent(artifact.Content{Descriptor: artifact.Descriptor{MediaType: media.MP4MediaType}, Data: gifVideo.Data}); err == nil {
		t.Fatal("GIF bytes labelled as an MP4 were read back as one")
	}

	// A policy of one latent frame a chunk admits two latent frames when it
	// attends to one before, which is five frames at the stride of four, and nine
	// when it attends to eight: the nine-frame clip is cut to five, and is kept
	// whole.
	source := testcheck.Must(VideoContent(mp4Video))(t)
	profile := Profile{SampleFPS: fps, Policy: DenoiserPolicy{VAEStride: [3]int{4, 8, 8}}}
	for attended, want := range map[int]int{1: 5, 8: frames} {
		policy := editPolicy{FramesPerChunk: 1, LocalAttentionFrames: attended, SourceWidth: 48, SourceHeight: 64}
		cut := testcheck.Must(sourceVideoFromContent(t.Context(), source, policy, profile))(t)
		if cut.Frames != want || cut.Width != policy.SourceWidth || cut.Height != policy.SourceHeight || cut.Channels != media.RGBChannels {
			t.Fatalf("attending to %d frames, the MP4 source is cut to %d frames of %dx%d, want %d of %dx%d",
				attended, cut.Frames, cut.Width, cut.Height, want, policy.SourceWidth, policy.SourceHeight)
		}
	}
}
