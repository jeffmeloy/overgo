package latentvideo

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func syntheticLiveEditDir(t *testing.T) string {
	t.Helper()
	models := t.TempDir()
	editDir := filepath.Join(models, "LiveEdit")
	wanDir, checkpoint := LiveEditArtifacts(editDir)
	testcheck.NoError(t, os.MkdirAll(editDir, 0o700))
	testcheck.NoError(t, os.MkdirAll(wanDir, 0o700))
	// Non-checkpoint stub proves PrepareEditClip and refused ResolveClipRequest never open model weights.
	testcheck.NoError(t, os.WriteFile(checkpoint, []byte("not-a-checkpoint"), 0o600))
	cfg := `{"dim":16,"ffn_dim":32,"freq_dim":16,"in_dim":16,"out_dim":16,"num_heads":2,"num_layers":1,"text_len":512,"eps":1e-6}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(wanDir, "config.json"), []byte(cfg), 0o600))
	patch := make([]float32, 16*16*1*2*2)
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(wanDir, "diffusion_pytorch_model.safetensors"),
		map[string][]float32{"patch_embedding.weight": patch},
		map[string][]int{"patch_embedding.weight": {16, 16, 1, 2, 2}},
		nil,
	))
	return editDir
}

func syntheticHeldGIF(t *testing.T, frames, width, height int) artifact.Content {
	t.Helper()
	palette := color.Palette{
		color.RGBA{R: 20, G: 40, B: 80, A: 255},
		color.RGBA{R: 200, G: 120, B: 60, A: 255},
	}
	anim := &gif.GIF{
		Config: image.Config{ColorModel: palette, Width: width, Height: height},
		Image:  make([]*image.Paletted, frames),
		Delay:  make([]int, frames),
	}
	rect := image.Rect(0, 0, width, height)
	for i := range frames {
		img := image.NewPaletted(rect, palette)
		for y := range height {
			row := img.Pix[y*img.Stride : y*img.Stride+width]
			fill := byte((i + y/16) % 2)
			for x := range width {
				row[x] = fill
			}
		}
		anim.Image[i] = img
		anim.Delay[i] = 6
	}
	var buf bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&buf, anim))
	return testcheck.Must(VideoContent(EncodedVideo{
		Data: buf.Bytes(), MediaType: media.GIFMediaType,
		Channels: media.RGBChannels, Frames: frames, Width: width, Height: height, FPS: 16,
	}))(t)
}

func syntheticHeldMP4(t *testing.T, ffmpeg string, frames, width, height int) artifact.Content {
	t.Helper()
	enc := testcheck.Must(NewMP4Encoder(t.Context(), ffmpeg, 16, UnitPixels))(t)
	plane := width * height
	framePixels := make([]float32, media.RGBChannels*plane)
	for i := range frames {
		v := float32(i%8) / 8
		for p := range framePixels {
			framePixels[p] = v
		}
		testcheck.NoError(t, enc.Add(i, framePixels, height, width))
	}
	video := testcheck.Must(enc.Finish())(t)
	return testcheck.Must(VideoContent(video))(t)
}

// TestAnyHeldClipIsPreparedForTheEditorOrRefused verifies liveedit-clips/prepare:
// every clip shape overgo produces (Wan 81f and official 33f at 832x480, InP 81f
// at 480x768, Control 77f at 960x544) is prepared to LiveEdit's trained 832x480
// chunk-aligned geometry with fitting stated in its record, and clips that
// cannot be edited are refused by name before any model loads.
func TestAnyHeldClipIsPreparedForTheEditorOrRefused(t *testing.T) {
	t.Parallel()
	editDir := syntheticLiveEditDir(t)
	store := overgodbtest.Open(t, t.TempDir())

	cases := []struct {
		name          string
		frames        int
		width, height int
		wantFrames    int
		wantFitted    bool
		wantCroppedW  int
		wantCroppedH  int
	}{
		{name: "wan-81f-832x480", frames: 81, width: 832, height: 480, wantFrames: 81, wantFitted: false},
		{name: "official-33f-832x480", frames: 33, width: 832, height: 480, wantFrames: 33, wantFitted: false},
		{name: "inp-81f-480x768", frames: 81, width: 480, height: 768, wantFrames: 81, wantFitted: true, wantCroppedW: 480, wantCroppedH: 276},
		{name: "control-77f-960x544", frames: 77, width: 960, height: 544, wantFrames: 69, wantFitted: true, wantCroppedW: 942, wantCroppedH: 544},
	}
	checkPrepared := func(t *testing.T, content artifact.Content, tc struct {
		name          string
		frames        int
		width, height int
		wantFrames    int
		wantFitted    bool
		wantCroppedW  int
		wantCroppedH  int
	}) {
		t.Helper()
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test/clip/" + tc.name + "/" + content.Descriptor.MediaType, Contents: []artifact.Content{content}}))(t)
		prepared := testcheck.Must(PrepareEditClip(t.Context(), store, editDir, content.Descriptor.ID))(t)
		if prepared.Width != 832 || prepared.Height != 480 || prepared.Frames != tc.wantFrames || prepared.Channels != media.RGBChannels {
			t.Fatalf("%s (%s): got %dx%d %df, want 832x480 %df", tc.name, content.Descriptor.MediaType, prepared.Width, prepared.Height, prepared.Frames, tc.wantFrames)
		}
		recordBytes := testcheck.Must(json.Marshal(prepared.Record()))(t)
		if !tc.wantFitted {
			if prepared.Fitted != nil || bytes.Contains(recordBytes, []byte(`"fitted"`)) {
				t.Fatalf("%s (%s): already-exact clip recorded fitting %+v", tc.name, content.Descriptor.MediaType, prepared.Fitted)
			}
			return
		}
		if prepared.Fitted == nil {
			t.Fatalf("%s (%s): fitted clip has nil SourceFitting", tc.name, content.Descriptor.MediaType)
		}
		f := prepared.Fitted
		if f.SourceWidth != tc.width || f.SourceHeight != tc.height || f.SourceFrames != tc.frames ||
			f.Width != 832 || f.Height != 480 || f.Frames != tc.wantFrames ||
			f.CroppedWidth != tc.wantCroppedW || f.CroppedHeight != tc.wantCroppedH {
			t.Fatalf("%s (%s): fitted = %+v", tc.name, content.Descriptor.MediaType, f)
		}
		if !bytes.Contains(recordBytes, []byte(`"fitted"`)) {
			t.Fatalf("%s (%s): SourceVideo.Record() omitted fitted field: %s", tc.name, content.Descriptor.MediaType, recordBytes)
		}
	}

	for _, tc := range cases {
		t.Run("gif/"+tc.name, func(t *testing.T) {
			checkPrepared(t, syntheticHeldGIF(t, tc.frames, tc.width, tc.height), tc)
		})
	}
	if ffmpeg, err := media.FFmpeg(); err == nil {
		for _, tc := range cases {
			t.Run("mp4/"+tc.name, func(t *testing.T) {
				checkPrepared(t, syntheticHeldMP4(t, ffmpeg, tc.frames, tc.width, tc.height), tc)
			})
		}
	}

	// Refusals before any model loads: too-short clip, unsupported media type, missing artifact, bad PNG size.
	shortGIF := syntheticHeldGIF(t, 17, 832, 480)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test/short-gif", Contents: []artifact.Content{shortGIF}}))(t)
	if _, err := PrepareEditClip(t.Context(), store, editDir, shortGIF.Descriptor.ID); err == nil || !strings.Contains(err.Error(), "17 frames") {
		t.Fatalf("too-short GIF err = %v; want refusal naming 17 frames", err)
	}
	webm := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "video/webm", Schema: "test.webm.v1"}.OwnedContentBytes([]byte("webm")))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test/webm", Contents: []artifact.Content{webm}}))(t)
	if _, err := PrepareEditClip(t.Context(), store, editDir, webm.Descriptor.ID); err == nil || !strings.Contains(err.Error(), "video/webm") {
		t.Fatalf("unsupported media err = %v; want refusal naming video/webm", err)
	}
	absent := testutil.ArtifactID(t, artifact.KindFile, "absent-clip")
	if _, err := PrepareEditClip(t.Context(), store, editDir, absent); err == nil || !strings.Contains(err.Error(), absent.String()) {
		t.Fatalf("absent clip err = %v; want refusal naming artifact id", err)
	}
	oddPNG := testcheck.Must(SourceFramesContent(SourceVideo{
		Pixels: make([]float32, media.RGBChannels*21*14*16), Channels: media.RGBChannels, Frames: 21, Height: 14, Width: 16,
	}))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test/odd-png", Contents: []artifact.Content{oddPNG}}))(t)
	if _, err := PrepareEditClip(t.Context(), store, editDir, oddPNG.Descriptor.ID); err == nil {
		t.Fatal("non-VAE-divisible PNG frames were admitted")
	}
}
