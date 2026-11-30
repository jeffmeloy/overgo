package mediacapability

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAnyHeldClipIsPreparedForTheEditorOrRefused verifies that the serving
// boundary prepares held clips of every Wan output shape with fitting recorded
// in overgo.source-video-record.v1 and refuses uneditable clips by name before
// any model session loads.
func TestAnyHeldClipIsPreparedForTheEditorOrRefused(t *testing.T) {
	t.Parallel()
	models := t.TempDir()
	editDir := filepath.Join(models, "LiveEdit")
	wanDir, checkpoint := latentvideo.LiveEditArtifacts(editDir)
	testcheck.NoError(t, os.MkdirAll(editDir, 0o700))
	testcheck.NoError(t, os.MkdirAll(wanDir, 0o700))
	testcheck.NoError(t, os.WriteFile(checkpoint, []byte("not-a-checkpoint"), 0o600))
	cfg := `{"dim":16,"ffn_dim":32,"freq_dim":16,"in_dim":16,"out_dim":16,"num_heads":2,"num_layers":1,"text_len":512,"eps":1e-6}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(wanDir, "config.json"), []byte(cfg), 0o600))
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(wanDir, "diffusion_pytorch_model.safetensors"),
		map[string][]float32{"patch_embedding.weight": make([]float32, 16*16*1*2*2)},
		map[string][]int{"patch_embedding.weight": {16, 16, 1, 2, 2}},
		nil,
	))

	store := overgodbtest.Open(t, t.TempDir())
	makeGIF := func(key string, frames, width, height int) artifact.ID {
		t.Helper()
		palette := color.Palette{color.RGBA{R: 30, G: 60, B: 90, A: 255}, color.RGBA{R: 180, G: 90, B: 40, A: 255}}
		anim := &gif.GIF{
			Config: image.Config{ColorModel: palette, Width: width, Height: height},
			Image:  make([]*image.Paletted, frames),
			Delay:  make([]int, frames),
		}
		rect := image.Rect(0, 0, width, height)
		for i := range frames {
			img := image.NewPaletted(rect, palette)
			for p := range img.Pix {
				img.Pix[p] = byte(i % 2)
			}
			anim.Image[i] = img
			anim.Delay[i] = 6
		}
		var buf bytes.Buffer
		testcheck.NoError(t, gif.EncodeAll(&buf, anim))
		content := testcheck.Must(latentvideo.VideoContent(latentvideo.EncodedVideo{
			Data: buf.Bytes(), MediaType: media.GIFMediaType, Channels: media.RGBChannels, Frames: frames, Width: width, Height: height, FPS: 16,
		}))(t)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: key, Contents: []artifact.Content{content}}))(t)
		return content.Descriptor.ID
	}

	// Control 77f 960x544 clip fits to 832x480 69f and records fitting in the run's input record.
	controlID := makeGIF("test/control-77f", 77, 960, 544)
	prepared := testcheck.Must(latentvideo.PrepareEditClip(t.Context(), store, editDir, controlID))(t)
	mapped := testcheck.Must(capabilityruntime.InputContent("overgo.source-video-record.v1", prepared.Record()))(t)
	if !bytes.Contains(mapped.Data, []byte(`"source_width":960`)) || !bytes.Contains(mapped.Data, []byte(`"source_frames":77`)) || !bytes.Contains(mapped.Data, []byte(`"frames":69`)) {
		t.Fatalf("overgo.source-video-record.v1 omitted fitting details: %s", mapped.Data)
	}

	// Through resolveEditForm + ResolveClipRequest, refused clips fail by name before any model loads.
	loads := 0
	executor := resolveEditForm(
		latentvideo.ResolveClipRequest,
		func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
			loads++
			return nil, nil
		},
		func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, latentvideo.ReferenceEditRequest, artifact.Content) (any, error) {
			loads++
			return nil, nil
		},
	)
	shortID := makeGIF("test/short-17f", 17, 832, 480)
	webm := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "video/webm", Schema: "test.webm.v1"}.OwnedContentBytes([]byte("webm")))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test/webm", Contents: []artifact.Content{webm}}))(t)
	missingID := testutil.ArtifactID(t, artifact.KindFile, "missing-clip")

	for _, refusal := range []struct {
		name string
		id   artifact.ID
		want string
	}{
		{"too-short-17f", shortID, "17 frames"},
		{"unsupported-webm", webm.Descriptor.ID, "video/webm"},
		{"missing-artifact", missingID, missingID.String()},
	} {
		raw := testcheck.Must(json.Marshal(latentvideo.ReferenceEditRequest{Prompt: "turn the sky blue", Seed: 1, SourceArtifact: refusal.id}))(t)
		_, err := executor(t.Context(), store, editDir, modelrecipe.CapabilityEvidenceSelection{}, string(raw))
		if err == nil || !strings.Contains(err.Error(), refusal.want) {
			t.Errorf("%s: err = %v; want refusal containing %q", refusal.name, err, refusal.want)
		}
	}
	if loads != 0 {
		t.Fatalf("refused clip requests invoked model serving %d times; want 0", loads)
	}
}
