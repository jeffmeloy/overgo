//go:build modeltest

package vitencoder

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The depth section as the MOSS Ultra workflow runs it at 1024 x 576 (comfy-recorder/record-rest, pass-1): the
// recorder's picture scaled to the canvas (612:514, lanczos, centre crop), the preprocessor at its resolution of 512
// (612:438), the map scaled back to the canvas (612:439, bilinear, no crop), and the preview of it ComfyUI kept (667).
const (
	depthRecording  = "fixtures/comfy/moss-ultra/recordings/pass-1/depth-control.json"
	depthPreview    = "667"
	depthPicture    = "8f6948d0518656d9d19c2dc797e05e95fd990e37d84eadf0436d52be9de53d8a"
	depthResolution = 512
	depthWidth      = 1024
	depthHeight     = 576
)

func readDepthFile(t *testing.T, path, digest string) []byte {
	t.Helper()
	data := testcheck.Must(os.ReadFile(path))(t)
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != digest {
		t.Fatalf("%s hashes %x; want %s", path, sum, digest)
	}
	return data
}

func recordedDepthPicture(t *testing.T) image.Image {
	t.Helper()
	path := testcheck.Must(dataroot.Resolve())(t).References("comfy", "moss-ultra", "overgo-recorder-input.png")
	return testcheck.Must(png.Decode(bytes.NewReader(readDepthFile(t, path, depthPicture))))(t)
}

// The two pictures are already at the trained size. Reading the normalized
// planes directly gives an independent oracle before any range adjustment.
func TestClipDepthKeepsRawValuesAcrossFrames(t *testing.T) {
	m := testcheck.Must(LoadDepthAnything(filepath.Join(testutil.ModelArtifactDir(t, "depth-anything-v2-small"), "depth_anything_v2_vits.pth")))(t)
	side := m.spec.InputSize
	area := side * side
	clip := make([]float32, 2*area*channels)
	pixels := make([]float32, len(clip))
	levels := testcheck.Must(media.ScaleLikeComfyUI(recordedDepthPicture(t), side, side))(t)
	for i := range 2 * area {
		index := i
		if i >= area {
			index = 2*area - 1 - i
		}
		for c := range channels {
			level := levels[index*channels+c]
			clip[i*channels+c] = float32(level) / 255
			pixels[(i/area*channels+c)*area+i%area] = float32((float64(level)/255 - m.spec.Mean[c]) / m.spec.Std[c])
		}
	}
	type reader func([]float32, int, int) ([]float32, error)
	check := func(t *testing.T, read, forward reader) {
		t.Helper()
		got := testcheck.Must(read(clip, side, side))(t)
		if len(got) != 2*area || slices.Equal(got[:area], got[area:]) {
			t.Fatal("expected two distinct source-sized planes")
		}
		for frame := range 2 {
			want := testcheck.Must(forward(pixels[frame*area*channels:(frame+1)*area*channels], side, side))(t)
			for i, v := range want {
				if got[frame*area+i] != v {
					t.Fatalf("frame %d pixel %d: got %g want raw %g", frame, i, got[frame*area+i], v)
				}
			}
		}
	}
	t.Run("host", func(t *testing.T) {
		if _, err := m.RawDepth(clip[1:], side, side); err == nil {
			t.Fatal("read partial RGB frame")
		}
		if _, _, _, err := m.DepthMap(clip, side, side, side); err == nil {
			t.Fatal("single-picture preview accepted a clip")
		}
		check(t, m.RawDepth, m.Depth)
	})
	t.Run("card", func(t *testing.T) {
		session := testcheck.Must(graphruntime.NewResidentSession(device.DefaultOrdinal()))(t)
		t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
		card := m.OpenCard(session)
		t.Cleanup(func() { testcheck.NoError(t, card.Close()) })
		check(t, func(unit []float32, h, w int) ([]float32, error) { return card.RawDepth(t.Context(), unit, h, w) },
			func(p []float32, h, w int) ([]float32, error) { return card.depth(t.Context(), p, h, w) })
	})
}

// TestDepthMapIsWithinOneLevelOfTheRecordedOne holds overgo's Depth Anything V2 Small (moss-ultra-sections/depth) to
// the MOSS Ultra workflow's depth map as ComfyUI made it: the checkpoint the workflow loads, read from its PyTorch file
// through internal/vitencoder's DINOv2 encoder and the DPT head, given the section's picture and run as
// comfyui_controlnet_aux's DepthAnythingV2Preprocessor runs it, then scaled to the canvas as ComfyUI's ImageScale scales
// it and kept as PreviewImage keeps a picture, gives every pixel of ComfyUI's preview within one 8-bit level.
func TestDepthMapIsWithinOneLevelOfTheRecordedOne(t *testing.T) {
	model := testcheck.Must(LoadDepthAnything(filepath.Join(testutil.ModelArtifactDir(t, "depth-anything-v2-small"), "depth_anything_v2_vits.pth")))(t)
	holdDepthMapToTheRecording(t, model.DepthMap)
}

// TestTheCardsDepthMapIsWithinOneLevelOfTheRecordedOne holds the depth model on the card (DepthCard, moss-depth-card)
// to ComfyUI's depth map as the host's is held: every pixel of ComfyUI's preview within one 8-bit level. The host's
// estimate took 7.8 s at the workflow's size, on about 24 cores.
func TestTheCardsDepthMapIsWithinOneLevelOfTheRecordedOne(t *testing.T) {
	model := testcheck.Must(LoadDepthAnything(filepath.Join(testutil.ModelArtifactDir(t, "depth-anything-v2-small"), "depth_anything_v2_vits.pth")))(t)
	session := testcheck.Must(graphruntime.NewResidentSession(device.DefaultOrdinal()))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	card := model.OpenCard(session)
	t.Cleanup(func() { testcheck.NoError(t, card.Close()) })
	holdDepthMapToTheRecording(t, func(unit []float32, height, width, resolution int) ([]uint8, int, int, error) {
		began := time.Now()
		defer func() { t.Logf("the card's map took %v", time.Since(began).Round(time.Millisecond)) }()
		return card.DepthMap(t.Context(), unit, height, width, resolution)
	})
}

// holdDepthMapToTheRecording reads the section's picture as ComfyUI holds it on the canvas, maps it with depthMap, and
// holds the map, scaled to the canvas as ComfyUI's ImageScale scales it, within one 8-bit level of ComfyUI's preview.
func holdDepthMapToTheRecording(t *testing.T, depthMap func(unit []float32, height, width, resolution int) ([]uint8, int, int, error)) {
	t.Helper()
	repo := testcheck.RepoRoot(t)
	references := testcheck.Must(dataroot.Resolve())(t).References("comfy", "moss-ultra")
	var recording struct {
		Set   map[string]any `json:"set"`
		Files []struct {
			Node   string `json:"node"`
			Name   string `json:"name"`
			SHA256 string `json:"sha256"`
		} `json:"files"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, filepath.FromSlash(depthRecording))))(t), &recording))
	if recording.Set["513.image"] != "overgo-recorder-input.png" || recording.Set["690.megapixels"] != 0.5625 {
		t.Fatalf("the recording set %v; want the recorder's picture at 1024 x 576", recording.Set)
	}
	var preview image.Image
	for _, file := range recording.Files {
		if file.Node == depthPreview {
			data := readDepthFile(t, filepath.Join(references, "pass-1", "depth-control", file.Name), file.SHA256)
			preview = testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
		}
	}
	if preview == nil || preview.Bounds().Dx() != depthWidth || preview.Bounds().Dy() != depthHeight {
		t.Fatalf("the recording keeps no %d x %d preview of the depth map", depthWidth, depthHeight)
	}
	picture := recordedDepthPicture(t)

	// The section's picture as ComfyUI holds it on the canvas.
	levels := testcheck.Must(media.ScaleLikeComfyUI(picture, depthWidth, depthHeight))(t)
	unit := make([]float32, len(levels))
	for index, level := range levels {
		unit[index] = float32(level) / media.UnitLevels
	}
	detected, mapHeight, mapWidth := func() ([]uint8, int, int) {
		detected, mapHeight, mapWidth, err := depthMap(unit, depthHeight, depthWidth, depthResolution)
		testcheck.NoError(t, err)
		return detected, mapHeight, mapWidth
	}()
	if mapHeight != 512 || mapWidth != 910 {
		t.Fatalf("the map is %d x %d; want the preprocessor's 910 x 512", mapWidth, mapHeight)
	}
	shown := make([]float32, len(detected))
	for index, level := range detected {
		shown[index] = float32(level) / media.UnitLevels
	}
	canvas := testcheck.Must(media.BilinearLikeComfyUI(shown, mapHeight, mapWidth, 1, depthHeight, depthWidth))(t)
	var counts [256]int
	worst := 0
	for y := range depthHeight {
		for x := range depthWidth {
			got := int(uint8(min(max(canvas[y*depthWidth+x]*255, 0), 255)))
			r, g, b, _ := preview.At(x, y).RGBA()
			want := int(r >> 8)
			if int(g>>8) != want || int(b>>8) != want {
				t.Fatalf("the preview's pixel (%d, %d) is not grey", x, y)
			}
			difference := max(got-want, want-got)
			counts[difference]++
			worst = max(worst, difference)
		}
	}
	t.Logf("of %d pixels: %d equal, %d one level off, %d more; the worst %d levels", depthWidth*depthHeight, counts[0], counts[1], depthWidth*depthHeight-counts[0]-counts[1], worst)
	if worst > 1 {
		t.Errorf("the depth map lies up to %d levels from ComfyUI's; want within one", worst)
	}
}
