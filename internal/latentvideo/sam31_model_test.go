//go:build modeltest

package latentvideo

import (
	"bytes"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// These are the original speaker, smaller listener and passing screen of
// TestAvatarCharacterReplacement, at 24 fps. The incoming mask is from
// ComfyUI 892d255e7 nodes 741-743, not inferred from the desired result.
const (
	stageW      = 720
	stageH      = 576
	stageFrames = 56
	stageArea   = stageW * stageH
)

func stageRGB(t *testing.T, path string) []byte {
	t.Helper()
	tool := testcheck.Must(media.FFmpeg())(t)
	data := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: []string{"-v", "error", "-i", path, "-vf", "scale=720:576", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"}}))(t)
	if len(data) != 3*stageFrames*stageArea {
		t.Fatalf("unexpected decoded length %d", len(data))
	}
	return data
}

// Match the original brush stroke (radius 160) and the two intervals
// where the orange panel hides the right edge and then the whole speaker.
func paintedSpeaker(frame, x, y int) bool {
	if frame >= 26 && frame < 30 || frame >= 23 && frame < 33 && x >= 336 {
		return false
	}
	dx, dy := 2*x+1-480, max(0, 320-2*y-1, 2*y+1-472)
	return dx*dx+dy*dy < 320*320
}

type replacementShot struct {
	source, manual, detected []byte
	portrait                 image.Image
	line                     media.DecodedAudio
}

func readReplacementShot(t *testing.T, exp string) replacementShot {
	t.Helper()
	dir := filepath.Join(exp, "h3-video", "avatar-ines", "sam31")
	read := func(path, digest string) []byte {
		t.Helper()
		raw := testcheck.Must(os.ReadFile(path))(t)
		if artifact.SHA256Hex(raw) != digest {
			t.Fatalf("changed comparison input %s", path)
		}
		return raw
	}
	capture := func(file, digest string) []byte { return read(filepath.Join(dir, file), digest) }
	capture("capture.json", "793280c1ac35460ff1f3c0f70ce80829f74529ab8318e0315c54cfa136d39a3f")
	capture("two.mp4", "2e678f268c41184e4069c2b171b742b095e462bcba7228335580ba0082da72b0")
	original := stageRGB(t, filepath.Join(dir, "two.mp4"))
	if artifact.SHA256Hex(original) != "52cb2e9e8f0081fdbc4a41e7e5fb1cd6027b3de50c294c553fe47eda1e3cc018" {
		t.Fatal("decoder changed reference RGB")
	}
	mask := capture("foreground.gray8", "354dfa5c2419098c37f6c5319099db51d2b02f560cf23401680c991c7fb84a9d")
	ref := capture("reference.rgb24", "a3916c6f4f91741d9dd10f6362bff1c35bd5dbcb581c57f5a14eb700e6f117ca")
	manual := bytes.Clone(original)
	var wrong, visible, overlap, union int
	for n := range stageFrames {
		var listener, speaker int
		for j := range stageArea {
			i := n*stageArea + j
			x, y := j%stageW, j/stageW
			selected := paintedSpeaker(n, x, y)
			if selected || mask[i] != 0 {
				union++
			}
			if selected && mask[i] != 0 {
				overlap++
				speaker++
			}
			if mask[i] != 0 && x >= 480 {
				listener++
			}
			for c := range 3 {
				k := 3*i + c
				if ref[k] != original[k]^mask[i] {
					t.Fatalf("wrong SAM inversion at frame %d pixel %d", n, j)
				}
				if selected {
					manual[k] = 255 - original[k]
				}
			}
		}
		if speaker > 0 {
			visible++
		}
		if (listener > 0) != (n >= 26 && n < 30) {
			t.Fatalf("wrong occlusion mask at frame %d", n)
		}
		if listener > 0 {
			wrong++
			t.Logf("SAM selected %d listener pixels on frame %d", listener, n)
		}
	}
	if visible != 52 || wrong != 4 {
		t.Fatalf("SAM intersected speaker %d and listener %d frames", visible, wrong)
	}
	t.Logf("SAM intersects the visible selection on %d frames, follows listener on %d hidden frames. Mask IoU %.4f", visible, wrong, float64(overlap)/float64(union))
	raw := read(filepath.Join(exp, "z-image-turbo", "bookstudio-client", "portrait", "output.png"), "003092bfc81b1ec1345a5ec4e359d0b757c68925517582d501c72bef25cbaa29")
	portrait := testcheck.Must(png.Decode(bytes.NewReader(raw)))(t)
	audio := read(filepath.Join(filepath.Dir(dir), "early.wav"), "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85")
	line, _, err := media.DecodeAudio(t.Context(), audio, 4*uint64(len(audio)))
	testcheck.NoError(t, err)
	return replacementShot{original, manual, ref, portrait, line}
}

// Small translations and changes of scale are scored independently for
// each template. Centering and normalizing remove brightness and contrast.
// This measures structural similarity of the eye and cheek region, not
// a general identity judgment.
func eyeSimilarity(frame, guide []byte, width, cx, cy int) float64 {
	best := -1.
	for _, step := range []int{3, 4, 5} {
		for dy := -32; dy <= 32; dy += 8 {
			for dx := -32; dx <= 32; dx += 8 {
				var a, b, aa, bb, ab float64
				for y := -12; y < 12; y++ {
					for x := -20; x < 20; x++ {
						u := float64(frame[((208+dy+y*step)*stageW+230+dx+x*step)*3+1])
						v := float64(guide[((cy+4*y)*width+cx+4*x)*3+1])
						a += u
						b += v
						aa += u * u
						bb += v * v
						ab += u * v
					}
				}
				const count = 24 * 40
				if d := (aa - a*a/count) * (bb - b*b/count); d > 0 {
					best = max(best, (ab-a*b/count)/math.Sqrt(d))
				}
			}
		}
	}
	return best
}

func (s replacementShot) score(t *testing.T, frames, portrait []byte) {
	t.Helper()
	var fixed, protected, loss, listener, edge, count, closer, after int
	for n := range stageFrames {
		base := 3 * n * stageArea
		if n < 26 || n >= 30 {
			current := frames[base:]
			if eyeSimilarity(current, portrait, 480, 240, 248) > eyeSimilarity(current, s.source[base:], stageW, 230, 208) {
				closer++
				if n >= 30 {
					after++
				}
			}
		}
		for j := range stageArea {
			x, y := j%stageW, j/stageW
			k := base + 3*j
			if paintedSpeaker(n, x, y) {
				continue
			}
			protected++
			diff := 0
			for c := range 3 {
				d := int(frames[k+c]) - int(s.source[k+c])
				diff += max(d, -d)
				if x > 0 && paintedSpeaker(n, x-1, y) {
					d -= int(frames[k+c-3]) - int(s.source[k+c-3])
					edge += max(d, -d)
					count++
				}
			}
			if diff == 0 {
				fixed++
			}
			if x >= 480 && y >= 288 {
				listener += diff
			}
			loss += diff
		}
	}
	if bytes.Equal(frames, s.source) && (closer != 0 || fixed != protected || listener != 0 || edge != 0) {
		t.Fatal("unmodified footage failed the negative control")
	}
	t.Logf("closer to portrait on %d/52, after re-entry %d/26, unchanged protected pixels %d/%d, protected MAE %.3f, listener MAE %.3f, right seam gradient error %.3f", closer, after, fixed, protected, float64(loss)/float64(3*protected), float64(listener)/float64(240*288*3*stageFrames), float64(edge)/float64(count))
}

func TestSAM31SubjectReplacement(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	s := readReplacementShot(t, roots.RoleRoot(dataroot.RoleExperiments))
	root := roots.References("bookstudio")
	picture := testcheck.Must(media.ResizeLikeComfyUI(s.portrait, 480, 576))(t)
	guide := make([]byte, 480*576*3)
	for i := range 480 * 576 {
		_, g, _, _ := picture.At(i%480, i/480).RGBA()
		guide[i*3+1] = byte(g >> 8)
	}
	t.Run("control", func(t *testing.T) {
		if eyeSimilarity(s.source, s.source, stageW, 230, 208) != 1 || eyeSimilarity(s.source, guide, 480, 240, 248) >= 1 {
			t.Fatal("templates fail to distinguish the speaker from the new portrait")
		}
		s.score(t, s.source, guide)
	})
	var soundtrack []byte
	pictures := map[string]string{artifact.SHA256Hex(s.source): "original"}
	for _, arm := range []struct {
		name      string
		reference []byte
	}{{"redraw", nil}, {"manual", s.manual}, {"sam31", s.detected}} {
		t.Run(arm.name, func(t *testing.T) {
			start := time.Now()
			driver.ResetStagePeakBytes()
			d := Ref2VADraw{Canvases: [2]image.Point{image.Pt(448, 352), image.Pt(704, 576)}, Frames: stageFrames, Seed: 42, DrivingAudio: &s.line}
			d.Pictures = []image.Image{s.portrait}
			d.Prompt = "The woman in <Picture 1> speaks on the left, then pauses. A smaller listener sits on the right. An orange panel passes across the speaker and reveals her again. Static camera."
			if arm.reference != nil {
				d.Prompt = "Replace the inverted head in <Video 1> with the woman in <Picture 1>. Preserve the motion, the listener and the background. " + d.Prompt
				frames := make([]image.Image, stageFrames)
				for n := range frames {
					pic := image.NewRGBA(image.Rect(0, 0, stageW, stageH))
					for i := range stageArea {
						k := 3 * (n*stageArea + i)
						copy(pic.Pix[i*4:], arm.reference[k:k+3])
						pic.Pix[i*4+3] = 255
					}
					frames[n] = pic
				}
				d.Videos = []Ref2VAReferenceClip{{Frames: frames}}
			}
			dir := t.TempDir()
			clips := testcheck.Must(SampleRef2VAShot(t.Context(), root, dir, d))(t)
			out := filepath.Join(dir, "clip.mp4")
			testcheck.NoError(t, clips.DecodeRef2VA(t.Context(), root, out))
			t.Logf("render and package %s, device peak %d, output %s", time.Since(start), driver.StagePeakBytes(), testcheck.Must(artifact.IdentifyFile(artifact.KindFile, out))(t))
			if arm.name == "sam31" {
				t.Log("add 21.262 s external segmentation and composition, peak allocated 2514504704 bytes per pinned capture")
			}
			// Compare decoded production tracks, independent of MP4 metadata.
			tool := testcheck.Must(media.FFmpeg())(t)
			pcm := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: []string{"-v", "error", "-i", out, "-map", "0:a:0", "-f", "f32le", "-"}}))(t)
			if len(pcm) == 0 || soundtrack != nil && !bytes.Equal(pcm, soundtrack) {
				t.Fatal("motion reference changed the driving track")
			}
			soundtrack = pcm
			frames := stageRGB(t, out)
			id := artifact.SHA256Hex(frames)
			if previous, ok := pictures[id]; ok {
				t.Fatalf("identical decoded pictures to %s", previous)
			}
			pictures[id] = arm.name
			s.score(t, frames, guide)
		})
	}
}
