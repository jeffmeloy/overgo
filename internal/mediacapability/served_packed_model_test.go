//go:build modeltest

package mediacapability

import (
	"bytes"
	"encoding/json"
	"image"
	"image/draw"
	"image/png"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestServedPackedImages runs the compiled recipe, including a second seed
// through its resident director. Both draws must prefer their own sd-server
// output to the other seed. This is a dispatch control, not a quality audit.
func TestServedPackedImages(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	for _, c := range []struct {
		name, set, reference string
		pins                 [2]string
	}{
		{"flux2-klein-4b", "004c5cd45fc1b6f0", filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b", "wide-four-stock"), [2]string{"bd4e5c60e7f7b866bb9cfd012c5ba8ca82507db668292e47c33403b08580bc04", "4ffcef0be78740079e1eaba55c037b718a8a586a2ecbe1e86e44acfeac711efc"}},
		{"z-image-turbo", "f3474f68ad26d594", roots.References("z-image-turbo", "532d2c15c4"), [2]string{"4cb4e9c723896bb4b11014689b298b49ea7bcc42cdbc1ccb60efe3766f93db0b", "71b605901a9598c412acdd44e174486a309de1849101f87b1b9450844920820c"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
			pictures := publishedPictures(t, store, roots.References(c.name, c.set))
			serve := pictureExecutor(pictureService(t), nil, heldfile.Session, enhancerOpener)
			const prompt = "A red cup on the table."
			pixels := func(data []byte) []byte {
				src := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
				bounds := image.Rect(0, 0, 1344, 768)
				if src.Bounds() != bounds {
					t.Fatal("wrong dimensions", src.Bounds())
				}
				dst := image.NewRGBA(bounds)
				draw.Draw(dst, bounds, src, image.Point{}, draw.Src)
				return dst.Pix
			}
			var targets [2][]byte
			for i, pin := range c.pins {
				data := testcheck.Must(artifact.ReadContentFile(filepath.Join(c.reference, strconv.Itoa(42+i)+".png")))(t)
				if artifact.SHA256Hex(data) != pin {
					t.Fatal("changed server image")
				}
				targets[i] = pixels(data)
			}
			for i := range targets {
				raw := testcheck.Must(json.Marshal(latentimage.Request{Prompt: prompt, Width: 1344, Height: 768, Seed: int64(42 + i)}))(t)
				result := testcheck.Must(serve(capabilityruntime.FreshRun(t.Context()), pictures.store, pictures.directory, pictures.execution, string(raw)))(t)
				m := result.(capabilityruntime.Measured)
				pic := m.Output.(latentimage.EncodedImage)
				if !m.Run.Valid() || len(m.Phases) != 3 || !m.PeakMeasured || m.PeakDeviceBytes == 0 || (m.Load > 0) != (i == 0) || pic.Prompt != prompt {
					t.Fatalf("missing served evidence: %v %v %v %v %q", m.Run, m.Phases, m.Load, m.PeakUnread, pic.Prompt)
				}
				var sums [2]int64
				for k, x := range pixels(pic.Data) {
					for j, target := range targets {
						d := int64(x) - int64(target[k])
						sums[j] += d * d
					}
				}
				if sums[i] >= sums[1-i] {
					t.Fatal("wrong server seed", sums)
				}
				t.Logf("seed %d load %v stages %v peak %d errors %v", 42+i, m.Load, m.Phases, m.PeakDeviceBytes, sums)
			}
		})
	}
}
