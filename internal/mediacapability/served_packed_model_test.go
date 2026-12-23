//go:build modeltest

package mediacapability

import (
	"bytes"
	"encoding/base64"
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
	"overgo/internal/modelrecipe"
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
			var targets [2][]byte
			for i, pin := range c.pins {
				data := testcheck.Must(artifact.ReadContentFile(filepath.Join(c.reference, strconv.Itoa(42+i)+".png")))(t)
				if artifact.SHA256Hex(data) != pin {
					t.Fatal("changed server image")
				}
				targets[i] = servedPixels(t, data)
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
				for k, x := range servedPixels(t, pic.Data) {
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

func servedPixels(t *testing.T, data []byte) []byte {
	src := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
	bounds := image.Rect(0, 0, 1344, 768)
	if src.Bounds() != bounds {
		t.Fatal("wrong dimensions", src.Bounds())
	}
	dst := image.NewRGBA(bounds)
	draw.Draw(dst, bounds, src, image.Point{}, draw.Src)
	return dst.Pix
}

// TestServedKleinEdit compares an actual capability request of one, two, three and four pictures with the matching
// 532d2c15 edit and the untouched first input. The served path had drawn the two-picture edit alone, while the archived
// comparison (TestKleinEditParity) stands on all four counts.
func TestServedKleinEdit(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	_, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	pictures := publishedPictures(t, store, roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"))
	controls, why := Controls(modelrecipe.ModuleLatentImagePrepare, pictures.directory)
	var slots []string
	for _, c := range controls {
		if c.Media == "image" {
			slots = append(slots, c.Name)
		}
	}
	if len(slots) != 4 || slots[0] != "reference_1" || slots[3] != "reference_4" {
		t.Fatalf("edit controls %v %s", slots, why)
	}
	serve := pictureExecutor(pictureService(t), nil, heldfile.Session, enhancerOpener)
	for count, edit := range []struct{ stock, request, picture string }{
		{"paired-1-stock", "3232b267df29876e4cc5c3a38f9fa2a44af40e67bb0cdb9f64aaa018814de20a", "52714b55e7eb0a5183001ef1f1aeea4b8dab3f071a253040995a1959ec2728cd"},
		{"first-2-stock", "6404a37b6e4be4eafe0a0f1826325efef58cf96d272699c4ce61d79162088a28", "1ffffb063d3ec4fd8447c93fc3dc7c06b4b87e9e0abcc94197c738e354711555"},
		{"first-3-stock", "a8ebefe0bff648494a6f7f58d209b3df1e074e1b1cac7ae497443a4a2724f12d", "c52ed09ad5e46e46d1992a3439b977eb3664f381ead367acadf67125cd1911e8"},
		{"paired-4-stock", "73f972a8a29a370412b88278865fd4dcb0c558f2299382735a1a5e1f4dccab9a", "a779a539650c4cdea2c3c45271fbbb2355bec7c8fed13722152c6c54534b7d51"},
	} {
		base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b", edit.stock, "42")
		data := testcheck.Must(artifact.ReadContentFile(base + ".json"))(t)
		result := testcheck.Must(artifact.ReadContentFile(base + ".png"))(t)
		if artifact.SHA256Hex(data) != edit.request || artifact.SHA256Hex(result) != edit.picture {
			t.Fatal("changed edit control", edit.stock)
		}
		var captured struct {
			Request struct {
				Prompt        string
				Width, Height int
				Seed          int64
				References    []string `json:"ref_images"`
			}
		}
		testcheck.NoError(t, json.Unmarshal(data, &captured))
		q := captured.Request
		if len(q.References) != count+1 {
			t.Fatalf("%s holds %d pictures", edit.stock, len(q.References))
		}
		req := map[string]any{"prompt": q.Prompt, "width": q.Width, "height": q.Height, "seed": q.Seed}
		for i, reference := range q.References {
			req[slots[i]] = reference
		}
		raw := testcheck.Must(json.Marshal(req))(t)
		m := testcheck.Must(serve(capabilityruntime.FreshRun(t.Context()), pictures.store, pictures.directory, pictures.execution, string(raw)))(t).(capabilityruntime.Measured)
		got := servedPixels(t, m.Output.(latentimage.EncodedImage).Data)
		target := servedPixels(t, result)
		src := servedPixels(t, testcheck.Must(base64.StdEncoding.DecodeString(q.References[0]))(t))
		var edited, untouched int64
		for i, x := range target {
			d, e := int64(x)-int64(got[i]), int64(x)-int64(src[i])
			edited += d * d
			untouched += e * e
		}
		t.Logf("%d pictures: load %v stages %v peak %d, error %d to the server's edit and %d from it to the first picture", count+1, m.Load, m.Phases, m.PeakDeviceBytes, edited, untouched)
		if !m.Run.Valid() || edited >= untouched {
			t.Fatalf("served edit of %d pictures %v error %d vs original %d", count+1, m.Run, edited, untouched)
		}
	}
}
