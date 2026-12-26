//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// The two uncached draws in avatar-ines encoded each canvas separately. Their conditions agreed byte for
// byte, and their pinned audio latents differed. Check both inputs to the sampler without sampling again.
func TestMiniMaxH3RefPacksParity(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("bookstudio")
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "ines.png")))(t)
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, raw))(t)
	if id.DigestHex() != "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c" {
		t.Fatal("unexpected portrait")
	}
	var session Ref2VASession
	testcheck.NoError(t, session.bind(root, testcheck.Must(Ref2VA().Content())(t).Descriptor.ID))
	defer func() { testcheck.NoError(t, session.Close()) }()
	shot := Ref2VADraw{
		Ref2VAPrompt: Ref2VAPrompt{Prompt: "A steady frontal close-up of the woman in <Picture 1>. She speaks clearly to camera, pausing silently with her lips closed. Her head remains still. Static camera.", PlatosKey: true, Pictures: []image.Image{testcheck.Must(png.Decode(bytes.NewReader(raw)))(t)}},
		Canvases:     [2]image.Point{{X: 320, Y: 384}, {X: 480, Y: 576}}, Frames: 56,
		refs: ref2vaSources{pictures: []artifact.ID{id}, last: &session.last},
	}
	passes := [...]struct{ name, digest string }{
		{"pass-one", "af00c41dc5defe9ce2db4b296c9971b64814cff4eab45c94869b9f5b34d3f11f"},
		{"refine", "f8e9615179bee71a01102e47cb98369982233e4806f738f0c06f88d8125822a9"},
	}
	var elapsed [2]time.Duration
	var previous []float32
	base := driver.ProcessCurrentBytes()
	for i, name := range []string{"first", "late"} {
		raw := testcheck.Must(os.ReadFile(filepath.Join(dir, []string{"early.wav", "late.wav"}[i])))(t)
		line, _, err := media.DecodeAudio(t.Context(), raw, 4*uint64(len(raw)))
		testcheck.NoError(t, err)
		shot.DrivingAudio = &line
		ctx, stages := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
		output := t.TempDir()
		var pack ref2vaPack
		var driving []float32
		start := time.Now()
		testcheck.NoError(t, ref2vaPart(ctx, "condition", func(ctx context.Context) (err error) {
			pack, driving, err = shot.conditions(ctx, root)
			return err
		}))
		for j, canvas := range shot.Canvases {
			pass := passes[j].name
			path := filepath.Join(output, pass)
			end := processmeasure.Stage(ctx, "write")
			testcheck.NoError(t, pack.write(path, canvas))
			end()
			end = processmeasure.Stage(ctx, "read")
			var r latentimage.H3AVRequest
			testcheck.NoError(t, readRef2VACondition(path, &r))
			end()
		}
		elapsed[i] = time.Since(start)
		for _, part := range testcheck.Must(stages.Parts())(t) {
			t.Logf("%s %s %s, use %+v, peak device bytes %d", name, part.Name, part.Wall, part.Use, part.PeakDeviceBytes)
		}
		if held := driver.ProcessCurrentBytes(); held != base {
			t.Fatalf("%s kept device bytes %d, began at %d", name, held, base)
		}
		for j, fixture := range passes {
			pass := fixture.name
			expected := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, name, pass, "condition.safetensors")))(t)
			got := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(output, pass)))(t)
			if got != expected || expected.DigestHex() != fixture.digest {
				t.Fatalf("%s %s condition %s differs from uncached %s or fixture changed", name, pass, got, expected)
			}
			if i > 0 {
				c, old := pack.conditions[shot.Canvases[j]], session.last.conditions[shot.Canvases[j]]
				if &c.hidden[0] != &old.hidden[0] || &c.pictures[0].Latent[0] != &old.pictures[0].Latent[0] {
					t.Fatalf("%s re-encoded unchanged references", pass)
				}
			}
		}
		_, audio, _, _, err := readRef2VALatents(filepath.Join(dir, name, "pass-one", "clip.safetensors"))
		testcheck.NoError(t, err)
		if !slices.Equal(driving, audio) || slices.Equal(driving, previous) || len(pack.sounds) != 0 {
			t.Fatalf("%s did not keep the performance separate", name)
		}
		previous, session.last = driving, pack
	}
	t.Logf("both conditions including the performance, writes and reads: cold %s, second line %s", elapsed[0], elapsed[1])
}

// Benchmark the two safetensors round trips still paid on a hit, using the saved conditions with no encoder.
func BenchmarkMiniMaxH3RefPackIO(b *testing.B) {
	roots := testcheck.Must(dataroot.Resolve())(b)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines", "first")
	output := b.TempDir()
	pack := ref2vaPack{conditions: make(map[image.Point]*ref2vaCondition)}
	canvases := []image.Point{{X: 320, Y: 384}, {X: 480, Y: 576}}
	for i, pass := range []string{"pass-one", "refine"} {
		var r latentimage.H3AVRequest
		testcheck.NoError(b, readRef2VACondition(filepath.Join(dir, pass, "condition.safetensors"), &r))
		pack.conditions[canvases[i]] = &ref2vaCondition{ref2vaText: ref2vaText{tokens: make([]int32, len(r.Tags)), hidden: r.Hidden, tags: r.Tags}, pictures: r.Pictures}
	}
	b.ReportAllocs()
	for b.Loop() {
		for _, canvas := range canvases {
			path := filepath.Join(output, "condition.safetensors")
			testcheck.NoError(b, pack.write(path, canvas))
			var r latentimage.H3AVRequest
			testcheck.NoError(b, readRef2VACondition(path, &r))
		}
	}
}
