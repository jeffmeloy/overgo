//go:build modeltest

package latentimage

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

// ComfyUI 892d255e7's packing of BookStudio v14's continued hop, recorded by experiments/h3-video/ref2va-guide's
// golden.py: SGUN b4330fd's MiniMaxH3LatentContinuationGuide places each of two staged hop tails of the seam test, one
// whose audio ran a third of a tick past its frames (sh01) and one a third short (sh02), at the start of a 39-frame
// clip conditioned on ref2va-sample's two pictures and sound, and the recording keeps the guide it made, the layout
// extra_conds builds from it (each row's position and the segments' kinds) and the condition rows at the draw's seed.
// golden.log records that the card run's first model call packed exactly these for sh01. Placement is arithmetic on
// the host, so a native layout holds every length, position, clock and row bit for bit, but for the noise mixed into
// the pinned rows: torchrng.CPUNormal holds torch 2.12's draw, and the recording's torch 2.14.1 draws other values in
// 3,309 of the guide's 342,720 (each at most two units in the last place away, the first at 218), so those rows are
// held only to differ where the two draws do.
func TestH3AVGuideAgainstComfy(t *testing.T) {
	// The recording's draw: its seed and BookStudio's context of 22 pixel frames.
	const seed, context = 7034, 22
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "ref2va-guide")
	for name, digest := range map[string]string{
		"condition.safetensors":      "d3eacdc2cbd7faff095a8f13ea5afa93eb31b091f45eca89c8cc2f8ae848a36d",
		"tail-sh01.h3latent":         "70be47cb0cba09de777ee53a1db48984f15d719fc6fc170faaac65052a710a3a",
		"tail-sh02.h3latent":         "c8bd1cb163538f73b5ab63d13cd6a17f2974822fa445d4233b39da76867a308c",
		"placement-sh01.safetensors": "f1051c91c0a87f2748a6512f2362152339a02e3dbeca04dc18c7571092e91388",
		"placement-sh02.safetensors": "ad1a5787049e05ead77233eeebc5ba5c929a46c073bf96ecee0d597525a802ad",
		"noise.safetensors":          "e6e513fcaa68445b14a983a064b9d25a713a64c69d135e1102f918cc59dc2ce8",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, name)))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", name)
		}
	}
	open := func(name string) (*safetensors.Source, map[string]string) {
		source := testcheck.Must(safetensors.OpenFile(filepath.Join(dir, name)))(t)
		t.Cleanup(func() { testcheck.NoError(t, source.Close()) })
		return source, source.Metadata[name]
	}
	read := func(source *safetensors.Source, name string) []float32 {
		return testcheck.Must(safetensors.ReadF32(source.Tensors[name]))(t)
	}
	raw := func(source *safetensors.Source, name string) []byte {
		bytes := make([]byte, source.Tensors[name].Size())
		testcheck.Must(io.ReadFull(source.Tensors[name].Reader(), bytes))(t)
		return bytes
	}
	same := func(t *testing.T, what string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Errorf("%s: %d values, ComfyUI's %d", what, len(got), len(want))
			return
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Errorf("%s: value %d is %g, ComfyUI's %g", what, i, got[i], want[i])
				return
			}
		}
	}
	drawn, _ := open("noise.safetensors")
	torch := read(drawn, "noise")
	native := testcheck.Must(torchrng.CPUNormal(seed, len(torch)))(t)
	condition, _ := open("condition.safetensors")
	r := H3AVRequest{Sounds: [][]float32{read(condition, "audio.1")}, Seed: seed}
	for _, tag := range read(condition, "tags") {
		r.Tags = append(r.Tags, int32(tag))
	}
	// Placement reads the text's length and tags, never its values.
	r.Hidden = make([]float32, len(r.Tags)*h3TextWidth)
	for _, name := range []string{"picture.1", "picture.2"} {
		shape := condition.Tensors[name].Shape
		r.Pictures = append(r.Pictures, H3AVReference{Latent: read(condition, name), Height: int(shape[2]), Width: int(shape[3])})
	}
	// A unit frequency turns each axis's position into its own sine and cosine, so two rows rotate alike only where
	// their positions agree to float32's last bit.
	var unit [16]float32
	for i := range unit {
		unit[i] = 1
	}
	// ComfyUI's timestep class of each segment kind, as Overgo's clocks name them (model.py's seg_t): guide and
	// reference pictures at max(t, 0.999), guide and reference audio at max(t, 1), the clip's streams at their own.
	clocks := map[string]uint32{"cond": h3PictureClock * 3, "ref_img": h3PictureClock * 3, "video": h3VideoClock * 3,
		"cond_audio": h3SoundClock*3 + h3AudioModality, "ref_audio": h3SoundClock*3 + h3AudioModality, "audio": h3AudioClock*3 + h3AudioModality}
	for _, tail := range []string{"sh01", "sh02"} {
		t.Run(tail, func(t *testing.T) {
			held, about := open("tail-" + tail + ".h3latent")
			placed, recorded := open("placement-" + tail + ".safetensors")
			overhang := testcheck.Must(strconv.ParseFloat(about["h3_audio_overhang"], 64))(t)
			shape := held.Tensors["video"].Shape
			var kinds []string
			var anchors []float64
			testcheck.NoError(t, json.Unmarshal([]byte(recorded["kinds"]), &kinds))
			testcheck.NoError(t, json.Unmarshal([]byte(recorded["anchors"]), &anchors))
			// SGUN anchors both of its keyframes at the clip's first frame, where a native guide always sits.
			if !slices.Equal(anchors, []float64{0, 0}) {
				t.Fatalf("SGUN anchored the guide at frames %v", anchors)
			}
			// The clip's grid is the tail's, its length the recorded segments' last two, its audio then its video.
			bounds := raw(placed, "segments")
			rows := func(segment int) int {
				return int(binary.LittleEndian.Uint64(bounds[16*segment+8:]) - binary.LittleEndian.Uint64(bounds[16*segment:]))
			}
			request := r
			request.Guide = &H3AVTail{Video: read(held, "video"), Frames: int(shape[2]), Audio: read(held, "audio"), Overhang: overhang, Context: context}
			request.Height, request.Width = int(shape[3]), int(shape[4])
			request.Frames = rows(len(kinds)-1) / (request.Height / h3Patch * (request.Width / h3Patch))
			request.Ticks = rows(len(kinds)-2) / h3AudioStreams
			p := testcheck.Must(packH3AV(request, unit[:]))(t)

			positions := raw(placed, "positions")
			var rope []float32
			for i := 0; i < len(positions); i += 24 {
				var axes [3]float32
				for axis := range axes {
					axes[axis] = float32(math.Float64frombits(binary.LittleEndian.Uint64(positions[i+8*axis:])))
				}
				rope = AppendH3Position(rope, &unit, axes[0], axes[1], axes[2])
			}
			same(t, "rotations", p.rope, rope)
			// Each row's clock is its segment kind's, and a text row's its tag's; each row after the text takes the
			// next row of the stream its kind belongs to.
			type place struct {
				audio bool
				row   int
			}
			var mods []uint32
			var streams, runs []place
			next := map[bool]int{}
			for segment, kind := range kinds {
				for row := range rows(segment) {
					if kind == "text" {
						mods = append(mods, uint32(r.Tags[row]))
						continue
					}
					mods = append(mods, clocks[kind])
					audio := clocks[kind]%3 == h3AudioModality
					streams = append(streams, place{audio, next[audio]})
					next[audio]++
				}
			}
			if !slices.Equal(p.mod, mods) {
				t.Errorf("the rows' clocks are not ComfyUI's segments' %v", kinds)
			}
			for _, run := range p.runs() {
				for row := range run.rows {
					runs = append(runs, place{run.audio, run.start + row})
				}
			}
			if !slices.Equal(runs, streams) {
				t.Errorf("the graph does not take its streams' rows in ComfyUI's segment order %v", kinds)
			}
			// Each pinned latent restarts the draw: a value's draw is its place in its own segment.
			want, differ := read(placed, "video_rows"), 0
			if len(p.refs) != len(want) {
				t.Fatalf("%d guide and picture values, ComfyUI's %d", len(p.refs), len(want))
			}
			value := 0
			for segment, kind := range kinds {
				if kind != "cond" && kind != "ref_img" {
					continue
				}
				for k := range rows(segment) * h3Features {
					if math.Float32bits(p.refs[value]) != math.Float32bits(want[value]) {
						if math.Float32bits(native[k]) == math.Float32bits(torch[k]) {
							t.Fatalf("guide and picture value %d is %g, ComfyUI's %g, from the same draw", value, p.refs[value], want[value])
						}
						differ++
					}
					value++
				}
			}
			t.Logf("%d of %d guide and picture values differ from ComfyUI's, each where the draws do", differ, len(want))
			same(t, "guide and sound rows", p.sounds, read(placed, "audio_rows"))
			t.Logf("%s: overhang %s, guide of %d video and %d audio rows, %d rows in %v", tail, about["h3_audio_overhang"], p.guideVideo, p.guideAudio, len(p.mod), kinds)
		})
	}
}
