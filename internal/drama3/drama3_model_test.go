//go:build modeltest

package drama3

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// recording is what llama.cpp b13584 computed for one line (experiments/drama3/golden.cpp says which tensors).
type recording struct {
	t      *testing.T
	source *safetensors.Source
}

func record(t *testing.T, path string) recording {
	t.Helper()
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	t.Cleanup(func() { testcheck.NoError(t, source.Close()) })
	return recording{t, source}
}

func (r recording) floats(name string) []float32 {
	r.t.Helper()
	return testcheck.Must(safetensors.ReadF32(r.source.Tensors[name]))(r.t)
}

func (r recording) ints(name string) []int32 {
	r.t.Helper()
	tensor := r.source.Tensors[name]
	raw := testcheck.Must(io.ReadAll(tensor.Reader()))(r.t)
	values := make([]int32, len(raw)/4)
	testcheck.Must(binary.Decode(raw, binary.LittleEndian, values))(r.t)
	return values
}

// apart is the root mean square of a-b over a's.
func apart(a, b []float32) float64 {
	var off, all float64
	for i := range a {
		off += float64(a[i]-b[i]) * float64(a[i]-b[i])
		all += float64(a[i]) * float64(a[i])
	}
	return math.Sqrt(off / all)
}

// TestDrama3AgainstLlama follows two lines llama.cpp b13584 read aloud, the second in the voice of the first's recording:
// each part is given what the recording's was, and what it gives is held to at most about twice what llama.cpp's own two
// arithmetics, the card's and the host's, part by on that line (experiments/drama3, *-host and *-replay). The speaker then
// reads the first line by itself.
func TestDrama3AgainstLlama(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	text, sound, err := Files(roots.Models + "/Drama-3-GGUF")
	testcheck.NoError(t, err)
	store := t.TempDir()
	db := testcheck.Must(overgodb.Open(store))(t)
	t.Cleanup(func() { testcheck.NoError(t, db.Close()) })
	speaker := testcheck.Must(Open(t.Context(), testcheck.Must(modelcli.OpenRunner(t.Context(), store, text, inference.OpenOptions{}))(t), sound))(t)
	t.Cleanup(func() { testcheck.NoError(t, speaker.Close()) })
	experiments := roots.RoleRoot(dataroot.RoleExperiments) + "/drama3/"
	width, size := int(speaker.tower.width), int(speaker.tower.bookSize)
	w := &weights{ctx: t.Context(), file: speaker.file}
	heads := w.read(towerRoot+"head.weight", codebooks-1, size, width)
	testcheck.NoError(t, w.err)

	const said = "The lighthouse keeper climbed the spiral stairs every evening."
	const line = "[warm, low voice] " + said
	follow := func(name, text, said string, heard []int32) (frames int) {
		near := func(what string, want, got []float32, bar float64) {
			t.Helper()
			if off := apart(want, got); len(want) != len(got) || !(off < bar) {
				t.Errorf("%s: %s: %d values %.3g apart from the recording's %d, more than %.3g", name, what, len(got), off, len(want), bar)
			} else {
				t.Logf("%s: %s: %.3g apart", name, what, off)
			}
		}
		recorded := record(t, experiments+name+"-card.safetensors")
		ask, rows, err := speaker.prompt(text, said, heard)
		testcheck.NoError(t, err)
		for at, want := range recorded.ints("prompt") {
			if want >= 0 && int32(ask.Tokens[at]) != want {
				t.Fatalf("%s: the prompt's token %d is %d, the recording's %d", name, at, ask.Tokens[at], want)
			}
		}

		// The text model over the prompt and the recorded frames.
		hidden, codes, logits := recorded.floats("tower.inp_raw"), recorded.ints("tower.out_codes"), recorded.floats("logits")
		frame := func(row int) []int32 { return codes[row*codebooks:][:codebooks] }
		batch := testcheck.Must(speaker.text.NewContinuousBatch(inference.ContinuousBatchOptions{MaxSequences: 1, Device: true}))(t)
		step := testcheck.Must(batch.StepHidden(t.Context(), ask))(t)
		first, count := len(rows)-1, len(hidden)/width
		near("the prompt's rows", hidden[:len(rows)*width], step.Hidden.Data, 0.12)
		var drawn, chances []float32
		for row := first; ; row++ {
			chances = append(append(chances, step.Logits[speaker.end]), step.Logits[speaker.first:][:size]...)
			if row > first {
				drawn = append(drawn, step.Hidden.Data...)
			}
			if row == count-1 {
				break
			}
			heard := testcheck.Must(speaker.tower.Embedding(frame(row)))(t)
			step = testcheck.Must(batch.StepHidden(t.Context(), inference.SequenceBatchInput{Tokens: []tokenizer.TokenID{speaker.first + tokenizer.TokenID(frame(row)[0])},
				Embeddings: []modelapi.EmbeddingOverride{{Embedding: heard}}}))(t)
		}
		testcheck.NoError(t, batch.Close())
		near("the frames' rows", hidden[(first+1)*width:], drawn, 0.09)
		near("the main codes' logits", logits[:len(chances)], chances, 0.06)

		// The tower over the recorded rows, by the logits of its first and last heads.
		speaker.tower.Begin()
		for row := range rows {
			rows[row].Hidden = hidden[row*width:][:width]
		}
		testcheck.NoError(t, speaker.tower.Read(t.Context(), rows[:first]))
		picked := map[int][]float32{}
		var given []int32
		for row := first; row < count; row++ {
			book := 0
			testcheck.Must(speaker.tower.Draw(t.Context(), Row{Hidden: hidden[row*width:][:width], Given: given}, frame(row)[0], func(logits []float32) (int, error) {
				book++
				if row%16 == 0 {
					picked[book] = append(picked[book], logits...)
				}
				return int(frame(row)[book]), nil
			}))(t)
			given = frame(row)
		}
		for book, layer := range map[int]string{1: "4", codebooks - 1: "12"} {
			out := recorded.floats("tower.tower_out-" + layer)
			out = out[len(out)-(count-first)*width:]
			var want []float32
			for row := first; row < count; row++ {
				for code := 0; row%16 == 0 && code < size; code++ {
					var sum float32
					for i, weight := range heads[((book-1)*size+code)*width:][:width] {
						sum += weight * out[(row-first)*width+i]
					}
					want = append(want, sum)
				}
			}
			near(fmt.Sprintf("codebook %d's logits", book), want, picked[book], 0.03)
		}

		want := recorded.floats("wave.out_audio")
		near("the sound", want, testcheck.Must(speaker.wave.Decode(t.Context(), codes[len(codes)-len(want)/frameSamples*codebooks:]))(t), 0.015)
		return count - first
	}
	frames := follow("own", line, "", nil)

	// The voice, as llama.cpp's encoder heard it: a code of a later codebook follows from every one before it, so a few part.
	after := record(t, experiments+"after-card.safetensors")
	want := make([]int32, 0, frames*codebooks)
	heard := make([][]int32, codebooks)
	for book := range heard {
		heard[book] = after.ints(fmt.Sprintf("voice.out_ref_code_%d", book))
	}
	for at := range heard[0] {
		for book := range heard {
			want = append(want, heard[book][at])
		}
	}
	audio, _, err := media.DecodeAudio(t.Context(), testcheck.Must(os.ReadFile(experiments+"own-card.wav"))(t), 1<<20)
	testcheck.NoError(t, err)
	voice := testcheck.Must(ReadVoice(t.Context(), speaker.file, speaker.wave))(t)
	got := testcheck.Must(voice.Codes(t.Context(), audio.Samples))(t)
	same := 0
	for at := range min(len(got), len(want)) {
		if got[at] == want[at] {
			same++
		}
	}
	if len(got) != len(want) || same < len(want)*95/100 {
		t.Errorf("the voice: %d of %d codes are the recording's, of %d", same, len(got), len(want))
	}
	t.Logf("the voice: %d of %d codes are the recording's", same, len(want))
	follow("after", "[whispering] Nobody had lit the lamp for thirty years.", said, want)

	begun := time.Now()
	read := testcheck.Must(speaker.Speak(t.Context(), Request{Text: line, Seed: 1}))(t)
	took := len(read.Codes) / codebooks
	t.Logf("read in %d frames, %v each", took, time.Since(begun)/time.Duration(took))
	if !read.Complete || took < frames/2 || took > frames*2 {
		t.Errorf("the line took %d frames, complete %v; llama.cpp's took %d", took, read.Complete, frames)
	}
}
