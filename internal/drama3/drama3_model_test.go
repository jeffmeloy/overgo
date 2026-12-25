//go:build modeltest

package drama3

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/inference"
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

// TestDrama3AgainstLlama follows one line llama.cpp b13584 read aloud: each part is given what the recording's was, and
// what it gives is held to about twice what llama.cpp's own two arithmetics, the card's and the host's, part by on that line
// (experiments/drama3, own-host and own-replay). The speaker then reads the line by itself.
func TestDrama3AgainstLlama(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	text, sound, err := Files(roots.Models + "/Drama-3-GGUF")
	testcheck.NoError(t, err)
	store := t.TempDir()
	db := testcheck.Must(overgodb.Open(store))(t)
	t.Cleanup(func() { testcheck.NoError(t, db.Close()) })
	begun := time.Now()
	speaker := testcheck.Must(Open(t.Context(), testcheck.Must(modelcli.OpenRunner(t.Context(), store, text, inference.OpenOptions{}))(t), sound))(t)
	t.Cleanup(func() { testcheck.NoError(t, speaker.Close()) })
	t.Logf("open in %v", time.Since(begun))
	near := func(what string, want, got []float32, bar float64) {
		t.Helper()
		if off := apart(want, got); len(want) != len(got) || !(off < bar) {
			t.Errorf("%s: %d values %.3g apart from the recording's %d, more than %.3g", what, len(got), off, len(want), bar)
		} else {
			t.Logf("%s: %.3g apart", what, off)
		}
	}
	const line = "<|speaker:0|> [warm, low voice] The lighthouse keeper climbed the spiral stairs every evening."
	own := record(t, roots.RoleRoot(dataroot.RoleExperiments)+"/drama3/own-card.safetensors")
	prompt := testcheck.Must(speaker.prompt(line))(t)
	if want := own.ints("prompt"); !slices.EqualFunc(want, prompt, func(a int32, b tokenizer.TokenID) bool { return a == int32(b) }) {
		t.Fatalf("the prompt is %v, the recording's %v", prompt, want)
	}

	// The text model over the prompt and the recorded frames.
	width, size := int(speaker.tower.width), int(speaker.tower.bookSize)
	hidden, codes, logits := own.floats("tower.inp_raw"), own.ints("tower.out_codes"), own.floats("logits")
	frame := func(row int) []int32 { return codes[row*codebooks:][:codebooks] }
	batch := testcheck.Must(speaker.text.NewContinuousBatch(inference.ContinuousBatchOptions{MaxSequences: 1, Device: true}))(t)
	step := testcheck.Must(batch.StepHidden(t.Context(), inference.SequenceBatchInput{Tokens: prompt}))(t)
	first, count := len(prompt)-1, len(hidden)/width
	near("the prompt's rows", hidden[:len(prompt)*width], step.Hidden.Data, 0.12)
	var rows, chances []float32
	for row := first; ; row++ {
		chances = append(append(chances, step.Logits[speaker.end]), step.Logits[speaker.first:][:size]...)
		if row > first {
			rows = append(rows, step.Hidden.Data...)
		}
		if row == count-1 {
			break
		}
		heard := testcheck.Must(speaker.tower.Embedding(frame(row)))(t)
		step = testcheck.Must(batch.StepHidden(t.Context(), inference.SequenceBatchInput{Tokens: []tokenizer.TokenID{speaker.first + tokenizer.TokenID(frame(row)[0])},
			Embeddings: []modelapi.EmbeddingOverride{{Embedding: heard}}}))(t)
	}
	testcheck.NoError(t, batch.Close())
	near("the frames' rows", hidden[(first+1)*width:], rows, 0.09)
	near("the main codes' logits", logits[:len(chances)], chances, 0.06)

	// The tower over the recorded rows, by the logits of its first and last heads.
	w := &weights{ctx: t.Context(), file: speaker.file}
	heads := w.read(towerRoot+"head.weight", codebooks-1, size, width)
	testcheck.NoError(t, w.err)
	speaker.tower.Begin()
	before := make([]Row, first)
	for row := range before {
		before[row].Hidden = hidden[row*width:][:width]
	}
	testcheck.NoError(t, speaker.tower.Read(t.Context(), before))
	drawn := map[int][]float32{}
	begun = time.Now()
	var given []int32
	for row := first; row < count; row++ {
		book := 0
		testcheck.Must(speaker.tower.Draw(t.Context(), Row{Hidden: hidden[row*width:][:width], Given: given}, frame(row)[0], func(logits []float32) (int, error) {
			book++
			if row%16 == 0 {
				drawn[book] = append(drawn[book], logits...)
			}
			return int(frame(row)[book]), nil
		}))(t)
		given = frame(row)
	}
	t.Logf("%v a frame", time.Since(begun)/time.Duration(count-first))
	for book, layer := range map[int]string{1: "4", codebooks - 1: "12"} {
		recorded := own.floats("tower.tower_out-" + layer)
		recorded = recorded[len(recorded)-(count-first)*width:]
		var want []float32
		for row := first; row < count; row++ {
			for code := 0; row%16 == 0 && code < size; code++ {
				var sum float32
				for i, weight := range heads[((book-1)*size+code)*width:][:width] {
					sum += weight * recorded[(row-first)*width+i]
				}
				want = append(want, sum)
			}
		}
		near(fmt.Sprintf("codebook %d's logits", book), want, drawn[book], 0.03)
	}

	want := own.floats("wave.out_audio")
	take := codes[len(codes)-len(want)/2048*codebooks:]
	begun = time.Now()
	got := testcheck.Must(speaker.wave.Decode(t.Context(), take))(t)
	t.Logf("%v a second of sound", time.Since(begun)*SampleRate/time.Duration(len(got)))
	near("the sound", want, got, 0.015)

	begun = time.Now()
	read := testcheck.Must(speaker.Speak(t.Context(), Request{Text: line, Seed: 1}))(t)
	frames := len(read.Codes) / codebooks
	t.Logf("read in %d frames, %v each, ended %v", frames, time.Since(begun)/time.Duration(frames), read.Complete)
	if recorded := count - first; !read.Complete || frames < recorded/2 || frames > recorded*2 {
		t.Errorf("the line took %d frames, complete %v; llama.cpp's took %d", frames, read.Complete, recorded)
	}
}
