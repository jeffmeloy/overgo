package drama3

import (
	"bytes"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/gguf"
)

func TestSelectQuantProfileAcrossVRAMTiers(t *testing.T) {
	cases := []struct {
		vram       float64
		wantBack   string
		wantProj   string
		wantStream bool
	}{
		{48, "drama3-4bpw-k256.gguf", "mmproj-drama3-q8_0.gguf", false},
		{24, "drama3-4bpw-k256.gguf", "mmproj-drama3-q8_0.gguf", false},
		{16, "drama3-3bpw-k192.gguf", "mmproj-drama3-q5_k.gguf", false},
		{12, "drama3-2bpw-k192.gguf", "mmproj-drama3-q4_k.gguf", false},
		{8, "drama3-2bpw-k192.gguf", "mmproj-drama3-q4_k.gguf", true},
	}
	for _, tc := range cases {
		got := SelectQuantProfile(tc.vram)
		if got.BackboneFile != tc.wantBack || got.MMProjFile != tc.wantProj || got.StreamExperts != tc.wantStream {
			t.Fatalf("vram=%.0fGB got=%+v want back=%s proj=%s stream=%v", tc.vram, got, tc.wantBack, tc.wantProj, tc.wantStream)
		}
		if len(got.BackboneSHA256) != 64 || len(got.MMProjSHA256) != 64 {
			t.Fatalf("expected pinned 64-hex SHA256 for vram=%.0fGB, got %+v", tc.vram, got)
		}
	}
}

func TestFormatScenePromptMonkeysPaw(t *testing.T) {
	prompt := FormatScenePrompt([]SpeakerTurn{
		{SpeakerSlot: 0, SpeakerName: "Mr. White", Direction: "gruff, leaning over chess board", Text: "Hark at the wind!"},
		{SpeakerSlot: 1, SpeakerName: "Herbert White", Direction: "playful", Text: "I'm listening. Check."},
		{SpeakerSlot: 2, SpeakerName: "Sergeant-Major Morris", Direction: "[whispering]", Text: "Better let it burn."},
		{SpeakerSlot: 3, SpeakerName: "Mrs. White", Direction: "trembling feverish maternal desperation, voice cracking with urgent grief", Text: "[gasping] The paw! Wish our boy alive again!"},
	})
	for _, want := range []string{
		"<|speaker:0|> [gruff, leaning over chess board] Hark at the wind!",
		"<|speaker:1|> [playful] I'm listening. Check.",
		"<|speaker:2|> [whispering] Better let it burn.",
		"<|speaker:3|> [trembling feverish maternal desperation, voice cracking with urgent grief] [gasping] The paw! Wish our boy alive again!",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("missing %q in prompt:\n%s", want, prompt)
		}
	}
}

func TestSnake1dAndRVQMath(t *testing.T) {
	// Snake1d: at x=0 -> 0; at a=2, x=pi/4 -> pi/4 + (1/2)*sin^2(pi/2) = pi/4 + 0.5
	x := []float32{0, float32(math.Pi / 4), 1.5, -0.5}
	alpha := []float32{2.0, 0.0}
	if err := Snake1dInPlace(x, alpha, 2, 2); err != nil {
		t.Fatalf("Snake1dInPlace: %v", err)
	}
	if math.Abs(float64(x[0])) > 1e-6 {
		t.Fatalf("Snake1d(0) = %v, want 0", x[0])
	}
	want1 := math.Pi/4 + 0.5
	if math.Abs(float64(x[1])-want1) > 1e-5 {
		t.Fatalf("Snake1d(pi/4, a=2) = %v, want %v", x[1], want1)
	}
	// Channel 1 has alpha=0 -> identity
	if math.Abs(float64(x[2])-1.5) > 1e-6 || math.Abs(float64(x[3])+0.5) > 1e-6 {
		t.Fatalf("Snake1d(alpha=0) altered values: %v %v", x[2], x[3])
	}

	// RVQ 10-codebook sum test
	dim := 4
	first := make([]float32, 8*dim)
	for d := 0; d < dim; d++ {
		first[3*dim+d] = float32(d + 1) // codebook0[3] = [1,2,3,4]
	}
	rest := make([]float32, 9*8*dim)
	for b := 0; b < 9; b++ {
		for d := 0; d < dim; d++ {
			rest[(b*8+2)*dim+d] = 0.5 // every residual book[2] adds 0.5
		}
	}
	frames, err := RVQSumFrames(first, 8, rest, 8, 9, dim, [][NumCodebooks]int{{3, 2, 2, 2, 2, 2, 2, 2, 2, 2}})
	if err != nil {
		t.Fatalf("RVQSumFrames: %v", err)
	}
	for d := 0; d < dim; d++ {
		want := float32(d+1) + 9*0.5
		if math.Abs(float64(frames[d]-want)) > 1e-6 {
			t.Fatalf("RVQ[%d]=%v want %v", d, frames[d], want)
		}
	}

	// Dual-codebook feedback
	fb, err := DualCodebookFeedback([]float32{1, 2}, []float32{0.5, -0.5}, []float32{0.25, 0.25})
	if err != nil || math.Abs(float64(fb[0]-1.75)) > 1e-6 || math.Abs(float64(fb[1]-1.75)) > 1e-6 {
		t.Fatalf("DualCodebookFeedback = %v, err=%v", fb, err)
	}
}

func TestInspectGGUFSyntheticDrama3(t *testing.T) {
	dir := t.TempDir()
	backPath := filepath.Join(dir, "drama3-test.gguf")
	mmPath := filepath.Join(dir, "mmproj-drama3-test.gguf")

	f32Bytes := make([]byte, 4*4)
	err := gguf.WriteFileExclusive(backPath, []gguf.Metadata{
		{Key: "general.architecture", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "qwen35moe"}},
		{Key: "qwen35moe.block_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(40)}},
		{Key: "qwen35moe.expert_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(192)}},
		{Key: "qwen35moe.expert_used_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(8)}},
	}, []gguf.TensorData{
		{Name: "token_embd.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
	}, gguf.WriteOptions{})
	if err != nil {
		t.Fatalf("WriteFileExclusive backbone: %v", err)
	}

	err = gguf.WriteFileExclusive(mmPath, []gguf.Metadata{
		{Key: "general.architecture", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "clip"}},
		{Key: "clip.gen.audio.projector_type", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "drama3_gen"}},
		{Key: "clip.gen.audio.block_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(13)}},
		{Key: "clip.audio.projector_type", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "fish_s2_spkenc"}},
	}, []gguf.TensorData{
		{Name: "a.gen.code.blk.0.eh_proj.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
		{Name: "a.gen.wav.quant.first.codebook.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
		{Name: "a.gen.wav.tfm.blk.0.attn_q.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
		{Name: "a.gen.wav.dac.entry.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
		{Name: "a.codec.enc.entry.weight", Shape: []uint64{4}, Type: gguf.DTypeF32, Data: bytes.NewReader(f32Bytes)},
	}, gguf.WriteOptions{})
	if err != nil {
		t.Fatalf("WriteFileExclusive mmproj: %v", err)
	}

	rep, err := InspectGGUF(backPath, mmPath)
	if err != nil {
		t.Fatalf("InspectGGUF: %v", err)
	}
	if !rep.ReadyForOvergo || rep.BackboneLayers != 40 || rep.BackboneExperts != 192 || rep.CodebookMTPLayers != 13 || !rep.HasSpeakerEncoder {
		t.Fatalf("unexpected inspection report: %+v", rep)
	}
}
