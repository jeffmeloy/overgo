package h3

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestDecodeDTypesAndLoadLoRAAdapters(t *testing.T) {
	// Test BF16, F16, I8, F8_E4M3 decoding accuracy.
	bf16 := make([]byte, 2)
	binary.LittleEndian.PutUint16(bf16, uint16(math.Float32bits(1.5)>>16))
	gotBF16, err := DecodeTensorToFloat32("BF16", bf16, 1.0)
	if err != nil || math.Abs(float64(gotBF16[0]-1.5)) > 1e-4 {
		t.Fatalf("BF16 decode=%v err=%v", gotBF16, err)
	}

	// F16 1.5 = sign 0, exp 15 (0x0f), mant 0x200 => 0x3e00
	f16 := make([]byte, 2)
	binary.LittleEndian.PutUint16(f16, 0x3e00)
	gotF16, err := DecodeTensorToFloat32("F16", f16, 1.0)
	if err != nil || math.Abs(float64(gotF16[0]-1.5)) > 1e-4 {
		t.Fatalf("F16 decode=%v err=%v", gotF16, err)
	}

	gotI8, err := DecodeTensorToFloat32("I8", []byte{0xfc, 10}, 0.25)
	if err != nil || gotI8[0] != -1.0 || gotI8[1] != 2.5 {
		t.Fatalf("I8 decode=%v err=%v", gotI8, err)
	}

	// F8_E4M3 1.5 = sign 0, exp 7 (0b0111), mant 4 (0b100) => 0b0_0111_100 = 0x3c
	gotF8, err := DecodeTensorToFloat32("F8_E4M3", []byte{0x3c}, 1.0)
	if err != nil || math.Abs(float64(gotF8[0]-1.5)) > 1e-4 {
		t.Fatalf("F8_E4M3 decode=%v err=%v", gotF8, err)
	}

	// Write a real binary safetensors LoRA file with F32 A, B, and alpha=4.0 (rank=2 => scale = strength * 2.0).
	dir := t.TempDir()
	loraPath := filepath.Join(dir, "natural_face_speech_lora.safetensors")
	writeRealFloat32Safetensors(t, loraPath, map[string]struct {
		shape []int64
		vals  []float32
	}{
		"blocks.0.attn.lora_down.weight": {shape: []int64{2, 2}, vals: []float32{1, 0, 0, 1}},
		"blocks.0.attn.lora_up.weight":   {shape: []int64{2, 2}, vals: []float32{2, 1, 1, 3}},
		"blocks.0.attn.alpha":            {shape: []int64{1}, vals: []float32{4.0}},
	})

	adapters, err := LoadLoRAAdapters(loraPath, 0.5)
	if err != nil {
		t.Fatalf("LoadLoRAAdapters: %v", err)
	}
	ad, ok := adapters["blocks.0.attn"]
	if !ok {
		t.Fatalf("expected blocks.0.attn adapter, got keys %+v", adapters)
	}
	// strength 0.5 * (alpha 4.0 / rank 2.0) = 1.0
	if ad.Rank != 2 || ad.InDim != 2 || ad.OutDim != 2 || math.Abs(float64(ad.Scale-1.0)) > 1e-5 {
		t.Fatalf("unexpected adapter metadata: %+v", ad)
	}

	inv := ScanSafetensorsDirs(dir)
	if len(inv.Reports) != 1 || !inv.Present[string(KindH3LoRA)] {
		t.Fatalf("unexpected scan inventory: %+v", inv)
	}
}

func writeRealFloat32Safetensors(t *testing.T, path string, tensors map[string]struct {
	shape []int64
	vals  []float32
}) {
	t.Helper()
	var payload bytes.Buffer
	header := map[string]any{}
	var offset int64
	for name, spec := range tensors {
		nBytes := int64(len(spec.vals) * 4)
		header[name] = map[string]any{
			"dtype":        "F32",
			"shape":        spec.shape,
			"data_offsets": []int64{offset, offset + nBytes},
		}
		for _, v := range spec.vals {
			_ = binary.Write(&payload, binary.LittleEndian, v)
		}
		offset += nBytes
	}
	hBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	var fileBuf bytes.Buffer
	_ = binary.Write(&fileBuf, binary.LittleEndian, uint64(len(hBytes)))
	fileBuf.Write(hBytes)
	fileBuf.Write(payload.Bytes())
	if err := os.WriteFile(path, fileBuf.Bytes(), 0o644); err != nil {
		t.Fatalf("write file: %v", err)
	}
}
