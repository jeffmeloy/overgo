//go:build modeltest

package representation

import (
	"fmt"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/dataroot"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestQwen4EncoderReplaysBoundTextAndVisionTaps checks token and tap order
// against independent token-first hashes from full native prefill. The text
// and projected red image are the inputs of TestQwen4EncoderMatchesOrdinaryPrefill.
func TestQwen4EncoderReplaysBoundTextAndVisionTaps(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	const width = 2048
	order := []int32{40, 4, 0, 39, 1, 20}
	for tokens, want := range map[int]string{
		31:  "9cd1751d74c47d599cdea1200dd67b3b1a649b18b4ea568967157d51e387924a",
		100: "b04d043201119a557bd3d7cdc937639c318b4772bd2ab628512162960e982995",
	} {
		values := map[int32]reference.Value{}
		for _, layer := range order {
			streams := 4
			if layer == 0 || layer == 40 {
				streams = 1
			}
			file := roots.References("qwen4-prefill-c3aa8197a", fmt.Sprintf("%d-%d.tap.bin", tokens, layer))
			raw := testcheck.Must(os.ReadFile(file))(t)
			if len(raw) != width*tokens*streams*binaryschema.Uint32Bytes {
				t.Fatal("wrong prefill extent", file)
			}
			data := make([]float32, width*tokens)
			for i := range tokens {
				row := data[i*width : (i+1)*width]
				for range streams {
					for j := range row {
						row[j] += binaryschema.LittleEndian.Float32(raw)
						raw = raw[binaryschema.Uint32Bytes:]
					}
				}
				for j := range row {
					row[j] /= float32(streams)
				}
			}
			values[layer] = reference.Value{Data: data, Shape: tensor.MustShape(width, uint64(tokens))}
		}
		got := testcheck.Must(StackTaps(order, values, width, tokens))(t)
		if got.Shape != tensor.MustShape(uint64(width*len(order)), uint64(tokens)) || artifact.SHA256Hex(binaryschema.LittleEndian.Float32s(got.Data)) != want {
			t.Fatalf("changed %d-token tap replay", tokens)
		}
		if _, err := StackTaps(order, values, width, tokens-1); err == nil {
			t.Fatal("accepted wrong token count")
		}
	}
}
