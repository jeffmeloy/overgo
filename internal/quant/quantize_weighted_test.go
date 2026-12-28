package quant

import (
	"encoding/hex"
	"testing"

	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// The quantize_iq* exports of shan18/llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521,
// libggml-base.so SHA256 0246c1a6eada810a81b3c1f2728aa46fd0ba803a5c579c3bef85e3c8f77c43b4.
// Each returned one row of the bytes below after ggml_quantize_init(type).
func TestQuantizeWeightedMatchesPinnedGGML(t *testing.T) {
	t.Parallel()
	values := quantizeOracleValues(256)
	weights := make([]float32, len(values))
	for index := range weights {
		weights[index] = 0.25 + float32((index*29)%37)/11
	}
	for _, test := range []struct {
		dataType dtype.Type
		want     string
	}{
		{dtype.IQ2XXS, "2b29ba7272744badd4f27498cad8160bade4d8e9a1aaa5562bedaa42ba7be9e552eb7272747452a9c5f298cad8d8345aa9f5f7aaaaaaad567ae942ba72724bad56fa"},
		{dtype.IQ2XS, "cf2bb496b4b47ea5882d822d5e2deb69b74bb74bb75b375bbbd344d34497b496b4b497a491a4822d822d5e695e69b74bb75b365b2e5b44d344975096b4b4b4b491a4ae9999e98d9b9dfe"},
		{dtype.IQ1S, "123634d5c90d0d0b0d2efb94927777223435c9c90d0b0d0d2e94949291223435d2c9937a95f4b07dfee6527592fcb6ff9b74"},
		{dtype.IQ1M, "3435c90d0b0b0d2e2e94947777343435c9c90d0b0d0dfb9492928334343535c9bb52a2aa6a6e3ebb22a5aa60e63eb32bb67db65df76ffe3d"},
	} {
		t.Run(test.dataType.String(), func(t *testing.T) {
			got := testcheck.Must(QuantizeWeighted(test.dataType, values, weights))(t)
			if hex.EncodeToString(got) != test.want {
				t.Fatalf("weighted bytes differ\n got: %x\nwant: %s", got, test.want)
			}
		})
	}
}
