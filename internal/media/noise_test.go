package media

import "testing"

func TestPureNoiseMixKeepsTheNoise(t *testing.T) {
	mix := NoiseMix{NoiseWeight: 1, NoiseScale: 1}
	values := []float32{7}
	MixNoiseBF16Into(values, []float32{2}, mix)
	if values[0] != 2 {
		t.Fatalf("mixed value = %v", values)
	}
}
