package mediatest

import (
	"encoding/binary"
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/cublas"
	"overgo/internal/testcheck"
)

// KleinHidden checks the three interleaved Qwen3 block captures against
// sd-server. The reduction order of Stream-K depends on the device.
func KleinHidden(t testing.TB, path string, got []byte) {
	t.Helper()
	const pin = "7ac9c85db46707c34b7b5a90ca83ea18245be62551457903aa4996411f0c4327"
	want := testcheck.Must(artifact.ReadContentFile(path))(t)
	if len(got) != len(want) || artifact.SHA256Hex(want) != pin {
		t.Fatal("changed Klein capture or hidden dimensions")
	}
	env := testcheck.Must(cublas.DetectNumericEnvironment(0))(t)
	if artifact.SHA256Hex(got) == pin {
		return
	}
	if env.GPUArch == "sm_89" && env.SMCount == 114 {
		t.Fatalf("Klein hidden state differs from sd-server on %s", env.Key())
	}
	// Cross-device smoke bound: below one normalized signed Q8 increment
	// per block. Check direction too so scaling cannot conceal drift.
	const step = 1.0 / math.MaxInt8
	for slot, block := range []int{9, 18, 27} {
		var d, x2, y2, xy float64
		for row := range 512 {
			start := (row*3 + slot) * 2560 * 4
			for j := start; j < start+2560*4; j += 4 {
				x := float64(math.Float32frombits(binary.LittleEndian.Uint32(got[j:])))
				y := float64(math.Float32frombits(binary.LittleEndian.Uint32(want[j:])))
				d += (x - y) * (x - y)
				x2 += x * x
				y2 += y * y
				xy += x * y
			}
		}
		rel, cos := math.Sqrt(d/y2), xy/math.Sqrt(x2*y2)
		if !(rel < step && cos > 1-step*step) {
			t.Errorf("%s Klein block %d: relative L2 %g, cosine %g", env.Key(), block, rel, cos)
		}
	}
}
