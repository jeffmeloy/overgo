package testcheck

import (
	"math"
	"testing"
)

// TestRequireRoundedRefusesDriftJustOverItsBound holds the rounded comparison to passing a float32 one rounding away
// from its float64 want and refusing the float32 next to it, one ulp, two roundings, away; to passing that neighbour
// when the count says two roundings; and to refusing a value that is not a number.
func TestRequireRoundedRefusesDriftJustOverItsBound(t *testing.T) {
	t.Parallel()
	exact := 1.0 / 3
	stored := float32(exact)
	over := math.Nextafter32(stored, 1)
	for _, check := range []struct {
		name    string
		got     float32
		narrow  int
		refused bool
	}{
		{"the rounding of its want, one rounding", stored, 1, false},
		{"its neighbour, one rounding", over, 1, true},
		{"its neighbour, two roundings", over, 2, false},
		{"the next neighbour, two roundings", math.Nextafter32(over, 1), 2, true},
		{"not a number", float32(math.NaN()), 2, true},
	} {
		recorded := &refusal{TB: t}
		RequireRounded(recorded, "x", []float32{check.got}, []float64{exact}, check.narrow, 0, exact)
		if recorded.refused != check.refused {
			t.Errorf("%s: refused %v, want %v", check.name, recorded.refused, check.refused)
		}
	}
}
