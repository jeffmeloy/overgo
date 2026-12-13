package roundoff

import (
	"math"
	"testing"
)

// TestRoundoffsAreHalfTheGapAboveOne holds each unit roundoff to its format, half the gap between one and the next
// value, and each epsilon to the gap.
func TestRoundoffsAreHalfTheGapAboveOne(t *testing.T) {
	t.Parallel()
	if gap := float64(math.Nextafter32(1, 2) - 1); F32 != gap/2 || F32Epsilon != gap {
		t.Errorf("F32 = %g and F32Epsilon = %g, want half of %g and it", F32, F32Epsilon, gap)
	}
	if gap := math.Nextafter(1, 2) - 1; F64 != gap/2 || F64Epsilon != gap {
		t.Errorf("F64 = %g and F64Epsilon = %g, want half of %g and it", F64, F64Epsilon, gap)
	}
}
