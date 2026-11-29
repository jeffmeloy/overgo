package latentimage

import (
	"testing"

	"overgo/internal/testutil"
)

// TestAReferenceOfNoSignalIsRefused verifies latentimage's golden-floor helper routes through internal/testutil and
// refuses a zero-signal reference before any draw runs (media-common/floors).
func TestAReferenceOfNoSignalIsRefused(t *testing.T) {
	t.Parallel()
	if _, err := testutil.LatentDecibels([]float32{1, -1}, []float32{0, 0}); err == nil {
		t.Fatal("shared LatentDecibels accepted an all-zero reference")
	}
}
