package executor

import "testing"

// TestDeviceBufferClass: the exact range keeps alignment, the classed
// range rounds up by an eighth of its octave and never below the request.
func TestDeviceBufferClass(t *testing.T) {
	for _, testCase := range []struct {
		size, want uint64
	}{
		{1, 256},
		{1000, 1024},
		{1 << 20, 1 << 20},
		{1<<20 + 1, 1<<20 + 1<<18},
		{1<<20 + 1<<18, 1<<20 + 1<<18},
		{3 << 20, 3 << 20},
		{3<<20 + 1, 3<<20 + 1<<19},
		{1 << 30, 1 << 30},
		{1<<30 + 5, 1<<30 + 1<<28},
	} {
		got, ok := deviceBufferClass(testCase.size)
		if !ok || got != testCase.want || got < testCase.size {
			t.Fatalf("class(%d) = %d, %t; want %d", testCase.size, got, ok, testCase.want)
		}
	}
	if _, ok := deviceBufferClass(0); ok {
		t.Fatal("zero size classed")
	}
}
