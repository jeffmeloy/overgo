//go:build modeltest

package mediatest

import (
	"math"
	"testing"
)

// InesSpeech checks the early phrase, shifted pause and free-speaking control
// in the frontal Ines fixture. Register eyes and nose before judging the mouth
// to discount the motion of the whole head.
func InesSpeech(t testing.TB, clip string, pixels []byte, speaking [2]bool) {
	t.Helper()
	const plane = 144 * 172
	if len(pixels) != 56*plane {
		t.Fatalf("unexpected video length %d", len(pixels))
	}
	for window, start := range []int{0, 30} {
		var mouth, face int
		for frame := start + 1; frame <= start+24; frame++ {
			change := func(offset, top, left, width int) int {
				total := 0
				for y := top; y < top+28; y++ {
					for x := left; x < left+width; x++ {
						i := frame*plane + y*144 + x
						delta := int(pixels[i]) - int(pixels[i-plane+offset])
						total += max(delta, -delta)
					}
				}
				return total
			}
			best, shift := math.MaxInt, 0
			for y := -6; y <= 6; y++ {
				for x := -6; x <= 6; x++ {
					if d := change(y*144+x, 44, 38, 62); d < best {
						best, shift = d, y*144+x
					}
				}
			}
			face += best
			mouth += change(shift, 75, 43, 56)
		}
		t.Logf("%s frame %d mouth/face motion %.2f", clip, start, float64(mouth*62)/float64(face*56))
		if face == 0 || (mouth*62 > face*56) != speaking[window] {
			t.Errorf("mouth activity at frame %d in %s does not follow speech", start, clip)
		}
	}
}
