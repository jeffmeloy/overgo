//go:build modeltest

package mediacapability

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// Pinned upstream CUDA runs at the two supported precisions on the same
// opaque 263 by 157 pattern. At 4x, two overlapping tiles cover the width.
// Bound every channel's absolute error, the worst line in either direction
// and the worst sample by the differences between those runs.
func TestKandinskyImageSRReference(t *testing.T) {
	// Serial: the upload and memory counters span the process.
	testcheck.Must(capabilityruntime.ReleaseIdleSessions(t.Context()))(t)
	base := driver.ProcessCurrentBytes()
	defer func() {
		testcheck.Must(capabilityruntime.ReleaseIdleSessions(t.Context()))(t)
		if driver.ProcessCurrentBytes() != base {
			t.Error("idle ImageSR weights did not release")
		}
	}()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.References("kandinsky-imagesr", "f8119222e190be41486adda7c5153751c198ff39")
	load := func(name, digest string) image.Image {
		raw := testcheck.Must(os.ReadFile(filepath.Join(dir, name)))(t)
		if artifact.SHA256Hex(raw) != digest {
			t.Fatalf("changed ImageSR reference %s", name)
		}
		return testcheck.Must(png.Decode(bytes.NewReader(raw)))(t)
	}
	src := load("source.png", "54424ef77e6bcc16c43ed41aae5fcb6d8de3da0539250cdd445194922bb331a4")
	for _, tc := range []struct {
		scale        int
		half, bfloat string
	}{
		{1, "fc36a9c9da32fa4cd91c356ea4fc817d80d50aaf2a6169d8300a36d23a9b8c04", "6d1a44c569de1ab55465045d21f103219c61b9b1fb5bac49bb5449846232156f"},
		{2, "ba39fe04a327922d39f04fbcfb7da4513b01f83f6bda594905fae917e1458970", "17ac67d1c9e07f410372bb63d6730f102e14427a375a42b2e2886988c4f81f96"},
		{4, "d8b2be8721b7721c4bb4041e40bd20a97f82e2fcb2febd012297f4773693127c", "1a0594b129b2777970ab70df1832a96b6e94de3246b74ef0097f21eaf7ff837d"},
	} {
		name := fmt.Sprintf("x%d.png", tc.scale)
		target := load(filepath.Join("cuda-float16", name), tc.half)
		control := load(filepath.Join("cuda-bfloat16", name), tc.bfloat)
		e := media.StillEnhancement{Method: "imagesr", Scale: tc.scale}
		draw := func() ([]byte, uint64) {
			before, _ := driver.ProcessTransferBytes()
			driver.ResetStagePeakBytes()
			start := time.Now()
			data := testcheck.Must(FinishStill(t.Context(), src, e))(t)
			after, _ := driver.ProcessTransferBytes()
			t.Logf("%s wall %s uploaded %d peak %d held %d", name, time.Since(start), after-before, driver.StagePeakBytes(), driver.ProcessCurrentBytes())
			return data, after - before
		}
		raw, cold := draw()
		if tc.scale == 2 {
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			if _, err := FinishStill(ctx, src, e); !errors.Is(err, context.Canceled) {
				t.Fatalf("cancelled render: %v", err)
			}
			again, warm := draw()
			if !bytes.Equal(raw, again) || warm >= cold {
				t.Fatalf("ImageSR did not reuse matching weights: cold %d, warm %d, identical %t", cold, warm, bytes.Equal(raw, again))
			}
		}
		got := testcheck.Must(png.Decode(bytes.NewReader(raw)))(t)
		size := src.Bounds().Size().Mul(tc.scale)
		for _, im := range []image.Image{target, control, got} {
			if im.Bounds() != (image.Rectangle{Max: size}) {
				t.Fatalf("%s: wrong bounds %v", name, im.Bounds())
			}
		}
		delta := func(im image.Image) [6]int64 {
			var stats [6]int64
			rows, cols := make([]int64, size.Y), make([]int64, size.X)
			for y := range size.Y {
				for x := range size.X {
					r, g, b, a := im.At(x, y).RGBA()
					if a != 65535 {
						t.Fatal("unexpected transparent output")
					}
					tr, tg, tb, _ := target.At(x, y).RGBA()
					for c, pair := range [3][2]uint32{{r, tr}, {g, tg}, {b, tb}} {
						diff := int64(max(pair[0], pair[1])>>8) - int64(min(pair[0], pair[1])>>8)
						stats[c] += diff
						rows[y] += diff
						cols[x] += diff
						stats[5] = max(stats[5], diff)
					}
				}
			}
			stats[3], stats[4] = slices.Max(rows), slices.Max(cols)
			return stats
		}
		actual, bound := delta(got), delta(control)
		t.Logf("%s RGB totals, worst row, column and sample: %v, upstream spread %v", name, actual, bound)
		for i, d := range actual {
			if d > bound[i] {
				t.Errorf("%s metric %d = %d over upstream precision spread %d", name, i, d, bound[i])
			}
		}
	}
}
