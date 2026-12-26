package latentvideo

import (
	"context"
	"errors"
	"math"
	"testing"

	"overgo/internal/testcheck"
)

func TestRealitaPlan(t *testing.T) {
	// streaming.py build_chunk_specs for 56 frames. At 40 Hz each full
	// 17-frame group spans 28 1/3 ticks. Only the final end rounds to nearest.
	p := testcheck.Must(NewRealitaPlan(56))(t)
	if p.VideoLatents != 17 || p.AudioLatents != 93 || p.Chunks != 4 || p.VisibleFrames != 56 {
		t.Fatalf("unexpected plan %+v", p)
	}
	for i, want := range []RealitaChunk{{0, 5, 0, 29}, {5, 10, 29, 57}, {10, 15, 57, 85}, {15, 17, 85, 93}} {
		if got := testcheck.Must(p.Chunk(i))(t); got != want {
			t.Fatalf("chunk %d = %+v, want %+v", i, got, want)
		}
	}
	for _, i := range []int{-1, p.Chunks} {
		if _, err := p.Chunk(i); err == nil {
			t.Fatalf("accepted chunk %d", i)
		}
	}
	for _, n := range []int{-1, 0, 5, 21, 23, math.MaxInt} {
		if _, err := NewRealitaPlan(n); err == nil {
			t.Fatalf("accepted %d frames", n)
		}
	}
}

func TestRealitaSpeechClock(t *testing.T) {
	for _, tc := range []struct{ samples, rate, visible, padded int }{
		{1, 32000, 1, 22}, {10000, 48000, 5, 22}, {44000, 48000, 22, 22},
		{44001, 48000, 23, 39}, {73001, 32000, 55, 56}, {441001, 44100, 241, 243},
	} {
		p := testcheck.Must(NewRealitaSpeechPlan(tc.samples, tc.rate))(t)
		if p.Frames != tc.padded || p.VisibleFrames != tc.visible {
			t.Fatalf("%+v gave %+v", tc, p)
		}
		for i := 0; i <= p.Frames; i++ {
			if got, want := p.SampleAt(i), min(tc.samples, i*tc.rate/24); got != want {
				t.Fatalf("%+v frame %d starts at %d, want %d", tc, i, got, want)
			}
		}
	}
	for _, args := range [][2]int{{0, 32000}, {-1, 48000}, {1, 0}, {math.MaxInt, 44100}} {
		if _, err := NewRealitaSpeechPlan(args[0], args[1]); err == nil {
			t.Fatalf("accepted sample clock %v", args)
		}
	}
}

func TestRealitaProgressiveDecode(t *testing.T) {
	p := testcheck.Must(NewRealitaPlan(56))(t)
	const width, height, stride = 64, 32, 2 * 96
	windows, frames := 0, 0
	// The decoder graph returns channel-major 4x16x16 patches. Reuse
	// the same storage to ensure the previous window is no longer borrowed.
	patches := make([]float32, 28*width*height*3)
	run := func(window []float32) ([]float32, error) {
		for i := range 7 {
			// Channel 23 at (x=2,y=1) is the third element in the
			// channel's second 2x2 patch.
			src := float32((windows*5+i)*stride + 96 + 23*4 + 2)
			want := src*float32(2.612784385681153) + float32(0.705603182315826)
			if got := window[i*stride+6*24+23]; got != want {
				t.Fatalf("window %d latent %d = %g, want %g", windows, i, got, want)
			}
		}
		clear(patches)
		for raw := range 28 {
			// One blue marker at x=55, y=21 identifies both the raw
			// frame and window. Red exposes accidental early clamping.
			at := (raw/4*8+7)*3072 + (8+raw%4)*256 + 5*16 + 7
			patches[at] = (float32(raw+windows*4)/64 - 0.406) / 0.225
			if windows == 0 && raw == 24 {
				patches[raw/4*8*3072] = -4
			}
			if windows == 1 && raw == 4 {
				patches[raw/4*8*3072] = 4
			}
		}
		windows++
		return patches, nil
	}
	// Reference schedule from VideoDecoder.push and finish, with the
	// five-point linear crossfade applied to the synthetic markers.
	want := [...]float32{
		3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
		23, 20.8, 18.6, 16.4, 14.2, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
		27, 24.8, 22.6, 20.4, 18.2, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
		31, 32, 33, 34, 35,
	}
	d := newRealitaVideo(t.Context(), width, height, p, run, func(i int, frame []float32, h, w int) error {
		if i != frames || w != width || h != height || len(frame) != 3*w*h || cap(frame) != len(frame) {
			t.Fatalf("frame %d after %d frames, size %dx%d, len/cap %d/%d", i, frames, w, h, len(frame), cap(frame))
		}
		got := frame[2*h*w+21*w+55]
		// Two F32 roundings for normalization, four for blending and
		// two to undo normalization. Signed conversion doubles the scale.
		testcheck.RequireRounded(t, "blue", []float32{got}, []float32{want[i]/32 - 1}, 8, 0, 2)
		if i == 18 && frame[0] != -1 {
			t.Fatalf("raw -4 and 4 at weight 1/5 should clip to black after blending, got %g", frame[0])
		}
		frames++
		return nil
	})
	// Split an upstream chunk at the exact readiness boundary.
	offset := 0
	for _, step := range []struct{ latents, emitted int }{{5, 0}, {1, 0}, {1, 17}, {3, 17}, {5, 34}, {2, 51}} {
		rows := make([]float32, step.latents*stride)
		for i := range rows {
			rows[i] = float32(offset + i)
		}
		offset += len(rows)
		testcheck.NoError(t, d.Push(rows))
		clear(rows)
		if frames != step.emitted || windows != step.emitted/17 {
			t.Fatalf("after %d latents got %d windows, %d frames, want %d frames", offset/stride, windows, frames, step.emitted)
		}
	}
	testcheck.NoError(t, d.Finish())
	if frames != len(want) || d.Finish() == nil || d.Push(make([]float32, stride)) == nil {
		t.Fatalf("stream did not terminate after %d frames", frames)
	}
	testcheck.NoError(t, d.Close())
}

func TestRealitaSpeechTail(t *testing.T) {
	patches := make([]float32, 28*32*32*3)
	run := func([]float32) ([]float32, error) { return patches, nil }
	for _, visible := range []int{1, 5, 17, 18, 21, 22, 23, 35, 39} {
		p := testcheck.Must(NewRealitaSpeechPlan(2000*(visible-1)+1, 48000))(t)
		count := 0
		d := newRealitaVideo(t.Context(), 32, 32, p, run, func(i int, _ []float32, _, _ int) error {
			if i != count || p.SampleAt(i+1) <= p.SampleAt(i) {
				t.Fatalf("frame %d out of sequence or has no samples", i)
			}
			count++
			return nil
		})
		testcheck.NoError(t, d.Push(make([]float32, p.VideoLatents*96)))
		if count != min(visible, p.Frames-5) {
			t.Fatalf("%d visible, got %d before finish", visible, count)
		}
		testcheck.NoError(t, d.Finish())
		if count != visible {
			t.Fatalf("%d visible, got %d after finish", visible, count)
		}
		testcheck.NoError(t, d.Close())
	}
}

func TestRealitaWindowStorage(t *testing.T) {
	const windows = 128
	p := testcheck.Must(NewRealitaPlan(17*windows + 5))(t)
	patches := make([]float32, 28*32*32*3)
	rows := make([]float32, 5*96)
	frames := 0
	d := newRealitaVideo(t.Context(), 32, 32, p, func([]float32) ([]float32, error) { return patches, nil }, func(int, []float32, int, int) error { frames++; return nil })
	testcheck.NoError(t, d.Push(rows[:2*96]))
	// One warmup plus windows-1 measured iterations. With the graph
	// returning a reusable slice the streaming adapter needs no new storage.
	allocs := testing.AllocsPerRun(windows-1, func() {
		testcheck.NoError(t, d.Push(rows))
	})
	if allocs != 0 || d.buffered != 2 || cap(d.window) != 7*96 || cap(d.tail) != 5*32*32*3 || cap(d.frame) != 32*32*3 {
		t.Fatalf("%g allocations/window, buffered %d, capacities %d/%d/%d", allocs, d.buffered, cap(d.window), cap(d.tail), cap(d.frame))
	}
	testcheck.NoError(t, d.Finish())
	if frames != p.Frames {
		t.Fatalf("emitted %d frames", frames)
	}
	testcheck.NoError(t, d.Close())
}

func TestRealitaInterrupt(t *testing.T) {
	p := testcheck.Must(NewRealitaPlan(39))(t)
	stop := errors.New("interrupted")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	joined := errors.Join(context.Canceled, nil)
	if !cleanRealitaStop(ctx, errors.Join(joined, nil)) || cleanRealitaStop(t.Context(), joined) ||
		cleanRealitaStop(ctx, errors.Join(joined, stop)) || cleanRealitaStop(ctx, stop) {
		t.Fatal("only a clean interruption can lend the transformer to another turn")
	}
	for _, tc := range []struct {
		name   string
		at     int
		cancel bool
	}{
		{"sink", 2, false}, {"cancel", 0, true}, {"next window", 16, true}, {"tail", 35, true}, {"last", 38, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			windows, count, closed := 0, 0, 0
			d := newRealitaVideo(ctx, 32, 32, p, func([]float32) ([]float32, error) {
				windows++
				return make([]float32, 28*32*32*3), nil
			}, func(i int, _ []float32, _, _ int) error {
				count++
				if i == tc.at {
					if !tc.cancel {
						return stop
					}
					cancel(stop)
				}
				return nil
			})
			d.release = func() error { closed++; return nil }
			rows := make([]float32, p.VideoLatents*96)
			err := d.Push(rows)
			if err == nil {
				err = d.Finish()
			}
			if !errors.Is(err, stop) || count != tc.at+1 || windows != min(2, tc.at/17+1) || d.Finish() == nil || d.Push(rows) == nil {
				t.Fatalf("got %v after %d frames, %d windows", err, count, windows)
			}
			testcheck.NoError(t, d.Close())
			testcheck.NoError(t, d.Close())
			if closed != 1 || d.window != nil || d.tail != nil || d.sink != nil || d.run != nil {
				t.Fatal("decoder retained after close")
			}
		})
	}
}

func TestRealitaRejectsInvalidStream(t *testing.T) {
	p := testcheck.Must(NewRealitaPlan(39))(t)
	run := func([]float32) ([]float32, error) { return make([]float32, 28*32*32*3), nil }
	frames := 0
	sink := func(int, []float32, int, int) error { frames++; return nil }
	bad := make([]float32, 96)
	bad[0] = float32(math.NaN())
	for _, rows := range [][]float32{nil, bad, make([]float32, 7*96+1), make([]float32, 13*96)} {
		d := newRealitaVideo(t.Context(), 32, 32, p, run, sink)
		if d.Push(rows) == nil || frames != 0 {
			t.Fatalf("accepted %d malformed values", len(rows))
		}
	}
	d := newRealitaVideo(t.Context(), 32, 32, p, run, sink)
	testcheck.NoError(t, d.Push(make([]float32, 7*96)))
	if d.Finish() == nil || frames != 17 {
		t.Fatalf("incomplete stream flushed %d frames", frames)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := OpenRealitaVideo(ctx, "", 32, 32, p, 0, sink); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled open: %v", err)
	}
}

func TestRealitaGraphFailure(t *testing.T) {
	p := testcheck.Must(NewRealitaPlan(22))(t)
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	stop := errors.New("decode interrupted")
	bad := make([]float32, 28*32*32*3)
	bad[len(bad)-1] = float32(math.Inf(1))
	for _, tc := range []struct {
		run   func([]float32) ([]float32, error)
		cause error
	}{
		{func([]float32) ([]float32, error) { return bad[:len(bad)-1], nil }, nil},
		{func([]float32) ([]float32, error) { return bad, nil }, nil},
		{func([]float32) ([]float32, error) { return nil, stop }, stop},
		{func([]float32) ([]float32, error) { cancel(stop); return nil, nil }, stop},
	} {
		d := newRealitaVideo(ctx, 32, 32, p, tc.run, func(int, []float32, int, int) error { t.Fatal("delivered a failed window"); return nil })
		err := d.Push(make([]float32, 7*96))
		if err == nil || tc.cause != nil && !errors.Is(err, tc.cause) || d.Finish() == nil {
			t.Fatalf("failed window returned %v", err)
		}
	}
}
