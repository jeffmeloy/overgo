package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/corepool"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
)

// MiniMaxH3VideoVAERunner at 532d2c15 expands seven tokens to 28 frames.
// Keep [3,20) and [23,28), advancing five tokens and 17 frames per window.
const (
	fl2vaChannels    = media.Ref2VAChannels
	fl2vaStride      = 16
	fl2vaPatchFrames = 4
	fl2vaPatchValues = 3 * fl2vaPatchFrames * fl2vaStride * fl2vaStride
	fl2vaWindow      = 7
	fl2vaAdvance     = 5
	fl2vaKeep        = 17
	fl2vaOverlap     = 5
)

var (
	fl2vaPixelMean = [3]float32{0.485, 0.456, 0.406}
	fl2vaPixelStd  = [3]float32{0.229, 0.224, 0.225}
	fl2vaVAEMean   = [fl2vaChannels]float32{
		0.858090341091156, -0.960659146308899, 1.066164016723633, -0.509032547473907,
		-0.272758185863495, -1.367541432380676, -0.255325496196747, -0.269075542688370,
		-0.537684082984924, -0.046409729868174, 0.665737032890320, 0.196901276707649,
		-0.546060800552368, -0.403534203767776, -0.236830249428749, 0.259284526109695,
		-0.301339447498322, 0.211341992020607, -1.120684862136841, 0.358193337917328,
		-0.042251437902451, 0.260482996702194, 0.228640928864479, 0.705603182315826,
	}
	fl2vaVAEStd = [fl2vaChannels]float32{
		1.222377419471741, 1.276726365089417, 1.683177471160889, 1.754945516586304,
		1.563621640205383, 2.194143533706665, 0.965313792228699, 1.056988596916199,
		0.841948926448822, 0.772995293140411, 1.895593762397766, 0.946841835975647,
		0.799680948257446, 0.449889004230499, 0.719739973545075, 0.693629324436188,
		2.961095094680786, 2.769419908523560, 3.049618482589722, 2.108805418014527,
		3.276226282119751, 3.162735700607300, 2.281681299209595, 2.612784385681153,
	}
)

type fl2vaSpan struct {
	start  int
	weight []float32
}

// fl2vaAxis follows runtime/tiling.cpp's non-circular plan. Choose the
// stride closest to 75% of the tile, distributing whole latent cells
// across the gaps. Feather each actual overlap in decoded pixel space.
func fl2vaAxis(size, tile int) []fl2vaSpan {
	extent := size - tile
	gaps := 0
	if extent > 0 {
		target := float32(extent) / (0.75 * float32(tile))
		lo, hi := 1+(extent-1)/(tile-1), max(1, 2*extent/tile)
		gaps = min(max(int(target), lo), hi)
		upper := min(max(int(math.Ceil(float64(target))), lo), hi)
		distance := func(n int) float64 { return math.Abs(float64(1/float32(n) - 1/target)) }
		if distance(upper) < distance(gaps) {
			gaps = upper
		}
	}
	spans := make([]fl2vaSpan, gaps+1)
	for i := range spans {
		spans[i].start = i * extent / max(gaps, 1)
	}
	for i, s := range spans {
		left, right := 0, 0
		if i > 0 {
			left = (spans[i-1].start + tile - s.start) * fl2vaStride
		}
		if i < gaps {
			right = (s.start + tile - spans[i+1].start) * fl2vaStride
		}
		weights := make([]float32, tile*fl2vaStride)
		for j := range weights {
			x := float32(1)
			if j < left {
				x = float32(j) / float32(left)
			}
			if j >= len(weights)-right {
				x = float32(len(weights)-j) / float32(right)
			}
			weights[j] = x * x * x * (x*(6*x-15) + 10)
		}
		spans[i].weight = weights
	}
	return spans
}

func (p *fl2vaVAEGraph) fill(dst, latent []float32, w, h, tokens, x, y, start int) {
	for t := range fl2vaWindow {
		frame := min(start+t, tokens-1)
		for j := range p.h {
			for i := range p.w {
				out := ((t*p.h+j)*p.w + i) * fl2vaChannels
				in := (frame*h+y+j)*w + x + i
				for c := range fl2vaChannels {
					dst[out+c] = latent[c*tokens*h*w+in]*fl2vaVAEStd[c] + fl2vaVAEMean[c]
				}
			}
		}
	}
}

func fl2vaRawFrame(frame int) int {
	if frame < fl2vaKeep {
		return frame + 3
	}
	return frame + 6
}

func fl2vaBlend(frame, previous []float32, i int) {
	t := float32(i) / fl2vaOverlap
	prev := previous[i*len(frame):]
	for j, v := range frame {
		frame[j] = prev[j]*(1-t) + v*t
	}
}

// fl2vaPatchRow locates the first pixel of a scanline in the graph's
// [token,channel,time,y,x] output. Adjacent patches are fl2vaPatchValues apart.
func fl2vaPatchRow(w, h, raw, channel, y int) int {
	row := (raw/fl2vaPatchFrames*h + y/fl2vaStride) * w
	offset := (channel*fl2vaPatchFrames+raw%fl2vaPatchFrames)*fl2vaStride*fl2vaStride + y%fl2vaStride*fl2vaStride
	return row*fl2vaPatchValues + offset
}

// merge unpatches [token,channel,time,y,x] directly into the retained
// frames. The original decoder clamps each tile before feathering it.
func (p *fl2vaVAEGraph) merge(canvas, patches []float32, width, height int, x, y fl2vaSpan) {
	// Split across independent frames. Each tile still accumulates in
	// the original order, including all four corners at a crossing.
	frames := len(canvas) / (3 * width * height)
	corepool.Cores.Split(frames, min(frames, corepool.Cores.Size()), func(lo, hi int) {
		for frame := lo; frame < hi; frame++ {
			raw := fl2vaRawFrame(frame)
			for c := range 3 {
				for j, wy := range y.weight {
					row := fl2vaPatchRow(p.w, p.h, raw, c, j)
					dst := ((frame*3+c)*height+y.start*fl2vaStride+j)*width + x.start*fl2vaStride
					for i, wx := range x.weight {
						src := row + i/fl2vaStride*fl2vaPatchValues + i%fl2vaStride
						v := min(max(patches[src]*fl2vaPixelStd[c]+fl2vaPixelMean[c], 0), 1)
						canvas[dst+i] += wx * wy * v
					}
				}
			}
		}
	})
}

func (p *fl2vaVAEGraph) stream(ctx context.Context, latent []float32, width, height, frames int, run func([]float32) ([]float32, error), sink VideoFrameSink) error {
	w, h := width/fl2vaStride, height/fl2vaStride
	xs, ys := fl2vaAxis(w, p.w), fl2vaAxis(h, p.h)
	chunks := (frames - fl2vaOverlap) / fl2vaKeep
	tokens := len(latent) / (fl2vaChannels * w * h)
	size := width * height * 3
	canvas := make([]float32, size*min(frames, fl2vaKeep+fl2vaOverlap))
	var previous []float32
	if chunks > 1 {
		previous = make([]float32, size*fl2vaOverlap)
	}
	tile := make([]float32, fl2vaChannels*fl2vaWindow*p.w*p.h)
	// Execute returns owned host patches. Decode at most one tile ahead
	// while the caller blends or writes frames. Join even on sink failure
	// before the caller can close the resident session or reuse the latent.
	perWindow := len(xs) * len(ys)
	count := max(1, chunks) * perWindow
	var pending sync.WaitGroup
	defer pending.Wait()
	var next []float32
	var runErr error
	position := func(i int) (int, fl2vaSpan, fl2vaSpan) { return i / perWindow, xs[i%len(xs)], ys[i%perWindow/len(xs)] }
	start := func(i int) {
		chunk, x, y := position(i)
		p.fill(tile, latent, w, h, tokens, x.start, y.start, chunk*fl2vaAdvance)
		next, runErr = run(tile)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	start(0)
	for i := range count {
		pending.Wait()
		if runErr != nil {
			return runErr
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		patches := next
		if i+1 < count {
			pending.Go(func() { start(i + 1) })
		}
		chunk, x, y := position(i)
		if checked.Length(patches, p.w, p.h, fl2vaWindow, fl2vaPatchValues) != nil || !checked.AllFinite32(patches) {
			return fmt.Errorf("FL2VA video VAE: invalid tile at %d,%d, chunk %d", x.start, y.start, chunk)
		}
		if i%perWindow == 0 && chunk > 0 {
			clear(canvas)
		}
		p.merge(canvas, patches, width, height, x, y)
		if (i+1)%perWindow != 0 {
			continue
		}
		emit := fl2vaKeep
		if chunk+1 >= chunks {
			emit = len(canvas) / size
		}
		// The overlap reads only the preceding window. Prepare disjoint
		// frames in parallel, then deliver them in presentation order.
		corepool.Cores.Split(emit, min(emit, corepool.Cores.Size()), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				frame := canvas[i*size : (i+1)*size]
				if chunk > 0 && i < fl2vaOverlap {
					fl2vaBlend(frame, previous, i)
				}
				for j, v := range frame {
					frame[j] = 2*min(max(v, 0), 1) - 1
				}
			}
		})
		for i := range emit {
			if err := ctx.Err(); err != nil {
				return err
			}
			frame := canvas[i*size : (i+1)*size : (i+1)*size]
			if err := sink(chunk*fl2vaKeep+i, frame, height, width); err != nil {
				return err
			}
		}
		if chunk+1 < chunks {
			copy(previous, canvas[fl2vaKeep*size:])
		}
	}
	return nil
}

func fl2vaLatentFrames(frames int) int {
	return 2 + (frames-fl2vaOverlap)/fl2vaKeep*fl2vaAdvance
}

type fl2vaDecoderKey struct {
	file                  artifact.ID
	profile               FL2VAProfile
	width, height, frames int
}

func (o FL2VAOutput) decoderKey(v SourceVideo) fl2vaDecoderKey {
	return fl2vaDecoderKey{o.videoID, o.profile, v.Width, v.Height, v.Frames}
}

type fl2vaDecoder struct {
	fl2vaResident
	graph *fl2vaVAEGraph
	key   fl2vaDecoderKey
}

func (o FL2VAOutput) openVideo(ctx context.Context, v SourceVideo, budgetBytes uint64) (d fl2vaDecoder, err error) {
	defer func() {
		if err != nil {
			err = errors.Join(err, d.session.Close())
			d = fl2vaDecoder{}
		}
	}()
	if err = context.Cause(ctx); err != nil {
		return d, err
	}

	w, h := v.Width/fl2vaStride, v.Height/fl2vaStride
	source, err := safetensors.OpenFile(o.videoPath)
	if err != nil {
		return d, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	matched, err := o.videoCheck.Matches(source, o.videoID.Digest())
	if err != nil {
		return d, err
	}
	if !matched {
		return d, errors.New("FL2VA: video VAE differs from bound weights")
	}
	// Only a successful uncapped transformer hands its session back.
	// Every draw still checks the source before reusing device weights.
	if o.weights != nil {
		d, o.weights.decoder = o.weights.decoder, fl2vaDecoder{}
		if d.graph != nil && (o.weights.transformer.session == nil || budgetBytes != 0 || d.key != o.decoderKey(v)) {
			err = d.session.Close()
			d = fl2vaDecoder{}
			if err != nil {
				return d, err
			}
		}
	}
	if d.graph == nil {
		d.key = o.decoderKey(v)
		d.session, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return d, err
		}
		d.graph, d.program, err = o.profile.prepareFL2VAVAE(ctx, d.session, source, w, h, budgetBytes)
		if err != nil {
			return d, err
		}
		if err = d.graph.bind(ctx, d.session, d.program, o.videoPath, source); err != nil {
			return d, err
		}
	}
	return d, nil
}

// decodeVideo streams borrowed planar RGB frames in SignedUnitPixels.
// The diffusion-normalized input is [24, 2+5*k, height/16, width/16] for
// 5+17*k output frames. A nonzero budgetBytes caps decoder allocations in
// addition to the device's available memory.
func (o FL2VAOutput) decodeVideo(ctx context.Context, clip FL2VAClip, budgetBytes uint64, sink VideoFrameSink) (err error) {
	v := clip.Video
	d, err := o.openVideo(ctx, v, budgetBytes)
	if err != nil {
		return err
	}
	keep := o.weights != nil && o.weights.transformer.session != nil && budgetBytes == 0
	defer func() {
		if err == nil && keep {
			err = d.session.ReleaseStageMemory()
			if err == nil {
				keep, err = fl2vaRoom(ctx, d.session, o.weights.transformer.session.StaticBytes())
			}
			if err == nil && keep {
				o.weights.decoder = d
				return
			}
		}
		err = errors.Join(err, d.session.Close())
	}()
	return d.graph.stream(ctx, clip.VideoLatent, v.Width, v.Height, v.Frames, d.runWindow(ctx), sink)
}

func (d fl2vaDecoder) runWindow(ctx context.Context) func([]float32) ([]float32, error) {
	p := d.graph
	feeds := make(map[*tensor.Tensor]reference.Value, 1)
	return func(data []float32) ([]float32, error) {
		feeds[p.input] = reference.Value{Shape: p.input.Shape, Data: data}
		result, err := d.session.Execute(ctx, d.program, feeds)
		return result[p.output].Data, err
	}
}
