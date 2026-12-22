package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// MiniMaxH3Runner at 532d2c15 uses a single time curve and separate
// audio and video velocities. FL2VA has no PDD output bank.
const (
	fl2vaDiTChannels  = fl2vaChannels
	fl2vaDiTPatch     = 2
	fl2vaDiTFeatures  = fl2vaDiTChannels * fl2vaDiTPatch * fl2vaDiTPatch
	fl2vaDiTTimeWidth = 8
	fl2vaDiTTimeGrid  = 1025
	fl2vaAudioShift   = 3
)

type fl2vaLayout struct {
	gridW, gridH             int
	text, refs, audio, video int
	mod                      []uint32
	rope                     []float32
}

func fl2vaSequence(width, height, frames, text int, tags []int32, indices []int, freq []float32) (fl2vaLayout, error) {
	var p fl2vaLayout
	profile := FL2VA(true, true, true)
	if err := profile.CheckClip(width, height, frames, profile.FPS); err != nil {
		return p, err
	}
	if text < 1 || len(tags) != 0 && len(tags) != text || len(indices) > 2 || len(freq) != 16 {
		return p, errors.New("FL2VA: invalid text, keyframe or rotary dimensions")
	}
	// The widest projection is the pair of SwiGLU inputs. Bound every
	// token count before sizing the rotary table or the audio carrier.
	const maxRows = math.MaxUint32 / (2 * fl2vaDiTFeed)
	p.gridW, p.gridH = width/profile.SizeMultiple, height/profile.SizeMultiple
	area, ok := checked.MulInt(p.gridW, p.gridH)
	ticks := fl2vaLatentFrames(frames)
	if !ok || text > maxRows || ticks > maxRows/area {
		return p, errors.New("FL2VA: video exceeds CUDA geometry")
	}
	p.text, p.refs, p.audio, p.video = text, area*len(indices), audioStreams*audioTicks(frames, profile.FPS), area*ticks
	rows := p.text + p.refs + p.audio + p.video
	if rows > maxRows {
		return p, errors.New("FL2VA: packed sequence exceeds CUDA geometry")
	}
	p.mod, p.rope = make([]uint32, 0, rows), make([]float32, 0, rows*96)
	// Three modalities per timestep, in video, text, audio order. Keep
	// fixed time rows even when the two clocks coincide at sigma one.
	add := func(mod uint32, t, y, x float32) {
		p.mod = append(p.mod, mod)
		p.rope = latentimage.AppendH3Position(p.rope, (*[16]float32)(freq), t, y, x)
	}
	for i := range text {
		tag := int32(1)
		if len(tags) != 0 {
			tag = tags[i]
			if tag < 0 || tag > 2 {
				return p, fmt.Errorf("FL2VA: invalid text tag %d", tag)
			}
		}
		add(uint32(tag), float32(i), 0, 0)
	}
	root := float32(math.Sqrt(float64(4 * area)))
	axis := func(n int) []float32 {
		ratio := float32(2*n) / root
		out := make([]float32, n)
		for i := range out {
			out[i] = (float32(i)*(ratio/float32(n)) + (1-ratio)*.5) * 32
		}
		return out
	}
	ys, xs := axis(p.gridH), axis(p.gridW)
	frame := func(mod uint32, t float32) {
		for _, y := range ys {
			for _, x := range xs {
				add(mod, t, y, x)
			}
		}
	}
	const rescale = float32(5.0 / 3)
	span := func(i int) float32 {
		if i%5 == 0 {
			return rescale
		}
		return 4 * rescale
	}
	var duration float32
	for i := range ticks {
		duration += span(i)
	}
	start := float32(text)
	for i, index := range indices {
		if index != 0 && index != frames-1 || i > 0 && index <= indices[i-1] {
			return p, errors.New("FL2VA: expected first and/or last keyframe")
		}
		t := start
		if index != 0 {
			t = start + duration - rescale
		}
		frame(6, t)
	}
	for _, x := range [...]float32{xs[0], xs[len(xs)-1]} {
		for i := range p.audio / audioStreams {
			add(5, start+float32(i), 0, x)
		}
	}
	for i := range ticks {
		frame(0, start)
		start += span(i)
	}
	return p, nil
}

// The previous program holds immutable checkpoint bindings until its
// successor binds them. Request inputs are never resident bindings.
type fl2vaResident struct {
	session *graphruntime.ResidentSession
	program *graphruntime.ResidentProgram
}

type fl2vaDiT struct {
	request *graphruntime.ResidentProgram
	session *graphruntime.ResidentSession
	graph   *fl2vaGraph
	stream  *fl2vaStream
	layout  fl2vaLayout
	table   []float32
}

// conditioning restores the audio latent from the shared Euler carrier.
// The output factors convert the signed audio prediction to d(carrier)/d(sigma).
func (d *fl2vaDiT) conditioning(sigma float32) (times []float32, input, residual, velocity float32) {
	shift := FL2VA(true, true, true).Shift
	sv := min(max(sigma*1000/1000, 1e-6), 1)
	base := sv / (shift + sv*(1-shift))
	sa := fl2vaAudioShift * base / (1 + (fl2vaAudioShift-1)*base)
	ratio := shift / fl2vaAudioShift
	times = make([]float32, 3*fl2vaDiTTimeWidth)
	for row, t := range [...]float32{1 - sv, 1 - sa, max(1-sv, .999)} {
		pos := t * (fl2vaDiTTimeGrid - 1)
		i := min(int(pos), fl2vaDiTTimeGrid-2)
		a := d.table[i*fl2vaDiTTimeWidth:]
		for j := range fl2vaDiTTimeWidth {
			times[row*fl2vaDiTTimeWidth+j] = a[j] + (a[j+fl2vaDiTTimeWidth]-a[j])*(pos-float32(i))
		}
	}
	return times, sa / sv, 1 - ratio, 1 + (ratio-1)*sa
}

func fl2vaTable(file *gguf.File, name string, dims ...uint64) ([]float32, error) {
	info, ok := file.Tensor(name)
	if !ok || info.Type != dtype.F32 || !slices.Equal(info.Extents(), dims) {
		return nil, fmt.Errorf("FL2VA: expected %s F32%v", name, dims)
	}
	data := make([]byte, info.Size)
	if err := file.ReadTensorData(info, data); err != nil {
		return nil, err
	}
	values, err := quant.Dequantize(info.Type, data, info.Size/4)
	if err != nil {
		return nil, err
	}
	if !checked.AllFinite32(values) {
		return nil, fmt.Errorf("FL2VA: nonfinite %s", name)
	}
	return values, nil
}

func openFL2VADiT(ctx context.Context, weights *FL2VAWeights, path string, c latentimage.FlowConditioning, keyframes, hidden []float32, tags []int32, width, height, frames int) (_ *fl2vaDiT, err error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	text, err := checked.Rows(hidden, fl2vaDiTTextWidth)
	if err != nil || !checked.AllFinite32(hidden) || c.LoRA == nil {
		return nil, errors.New("FL2VA: expected finite text states and turbo adapter")
	}
	file, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	d := new(fl2vaDiT)
	defer func() {
		err = errors.Join(err, file.Close())
		if err != nil && d.session != nil {
			err = errors.Join(err, d.close(ctx))
		}
	}()
	freq, err := fl2vaTable(file, "rope.inv_freq", 16)
	if err != nil {
		return nil, err
	}
	d.table, err = fl2vaTable(file, "adaln_t_table", fl2vaDiTTimeWidth, fl2vaDiTTimeGrid)
	if err != nil {
		return nil, err
	}
	p, err := fl2vaSequence(width, height, frames, text, tags, c.Keyframes, freq)
	if err != nil {
		return nil, err
	}
	if len(keyframes) != p.refs*fl2vaDiTFeatures || !checked.AllFinite32(keyframes) {
		return nil, errors.New("FL2VA: expected packed keyframes matching the clip")
	}
	d.layout = p
	refiner, err := compileFL2VARefiner(file, c, p.text)
	if err != nil {
		return nil, err
	}
	var prior *graphruntime.ResidentProgram
	if weights != nil {
		d.session, prior = weights.transformer.session, weights.transformer.program
		weights.transformer = fl2vaResident{}
	}
	if d.session == nil {
		d.session, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return nil, err
		}
	}
	if err := refiner.bind(ctx, d.session, path, file); err != nil {
		return nil, err
	}
	result, err := d.session.Execute(ctx, refiner.program, map[*tensor.Tensor]reference.Value{refiner.text: {Shape: refiner.text.Shape, Data: hidden}})
	if err != nil {
		return nil, err
	}
	if err := d.session.Release(ctx, refiner.program); err != nil {
		return nil, err
	}
	var capped bool
	if err := d.session.Do(ctx, func(state *device.State) error {
		info, err := state.Driver.DeviceInfo(0)
		capped = info.BudgetBytes != 0
		return err
	}); err != nil {
		return nil, err
	}
	if capped {
		d.graph = newFL2VAGraph(c, len(p.mod))
		d.stream = new(fl2vaStream)
		if err := d.prepareStream(ctx, path, file, result[refiner.refined].Data, keyframes); err != nil {
			return nil, err
		}
		return d, nil
	}
	d.graph, err = compileFL2VADiT(file, c, p)
	if err != nil {
		return nil, err
	}
	g := d.graph
	if err := g.bind(ctx, d.session, path, file); err != nil {
		return nil, err
	}
	if prior != nil {
		if err := d.session.Release(ctx, prior); err != nil {
			return nil, err
		}
	}
	// Share the graph's slots, but give the per-draw allocations their
	// own lifetime. All four steps read the same prompt and rotation.
	d.request = &graphruntime.ResidentProgram{IndexedGraph: g.program.IndexedGraph}
	for node, values := range map[*tensor.Tensor][]float32{g.text: result[refiner.refined].Data, g.rope: p.rope, g.refs: keyframes} {
		if node != nil {
			if err := d.session.BindF32(ctx, d.request, "FL2VA inputs", node, values); err != nil {
				return nil, err
			}
		}
	}
	return d, nil
}

func (d *fl2vaDiT) finish(ctx context.Context, w *FL2VAWeights, success bool) error {
	if !success || w == nil || d.stream != nil || ctx.Err() != nil {
		return d.close(ctx)
	}
	// Release also clears the shared slots. Only weight references are
	// handed off, never an executable graph.
	if err := d.session.Release(ctx, d.request); err != nil {
		return errors.Join(err, d.close(ctx))
	}
	if err := d.session.ReleaseStageMemory(ctx); err != nil {
		return errors.Join(err, d.close(ctx))
	}
	// The decoder and next prompt need room beside the retained weights.
	// Keep at least the size of the larger transformer free for those stages.
	keep, err := fl2vaRoom(ctx, d.session, 0)
	if err != nil || !keep {
		return errors.Join(err, d.close(ctx))
	}
	w.transformer = fl2vaResident{d.session, d.graph.program}
	return nil
}

// Leave at least the retained weight footprint free for the next stage.
func fl2vaRoom(ctx context.Context, s *graphruntime.ResidentSession, other uint64) (bool, error) {
	var free uint64
	err := s.Do(ctx, func(state *device.State) error {
		available, _, err := state.Driver.MemInfo()
		free = available
		return err
	})
	return free >= s.StaticBytes()+other, err
}

func (d *fl2vaDiT) close(ctx context.Context) error {
	if d.stream != nil {
		return errors.Join(d.stream.blocks.Close(), d.session.Close(ctx))
	}
	return d.session.Close(ctx)
}

// predict takes planar [24,T,H,W] and [32,2,ticks] in the sampler's clock.
func (d *fl2vaDiT) predict(ctx context.Context, video, audio []float32, sigma float32) ([]float32, []float32, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, nil, err
	}
	g, p := d.graph, d.layout
	if !(sigma > 0 && sigma <= 1) || len(video) != p.video*fl2vaDiTFeatures || len(audio) != p.audio*audioChannels || !checked.AllFinite32(video) || !checked.AllFinite32(audio) {
		return nil, nil, errors.New("FL2VA: invalid latent or noise level")
	}
	// Frames can share the height axis since their boundaries align to
	// whole patches. Each patch lists the four corners of each channel.
	rows, gh, gw, err := media.PackPlanar(video, fl2vaDiTChannels, p.video/p.gridW*fl2vaDiTPatch, p.gridW*fl2vaDiTPatch, fl2vaDiTPatch, media.PatchChannelsFirst)
	if err != nil {
		return nil, nil, err
	}
	times, scale, residual, velocity := d.conditioning(sigma)
	xa := make([]float32, len(audio))
	for i, v := range audio {
		xa[i] = v * scale
	}
	out, err := d.execute(ctx, map[*tensor.Tensor]reference.Value{
		g.video: {Shape: g.video.Shape, Data: rows}, g.audio: {Shape: g.audio.Shape, Data: xa}, g.time: {Shape: g.time.Shape, Data: times},
	})
	if err != nil {
		return nil, nil, err
	}
	dv, da := out[g.videoOut].Data, out[g.audioOut].Data
	for i, v := range da {
		da[i] = xa[i]*residual + v*velocity
	}
	if !checked.AllFinite32(dv) || !checked.AllFinite32(da) {
		return nil, nil, errors.New("FL2VA: nonfinite velocity")
	}
	planar, err := media.UnpackPlanar(dv, fl2vaDiTChannels, gh, gw, fl2vaDiTPatch, media.PatchChannelsFirst)
	return planar, da, err
}
