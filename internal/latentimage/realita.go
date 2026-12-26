package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/torchrng"
)

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// configs/inference.yaml, streaming.py and packing.py, one motion segment.
// The latest windows include the current chunk. The first chunk is a sink.
const (
	realitaPromptOrigin = 20480
	realitaMediaOrigin  = 30000
	realitaAudioHistory = 7 - 1
	realitaMaxOffset    = 7
	realitaMaxRows      = math.MaxUint32 / (2 * h3Feed)
)

// RealitaChunkEnd gives exclusive latent frame and audio tick boundaries
// for zero-based chunk. Five latents span 17 frames at 24 Hz, or 85/3
// ticks at 40 Hz. The last chunk takes the entire remainder.
func RealitaChunkEnd(chunk, frames, ticks int) (int, int) {
	if chunk < 0 {
		return 0, 0
	}
	if chunk >= (frames-1)/h3RunLatents {
		return frames, ticks
	}
	return (chunk + 1) * h3RunLatents, min(ticks, ((chunk+1)*h3RunFrames*5+2)/3)
}

type realitaGrid struct {
	width, height, frames, ticks int
	freq                         []float32
}

func (d realitaGrid) media(chunk, current int, audioOnly bool) h3Layout {
	start, first := RealitaChunkEnd(chunk-1, d.frames, d.ticks)
	end, last := RealitaChunkEnd(chunk, d.frames, d.ticks)
	// Shift video and audio by the same fractional interval. The sink stays
	// at slot zero, while the latest chunk stops advancing at slot seven.
	shift := 0
	if chunk != 0 {
		shift = max(0, current-realitaMaxOffset)
	}
	gh, gw := d.height/h3Patch, d.width/h3Patch
	var p h3Layout
	if !audioOnly {
		p.target = (end - start) * gh * gw
	}
	rows := p.target + h3AudioStreams*(last-first)
	p.mod, p.rope = make([]uint32, 0, rows), make([]float32, 0, rows*96)
	if !audioOnly {
		for i := range end - start {
			offset := max(0, 4*i-3)
			pixel := (chunk-shift)*h3RunFrames + offset
			p.frame(d.freq, 0, float32(realitaMediaOrigin+float64(pixel)*h3FrameRescale), gh, gw)
		}
	}
	for _, edge := range [h3AudioStreams]int{0, gw - 1} {
		for tick := first; tick < last; tick++ {
			t := realitaMediaOrigin + float64(3*tick-shift*h3RunFrames*5)/3
			p.row(d.freq, h3AudioClock*3+h3AudioModality, float32(t), 0, h3Axis(edge, gw, gh*gw))
		}
	}
	return p
}

func realitaDuration(frames, ticks int) bool {
	return frames >= h3HeadLatents && frames <= math.MaxInt/32 && (frames-h3HeadLatents)%h3RunLatents == 0 &&
		ticks == ((frames/h3RunLatents*h3RunFrames+h3HeadFrames)*5+1)/3
}

func realitaConditions(r H3AVRequest, motion []float32, tags []int32, freq []float32) ([3]h3Layout, error) {
	var blocks [3]h3Layout
	area, ok := checked.MulInt(r.Width/h3Patch, r.Height/h3Patch)
	if !ok || !checked.PositiveInts(r.Width, r.Height, r.Ticks) || r.Width%h3Patch != 0 || r.Height%h3Patch != 0 ||
		!realitaDuration(r.Frames, r.Ticks) || area > realitaMaxRows/h3RunLatents ||
		len(r.Pictures) == 0 || len(r.Sounds) > 0 || r.Held != 0 || r.Guide != nil || r.DrivingAudio != nil ||
		len(r.Tags)+len(r.Pictures) > realitaPromptOrigin || len(tags) > realitaMediaOrigin-realitaPromptOrigin {
		return blocks, errors.New("realita: invalid RefA2V geometry, conditions or overlapping position ranges")
	}
	text := func(p *h3Layout, hidden []float32, tags []int32, origin int) error {
		p.text = len(tags)
		if p.text == 0 || len(hidden) != p.text*h3TextWidth || !checked.AllFinite32(hidden) {
			return errors.New("realita: invalid text states")
		}
		for i, tag := range tags {
			if tag != 0 && tag != 1 {
				return fmt.Errorf("realita: invalid text tag %d", tag)
			}
			p.row(freq, uint32(tag), float32(origin+i), 0, 0)
		}
		return nil
	}
	if err := text(&blocks[0], r.Hidden, r.Tags, 0); err != nil {
		return blocks, err
	}
	if err := text(&blocks[2], motion, tags, realitaPromptOrigin); err != nil {
		return blocks, err
	}
	p := &blocks[1]
	for i, pic := range r.Pictures {
		cells, ok := checked.MulInt(pic.Height, pic.Width)
		if !ok || cells <= 0 || cells > (realitaMaxRows-p.target)*h3Patch*h3Patch || !checked.AllFinite32(pic.Latent) {
			return blocks, fmt.Errorf("realita: invalid reference %d", i)
		}
		rows, gh, gw, err := media.PackPlanar(pic.Latent, h3Channels, pic.Height, pic.Width, h3Patch, media.PatchChannelsFirst)
		if err != nil {
			return blocks, err
		}
		p.refs = append(p.refs, rows...)
		p.target += gh * gw
		p.frame(freq, 0, float32(len(r.Tags)+i), gh, gw)
	}
	return blocks, nil
}

// One retained entry owns its unrotated BF16 K,V pairs in block order.
// Only the three conditions have fixed positions. History is repositioned on read.
type realitaKV struct {
	chunk, rows, audio int
	rope               []float32
	held               *executor.RetainedOutputs
	ptrs               []driver.DevicePtr
}

// Realita is one sequential RefA2V draw. Sample commits one chunk at a time.
type Realita struct {
	realitaGrid
	path           string
	source         *safetensors.Source
	session        *graphruntime.ResidentSession
	table          []float32
	fixed, history []realitaKV
	current        int
	noisy, clean   h3AVProgram
	noise          *torchrng.Stream
	initial        torchrng.Draw
	noiseFrames    int
	seed           int64
	pictureDraws   []int
}

// OpenRealita prefills global text (Hidden, Tags), augments and prefills
// the clean Pictures, then motion text. Frames and Ticks describe the full clip. The
// caller supplies clean driving audio per chunk, never as conditioning audio.
func OpenRealita(ctx context.Context, path string, r H3AVRequest, motionHidden []float32, motionTags []int32) (_ *Realita, err error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d := &Realita{path: path, seed: r.Seed}
	for _, pic := range r.Pictures {
		d.pictureDraws = append(d.pictureDraws, len(pic.Latent))
	}
	d.source, err = safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, d.Close())
		}
	}()
	if d.source.Metadata[filepath.Base(path)]["source"] != "transformer_realita" {
		return nil, errors.New("realita: expected transformer_realita checkpoint")
	}
	d.realitaGrid = realitaGrid{width: r.Width, height: r.Height, frames: r.Frames, ticks: r.Ticks}
	d.table, d.freq, err = h3AVTables(d.source)
	if err != nil {
		return nil, err
	}
	blocks, err := realitaConditions(r, motionHidden, motionTags, d.freq)
	if err != nil {
		return nil, err
	}
	d.session, err = graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	if err = d.initNoise(ctx, r.Pictures, blocks[1].refs); err != nil {
		return nil, err
	}
	// This checkpoint's two refiner blocks are plain BF16. Refine the two
	// prompts independently with one set of weights before loading the DiT.
	data := [3][]float32{r.Hidden, blocks[1].refs, motionHidden}
	var refiners []*graphruntime.ResidentProgram
	for _, i := range []int{0, 2} {
		g, err := compileH3Refiner(blocks[i].text)
		if err != nil {
			return nil, err
		}
		program, err := g.load(ctx, d.session, "Realita refiner", path, d.source, nil, g.output)
		if err != nil {
			return nil, err
		}
		refiners = append(refiners, program)
		out, err := d.session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{g.text: {Shape: g.text.Shape, Data: data[i]}})
		if err != nil {
			return nil, err
		}
		data[i] = out[g.output].Data
	}
	if err = d.session.Release(refiners...); err != nil {
		return nil, err
	}
	for i, p := range blocks {
		t := float32(1)
		if i == 1 {
			t = h3Augment
		}
		_, entry, err := d.run(ctx, p, d.fixed, data[i], nil, t, true)
		if err != nil {
			return nil, err
		}
		entry.rope = p.rope
		d.fixed = append(d.fixed, entry)
	}
	return d, nil
}

// ReleaseTurn drops every speech-dependent cache and the noise stream.
// Call only once sampling has returned and no device call is in flight.
func (d *Realita) ReleaseTurn() error {
	var err error
	if d.noise != nil {
		err = d.session.Do(context.Background(), d.noise.Close)
		d.noise, d.initial = nil, torchrng.Draw{}
	}
	for _, entry := range d.history {
		err = errors.Join(err, entry.held.Release())
	}
	d.history = nil
	return err
}

// Close releases the conditions, history, transformer and checkpoint.
func (d *Realita) Close() error {
	err := d.ReleaseTurn()
	for _, entry := range d.fixed {
		err = errors.Join(err, entry.held.Release())
	}
	d.fixed = nil
	if d.source != nil {
		err = errors.Join(err, d.source.Close())
		d.source = nil
	}
	return errors.Join(err, d.session.Close())
}

// Bind a replacement before releasing the previous shape, keeping the
// shared transformer weights resident. The clean graph has no output head.
func (d *Realita) bind(ctx context.Context, p h3Layout, prefix []int, persist bool) (*h3AVProgram, error) {
	form := &d.noisy
	if persist {
		form = &d.clean
	}
	if g := form.graph; g != nil && slices.Equal(g.stream.prefix, prefix) && slices.Equal(g.mod, p.mod) && (g.text != nil) == (p.text > 0) {
		return form, nil
	}
	g, err := compileRealita(p, prefix, persist)
	if err != nil {
		return nil, err
	}
	// Retained execution places the KV outputs directly outside the arena.
	// Preparing the host-output plan would reserve another full KV copy.
	const label = "Realita transformer"
	program, err := graphruntime.CompileResidentProgram(label, g.stream.inputs, g.stream.outputs)
	if err != nil {
		return nil, err
	}
	if err = bindResident(ctx, d.session, program, label, d.path, d.source, g.weights, new(weightBuffer).payload); err != nil {
		return nil, errors.Join(err, d.session.Release(program))
	}
	previous := form.program
	*form = h3AVProgram{program: program, graph: g}
	return form, d.session.Release(previous)
}

func (d *Realita) run(ctx context.Context, p h3Layout, prefix []realitaKV, data, audio []float32, t float32, persist bool) ([]float32, realitaKV, error) {
	var entry realitaKV
	sizes := make([]int, len(prefix))
	rows := len(p.mod)
	for i, e := range prefix {
		sizes[i] = e.rows
		rows += e.rows
	}
	if rows > realitaMaxRows {
		return nil, entry, errors.New("realita: attention exceeds CUDA geometry")
	}
	form, err := d.bind(ctx, p, sizes, persist)
	if err != nil {
		return nil, entry, err
	}
	g := form.graph
	rotation := make([]float32, 0, 96*rows)
	for _, e := range prefix {
		rope := e.rope
		if rope == nil {
			rope = d.media(e.chunk, d.current, e.rows == e.audio).rope
		}
		rotation = append(rotation, rope...)
	}
	rotation = append(rotation, p.rope...)
	inputs := map[*tensor.Tensor]reference.Value{
		g.rope: {Shape: g.rope.Shape, Data: rotation},
		g.unit: {Shape: g.unit.Shape, Data: []float32{1}},
	}
	x := g.latent
	if g.text != nil {
		x = g.text
	}
	inputs[x] = reference.Value{Shape: x.Shape, Data: data}
	times := []float32{t}
	if g.audio != nil {
		inputs[g.audio] = reference.Value{Shape: g.audio.Shape, Data: audio}
		times = append(times, 1)
	}
	inputs[g.time] = reference.Value{Shape: g.time.Shape, Data: h3TimeRows(d.table, times...)}
	ptrs := make([]driver.DevicePtr, len(g.stream.inputs))
	for i := range ptrs {
		ptrs[i] = prefix[i%len(prefix)].ptrs[i/len(prefix)]
	}
	if !persist {
		out, err := d.session.ExecuteDevice(ctx, form.program, inputs, ptrs)
		return out[g.output].Data, entry, err
	}
	held, err := d.session.RetainOnce(ctx, form.program, inputs, ptrs)
	if err != nil {
		return nil, entry, err
	}
	entry = realitaKV{chunk: d.current, rows: len(p.mod), audio: len(audio) / h3AudioChannels, held: held}
	for _, output := range g.stream.outputs {
		value, ok := held.Value(output)
		if !ok {
			return nil, realitaKV{}, errors.Join(errors.New("realita: missing cached KV"), held.Release())
		}
		entry.ptrs = append(entry.ptrs, value.Pointer)
	}
	return nil, entry, nil
}

func (d *Realita) chunk(ctx context.Context, video, audio []float32, sigma float32) ([]float32, realitaKV, error) {
	if err := ctx.Err(); err != nil {
		return nil, realitaKV{}, err
	}
	if d.source == nil || d.current > d.frames/h3RunLatents {
		return nil, realitaKV{}, errors.New("realita: draw ended")
	}
	p := d.media(d.current, d.current, false)
	if len(video) != p.target*h3Features || len(audio) != (len(p.mod)-p.target)*h3AudioChannels || !checked.AllFinite32(video) || !checked.AllFinite32(audio) {
		return nil, realitaKV{}, fmt.Errorf("realita: invalid video or audio for chunk %d", d.current)
	}
	return d.run(ctx, p, d.prefix(sigma == 0), video, audio, 1-sigma, sigma == 0)
}

func (d *Realita) prefix(clean bool) []realitaKV {
	fixed := d.fixed
	if clean {
		fixed = fixed[:2] // Clean history never reads motion text.
	}
	return slices.Concat(fixed, d.history)
}

// No noisy KV survives a velocity evaluation. Both streams stay in token order.
func (d *Realita) velocity(ctx context.Context, video, audio []float32, sigma float32) ([]float32, error) {
	if !(sigma > 0 && sigma <= 1) {
		return nil, errors.New("realita: invalid video noise level")
	}
	out, _, err := d.chunk(ctx, video, audio, sigma)
	if err != nil {
		return nil, err
	}
	if !checked.AllFinite32(out) {
		return nil, errors.New("realita: nonfinite velocity")
	}
	return out, nil
}

// Recompute clean KV at time one. Keep the sink and newest chunk
// whole and detach audio from the previous chunk before releasing its video.
func (d *Realita) commit(ctx context.Context, video, audio []float32) error {
	// No subsequent attention can read the final chunk's clean KV.
	if d.current == d.frames/h3RunLatents {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		if !checked.AllFinite32(video) {
			return errors.New("realita: nonfinite final video")
		}
		return d.advance(realitaKV{})
	}
	_, entry, err := d.chunk(ctx, video, audio, 0)
	if err != nil {
		return err
	}
	if len(d.history) > 1 {
		previous := &d.history[len(d.history)-1]
		compact, copyErr := d.audioOnly(ctx, *previous)
		if copyErr != nil {
			return errors.Join(copyErr, entry.held.Release())
		}
		err = previous.held.Release()
		*previous = compact
	}
	return errors.Join(err, d.advance(entry))
}

func (d *Realita) advance(entry realitaKV) error {
	d.current++
	var err error
	if d.current > d.frames/h3RunLatents {
		return d.ReleaseTurn()
	}
	d.history = append(d.history, entry)
	if len(d.history) > 1+realitaAudioHistory {
		err = d.history[1].held.Release()
		d.history = slices.Delete(d.history, 1, 2)
	}
	return err
}

// All layers' stereo tails share one new allocation. A view alone would
// pin every video row until it also left the longer audio window.
func (e realitaKV) audioCopy() executor.DeviceCopy {
	const rowBytes = h3Inner * 2 // BF16
	size := uint64(e.audio) * rowBytes
	offset := driver.DevicePtr(e.rows-e.audio) * rowBytes
	spec := executor.DeviceCopy{Storage: dtype.BF16, Shape: tensor.MustShape(h3Inner, uint64(e.audio), uint64(len(e.ptrs)))}
	for _, ptr := range e.ptrs {
		spec.Segments = append(spec.Segments, executor.DeviceCopySegment{Source: ptr + offset, Bytes: size})
	}
	return spec
}

func (d *Realita) audioOnly(ctx context.Context, e realitaKV) (realitaKV, error) {
	spec := e.audioCopy()
	held, values, err := d.session.CopyDeviceValues(ctx, []executor.DeviceCopy{spec})
	if err != nil {
		return realitaKV{}, err
	}
	e.held, e.rows = held, e.audio
	e.ptrs = make([]driver.DevicePtr, len(e.ptrs))
	for i := range e.ptrs {
		e.ptrs[i] = values[0].Pointer + driver.DevicePtr(uint64(i)*spec.Segments[i].Bytes)
	}
	return e, nil
}
