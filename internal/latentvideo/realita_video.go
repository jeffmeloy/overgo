package latentvideo

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/safetensors"
)

// RealitaVideoDecoder accepts finalized transformer rows in presentation
// order. Push and Finish call the sink synchronously with borrowed signed
// planar RGB. Use from one goroutine and always defer Close.
type RealitaVideoDecoder struct {
	ctx           context.Context
	plan          RealitaPlan
	width, height int
	run           func([]float32) ([]float32, error)
	release       func() error
	codec         fl2vaDecoder
	sink          VideoFrameSink

	window, frame, tail         []float32
	received, buffered, emitted int
}

// OpenRealitaVideo uses the pinned H3 decoder in root. The upstream
// _decode_clip sees the whole spatial plane, so refuse an insufficient
// device budget instead of changing attention by splitting into tiles.
func OpenRealitaVideo(ctx context.Context, root string, width, height int, plan RealitaPlan, budgetBytes uint64, sink VideoFrameSink) (*RealitaVideoDecoder, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	want, err := NewRealitaSpeechPlan(plan.Samples, plan.SampleRate)
	if err != nil {
		return nil, err
	}
	if plan != want || sink == nil {
		return nil, errors.New("realita: invalid plan or missing video sink")
	}
	profile := FL2VA(false, false, false)
	profile.TiledVAE = false
	if err := profile.CheckClip(width, height, plan.Frames, refFPS); err != nil {
		return nil, err
	}
	if _, ok := checked.ProductInt(width, height, 3, fl2vaWindow, fl2vaPatchFrames, 4); !ok {
		return nil, errors.New("realita: decoder window size overflow")
	}
	id, err := artifact.ParseID(ref2vaVideoVAE)
	if err != nil {
		return nil, err
	}
	o := FL2VAOutput{profile: profile, videoPath: FL2VAVideoPath(root), videoID: id, videoCheck: new(safetensors.FileCheck)}
	v := SourceVideo{Width: width, Height: height, Frames: plan.Frames}
	codec, err := o.openVideo(ctx, v, budgetBytes)
	if err != nil {
		return nil, err
	}
	d := newRealitaVideo(ctx, width, height, plan, codec.runWindow(ctx), sink)
	d.codec, d.release = codec, codec.session.Close
	return d, nil
}

func newRealitaVideo(ctx context.Context, width, height int, plan RealitaPlan, run func([]float32) ([]float32, error), sink VideoFrameSink) *RealitaVideoDecoder {
	cells := width / fl2vaStride * (height / fl2vaStride)
	return &RealitaVideoDecoder{
		ctx: ctx, width: width, height: height, plan: plan, run: run, sink: sink,
		window: make([]float32, fl2vaWindow*cells*fl2vaChannels),
		frame:  make([]float32, 3*width*height),
		tail:   make([]float32, fl2vaOverlap*3*width*height),
	}
}

// Push accepts complete latent frames [time,height/32,width/32,24,2,2].
// Input storage is borrowed only for this call. A failed push is terminal.
func (d *RealitaVideoDecoder) Push(rows []float32) (err error) {
	defer func() {
		if err != nil {
			err = errors.Join(err, d.Close())
		}
	}()
	if d.run == nil {
		return errors.New("realita: decoder no longer accepting latents")
	}
	if err := context.Cause(d.ctx); err != nil {
		return err
	}
	stride := len(d.window) / fl2vaWindow
	count := len(rows) / stride
	if count == 0 || len(rows)%stride != 0 || count > d.plan.VideoLatents-d.received {
		return errors.New("realita: expected complete latent frames within the plan")
	}
	for range count {
		if err := context.Cause(d.ctx); err != nil {
			return err
		}
		frame := d.window[d.buffered*stride : (d.buffered+1)*stride]
		d.unpack(frame, rows[:stride])
		if !checked.AllFinite32(frame) {
			return errors.New("realita: nonfinite video latent")
		}
		rows = rows[stride:]
		d.buffered++
		d.received++
		if d.buffered == fl2vaWindow {
			if err := d.decode(); err != nil {
				return err
			}
			copy(d.window, d.window[fl2vaAdvance*stride:])
			d.buffered -= fl2vaAdvance
		}
	}
	return context.Cause(d.ctx)
}

// Fuse packing.py unpatchify_video_tokens and H3 denormalization into the
// graph's [time,y,x,channel] input. Each 2x2 patch is channel-major.
func (d *RealitaVideoDecoder) unpack(dst, rows []float32) {
	w, h := d.width/fl2vaStride, d.height/fl2vaStride
	for y := range h {
		for x := range w {
			patch := (y/2*(w/2) + x/2) * fl2vaDiTFeatures
			for c := range fl2vaChannels {
				value := rows[patch+4*c+2*(y%2)+x%2]
				dst[(y*w+x)*fl2vaChannels+c] = value*fl2vaVAEStd[c] + fl2vaVAEMean[c]
			}
		}
	}
}

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// models/vae.py VideoDecoder.push. Keep raw [23,28) for the next [3,20).
// Diffusers v0.40.0 AutoencoderKLMiniMaxH3._blend weights the new frame by
// i/5 before postprocessing, including when either side would clip.
func (d *RealitaVideoDecoder) decode() error {
	patches, err := d.run(d.window)
	if err != nil {
		return err
	}
	if err := context.Cause(d.ctx); err != nil {
		return err
	}
	if checked.Length(patches, len(d.frame), fl2vaWindow, fl2vaPatchFrames) != nil || !checked.AllFinite32(patches) {
		return errors.New("realita: expected 28 finite decoded frames")
	}
	for i := range min(fl2vaKeep, d.plan.VisibleFrames-d.emitted) {
		if err := context.Cause(d.ctx); err != nil {
			return err
		}
		d.unpatch(d.frame, patches, fl2vaRawFrame(i))
		if d.received > fl2vaWindow && i < fl2vaOverlap {
			fl2vaBlend(d.frame, d.tail, i)
		}
		if err := d.emit(d.frame); err != nil {
			return err
		}
	}
	for i := range len(d.tail) / len(d.frame) {
		if d.emitted+i >= d.plan.VisibleFrames {
			break
		}
		d.unpatch(d.tail[i*len(d.frame):], patches, fl2vaRawFrame(fl2vaKeep+i))
	}
	return nil
}

func (d *RealitaVideoDecoder) unpatch(dst, patches []float32, raw int) {
	w, h := d.width/fl2vaStride, d.height/fl2vaStride
	for c := range 3 {
		for y := range d.height {
			src := fl2vaPatchRow(w, h, raw, c, y)
			for range w {
				copy(dst[:fl2vaStride], patches[src:src+fl2vaStride])
				dst = dst[fl2vaStride:]
				src += fl2vaPatchValues
			}
		}
	}
}

func (d *RealitaVideoDecoder) emit(frame []float32) error {
	area := d.width * d.height
	for c := range 3 {
		for j, v := range frame[c*area : (c+1)*area] {
			frame[c*area+j] = 2*min(max(v*fl2vaPixelStd[c]+fl2vaPixelMean[c], 0), 1) - 1
		}
	}
	if err := context.Cause(d.ctx); err != nil {
		return err
	}
	if err := d.sink(d.emitted, frame, d.height, d.width); err != nil {
		return err
	}
	d.emitted++
	return context.Cause(d.ctx)
}

// Finish commits the unblended five-frame tail only after all planned rows.
func (d *RealitaVideoDecoder) Finish() error {
	if d.run == nil {
		return errors.New("realita: decoder already stopped")
	}
	d.run = nil
	if err := context.Cause(d.ctx); err != nil {
		return err
	}
	if d.received != d.plan.VideoLatents || d.buffered != fl2vaWindow-fl2vaAdvance || d.emitted != min(d.plan.VisibleFrames, d.plan.Frames-fl2vaOverlap) {
		return errors.New("realita: incomplete latent stream")
	}
	size := len(d.frame)
	for frame := range slices.Chunk(d.tail[:(d.plan.VisibleFrames-d.emitted)*size], size) {
		if err := d.emit(frame); err != nil {
			return err
		}
	}
	return nil
}

// Close releases the session and drops any uncommitted output.
func (d *RealitaVideoDecoder) Close() error {
	release := d.release
	*d = RealitaVideoDecoder{}
	if release != nil {
		return release()
	}
	return nil
}
