package latentvideo

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"
	"strconv"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/nvvfx"
	"overgo/internal/media"
)

// ClipFinish is how a clip's frames are finished on the card before they are encoded, by NVIDIA's RTX Video Super
// Resolution from the runtime the data root records (internal/cuda/nvvfx): denoised, then deblurred, then upscaled, each
// only where the request asks, in the order NVIDIA's own upscaler script runs them (upscale_video.py _PIPELINE_ORDER).
type ClipFinish struct {
	// Upscale multiplies the clip's sides by 2, 3 or 4; none where unset.
	Upscale int `json:"upscale,omitzero"`
	// UpscaleLevel is the upscaling's level, where unset the one the upscale reading scores highest (UpscaleReading). It
	// applies with an upscale, so a request is given its default only where it asks for one (the with tag,
	// mediacapability.Control.With).
	UpscaleLevel UpscaleLevel `json:"upscale_level,omitzero" with:"upscale"`
	// Denoise and Deblur are a strength from 1 to 4; none where unset.
	Denoise int `json:"denoise,omitzero"`
	Deblur  int `json:"deblur,omitzero"`
}

// The bounds of a finish, and the effect's levels it maps to (nvidia-vfx QualityLevel): denoising at 8 to 11 and
// deblurring at 12 to 15, by strength from 1 to 4.
const (
	smallestUpscale  = 2
	largestUpscale   = 4
	strongestFinish  = 4
	denoiseLevelBase = 7
	deblurLevelBase  = 11
)

// FinishControls gives the page the same choices that Validate admits. Missing
// effects libraries leave the underlying video recipe available.
func FinishControls(controls []media.Control) {
	choices := func(low, high int) []string {
		var values []string
		for i := low; i <= high; i++ {
			values = append(values, strconv.Itoa(i))
		}
		return values
	}
	for i := range controls {
		c := &controls[i]
		switch c.Name {
		case "upscale":
			c.Label, c.Choices = "Upscale", choices(smallestUpscale, largestUpscale)
			if _, err := nvvfx.Found(); err != nil {
				c.Unavailable = "Check the NVIDIA Video Effects installation and its registered library path."
				if errors.Is(err, media.ErrNoEffectsRuntime) {
					c.Unavailable = "Install or register the NVIDIA Video Effects runtime to enhance video."
				}
			}
		case "upscale_level":
			c.Label = "Upscale quality"
		case "denoise":
			c.Label, c.Choices = "Noise reduction", choices(1, strongestFinish)
		case "deblur":
			c.Label, c.Choices = "Deblur", choices(1, strongestFinish)
		}
	}
}

// UpscaleLevel names a level of RTX Video Super Resolution's upscaling: bicubic, the four trained on compressed video
// (low to ultra), and the four for clean sources (clean-low to clean-ultra), which skip artifact suppression.
type UpscaleLevel string

// The effect's upscaling levels (nvidia-vfx QualityLevel): bicubic, then low to ultra for compressed video, and the same
// four for clean sources cleanLevelOffset above them (clean-low is 16).
const (
	bicubicLevel uint32 = iota
	lowLevel
	mediumLevel
	highLevel
	ultraLevel
	cleanLevelOffset = 15
)

// upscaleLevels are the levels an UpscaleLevel names, by the effect's QualityLevel.
var upscaleLevels = map[UpscaleLevel]uint32{
	"bicubic": bicubicLevel, "low": lowLevel, "medium": mediumLevel, "high": highLevel, "ultra": ultraLevel,
	"clean-low": lowLevel + cleanLevelOffset, "clean-medium": mediumLevel + cleanLevelOffset,
	"clean-high": highLevel + cleanLevelOffset, "clean-ultra": ultraLevel + cleanLevelOffset,
}

// Choices are the levels a page offers.
func (UpscaleLevel) Choices() []string {
	names := make([]string, 0, len(upscaleLevels))
	for name := range upscaleLevels {
		names = append(names, string(name))
	}
	slices.SortFunc(names, func(a, b string) int {
		return int(upscaleLevels[UpscaleLevel(a)]) - int(upscaleLevels[UpscaleLevel(b)])
	})
	return names
}

// Default is the level a page shows where the request names none, the one the data root's upscale reading scores
// highest (UpscaleReading.Default); none where it keeps no reading or its reading names none, which Validate refuses an
// upscale naming no level for.
func (UpscaleLevel) Default() string {
	level, _ := upscaleDefault()
	return string(level)
}

// None says the request asks for no finish. It is not named IsZero: the finish is embedded in Wan's request, LiveEdit's
// request, its condition and its record, which would each take an IsZero as their own, and encoding/json's omitzero
// reads it, so from 2026-11-09 an edit's condition that asked for no finish was left out of its request's JSON
// (finish-embed/keep-condition).
func (finish ClipFinish) None() bool {
	return finish.Upscale == 0 && finish.Denoise == 0 && finish.Deblur == 0 && finish.UpscaleLevel == ""
}

// Validate refuses a finish the effect cannot run.
func (finish ClipFinish) Validate() error {
	_, named := upscaleLevels[finish.UpscaleLevel]
	switch {
	case finish.Upscale != 0 && (finish.Upscale < smallestUpscale || finish.Upscale > largestUpscale):
		return fmt.Errorf("latent video: upscale is %d, and a clip is upscaled by %d to %d", finish.Upscale, smallestUpscale, largestUpscale)
	case finish.UpscaleLevel != "" && !named:
		return fmt.Errorf("latent video: upscale_level %q is none of %v", finish.UpscaleLevel, UpscaleLevel("").Choices())
	case finish.UpscaleLevel != "" && finish.Upscale == 0:
		return errors.New("latent video: upscale_level names a level of an upscale the request does not ask for")
	case finish.Denoise < 0 || finish.Denoise > strongestFinish || finish.Deblur < 0 || finish.Deblur > strongestFinish:
		return fmt.Errorf("latent video: denoise and deblur are a strength from 1 to %d", strongestFinish)
	case finish.Upscale != 0 && finish.UpscaleLevel == "":
		// An upscale naming no level runs at the one the data root's upscale reading names.
		_, err := upscaleDefault()
		return err
	}
	return nil
}

// levels are the effect's levels the finish runs, in order, each with the scale it writes at: an upscale naming no
// level at the reading's default, which Validate has found.
func (finish ClipFinish) levels() []finishStage {
	var stages []finishStage
	if finish.Denoise > 0 {
		stages = append(stages, finishStage{level: uint32(denoiseLevelBase + finish.Denoise), scale: 1})
	}
	if finish.Deblur > 0 {
		stages = append(stages, finishStage{level: uint32(deblurLevelBase + finish.Deblur), scale: 1})
	}
	if finish.Upscale > 0 {
		level := finish.UpscaleLevel
		if level == "" {
			level, _ = upscaleDefault()
		}
		stages = append(stages, finishStage{level: upscaleLevels[level], scale: finish.Upscale})
	}
	return stages
}

// EffectLevels are the effect's levels (nvidia-vfx QualityLevel) the finish runs, in order: what a reading of the
// effect's levels runs each level and repair it reads at (cmd/evaluate -read-upscale-levels).
func (finish ClipFinish) EffectLevels() []uint32 {
	stages := finish.levels()
	levels := make([]uint32, len(stages))
	for index, stage := range stages {
		levels[index] = stage.level
	}
	return levels
}

// finishStage is one run of the effect: its level and the scale it writes at.
type finishStage struct {
	level uint32
	scale int
}

// runtimeIdentity is the identity of the runtime's libraries, read once a process: 792 MB that do not change while it
// runs.
var runtimeIdentity = sync.OnceValues(func() ([]artifact.ID, error) {
	runtime, err := nvvfx.Open()
	if err != nil {
		return nil, err
	}
	var identity []artifact.ID
	for _, library := range runtime.Libraries() {
		id, err := artifact.IdentifyFile(artifact.KindFile, library)
		if err != nil {
			return nil, err
		}
		identity = append(identity, id)
	}
	return identity, nil
})

// finishingEncoder finishes each frame on the card and hands it to the encoder after it at the finished size: the
// frame mapped to [0, 1], uploaded, run through each stage of the finish on a device worker of its own, and read back.
type finishingEncoder struct {
	next   clipEncoder
	finish ClipFinish
	pixels PixelRange
	// encodedBy is the encoder the clip after the finish is written by, and why where it is not NVENC.
	encodedBy string
	// runtime is the effects' runtime, opened when the encoder is made, before any frame is drawn.
	runtime *nvvfx.Runtime
	worker  *device.Worker
	stages  []*nvvfx.Upscaler
	// frames are the device frames the stages read and write: the input, then each stage's output, the last of which
	// holds no float32 frame where it is written as YUV.
	frames         []nvvfx.Image
	upload, result []byte
	finished       []float32
	// yuv is the encoder after the finish where it takes 8-bit YUV 4:2:0, and yuvFrame the device frame the last stage
	// writes it into: the frame is converted on the card and read back as the bytes FFmpeg encodes, an eighth of its
	// float32 RGB, where it was read as float32, rebuilt, and converted value by value again on the host.
	yuv      yuvEncoder
	yuvFrame driver.DevicePtr
}

// yuvEncoder takes frames already in 8-bit BT.709 limited-range YUV 4:2:0 (mp4Encoder.addYUV).
type yuvEncoder interface {
	addYUV(ctx context.Context, index int, yuv []byte, height, width int) error
}

// newFinishingEncoder finishes frames in the pixel range given before next, which takes them in [0, 1].
func newFinishingEncoder(next clipEncoder, finish ClipFinish, pixels PixelRange) (*finishingEncoder, error) {
	if err := finish.Validate(); err != nil {
		return nil, err
	}
	// The runtime is opened here, not at the first frame: a finish whose runtime is not found or misses a library is
	// refused before the generation runs, where Wan's 50 steps and its decode ran first (clip-encode/admit-runtime).
	runtime, err := nvvfx.Open()
	if err != nil {
		return nil, err
	}
	worker, err := device.New(0)
	if err != nil {
		return nil, err
	}
	return &finishingEncoder{next: next, finish: finish, pixels: pixels, runtime: runtime, worker: worker}, nil
}

// build builds the stages for frames of height by width, on the encoder's device worker.
func (f *finishingEncoder) build(state *device.State, height, width int) (err error) {
	frame := nvvfx.Image{Width: width, Height: height}
	if frame.Pixels, err = state.Driver.MemAlloc(frame.Bytes()); err != nil {
		return err
	}
	f.frames = append(f.frames, frame)
	f.yuv, _ = f.next.(yuvEncoder)
	levels := f.finish.levels()
	for index, stage := range levels {
		target := nvvfx.Image{Width: frame.Width * stage.scale, Height: frame.Height * stage.scale}
		if f.yuv == nil || index < len(levels)-1 {
			if target.Pixels, err = state.Driver.MemAlloc(target.Bytes()); err != nil {
				return err
			}
		}
		f.frames = append(f.frames, target)
		upscaler, err := f.runtime.NewUpscaler(state.Driver, state.Stream, stage.level, frame, target)
		if err != nil {
			return err
		}
		f.stages = append(f.stages, upscaler)
		frame = target
	}
	f.upload = make([]byte, f.frames[0].Bytes())
	if f.yuv != nil {
		if f.yuvFrame, err = state.Driver.MemAlloc(nvvfx.YUV420Bytes(frame.Width, frame.Height)); err != nil {
			return err
		}
		f.result = make([]byte, nvvfx.YUV420Bytes(frame.Width, frame.Height))
		return nil
	}
	f.result = make([]byte, frame.Bytes())
	f.finished = make([]float32, len(f.result)/float32Bytes)
	return nil
}

// float32Bytes is the bytes of one planar float32 value, and signedUnitSpan the width of [-1, 1], which a signed frame
// is divided by, once shifted, to lie in [0, 1].
const (
	float32Bytes   = 4
	signedUnitSpan = 2
)

// add finishes the frame and hands it on.
func (f *finishingEncoder) add(ctx context.Context, index int, frame []float32, height, width int) error {
	if err := f.process(ctx, frame, height, width); err != nil {
		return err
	}
	last := f.frames[len(f.frames)-1]
	if f.yuv != nil {
		return f.yuv.addYUV(ctx, index, f.result, last.Height, last.Width)
	}
	return f.next.add(ctx, index, f.finished, last.Height, last.Width)
}

func (f *finishingEncoder) process(ctx context.Context, frame []float32, height, width int) error {
	err := f.worker.Do(ctx, func(state *device.State) error {
		if f.frames == nil {
			if err := f.build(state, height, width); err != nil {
				return err
			}
		}
		if len(frame) != len(f.upload)/float32Bytes || height != f.frames[0].Height || width != f.frames[0].Width {
			return fmt.Errorf("latent video: a %dx%d frame of %d values, where the clip's first was %dx%d", width, height, len(frame),
				f.frames[0].Width, f.frames[0].Height)
		}
		for index, value := range frame {
			if f.pixels == SignedUnitPixels {
				value = (value + 1) / signedUnitSpan
			}
			binary.LittleEndian.PutUint32(f.upload[index*float32Bytes:], math.Float32bits(min(max(value, 0), 1)))
		}
		if err := state.Driver.MemcpyHtoD(f.frames[0].Pixels, f.upload); err != nil {
			return err
		}
		result := f.frames[len(f.frames)-1].Pixels
		for stage, upscaler := range f.stages {
			var err error
			if f.yuv != nil && stage == len(f.stages)-1 {
				result, err = f.yuvFrame, upscaler.FrameYUV(f.frames[stage].Pixels, f.yuvFrame)
			} else {
				err = upscaler.Frame(f.frames[stage].Pixels, f.frames[stage+1].Pixels)
			}
			if err != nil {
				return err
			}
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(f.result, result)
	})
	if err != nil || f.yuv != nil {
		return err
	}
	for index := range f.finished {
		f.finished[index] = math.Float32frombits(binary.LittleEndian.Uint32(f.result[index*float32Bytes:]))
	}
	return nil
}

// FinishStill runs one opaque RGB frame, keeping the effects' float output
// through sharpening. No video, chroma subsampling or frame history is used.
func (finish ClipFinish) FinishStill(ctx context.Context, source image.Image, sharpen bool) ([]byte, error) {
	if source == nil || finish.None() {
		return nil, errors.New("choose an image and at least one NVIDIA RTX effect")
	}
	if err := finish.Validate(); err != nil {
		return nil, err
	}
	bounds := source.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	scale := max(1, finish.Upscale)
	if w <= 0 || h <= 0 || w > artifact.MaxContentBytes/4/scale/scale/h {
		return nil, errors.New("choose a finish that fits one decoded image")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	plane := w * h
	frame := make([]float32, media.RGBChannels*plane)
	for y := range h {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for x := range w {
			r, g, b, a := source.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			if a != math.MaxUint16 {
				return nil, errors.New("NVIDIA RTX processes opaque RGB only. Choose Lanczos to keep transparency")
			}
			i := y*w + x
			frame[i], frame[i+plane], frame[i+2*plane] = media.NormalizedRGBAChannel(r), media.NormalizedRGBAChannel(g), media.NormalizedRGBAChannel(b)
		}
	}
	f, err := newFinishingEncoder(nil, finish, UnitPixels)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(f.process(ctx, frame, h, w), f.release()); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	w, h = w*scale, h*scale
	plane = w * h
	pixels := make([]float32, len(f.finished))
	for i := range plane {
		for channel := range media.RGBChannels {
			pixels[i*media.RGBChannels+channel] = f.finished[channel*plane+i]
		}
	}
	if sharpen {
		// Match the MOSS Ultra ImageSharpen pass.
		pixels, err = media.Sharpen(pixels, h, w, media.Sharpening{Radius: 1, Sigma: 0.6, Alpha: 0.7})
		if err != nil {
			return nil, err
		}
	}
	data, _, _, err := media.EncodeUnitRGBPNG(pixels, h, w)
	return data, errors.Join(err, ctx.Err())
}

// Finish finishes the clip after it and records the finish beside its encoding.
func (f *finishingEncoder) Finish() (EncodedVideo, error) {
	video, err := f.next.Finish()
	if err != nil {
		return video, errors.Join(err, f.release())
	}
	identity, err := runtimeIdentity()
	if err != nil {
		return video, errors.Join(err, f.release())
	}
	record := &media.Finish{Scale: 1, Runtime: identity, Encoder: f.encodedBy}
	for _, stage := range f.finish.levels() {
		record.Levels = append(record.Levels, stage.level)
		record.Scale *= stage.scale
	}
	video.Encoding.Finish = record
	return video, f.release()
}

// Close closes the encoder after it and frees the finish's device memory.
func (f *finishingEncoder) Close() error {
	return errors.Join(f.next.Close(), f.release())
}

// release frees the stages and frames on the device worker, and stops it.
func (f *finishingEncoder) release() error {
	if f.worker == nil {
		return nil
	}
	err := f.worker.Cleanup(func(state *device.State) error {
		var failed error
		for _, upscaler := range f.stages {
			failed = errors.Join(failed, upscaler.Close())
		}
		held := []driver.DevicePtr{f.yuvFrame}
		for _, frame := range f.frames {
			held = append(held, frame.Pixels)
		}
		for _, pixels := range held {
			if pixels != 0 {
				failed = errors.Join(failed, state.Driver.MemFree(pixels))
			}
		}
		return failed
	})
	f.stages, f.frames, f.yuvFrame = nil, nil, 0
	err = errors.Join(err, f.worker.Close())
	f.worker = nil
	return err
}
