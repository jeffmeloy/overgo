package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/nvvfx"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
)

// The source clips RTX Video Super Resolution's levels are read on (-read-upscale-levels), and how: the first VidGen
// clips the harder video suite describes (the names VidGen_frames holds) that decode to sixteen frames at 1280 x 720,
// each shrunk by each factor by averaging each block (FFmpeg's area filter on whole factors), upscaled back by each
// level, and read against its original.
const (
	upscaleClips  = 24
	upscaleFrames = 16
	upscaleFPS    = 4
	upscaleWidth  = 1280
	upscaleHeight = 720
	float32Size   = 4
)

// upscaleFactors are the factors a clip is shrunk by and upscaled back.
var upscaleFactors = []int{2, 4}

// The degradations the repairs are read on: noise of a known deviation in [0, 1] on each channel, which denoising
// undoes, and a blur of three box passes of a known radius, which deblurring undoes, each applied to the source clips.
const (
	degradeNoise      = 0.05
	degradeBlurRadius = 2
	degradeBlurPasses = 3
	// degradeSeed seeds the noise, so every reading reads the same noised clips.
	degradeSeed = 20261109
	// strongestRepair is a repair's strongest strength, read from 1 up.
	strongestRepair = 4
)

// upscaleRepair is a repair the reading reads: the finish that runs it at a strength, and how a clip is degraded first.
type upscaleRepair struct {
	name    string
	finish  func(strength int) latentvideo.ClipFinish
	degrade func(frame []float32, random *rand.Rand) []float32
}

// upscaleRepairs are the repairs read, as a request asks for each (latentvideo.ClipFinish).
var upscaleRepairs = []upscaleRepair{
	{name: "denoise", finish: func(strength int) latentvideo.ClipFinish { return latentvideo.ClipFinish{Denoise: strength} }, degrade: noisedFrame},
	{name: "deblur", finish: func(strength int) latentvideo.ClipFinish { return latentvideo.ClipFinish{Deblur: strength} }, degrade: func(frame []float32, _ *rand.Rand) []float32 { return blurredFrame(frame) }},
}

// readUpscaleLevels reads each upscaling level of RTX Video Super Resolution (latentvideo.UpscaleLevel's choices) on
// the source clips, at each factor, and each repair at each strength, scored by VMAF (FFmpeg's libvmaf) and PSNR against
// the clean original, on the device given; and writes the reading, naming the runtime and the machine it was read on,
// into the data root (latentvideo.WriteUpscaleReading), from which the level an upscale naming none runs at is read. It
// is taken again when the code it runs, the effects runtime or the machine changes (cmd/validate's upscale-reading
// cell); no test holds its numbers. A preflight stops once the runtime loads and FFmpeg is found, before the clips are
// decoded and the card is opened.
func readUpscaleLevels(ctx context.Context, roots dataroot.Roots, ordinal int) (err error) {
	runtimeDirectory, err := nvvfx.FoundIn(roots)
	if err != nil {
		return err
	}
	runtimeIdentity, err := nvvfx.Identity(roots)
	if err != nil {
		return err
	}
	ffmpeg, err := media.FFmpeg()
	if err != nil {
		return err
	}
	runtime, err := nvvfx.Open()
	if err != nil {
		return err
	}
	if err := clioptions.Ready(); err != nil {
		return err
	}
	clips, names, err := upscaleSources(ctx, roots, ffmpeg)
	if err != nil {
		return err
	}
	worker, err := device.New(ordinal)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, worker.Close()) }()
	if err := os.MkdirAll(roots.Scratch(), renderDirectoryMode); err != nil {
		return err
	}
	scratch, err := os.MkdirTemp(roots.Scratch(), "upscale-levels-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	read := upscaleScorer{ctx: ctx, ffmpeg: ffmpeg, scratch: scratch, worker: worker, runtime: runtime}
	reading := latentvideo.UpscaleReading{Read: time.Now().Format(time.DateOnly), Clips: names, Runtime: runtimeIdentity, Machine: plan.MachineIdentity(),
		Source: fmt.Sprintf("go run ./cmd/evaluate -read-upscale-levels on NVIDIA's Video Effects runtime at %s and FFmpeg %s: %d VidGen clips, %d frames each at %d x %d",
			runtimeDirectory, ffmpeg, len(clips), upscaleFrames, upscaleWidth, upscaleHeight)}
	levels := latentvideo.UpscaleLevel("").Choices()
	for _, factor := range upscaleFactors {
		// Each clip is shrunk once and upscaled back by every level, the scores summed by level.
		vmaf, psnr := make([]float64, len(levels)), make([]float64, len(levels))
		for _, frames := range clips {
			small := make([][]float32, len(frames))
			for index, frame := range frames {
				small[index] = boxShrink(frame, factor)
			}
			for at, name := range levels {
				effect := latentvideo.ClipFinish{Upscale: factor, UpscaleLevel: latentvideo.UpscaleLevel(name)}.EffectLevels()
				upscaled, err := read.upscale(effect[0], small, factor)
				if err != nil {
					return fmt.Errorf("evaluate: level %s at %dx: %w", name, factor, err)
				}
				if err := read.add(frames, upscaled, &vmaf[at], &psnr[at], len(clips)); err != nil {
					return err
				}
			}
		}
		for at, name := range levels {
			reading.Levels = append(reading.Levels, latentvideo.LevelReading{Level: latentvideo.UpscaleLevel(name), Factor: factor, Clips: len(clips), VMAF: vmaf[at], PSNR: psnr[at]})
		}
	}
	for _, repair := range upscaleRepairs {
		// Each clip is degraded once and read unrepaired and repaired at every strength, against the clean original.
		random := rand.New(rand.NewPCG(degradeSeed, degradeSeed))
		vmaf, psnr := make([]float64, strongestRepair+1), make([]float64, strongestRepair+1)
		for _, frames := range clips {
			degraded := make([][]float32, len(frames))
			for index, frame := range frames {
				degraded[index] = repair.degrade(frame, random)
			}
			for strength := range strongestRepair + 1 {
				repaired := degraded
				if strength > 0 {
					if repaired, err = read.upscale(repair.finish(strength).EffectLevels()[0], degraded, 1); err != nil {
						return fmt.Errorf("evaluate: %s at strength %d: %w", repair.name, strength, err)
					}
				}
				if err := read.add(frames, repaired, &vmaf[strength], &psnr[strength], len(clips)); err != nil {
					return err
				}
			}
		}
		for strength := range strongestRepair + 1 {
			reading.Repairs = append(reading.Repairs, latentvideo.RepairReading{Repair: repair.name, Strength: strength, Clips: len(clips), VMAF: vmaf[strength], PSNR: psnr[strength]})
		}
	}
	level, err := latentvideo.WriteUpscaleReading(roots, reading)
	if err != nil {
		return err
	}
	written, err := json.Marshal(reading.Levels)
	if err != nil {
		return err
	}
	_, err = fmt.Printf("read %d levels and %d repair strengths on %d clips into %s; a request naming no level now runs at %s: %s\n",
		len(reading.Levels), len(reading.Repairs), len(clips), latentvideo.UpscaleReadingPath(roots), level, written)
	return err
}

// upscaleScorer scores the effect's output on the device worker against each clip's original, in a scratch directory of
// its own.
type upscaleScorer struct {
	ctx     context.Context
	ffmpeg  string
	scratch string
	worker  *device.Worker
	runtime *nvvfx.Runtime
}

// add scores produced against the original clip by VMAF and PSNR, and adds each, as a share of a mean over clips
// clips, to vmaf and psnr.
func (read upscaleScorer) add(original, produced [][]float32, vmaf, psnr *float64, clips int) error {
	grid := media.MP4Shape{Width: upscaleWidth, Height: upscaleHeight, Frames: upscaleFrames, FPS: upscaleFPS}
	score, peak, err := read.score(grid, original, produced)
	if err != nil {
		return err
	}
	*vmaf += score / float64(clips)
	*psnr += peak / float64(clips)
	return nil
}

// A short input can otherwise be repeated by FFmpeg's framesync, while
// the PSNR loop silently averages only the frames that were supplied.
func (read upscaleScorer) score(grid media.MP4Shape, original, produced [][]float32) (float64, float64, error) {
	if grid.Frames < 1 || grid.FPS < 1 || len(original) != grid.Frames || len(produced) != grid.Frames {
		return 0, 0, fmt.Errorf("evaluate: need %d frames at %d fps, got %d reference and %d output frames", grid.Frames, grid.FPS, len(original), len(produced))
	}
	if err := media.ValidatePlanarGeometry(media.RGBChannels, grid.Height, grid.Width); err != nil {
		return 0, 0, err
	}
	reference, distorted := filepath.Join(read.scratch, "reference.rgb"), filepath.Join(read.scratch, "distorted.rgb")
	plane := grid.Width * grid.Height
	if err := errors.Join(writeRaw(reference, original, plane), writeRaw(distorted, produced, plane)); err != nil {
		return 0, 0, err
	}
	score, err := readVMAF(read.ctx, read.ffmpeg, distorted, reference, read.scratch, grid)
	if err != nil {
		return 0, 0, err
	}
	return score, meanPSNR(produced, original), nil
}

// upscaleSources are the first upscaleClips VidGen clips VidGen_frames names that decode to upscaleFrames frames at
// 1280 x 720, each frame planar float32 RGB in [0, 1], and their names.
func upscaleSources(ctx context.Context, roots dataroot.Roots, ffmpeg string) ([][][]float32, []string, error) {
	listed, err := os.ReadDir(roots.Dataset("VidGen_frames"))
	if err != nil {
		return nil, nil, err
	}
	var clips [][][]float32
	var names []string
	for _, entry := range listed {
		clip := strings.TrimSuffix(entry.Name(), filepath.Ext(entry.Name()))
		pictures, err := media.DecodeVideoFile(ctx, roots.Dataset("VidGen", clip+clipFileExtension), ffmpeg, upscaleFPS, upscaleFrames)
		switch {
		case err != nil && ctx.Err() != nil:
			return nil, nil, err
		case err != nil:
			// A clip FFmpeg cannot decode is no source with a ground truth; the next is read.
			fmt.Fprintf(os.Stderr, "evaluate: VidGen clip %s is passed over: %v\n", clip, err)
			continue
		case len(pictures) < upscaleFrames || pictures[0].Bounds().Dx() != upscaleWidth || pictures[0].Bounds().Dy() != upscaleHeight:
			continue
		}
		frames := make([][]float32, len(pictures))
		for index, picture := range pictures {
			frames[index] = planarUnit(picture.Bounds().Min.X, picture.Bounds().Min.Y, func(x, y int) (uint32, uint32, uint32) {
				r, g, b, _ := picture.At(x, y).RGBA()
				return r, g, b
			})
		}
		clips, names = append(clips, frames), append(names, clip)
		if len(clips) == upscaleClips {
			return clips, names, nil
		}
	}
	return nil, nil, fmt.Errorf("evaluate: VidGen holds %d decodable 1280 x 720 clips among VidGen_frames' names, not %d", len(clips), upscaleClips)
}

// planarUnit is a 1280 x 720 picture as planar float32 RGB in [0, 1], read by pixel.
func planarUnit(minX, minY int, at func(x, y int) (uint32, uint32, uint32)) []float32 {
	plane := upscaleWidth * upscaleHeight
	frame := make([]float32, media.RGBChannels*plane)
	for y := range upscaleHeight {
		for x := range upscaleWidth {
			r, g, b := at(minX+x, minY+y)
			for channel, value := range []uint32{r, g, b} {
				frame[channel*plane+y*upscaleWidth+x] = media.NormalizedRGBAChannel(value)
			}
		}
	}
	return frame
}

// boxShrink is a 1280 x 720 planar frame shrunk by factor, each pixel the mean of its factor by factor block.
func boxShrink(frame []float32, factor int) []float32 {
	width, height := upscaleWidth/factor, upscaleHeight/factor
	plane, small := upscaleWidth*upscaleHeight, make([]float32, media.RGBChannels*width*height)
	for channel := range media.RGBChannels {
		for y := range height {
			for x := range width {
				var sum float32
				for dy := range factor {
					for dx := range factor {
						sum += frame[channel*plane+(y*factor+dy)*upscaleWidth+x*factor+dx]
					}
				}
				small[channel*width*height+y*width+x] = sum / float32(factor*factor)
			}
		}
	}
	return small
}

// upscale runs each small frame through the effect at level back to 1280 x 720, on the device worker.
func (read upscaleScorer) upscale(level uint32, small [][]float32, factor int) ([][]float32, error) {
	upscaled := make([][]float32, len(small))
	err := read.worker.Do(read.ctx, func(state *device.State) (failed error) {
		source := nvvfx.Image{Width: upscaleWidth / factor, Height: upscaleHeight / factor}
		target := nvvfx.Image{Width: upscaleWidth, Height: upscaleHeight}
		for _, image := range []*nvvfx.Image{&source, &target} {
			pixels, err := state.Driver.MemAlloc(image.Bytes())
			if err != nil {
				return err
			}
			image.Pixels = pixels
			defer func() { failed = errors.Join(failed, state.Driver.MemFree(pixels)) }()
		}
		upscaler, err := read.runtime.NewUpscaler(state.Driver, state.Stream, level, source, target)
		if err != nil {
			return err
		}
		defer func() { failed = errors.Join(failed, upscaler.Close()) }()
		host, result := make([]byte, source.Bytes()), make([]byte, target.Bytes())
		for index, frame := range small {
			for at, value := range frame {
				binary.LittleEndian.PutUint32(host[at*float32Size:], math.Float32bits(value))
			}
			if err := errors.Join(state.Driver.MemcpyHtoD(source.Pixels, host), upscaler.Frame(source.Pixels, target.Pixels),
				state.Driver.StreamSynchronize(state.Stream), state.Driver.MemcpyDtoH(result, target.Pixels)); err != nil {
				return err
			}
			out := make([]float32, len(result)/float32Size)
			for at := range out {
				out[at] = math.Float32frombits(binary.LittleEndian.Uint32(result[at*float32Size:]))
			}
			upscaled[index] = out
		}
		return nil
	})
	return upscaled, err
}

// writeRaw writes planar frames as interleaved 8-bit RGB, the raw video FFmpeg reads.
func writeRaw(path string, frames [][]float32, plane int) error {
	for i, frame := range frames {
		if len(frame) != media.RGBChannels*plane {
			return fmt.Errorf("evaluate: frame %d has %d values, want %d", i, len(frame), media.RGBChannels*plane)
		}
	}
	data := make([]byte, 0, len(frames)*media.RGBChannels*plane)
	for i, frame := range frames {
		for at := range plane {
			for channel := range media.RGBChannels {
				v := frame[channel*plane+at]
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return fmt.Errorf("evaluate: nonfinite sample in frame %d", i)
				}
				data = append(data, byte(math.Round(float64(min(max(v, 0), 1))*math.MaxUint8)))
			}
		}
	}
	return os.WriteFile(path, data, frameFileMode)
}

// readVMAF is the pooled mean VMAF of the distorted raw clip against the reference, by FFmpeg's libvmaf.
func readVMAF(ctx context.Context, ffmpeg, distorted, reference, scratch string, grid media.MP4Shape) (float64, error) {
	// The log is named relative to the scratch directory FFmpeg runs in: a drive letter's colon ends a filter option.
	const logName = "vmaf.json"
	size := fmt.Sprintf("%dx%d", grid.Width, grid.Height)
	raw := []string{"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", fmt.Sprint(grid.FPS)}
	args := slices.Concat([]string{"-nostdin", "-hide_banner", "-loglevel", "error"}, raw, []string{"-i", distorted}, raw,
		[]string{"-i", reference, "-lavfi", "[0:v][1:v]libvmaf=log_fmt=json:log_path=" + logName + ":n_threads=8", "-f", "null", "-"})
	var diagnostic strings.Builder
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: ffmpeg, Args: args, Stderr: &diagnostic, Dir: scratch})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("libvmaf exited %d: %s", receipt.ExitCode, diagnostic.String())
	}
	if err != nil {
		return 0, err
	}
	var log struct {
		Frames []struct{} `json:"frames"`
		Pooled struct {
			VMAF struct {
				Mean *float64 `json:"mean"`
			} `json:"vmaf"`
		} `json:"pooled_metrics"`
	}
	if err := jsonfile.Decode(dataroot.ReadPath(filepath.Join(scratch, logName)), &log); err != nil {
		return 0, err
	}
	if len(log.Frames) != grid.Frames || log.Pooled.VMAF.Mean == nil {
		return 0, fmt.Errorf("evaluate: incomplete VMAF report for %d frames", grid.Frames)
	}
	return *log.Pooled.VMAF.Mean, nil
}

// meanPSNR is the mean over frames of each frame's peak signal-to-noise ratio, in dB, in [0, 1].
func meanPSNR(produced, original [][]float32) float64 {
	var total float64
	for index, frame := range produced {
		var squared float64
		for at, value := range frame {
			difference := float64(min(max(value, 0), 1) - original[index][at])
			squared += difference * difference
		}
		total += 10 * math.Log10(float64(len(frame))/squared)
	}
	return total / float64(len(produced))
}

// noisedFrame is the frame with Gaussian noise of deviation degradeNoise added to each value, kept in [0, 1].
func noisedFrame(frame []float32, random *rand.Rand) []float32 {
	noised := make([]float32, len(frame))
	for index, value := range frame {
		noised[index] = float32(math.Min(math.Max(float64(value)+random.NormFloat64()*degradeNoise, 0), 1))
	}
	return noised
}

// blurredFrame is the 1280 x 720 planar frame smoothed by degradeBlurPasses box passes of radius degradeBlurRadius,
// along each row and then each column, the edge repeated beyond it.
func blurredFrame(frame []float32) []float32 {
	plane := upscaleWidth * upscaleHeight
	blurred := slices.Clone(frame)
	line := make([]float32, max(upscaleWidth, upscaleHeight))
	for range degradeBlurPasses {
		for channel := range media.RGBChannels {
			values := blurred[channel*plane : (channel+1)*plane]
			for y := range upscaleHeight {
				boxLine(values[y*upscaleWidth:(y+1)*upscaleWidth], 1, upscaleWidth, line)
			}
			for x := range upscaleWidth {
				boxLine(values[x:], upscaleWidth, upscaleHeight, line)
			}
		}
	}
	return blurred
}

// boxLine replaces each of count values stride apart by the mean of the values within degradeBlurRadius of it.
func boxLine(values []float32, stride, count int, line []float32) {
	for index := range count {
		line[index] = values[index*stride]
	}
	for index := range count {
		var sum float32
		for offset := -degradeBlurRadius; offset <= degradeBlurRadius; offset++ {
			sum += line[min(max(index+offset, 0), count-1)]
		}
		values[index*stride] = sum / (2*degradeBlurRadius + 1)
	}
}
