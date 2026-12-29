package media

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

// StillEnhancement describes a whole-image finish. At scale one the
// original resolution is kept while repairing noise or blur.
type StillEnhancement struct {
	Method       string `json:"method" says:"Use lanczos to preserve transparency, rtx for NVIDIA effects or imagesr for Kandinsky ImageSR 2.0 Q8_0."`
	Scale        int    `json:"scale" says:"Use 1, 2 or 4 for ImageSR, 2 to 4 for Lanczos or 1 to 4 for RTX."`
	Creativity   *int   `json:"creativity,omitzero" says:"ImageSR detail strength from 0 to 8, default 4. May invent details."`
	UpscaleLevel string `json:"upscale_level,omitzero" says:"RTX quality for enlargement, such as clean-high or high."`
	Denoise      int    `json:"denoise,omitzero" says:"RTX noise reduction from 1 to 4, or zero for off."`
	Deblur       int    `json:"deblur,omitzero" says:"RTX deblur strength from 1 to 4, or zero for off."`
	Sharpen      bool   `json:"sharpen,omitzero" says:"Sharpen after the RTX effects."`
}

// StillFinisher returns the finished PNG without a video codec round trip.
type StillFinisher func(context.Context, image.Image, StillEnhancement) ([]byte, error)

// ClipEnhancement identifies an immutable source and an optional preview
// interval. A full export has both frame numbers zero.
type ClipEnhancement struct {
	Stereo       string      `json:"stereo,omitzero" says:"Use sbs for full side-by-side, half-sbs for half-width views or red-cyan for anaglyph. Use separately from other effects."`
	Disparity    int         `json:"disparity,omitzero" says:"Maximum stereo shift in source pixels. Defaults to 32."`
	Convergence  float64     `json:"convergence,omitzero" says:"Stereo zero-disparity plane from 0 (far) to 1 (near)."`
	VideoSR      float64     `json:"video_sr,omitzero" says:"Kandinsky VSR scale 2, 2.25 or 4, without RTX effects. Requires 24 fps."`
	Cuts         string      `json:"cuts,omitzero" says:"Comma-separated first frame numbers of new shots for Video SR, starting at zero."`
	Source       artifact.ID `json:"source" says:"The saved MP4 to finish. The original stays available for continuation."`
	From         int         `json:"from,omitzero" says:"First frame of a preview, starting at zero."`
	To           int         `json:"to,omitzero" says:"Exclusive preview end frame. Omit both frame numbers to export with original sound and captions."`
	Upscale      int         `json:"upscale,omitzero" says:"Enlarge 2, 3 or 4 times. Omit to retain the original size."`
	UpscaleLevel string      `json:"upscale_level,omitzero" says:"RTX quality such as high or clean-high."`
	Denoise      int         `json:"denoise,omitzero" says:"Noise reduction from 1 to 4."`
	Deblur       int         `json:"deblur,omitzero" says:"Deblur from 1 to 4."`
}

// ClipFinisher resolves an encoding before work starts, so Studio can
// reuse an existing result without starting a device worker.
type ClipFinisher func(context.Context, ClipEnhancement, int) (Encoding, func([]byte) ([]byte, Encoding, error), error)

// DeviceBytes estimates the tracked working set for one sequential render.
// ImageSR uses fixed-size tiles. Use the largest peak measured across 1×,
// 2× and 4× on a 263×157 input at default creativity (RTX 4090 D, Q8_0).
func (e StillEnhancement) DeviceBytes(src image.Image) uint64 {
	if e.Method == "imagesr" {
		return 8078403584
	}
	if e.Method != "rtx" || src == nil {
		return 0
	}
	return effectBytes(src.Bounds().Size(), e.Scale, e.Denoise, e.Deblur, false)
}

// DeviceBytes uses the peak of two consecutive five-frame Q8_0 windows
// sharing one RTX 4090 D session. Both 256² scales peak at the same
// transformer workspace. The 128² source uses the larger 4× upscaler.
func (e ClipEnhancement) DeviceBytes(src []byte) uint64 {
	// Depth Anything V2 Small keeps one graph per clip. Two consecutive
	// frames on the RTX 4090 D at 512x128 peaked at 665357824 bytes,
	// above the transposed 4:1, square, 320x180 and 960x544 probes.
	if e.Stereo != "" {
		return 665357824
	}
	switch e.VideoSR {
	case 2, 2.25:
		return 18945480960
	case 4:
		return 20307777792
	}
	w, h, ok := MP4Dimensions(src)
	if !ok || e.VideoSR != 0 {
		return 0
	}
	return effectBytes(image.Pt(w, h), max(1, e.Upscale), e.Denoise, e.Deblur, true)
}

// The NVIDIA pipeline retains a planar float32 RGB input and stages
// RGBA bytes at both ends of each effect. Intermediate images are RGB
// float32. Video writes its last output directly to 8-bit YUV420.
// Driver-external allocations are not counted here.
func effectBytes(size image.Point, scale, denoise, deblur int, video bool) uint64 {
	if size.X <= 0 || size.Y <= 0 || scale < 1 || scale > 4 {
		return 0
	}
	stages := 0
	for _, active := range []bool{denoise > 0, deblur > 0, scale > 1} {
		if active {
			stages++
		}
	}
	if stages == 0 {
		return 0
	}
	input := uint64(size.X) * uint64(size.Y)
	output := input * uint64(scale*scale)
	const rgb, rgba = RGBChannels * 4, 4
	bytes := input*uint64(rgb*stages+rgba*(2*stages-1)) + output*rgba
	if video {
		return bytes + output*3/2
	}
	return bytes + output*rgb
}

// ImageSRLevel distinguishes an explicit zero from the calibrated default.
func (e StillEnhancement) ImageSRLevel() (int, error) {
	level := 4
	if e.Creativity != nil {
		level = *e.Creativity
	}
	if e != (StillEnhancement{Method: "imagesr", Scale: e.Scale, Creativity: e.Creativity}) ||
		(e.Scale != 1 && e.Scale != 2 && e.Scale != 4) || level < 0 || level > 8 {
		return 0, errors.New("choose ImageSR at 1×, 2× or 4× with creativity 0 to 8 and no RTX effects")
	}
	return level, nil
}

// OpaqueStill returns unit RGB planes for device effects that lack alpha.
func OpaqueStill(ctx context.Context, source image.Image, scale int) ([]float32, error) {
	if source == nil || scale < 1 {
		return nil, errors.New("choose an image and a positive scale")
	}
	bounds := source.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	if w <= 0 || h <= 0 || w > artifact.MaxContentBytes/4/scale/scale/h {
		return nil, errors.New("choose a finish that fits one decoded image")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	plane := w * h
	frame := make([]float32, RGBChannels*plane)
	for y := range h {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for x := range w {
			r, g, b, a := source.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			if a != math.MaxUint16 {
				return nil, errors.New("this effect processes opaque RGB only. Choose Lanczos to keep transparency")
			}
			i := y*w + x
			frame[i], frame[i+plane], frame[i+2*plane] = NormalizedRGBAChannel(r), NormalizedRGBAChannel(g), NormalizedRGBAChannel(b)
		}
	}
	return frame, nil
}

// sharpenGain is the factor the alpha of a sharpening scales the subtracted blur by.
const sharpenGain = 10

// maxSharpenAlpha is the largest alpha whose kernel sums finitely: its taps, 1 + 10α at the centre less 10α of a blur
// summing to 1, sum in magnitude to 1 + 20α, so every product with a unit pixel and every partial sum of them stays
// finite below it. Past it the taps overflowed and the picture was NaN (SQA-393: alpha 1e308).
const maxSharpenAlpha = math.MaxFloat64 / (2 * sharpenGain)

// megapixelSide is the side of a square megapixel, as ComfyUI counts one in sizing a canvas: 1024 pixels.
const megapixelSide = 1024

// Sharpening is how a picture is sharpened after it is drawn, as ComfyUI's ImageSharpen takes it (the MOSS Ultra
// workflow's is radius 1, sigma 0.6 and alpha 0.7).
type Sharpening struct {
	Radius int     `json:"radius"`
	Sigma  float64 `json:"sigma"`
	Alpha  float64 `json:"alpha"`
}

// Validate holds a sharpening to a radius of 1 or more, a positive sigma and an alpha from 0 to maxSharpenAlpha.
func (s Sharpening) Validate() error {
	if s.Radius < 1 || !checked.PositiveFinite64(s.Sigma) || !checked.NonNegativeFinite64(s.Alpha) || s.Alpha > maxSharpenAlpha {
		return fmt.Errorf("media: a sharpening has a radius of 1 or more, a positive sigma and an alpha from 0 to %g, not %d, %g and %g", maxSharpenAlpha, s.Radius, s.Sigma, s.Alpha)
	}
	return nil
}

// Admit holds a sharpening to Validate's bounds and to a picture of height × width wider and taller than its radius,
// so a request is refused before it draws a picture its finish cannot sharpen.
func (s Sharpening) Admit(height, width int) error {
	if err := s.Validate(); err != nil {
		return err
	}
	if height <= 0 || width <= 0 || s.Radius >= min(height, width) {
		return fmt.Errorf("media: sharpening at radius %d needs a picture wider and taller than the radius, not %d×%d", s.Radius, width, height)
	}
	return nil
}

// Sharpen sharpens a picture of unit RGB, height × width pixels of RGBChannels interleaved, as ComfyUI's ImageSharpen
// does (moss-ultra-sections/finishing): an unsharp mask whose kernel is (1 + 10α) at its centre less 10α times a
// Gaussian blur, the blur's 2·radius + 1 taps a side lying at even steps over [−1, 1] with deviation sigma and summing
// to 1, the picture's edges reflected (an edge pixel not repeated), and each value clamped to [0, 1].
func Sharpen(pixels []float32, height, width int, s Sharpening) ([]float32, error) {
	if err := s.Admit(height, width); err != nil {
		return nil, err
	}
	if len(pixels) != height*width*RGBChannels {
		return nil, fmt.Errorf("media: sharpening needs %d×%d RGB pixels, not %d values", height, width, len(pixels))
	}
	size := 2*s.Radius + 1
	kernel := make([]float64, size*size)
	var total float64
	for i := range size {
		for j := range size {
			y := -1 + 2*float64(i)/float64(size-1)
			x := -1 + 2*float64(j)/float64(size-1)
			// Each offset is scaled by sigma before it is squared: 2·sigma² underflows to 0 below a sigma of about
			// 1e-154, and the centre's 0/0 made every value NaN (SQA-393).
			x, y = x/s.Sigma, y/s.Sigma
			kernel[i*size+j] = math.Exp(-(x*x + y*y) / 2)
			total += kernel[i*size+j]
		}
	}
	for i := range kernel {
		kernel[i] *= -sharpenGain * s.Alpha / total
	}
	kernel[s.Radius*size+s.Radius] += 1 + sharpenGain*s.Alpha
	reflect := func(at, extent int) int {
		if at < 0 {
			return -at
		}
		if at >= extent {
			return 2*(extent-1) - at
		}
		return at
	}
	sharpened := make([]float32, len(pixels))
	for y := range height {
		for x := range width {
			for channel := range RGBChannels {
				var value float64
				for i := range size {
					row := reflect(y+i-s.Radius, height) * width
					for j := range size {
						value += kernel[i*size+j] * float64(pixels[(row+reflect(x+j-s.Radius, width))*RGBChannels+channel])
					}
				}
				sharpened[(y*width+x)*RGBChannels+channel] = float32(min(max(value, 0), 1))
			}
		}
	}
	return sharpened, nil
}

// Canvas is a picture's size asked as ComfyUI's ResolutionSelector asks it: an aspect ratio ("16:9"), megapixels and
// the multiple each side is rounded to.
type Canvas struct {
	Aspect     AspectRatio `json:"aspect"`
	Megapixels float64     `json:"megapixels"`
	Multiple   int         `json:"multiple"`
}

// AspectRatio is a canvas's aspect, a ratio of two whole numbers ("16:9").
type AspectRatio string

// Choices are the ratios a page offers a canvas's aspect as, wide to tall: a choice, set on one line, where a typed
// field had been a box of prose (moss-page/faults). A request may state any ratio of two whole numbers.
func (AspectRatio) Choices() []string {
	return []string{"21:9", "16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16", "9:21"}
}

// Size is the canvas's width and height (AspectSize).
func (c Canvas) Size() (width, height int, err error) {
	across, down, found := strings.Cut(string(c.Aspect), ":")
	ratioWidth, widthErr := strconv.Atoi(across)
	ratioHeight, heightErr := strconv.Atoi(down)
	if !found || widthErr != nil || heightErr != nil {
		return 0, 0, errors.Join(widthErr, heightErr, fmt.Errorf("media: a canvas's aspect is a ratio of two whole numbers such as 16:9, not %q", c.Aspect))
	}
	return AspectSize(ratioWidth, ratioHeight, c.Megapixels, c.Multiple)
}

// AspectSize is the canvas ComfyUI's ResolutionSelector sizes for megapixels at the aspect ratio ratioWidth:ratioHeight:
// each side the one a canvas of that ratio and area takes, the area megapixels of 1024 × 1024 pixels, rounded to the
// nearest multiple of multiple, a half rounding to even.
func AspectSize(ratioWidth, ratioHeight int, megapixels float64, multiple int) (width, height int, err error) {
	if !checked.PositiveInts(ratioWidth, ratioHeight, multiple) || !checked.PositiveFinite64(megapixels) {
		return 0, 0, fmt.Errorf("media: a canvas is sized from a positive ratio, megapixels and multiple, not %d:%d, %g and %d", ratioWidth, ratioHeight, megapixels, multiple)
	}
	area := megapixels * megapixelSide * megapixelSide
	ratio := float64(ratioWidth) / float64(ratioHeight)
	side := func(length float64) int { return int(math.RoundToEven(length/float64(multiple))) * multiple }
	width, height = side(math.Sqrt(area*ratio)), side(math.Sqrt(area/ratio))
	if width <= 0 || height <= 0 {
		return 0, 0, fmt.Errorf("media: %g megapixels at %d:%d round to a %d×%d canvas at multiples of %d", megapixels, ratioWidth, ratioHeight, width, height, multiple)
	}
	return width, height, nil
}
