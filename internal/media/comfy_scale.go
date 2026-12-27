package media

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"sync"
	"unsafe"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

// ComfyUI's ImageScale at lanczos with a centre crop (comfy.utils.common_upscale), which the MOSS Ultra workflow's image
// to image sections scale their source by, reproduced to the byte: LoadImage reads a picture as 8-bit RGB over 255 in
// float32; the crop keeps the middle of the side the canvas's aspect cuts, its margin rounded half to even as Python
// rounds; lanczos turns the float32 picture back to 8 bits as 255 * x truncated, and Pillow resamples those 8-bit
// values with its LANCZOS filter in fixed point (Resample.c), the rows first and the columns after, a pass skipped where
// its side keeps its size; the scaled picture is its 8-bit values over 255.
const (
	// pillowPrecisionBits is the fixed-point precision of Pillow's 8-bit resampling coefficients (PRECISION_BITS).
	pillowPrecisionBits = 32 - 8 - 2
	// lanczosSupport is the half-width of Pillow's LANCZOS filter, three lobes of sinc.
	lanczosSupport = 3.0
	// UnitLevels is the largest 8-bit level, the divisor ComfyUI reads a picture over.
	UnitLevels = 255
)

// comfyLevels is the 8-bit level ComfyUI's lanczos makes of each level LoadImage read: float32(v) / 255, times 255 in
// float32, truncated.
var comfyLevels = sync.OnceValue(func() (levels [UnitLevels + 1]uint8) {
	for value := range levels {
		unit := float32(value) / UnitLevels
		levels[value] = uint8(unit * UnitLevels)
	}
	return levels
})

// CropLikeComfyUI is the part of a picture of inputWidth by inputHeight that ComfyUI's ImageScale keeps for a canvas
// of width by height with a centre crop, before it scales it (ScaleLikeComfyUI): the margins off the left and the top,
// and the width and height left between them, refused where a side is not positive or the crop leaves no picture.
func CropLikeComfyUI(inputWidth, inputHeight, width, height int) (left, top, croppedWidth, croppedHeight int, err error) {
	if !checked.PositiveInts(width, height, inputWidth, inputHeight) {
		return 0, 0, 0, 0, fmt.Errorf("media: scale a %dx%d picture to %dx%d: sides must be positive", inputWidth, inputHeight, width, height)
	}
	left, top = centreCrop(inputWidth, inputHeight, width, height)
	croppedWidth, croppedHeight = inputWidth-2*left, inputHeight-2*top
	if croppedWidth <= 0 || croppedHeight <= 0 {
		return 0, 0, 0, 0, errors.New("media: the centre crop leaves no picture")
	}
	return left, top, croppedWidth, croppedHeight, nil
}

// ScaleLikeComfyUI is picture scaled to width by height as ComfyUI's ImageScale scales it at lanczos with a centre
// crop: its 8-bit RGB levels, a row's pixels after another's. A picture is read as LoadImage converts it to RGB, its
// alpha dropped; its EXIF orientation is not applied, nor JPEG decoded as Pillow decodes it, so a PNG without one is
// what this scales to ComfyUI's bytes.
func ScaleLikeComfyUI(picture image.Image, width, height int) ([]uint8, error) {
	bounds := picture.Bounds()
	inputWidth, inputHeight := bounds.Dx(), bounds.Dy()
	left, top, croppedWidth, croppedHeight, err := CropLikeComfyUI(inputWidth, inputHeight, width, height)
	if err != nil {
		return nil, err
	}
	return scaleLanczos(picture, width, height, left, top, croppedWidth, croppedHeight), nil
}

// ResizeLikeComfyUI resamples the full picture with Lanczos and crop disabled.
func ResizeLikeComfyUI(picture image.Image, width, height int) (image.Image, error) {
	size := picture.Bounds().Size()
	if !checked.PositiveInts(size.X, size.Y, width, height) {
		return nil, errors.New("media: invalid resize dimensions")
	}
	if size == image.Pt(width, height) {
		return picture, nil
	}
	levels := scaleLanczos(picture, width, height, 0, 0, size.X, size.Y)
	dst := image.NewNRGBA(image.Rect(0, 0, width, height))
	for i := range width * height {
		copy(dst.Pix[4*i:4*i+3], levels[3*i:3*i+3])
		dst.Pix[4*i+3] = UnitLevels
	}
	return dst, nil
}

func scaleLanczos(picture image.Image, width, height, left, top, croppedWidth, croppedHeight int) []uint8 {
	bounds := picture.Bounds()
	levels, comfy := make([]uint8, croppedWidth*croppedHeight*RGBChannels), comfyLevels()
	for y := range croppedHeight {
		for x := range croppedWidth {
			pixel := color.NRGBAModel.Convert(picture.At(bounds.Min.X+left+x, bounds.Min.Y+top+y)).(color.NRGBA)
			at := (y*croppedWidth + x) * RGBChannels
			levels[at], levels[at+1], levels[at+2] = comfy[pixel.R], comfy[pixel.G], comfy[pixel.B]
		}
	}
	if croppedWidth != width {
		levels = pillowLanczosRows(levels, croppedWidth, croppedHeight, width, RGBChannels)
	}
	if croppedHeight != height {
		levels = pillowLanczosColumns(levels, width, croppedHeight, height, RGBChannels)
	}
	return levels
}

// ScaleBilinearLikeComfyUI scales picture to width by height as ComfyUI's
// comfy.utils.common_upscale(..., "bilinear", "center") does: reads RGB as
// float32 over 255, centre-crops using CropLikeComfyUI (rounding half-to-even),
// and resamples via BilinearLikeComfyUI (align_corners=False) when the cropped
// extent differs from width by height.
func ScaleBilinearLikeComfyUI(picture image.Image, width, height int) ([]float32, error) {
	if picture == nil {
		return nil, errors.New("media: cannot scale nil image")
	}
	bounds := picture.Bounds()
	left, top, croppedWidth, croppedHeight, err := CropLikeComfyUI(bounds.Dx(), bounds.Dy(), width, height)
	if err != nil {
		return nil, err
	}
	unit := make([]float32, croppedWidth*croppedHeight*RGBChannels)
	for y := range croppedHeight {
		for x := range croppedWidth {
			pixel := color.NRGBAModel.Convert(picture.At(bounds.Min.X+left+x, bounds.Min.Y+top+y)).(color.NRGBA)
			at := (y*croppedWidth + x) * RGBChannels
			unit[at] = float32(pixel.R) / UnitLevels
			unit[at+1] = float32(pixel.G) / UnitLevels
			unit[at+2] = float32(pixel.B) / UnitLevels
		}
	}
	if croppedWidth == width && croppedHeight == height {
		return unit, nil
	}
	return BilinearLikeComfyUI(unit, croppedHeight, croppedWidth, RGBChannels, height, width)
}

// centreCrop is the margin ComfyUI's centre crop takes off each side of a width by height picture for a canvas of
// width by height: off the left and right where the picture is wider than the canvas's aspect, off the top and bottom
// where it is taller, rounded half to even.
func centreCrop(inputWidth, inputHeight, width, height int) (left, top int) {
	old := float64(inputWidth) / float64(inputHeight)
	aspect := float64(width) / float64(height)
	switch {
	case old > aspect:
		left = int(math.RoundToEven((float64(inputWidth) - float64(inputWidth)*(aspect/old)) / 2))
	case old < aspect:
		top = int(math.RoundToEven((float64(inputHeight) - float64(inputHeight)*(old/aspect)) / 2))
	}
	return left, top
}

// pillowWindow is the input positions one output position of a Pillow pass reads, from first, and their
// fixed-point coefficients.
type pillowWindow struct {
	first        int
	coefficients []int32
}

// pillowLanczosWindows are Pillow's LANCZOS windows for a side of input positions resampled to output (precompute_coeffs
// with normalize_coeffs_8bpc): each output position's centre, the inputs within the filter's support, widened by the
// scale where it shrinks, their weights normalized and rounded half away from zero to fixed point.
func pillowLanczosWindows(input, output int) []pillowWindow {
	scale := float64(input) / float64(output)
	filterScale := max(scale, 1)
	support := lanczosSupport * filterScale
	windows := make([]pillowWindow, output)
	for index := range output {
		centre := (float64(index) + 0.5) * scale
		first := max(int(centre-support+0.5), 0)
		last := min(int(centre+support+0.5), input)
		weights := make([]float64, last-first)
		total := 0.0
		for offset := range weights {
			weights[offset] = pillowLanczos((float64(offset+first) - centre + 0.5) / filterScale)
			total += weights[offset]
		}
		coefficients := make([]int32, len(weights))
		for offset, weight := range weights {
			if total != 0 {
				weight /= total
			}
			if weight < 0 {
				coefficients[offset] = int32(-0.5 + weight*(1<<pillowPrecisionBits))
			} else {
				coefficients[offset] = int32(0.5 + weight*(1<<pillowPrecisionBits))
			}
		}
		windows[index] = pillowWindow{first: first, coefficients: coefficients}
	}
	return windows
}

// pillowLanczos is Pillow's LANCZOS filter: sinc times sinc of a third, within three lobes.
func pillowLanczos(x float64) float64 {
	if x < -lanczosSupport || x >= lanczosSupport {
		return 0
	}
	return pillowSinc(x) * pillowSinc(x/lanczosSupport)
}

func pillowSinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	x *= math.Pi
	return math.Sin(x) / x
}

// pillowLevel is a fixed-point sum's 8-bit level: shifted down, clipped to 0..255 (Pillow's clip8).
func pillowLevel(sum int32) uint8 {
	return uint8(min(max(sum>>pillowPrecisionBits, 0), UnitLevels))
}

// pillowLanczosRows resamples each row of a width by height picture to output pixels (ImagingResampleHorizontal_8bpc).
func pillowLanczosRows(levels []uint8, width, height, output, channels int) []uint8 {
	windows := pillowLanczosWindows(width, output)
	resampled := make([]uint8, output*height*channels)
	for y := range height {
		row := levels[y*width*channels:]
		for x, window := range windows {
			for channel := range channels {
				sum := int32(1 << (pillowPrecisionBits - 1))
				for offset, coefficient := range window.coefficients {
					sum += int32(row[(window.first+offset)*channels+channel]) * coefficient
				}
				resampled[(y*output+x)*channels+channel] = pillowLevel(sum)
			}
		}
	}
	return resampled
}

// pillowLanczosColumns resamples each column of a width by height picture to output pixels
// (ImagingResampleVertical_8bpc).
func pillowLanczosColumns(levels []uint8, width, height, output, channels int) []uint8 {
	windows := pillowLanczosWindows(height, output)
	resampled := make([]uint8, width*output*channels)
	for y, window := range windows {
		for x := range width {
			for channel := range channels {
				sum := int32(1 << (pillowPrecisionBits - 1))
				for offset, coefficient := range window.coefficients {
					sum += int32(levels[((window.first+offset)*width+x)*channels+channel]) * coefficient
				}
				resampled[(y*width+x)*channels+channel] = pillowLevel(sum)
			}
		}
	}
	return resampled
}

// EnlargeLanczos filters premultiplied color and coverage together so hidden
// color behind a transparent edge cannot leak into the enlarged picture.
func EnlargeLanczos(ctx context.Context, source image.Image, scale int) (*image.RGBA, error) {
	const channels = RGBChannels + 1
	size := source.Bounds().Size()
	width, okW := checked.MulInt(size.X, scale)
	height, okH := checked.MulInt(size.Y, scale)
	// A thin strip may fit as a raster but need more memory for the
	// per-axis windows. Enlargement never widens the filter support.
	const windowBytes = int(unsafe.Sizeof(pillowWindow{}) + unsafe.Sizeof([2 * lanczosSupport]int32{}))
	if scale < 2 || !okW || !okH || !checked.PositiveInts(width, height) ||
		width > artifact.MaxContentBytes/channels/height || max(width, height) > artifact.MaxContentBytes/windowBytes {
		return nil, errors.New("choose an enlargement that fits one decoded image")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	src := image.NewRGBA(image.Rectangle{Max: size})
	draw.Draw(src, src.Bounds(), source, source.Bounds().Min, draw.Src)
	rows := pillowLanczosRows(src.Pix, size.X, size.Y, width, channels)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	pixels := pillowLanczosColumns(rows, width, size.Y, height, channels)
	// Negative lobes can raise a color channel above its alpha.
	for i := 0; i < len(pixels); i += channels {
		for c := range RGBChannels {
			pixels[i+c] = min(pixels[i+c], pixels[i+RGBChannels])
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &image.RGBA{Pix: pixels, Stride: width * channels, Rect: image.Rect(0, 0, width, height)}, nil
}
