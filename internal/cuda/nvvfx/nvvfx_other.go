// Package nvvfx is the binding of NVIDIA Video Effects, whose runtime ships for Windows alone: on Linux, which overgo
// runs on, every call answers that the runtime is unsupported, and the video finish runs without super resolution.
package nvvfx

import (
	"errors"

	"overgo/internal/cuda/driver"
)

const (
	float32Bytes      = 4
	rgbChannels       = 3
	yuv420Numerator   = 3
	yuv420Denominator = 2
)

var errUnsupported = errors.New("nvvfx: NVIDIA Video Effects runtime is only supported on Windows")

// Runtime is unavailable off Windows.
type Runtime struct{}

// Open reports that NVIDIA Video Effects is only supported on Windows.
func Open() (*Runtime, error) {
	if _, err := Found(); err != nil {
		return nil, errors.Join(errUnsupported, err)
	}
	return nil, errUnsupported
}

// Libraries reports no libraries off Windows.
func (*Runtime) Libraries() []string { return nil }

// Image is a planar float32 RGB image on the card in [0, 1].
type Image struct {
	Pixels        driver.DevicePtr
	Width, Height int
}

// Bytes is the image's size on the card.
func (image Image) Bytes() uint64 {
	return uint64(image.Width) * uint64(image.Height) * rgbChannels * float32Bytes
}

// YUV420Bytes is the size of a width by height frame in 8-bit YUV 4:2:0.
func YUV420Bytes(width, height int) uint64 {
	return uint64(width) * uint64(height) * yuv420Numerator / yuv420Denominator
}

// Upscaler is unavailable off Windows.
type Upscaler struct{}

// NewUpscaler reports that NVIDIA Video Effects is only supported on Windows.
func (*Runtime) NewUpscaler(*driver.Library, driver.Stream, uint32, Image, Image) (*Upscaler, error) {
	return nil, errUnsupported
}

// Frame reports that NVIDIA Video Effects is only supported on Windows.
func (*Upscaler) Frame(driver.DevicePtr, driver.DevicePtr) error { return errUnsupported }

// FrameYUV reports that NVIDIA Video Effects is only supported on Windows.
func (*Upscaler) FrameYUV(driver.DevicePtr, driver.DevicePtr) error { return errUnsupported }

// Close is a no-op off Windows.
func (*Upscaler) Close() error { return nil }
