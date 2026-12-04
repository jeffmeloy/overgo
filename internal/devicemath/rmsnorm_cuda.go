package devicemath

import (
	"unsafe"

	"overgo/internal/cuda/driver"
)

// rmsNormBackward writes affine RMSNorm's input gradient over rows of width into dx, a thread to a row, and adds its
// weight gradient into dscale, a thread to a column summing the rows in order from each row's scale, which inverse
// holds between the two passes: an atomic sum over the rows gave other bytes run to run, so a training session stopped
// and resumed ended apart from the uninterrupted one (fixed-order/do).
func (s *cudaScope) rmsNormBackward(dy, x, weight, dx, dscale, inverse driver.DevicePtr, rows, width int, eps float64) error {
	rowPass, err := s.function("rms_norm_backward_f32")
	if err != nil {
		return err
	}
	columnPass, err := s.function("rms_norm_weight_backward_f32")
	if err != nil {
		return err
	}
	rowsU, widthU, epsF := uint32(rows), uint32(width), float32(eps)
	if err := s.launch1D(rowPass, rowsU, unsafe.Pointer(&dy), unsafe.Pointer(&x), unsafe.Pointer(&weight),
		unsafe.Pointer(&dx), unsafe.Pointer(&inverse), unsafe.Pointer(&rowsU), unsafe.Pointer(&widthU), unsafe.Pointer(&epsF)); err != nil {
		return err
	}
	return s.launch1D(columnPass, widthU, unsafe.Pointer(&dy), unsafe.Pointer(&x), unsafe.Pointer(&inverse),
		unsafe.Pointer(&dscale), unsafe.Pointer(&rowsU), unsafe.Pointer(&widthU))
}
