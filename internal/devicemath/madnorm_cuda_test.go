//go:build cudatest

package devicemath

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/hostmath"
	"overgo/internal/testcheck"
)

func TestMADNormDeviceMatchesHost(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()
	const rows, width = 7, 8
	const epsilon = 1e-8
	rng := rand.New(rand.NewSource(7))
	input, incoming := randSlice(rng, rows*width), randSlice(rng, rows*width)
	wantForward := testcheck.Must(hostmath.MADNorm(input, rows, width, epsilon))(t)
	wantBackward := hostMADNormBackward(incoming, input, rows, width, epsilon)
	gotForward := testcheck.Must(MADNormForward(worker, input, rows, width, epsilon))(t)
	gotBackward := testcheck.Must(MADNormBackward(worker, incoming, input, rows, width, epsilon))(t)
	forwardDelta, backwardDelta := 0.0, 0.0
	for index := range input {
		forwardDelta = max(forwardDelta, math.Abs(float64(gotForward[index]-wantForward[index])))
		backwardDelta = max(backwardDelta, math.Abs(float64(gotBackward[index]-wantBackward[index])))
	}
	t.Logf("MADNorm CUDA/host forward=%.3e backward=%.3e", forwardDelta, backwardDelta)
	if forwardDelta > 1e-5 || backwardDelta > 1e-4 {
		t.Fatalf("MADNorm CUDA/host delta forward=%.3e backward=%.3e", forwardDelta, backwardDelta)
	}
}

func TestMADNormBackwardResidentMatchesShared(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()
	const rows, width = 9, 12
	const epsilon = 1e-8
	rng := rand.New(rand.NewSource(29))
	input, incoming := randSlice(rng, rows*width), randSlice(rng, rows*width)
	output := testcheck.Must(MADNormForward(worker, input, rows, width, epsilon))(t)
	want := testcheck.Must(MADNormBackward(worker, incoming, input, rows, width, epsilon))(t)
	var pointers []driver.DevicePtr
	allocate := func(initial []float32) driver.DevicePtr {
		t.Helper()
		pointer := testcheck.Must(AllocResidentF32(worker, len(input), initial))(t)
		pointers = append(pointers, pointer)
		return pointer
	}
	defer func() {
		if err := FreeResident(worker, pointers...); err != nil {
			t.Error(err)
		}
	}()
	incomingPtr := allocate(incoming)
	inputPtr := allocate(input)
	outputPtr := allocate(output)
	gradientPtr := allocate(nil)
	testcheck.NoError(t, MADNormBackwardResident(worker, incomingPtr, inputPtr, outputPtr, gradientPtr, rows, width, epsilon))
	got := make([]float32, len(want))
	testcheck.NoError(t, ReadResident(worker, gradientPtr, ResidentSlice{Data: got}))
	delta := testcheck.MaxAbsDiff(got, want)
	t.Logf("resident/shared MADNorm VJP=%.3e", delta)
	if delta != 0 {
		t.Fatalf("resident MADNorm VJP differs: %.3e", delta)
	}
}

// MADNormBackwardResident writes the rank/MAD input VJP between device buffers.
func MADNormBackwardResident(
	worker *device.Worker,
	incoming, input, output, gradient driver.DevicePtr,
	rows, width int,
	epsilon float64,
) error {
	if worker == nil || incoming == 0 || input == 0 || output == 0 || gradient == 0 || rows <= 0 || width <= 0 || epsilon <= 0 || math.IsNaN(epsilon) || math.IsInf(epsilon, 0) {
		return fmt.Errorf("MADNormBackwardResident: invalid buffer, geometry, or epsilon")
	}
	return WithResidentOps(worker, func(ops *ResidentOps) error {
		return ops.MADNormBackward(incoming, input, output, gradient, rows, width, epsilon)
	})
}

// MADNormForward applies row-wise rank/MAD normalization on device.
func MADNormForward(worker *device.Worker, input []float32, rows, width int, epsilon float64) ([]float32, error) {
	if rows <= 0 || width <= 0 || len(input) != rows*width || epsilon <= 0 || math.IsNaN(epsilon) || math.IsInf(epsilon, 0) {
		return nil, fmt.Errorf("MADNormForward: invalid geometry or epsilon")
	}
	output := make([]float32, len(input))
	err := withCUDA(worker, func(scope *cudaScope) error {
		fn, err := scope.function("mad_norm_f32")
		if err != nil {
			return err
		}
		inputPtr, err := scope.upload(input)
		if err != nil {
			return err
		}
		outputPtr, err := scope.alloc(len(output))
		if err != nil {
			return err
		}
		widthU, rowsU, epsilonF := uint32(width), uint32(rows), float32(epsilon)
		if err := scope.launch1D(fn, rowsU,
			unsafe.Pointer(&inputPtr), unsafe.Pointer(&outputPtr), unsafe.Pointer(&widthU), unsafe.Pointer(&rowsU), unsafe.Pointer(&epsilonF),
		); err != nil {
			return err
		}
		return scope.finish(cudaDownload{output, outputPtr})
	})
	return output, err
}

// MADNormBackward computes the rank/MAD input VJP on device.
func MADNormBackward(worker *device.Worker, incoming, input []float32, rows, width int, epsilon float64) ([]float32, error) {
	if rows <= 0 || width <= 0 || len(input) != rows*width || len(incoming) != len(input) || epsilon <= 0 || math.IsNaN(epsilon) || math.IsInf(epsilon, 0) {
		return nil, fmt.Errorf("MADNormBackward: invalid geometry or epsilon")
	}
	output, err := MADNormForward(worker, input, rows, width, epsilon)
	if err != nil {
		return nil, err
	}
	gradient := make([]float32, len(input))
	err = withCUDA(worker, func(scope *cudaScope) error {
		fn, err := scope.function("mad_norm_backward_f32")
		if err != nil {
			return err
		}
		incomingPtr, err := scope.upload(incoming)
		if err != nil {
			return err
		}
		inputPtr, err := scope.upload(input)
		if err != nil {
			return err
		}
		outputPtr, err := scope.upload(output)
		if err != nil {
			return err
		}
		gradientPtr, err := scope.alloc(len(gradient))
		if err != nil {
			return err
		}
		widthU, rowsU, epsilonF := uint32(width), uint32(rows), float32(epsilon)
		if err := scope.launch1D(fn, rowsU,
			unsafe.Pointer(&incomingPtr), unsafe.Pointer(&inputPtr), unsafe.Pointer(&outputPtr), unsafe.Pointer(&gradientPtr),
			unsafe.Pointer(&widthU), unsafe.Pointer(&rowsU), unsafe.Pointer(&epsilonF),
		); err != nil {
			return err
		}
		return scope.finish(cudaDownload{gradient, gradientPtr})
	})
	return gradient, err
}

func hostMADNormBackward(incoming, input []float32, rows, width int, epsilon float64) []float32 {
	normW, rawW := make([]float32, width), make([]float32, width)
	for index := range width {
		rawW[index] = float32(2*(float64(index)+0.5)/float64(width) - 1)
		normW[index] = rawW[index] / float32(width)
	}
	twoOver := 2 / float64(width)
	result := make([]float32, len(incoming))
	for row := range rows {
		start := row * width
		inRow, incRow := input[start:start+width], incoming[start:start+width]
		type ranked struct {
			value float32
			index int
		}
		rankedValues := make([]ranked, width)
		for index, value := range inRow {
			rankedValues[index] = ranked{value, index}
		}
		for left := 1; left < width; left++ {
			for right := left; right > 0 && rankedValues[right].value < rankedValues[right-1].value; right-- {
				rankedValues[right], rankedValues[right-1] = rankedValues[right-1], rankedValues[right]
			}
		}
		var location float64
		for index, value := range rankedValues {
			location += float64(value.value) * float64(normW[index])
		}
		split := 0
		for split < width && float64(rankedValues[split].value) < location {
			split++
		}
		type dist struct {
			value float64
			index int
		}
		distances := make([]dist, width)
		left, right := split-1, split
		for index := range distances {
			switch {
			case left < 0:
				distances[index] = dist{float64(rankedValues[right].value) - location, right}
				right++
			case right >= width:
				distances[index] = dist{location - float64(rankedValues[left].value), left}
				left--
			case location-float64(rankedValues[left].value) <= float64(rankedValues[right].value)-location:
				distances[index] = dist{location - float64(rankedValues[left].value), left}
				left--
			default:
				distances[index] = dist{float64(rankedValues[right].value) - location, right}
				right++
			}
		}
		var scale float64
		for index, d := range distances {
			scale += d.value * float64(rawW[index])
		}
		inverse := 1 / (scale*twoOver + epsilon)
		distanceRank := make([]int, width)
		for index, d := range distances {
			distanceRank[d.index] = index
		}
		bc := make([]float64, width)
		var c float64
		for index := range bc {
			boundary := -1.0
			if float64(rankedValues[index].value) >= location {
				boundary = 1
			}
			bc[index] = float64(rawW[distanceRank[index]]) * twoOver * boundary
			c += bc[index]
		}
		originalRank := make([]int, width)
		for index, value := range rankedValues {
			originalRank[value.index] = index
		}
		var sum, weighted float64
		for index := range width {
			out := float32((float64(inRow[index]) - location) * inverse)
			sum += float64(incRow[index])
			weighted += float64(incRow[index]) * float64(out)
		}
		t1 := inverse * (sum + c*weighted)
		t2 := inverse * weighted
		for index := range width {
			a := normW[originalRank[index]]
			b := float32(bc[originalRank[index]])
			result[start+index] = float32(inverse*float64(incRow[index]) - float64(a)*t1 - float64(b)*t2)
		}
	}
	return result
}
