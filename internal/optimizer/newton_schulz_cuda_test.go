//go:build cudatest

package optimizer

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/hostoptimizer"
	"overgo/internal/testcheck"
)

// TestDeviceNewtonSchulzMatchesHost gates the fp32 device Newton-Schulz against
// the fp64 host oracle across tall/wide/square shapes within tolerance.
func TestDeviceNewtonSchulzMatchesHost(t *testing.T) {
	worker := testcheck.Must(device.New(0))(t)
	defer worker.Close()
	var ops *deviceOps
	testcheck.NoError(t, worker.Do(context.Background(), func(state *device.State) error { var err error; ops, err = newDeviceOps(state); return err }))
	defer worker.Do(context.Background(), func(_ *device.State) error { ops.close(); return nil })

	cases := []struct {
		name       string
		rows, cols int
	}{
		{"square", 32, 32},
		{"tall", 64, 16},
		{"wide", 16, 64},
		{"small", 8, 8},
	}

	rng := rand.New(rand.NewSource(1))
	for _, tc := range cases {
		var buffers nsBuffers
		testcheck.NoError(t, worker.Do(context.Background(), func(_ *device.State) error {
			var err error
			buffers, err = ops.allocBuffers(tc.rows*tc.cols, gramDim(tc.rows, tc.cols)*gramDim(tc.rows, tc.cols))
			return err
		}))
		defer worker.Do(context.Background(), func(_ *device.State) error { buffers.free(ops.lib); return nil })
		for _, distribution := range []string{"ordinary", "rank-one", "zero", "below-guard", "threshold-below", "threshold-above", "underflow"} {
			input := make([]float32, tc.rows*tc.cols)
			switch distribution {
			case "ordinary":
				for i := range input {
					input[i] = float32(rng.NormFloat64())
				}
			case "rank-one":
				for i := range input {
					input[i] = float32(i%tc.cols + 1)
				}
			case "below-guard":
				input[0] = float32(hostoptimizer.NewtonSchulzFrobeniusGuard / 2)
			case "threshold-below", "threshold-above":
				guard := hostoptimizer.NewtonSchulzFrobeniusGuard
				value := float32(guard)
				below := distribution == "threshold-below"
				// The old branch consumes the rounded FP32 reduction, not a FP64 sum.
				for (math.Sqrt(float64(value*value)) < guard) != below {
					toward := float32(math.Inf(1))
					if below {
						toward = 0
					}
					value = math.Nextafter32(value, toward)
				}
				input[0] = value
			case "underflow":
				input[0] = math.SmallestNonzeroFloat32
			}
			for _, tf32 := range []bool{false, true} {
				schedule := "8+2-FP32"
				if tf32 {
					schedule = "4+2-TF32"
				}
				t.Run(tc.name+"/"+distribution+"/"+schedule, func(t *testing.T) {
					got, squared, err := deviceNewtonSchulz(worker, ops, buffers, input, tc.rows, tc.cols, tf32)
					testcheck.NoError(t, err)
					guarded := math.Sqrt(float64(squared)) < hostoptimizer.NewtonSchulzFrobeniusGuard
					for i, v := range got {
						if guarded && math.Float32bits(v) != math.Float32bits(input[i]) {
							t.Fatalf("guarded direction[%d]=%g, input %g", i, v, input[i])
						}
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatalf("nonfinite direction[%d]=%g", i, v)
						}
					}
					if distribution == "threshold-above" && slices.Equal(got, input) {
						t.Fatal("nonguarded direction was not normalized")
					}
					if !tf32 && distribution == "ordinary" {
						host := make([]float64, len(input))
						for i, v := range input {
							host[i] = float64(v)
						}
						hostNewtonSchulz(host, tc.rows, tc.cols, hostoptimizer.NewtonSchulzStage1Iterations)
						// Retain the established FP32 versus FP64 host-oracle bound.
						const tolerance = 1e-5
						for i, v := range got {
							if math.IsNaN(float64(v)) || math.Abs(float64(v)-host[i]) > tolerance {
								t.Fatalf("host-oracle direction[%d]=%g, GPU %g", i, host[i], v)
							}
						}
					}
					if guarded {
						t.Logf("FP32 squared norm=%08x guard=true; multiplier undefined", math.Float32bits(squared))
					} else {
						multiplier := float32(1 / math.Sqrt(float64(squared)))
						t.Logf("FP32 squared norm=%08x guard=false; reference multiplier=%08x", math.Float32bits(squared), math.Float32bits(multiplier))
					}
				})
			}
		}
	}
}

// deviceNewtonSchulz compares schedules with retained handles and shape-sized scratch.
func deviceNewtonSchulz(worker *device.Worker, ops *deviceOps, buffers nsBuffers, input []float32, rows, cols int, tf32 bool) ([]float32, float32, error) {
	if rows <= 0 || cols <= 0 || len(input) != rows*cols {
		return nil, 0, fmt.Errorf("deviceNewtonSchulz: len %d != %d*%d", len(input), rows, cols)
	}
	if uint64(len(input)) > math.MaxUint32 {
		return nil, 0, fmt.Errorf("deviceNewtonSchulz: matrix too large for a 32-bit element count")
	}
	normSquared := make([]float32, 1)
	result := make([]float32, len(input))
	copy(result, input)
	err := worker.Do(context.Background(), func(_ *device.State) error {
		if err := ops.lib.MemcpyHtoD(buffers.dX, driver.Bytes(result)); err != nil {
			return err
		}
		handle, iterations := ops.handle, hostoptimizer.NewtonSchulzStage1Iterations
		if tf32 {
			handle, iterations = ops.tf32, residentNewtonSchulzStage1Iterations
		}
		final, err := ops.runNewtonSchulz(buffers, rows, cols, handle, iterations)
		if err != nil {
			return err
		}
		if err := ops.lib.StreamSynchronize(ops.stream); err != nil {
			return err
		}
		if err := ops.lib.MemcpyDtoH(driver.Bytes(normSquared), buffers.dNorm); err != nil {
			return err
		}
		return ops.lib.MemcpyDtoH(driver.Bytes(result), final)
	})
	if err != nil {
		return nil, 0, err
	}
	return result, normSquared[0], nil
}

// hostNewtonSchulz is the fp64 two-stage Newton-Schulz host oracle for device parity tests.
func hostNewtonSchulz(input []float64, rows, cols, stage1 int) {
	var normSquared float64
	for _, value := range input {
		normSquared += value * value
	}
	norm := math.Sqrt(normSquared)
	if math.IsNaN(norm) || math.IsInf(norm, 0) || norm < hostoptimizer.NewtonSchulzFrobeniusGuard {
		return
	}
	for index := range input {
		input[index] /= norm
	}
	tall := rows >= cols
	dim := min(rows, cols)
	gram := make([]float64, dim*dim)
	square := make([]float64, dim*dim)
	output := make([]float64, rows*cols)
	for iteration := range stage1 + hostoptimizer.NewtonSchulzStage2Iterations {
		coeffs := hostoptimizer.NewtonSchulzStage1
		if iteration >= stage1 {
			coeffs = hostoptimizer.NewtonSchulzStage2
		}
		if tall {
			for left := range cols {
				for right := left; right < cols; right++ {
					var sum float64
					for row := range rows {
						sum += input[row*cols+left] * input[row*cols+right]
					}
					gram[left*cols+right] = sum
					gram[right*cols+left] = sum
				}
			}
		} else {
			for upper := range rows {
				for lower := upper; lower < rows; lower++ {
					var sum float64
					for col := range cols {
						sum += input[upper*cols+col] * input[lower*cols+col]
					}
					gram[upper*rows+lower] = sum
					gram[lower*rows+upper] = sum
				}
			}
		}
		for row := range dim {
			for col := row; col < dim; col++ {
				var sum float64
				for inner := range dim {
					sum += gram[row*dim+inner] * gram[inner*dim+col]
				}
				square[row*dim+col] = sum
				square[col*dim+row] = sum
			}
		}
		for row := range dim {
			for col := range dim {
				index := row*dim + col
				value := coeffs[1]*gram[index] + coeffs[2]*square[index]
				if row == col {
					value += coeffs[0]
				}
				square[index] = value
			}
		}
		if tall {
			for row := range rows {
				for col := range cols {
					var sum float64
					for inner := range cols {
						sum += input[row*cols+inner] * square[inner*cols+col]
					}
					output[row*cols+col] = sum
				}
			}
		} else {
			for row := range rows {
				for col := range cols {
					var sum float64
					for inner := range rows {
						sum += square[row*rows+inner] * input[inner*cols+col]
					}
					output[row*cols+col] = sum
				}
			}
		}
		copy(input, output)
	}
}
