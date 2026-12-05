//go:build cudatest

package cublas

import (
	"errors"
	"math"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"testing"
)

func TestSGEMMIntegration(t *testing.T) {
	fixture := newBLASFixture(t)
	left := []float32{
		1, 2, 3,
		4, 5, 6,
	}
	right := []float32{
		1, 0, 0,
		0, 1, 0,
	}
	output := make([]float32, 4)
	fixture.run(func(state *device.State, lib *Library, handle Handle, memory *fixtureMemory) error {
		leftPtr, err := memory.copy(driver.Bytes(left))
		if err != nil {
			return err
		}
		rightPtr, err := memory.copy(driver.Bytes(right))
		if err != nil {
			return err
		}
		outputPtr, err := memory.allocate(uint64(len(output)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}

		if err := lib.SGEMM(
			handle,
			OperationTranspose,
			OperationNone,
			2,
			2,
			3,
			1,
			leftPtr,
			3,
			rightPtr,
			3,
			0,
			outputPtr,
			2,
		); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(output), outputPtr)
	})
	want := []float32{1, 4, 2, 5}
	testcheck.RequireSliceClose(t, "output", output, want, 1e-6)
}

// TestRowMajorGEMMF32Integration: non-square row-major convention.
func TestRowMajorGEMMF32Integration(t *testing.T) {
	fixture := newBLASFixture(t)
	const m, k, n = 2, 3, 4
	a := []float32{1, 2, 3, 4, 5, 6}
	b := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	want := make([]float32, m*n)
	for i := range m {
		for j := range n {
			var sum float32
			for p := range k {
				sum += a[i*k+p] * b[p*n+j]
			}
			want[i*n+j] = sum
		}
	}
	out := make([]float32, m*n)
	fixture.run(func(state *device.State, lib *Library, handle Handle, memory *fixtureMemory) error {
		aPtr, err := memory.copy(driver.Bytes(a))
		if err != nil {
			return err
		}
		bPtr, err := memory.copy(driver.Bytes(b))
		if err != nil {
			return err
		}
		cPtr, err := memory.allocate(uint64(len(out)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}
		if err := lib.RowMajorGEMMF32(handle, m, k, n, aPtr, bPtr, cPtr); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(out), cPtr)
	})
	testcheck.RequireSliceClose(t, "out", out, want, 1e-4)
}

// TestRowMajorGEMMExF32TransposeIntegration: non-square Gram products.
func TestRowMajorGEMMExF32TransposeIntegration(t *testing.T) {
	fixture := newBLASFixture(t)
	const rows, cols = 3, 2
	x := []float32{1, 2, 3, 4, 5, 6} // row-major [3x2]
	// Host X^T*X [cols, cols].
	wantXtX := make([]float32, cols*cols)
	for i := range cols {
		for j := range cols {
			var s float32
			for r := range rows {
				s += x[r*cols+i] * x[r*cols+j]
			}
			wantXtX[i*cols+j] = s
		}
	}
	// Host X*X^T [rows, rows].
	wantXXt := make([]float32, rows*rows)
	for i := range rows {
		for j := range rows {
			var s float32
			for c := range cols {
				s += x[i*cols+c] * x[j*cols+c]
			}
			wantXXt[i*rows+j] = s
		}
	}

	gotXtX := make([]float32, cols*cols)
	gotXXt := make([]float32, rows*rows)
	fixture.run(func(state *device.State, lib *Library, handle Handle, memory *fixtureMemory) error {
		xPtr, err := memory.copy(driver.Bytes(x))
		if err != nil {
			return err
		}
		xtxPtr, err := memory.allocate(uint64(len(gotXtX)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}
		xxtPtr, err := memory.allocate(uint64(len(gotXXt)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}

		if err := lib.RowMajorGEMMExF32(handle, true, false, cols, rows, cols, xPtr, xPtr, xtxPtr); err != nil {
			return err
		}

		if err := lib.RowMajorGEMMExF32(handle, false, true, rows, cols, rows, xPtr, xPtr, xxtPtr); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		if err := state.Driver.MemcpyDtoH(driver.Bytes(gotXtX), xtxPtr); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(gotXXt), xxtPtr)
	})
	testcheck.RequireSliceClose(t, "XtX", gotXtX, wantXtX, 1e-4)
	testcheck.RequireSliceClose(t, "XXt", gotXXt, wantXXt, 1e-4)
}

func TestGEMMExBF16Integration(t *testing.T) {
	fixture := newBLASFixture(t)
	encode := func(values ...float32) []uint16 {
		result := make([]uint16, len(values))
		for index, value := range values {
			result[index] = dtype.Float32ToBF16(value)
		}
		return result
	}
	left := encode(1, 2, 3, 4, 5, 6)
	right := encode(1, 0, 0, 0, 1, 0)
	output := make([]float32, 4)
	fixture.run(func(state *device.State, lib *Library, handle Handle, memory *fixtureMemory) error {
		leftPtr, err := memory.copy(driver.Bytes(left))
		if err != nil {
			return err
		}
		rightPtr, err := memory.copy(driver.Bytes(right))
		if err != nil {
			return err
		}
		outputPtr, err := memory.allocate(uint64(len(output)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}
		if err := lib.GEMMEx(
			handle, OperationTranspose, OperationNone, 2, 2, 3, 1,
			leftPtr, DataBF16, 3, rightPtr, DataBF16, 3, 0,
			outputPtr, DataF32, 2, ComputeF32, GemmDefault,
		); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(output), outputPtr)
	})
	want := []float32{1, 4, 2, 5}
	testcheck.RequireSliceClose(t, "output", output, want, 1e-6)
}

// TestMatmulIntegration: the cuBLASLt FP8 product of e4m3 weight
// rows and e4m3 columns. Every e4m3 product is exact in F32 and these
// sums stay exact, so the result matches the float64 reference.
func TestMatmulIntegration(t *testing.T) {
	fixture := newBLASFixture(t)
	const m, n, k = 32, 24, 64
	const workspaceLimit = uint64(4 << 20)
	a, b := make([]byte, m*k), make([]byte, n*k)
	for index := range a {
		a[index] = dtype.Float32ToF8E4M3(float32((index*37)%29-14) / 8)
	}
	for index := range b {
		b[index] = dtype.Float32ToF8E4M3(float32((index*11)%23-11) / 4)
	}
	want := make([]float32, m*n)
	for column := range n {
		for row := range m {
			var sum float64
			for p := range k {
				sum += float64(dtype.F8E4M3ToFloat32(a[row*k+p])) * float64(dtype.F8E4M3ToFloat32(b[column*k+p]))
			}
			want[column*m+row] = float32(sum)
		}
	}
	got := make([]float32, m*n)
	fixture.run(func(state *device.State, lib *Library, _ Handle, memory *fixtureMemory) (resultErr error) {
		lt, err := lib.CreateLt()
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.DestroyLt(lt)) }()
		plan, err := lib.PlanFP8(lt, m, n, k, workspaceLimit)
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.DestroyMatmulPlan(plan)) }()
		aPtr, err := memory.copy(a)
		if err != nil {
			return err
		}
		bPtr, err := memory.copy(b)
		if err != nil {
			return err
		}
		output, err := memory.allocate(uint64(len(got)) * fixtureFloat32Bytes)
		if err != nil {
			return err
		}
		workspace, err := memory.allocate(workspaceLimit)
		if err != nil {
			return err
		}
		if err := lib.Matmul(lt, plan, aPtr, bPtr, output, 0, workspace, workspaceLimit, state.Stream); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(got), output)
	})
	testcheck.RequireSliceClose(t, "output", got, want, 0)
}

func TestCuBLASLtGetVersion(t *testing.T) {
	lib, err := Open()
	if err != nil {
		t.Fatalf("open cuBLAS: %v", err)
	}
	defer func() {
		if err := lib.Close(); err != nil {
			t.Errorf("close cuBLAS: %v", err)
		}
	}()
	version := lib.LtVersion()
	if version < 110000 {
		t.Fatalf("cublasLtGetVersion() = %d, want >= 110000", version)
	}
	t.Logf("cublasLtGetVersion() = %d", version)
}

func TestPlanBF16GeluBiasIntegration(t *testing.T) {
	fixture := newBLASFixture(t)
	const m, n, k = 128, 32, 64
	const workspaceLimit = 1 << 20
	a := make([]uint16, m*k)
	b := make([]uint16, n*k)
	bias := make([]uint16, m)
	for i := range a {
		a[i] = dtype.Float32ToBF16(0.125*float32(((i*7+3)%19)-9) + 0.01)
	}
	for i := range b {
		b[i] = dtype.Float32ToBF16(0.8*float32(((i*7+6)%19)-9) + 0.02)
	}
	for i := range bias {
		bias[i] = dtype.Float32ToBF16(0.2*float32(((i*7+9)%19)-9) - 0.01)
	}
	want := make([]float32, m*n)
	sqrt2OverPi := math.Sqrt(2 / math.Pi)
	for col := range n {
		for row := range m {
			var sum float64
			for p := range k {
				sum += float64(dtype.BF16ToFloat32(a[row*k+p])) * float64(dtype.BF16ToFloat32(b[col*k+p]))
			}
			x := sum + float64(dtype.BF16ToFloat32(bias[row]))
			g := 0.5 * x * (1 + math.Tanh(sqrt2OverPi*(x+0.044715*x*x*x)))
			want[col*m+row] = dtype.BF16ToFloat32(dtype.Float32ToBF16(float32(g)))
		}
	}
	gotBits := make([]uint16, m*n)
	fixture.run(func(state *device.State, lib *Library, _ Handle, memory *fixtureMemory) (resultErr error) {
		lt, err := lib.CreateLt()
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.DestroyLt(lt)) }()
		plan, err := lib.PlanBF16GeluBias(lt, m, n, k, workspaceLimit)
		if err != nil {
			return err
		}
		defer func() { resultErr = errors.Join(resultErr, lib.DestroyMatmulPlan(plan)) }()
		aPtr, err := memory.copy(driver.Bytes(a))
		if err != nil {
			return err
		}
		bPtr, err := memory.copy(driver.Bytes(b))
		if err != nil {
			return err
		}
		biasPtr, err := memory.copy(driver.Bytes(bias))
		if err != nil {
			return err
		}
		output, err := memory.allocate(uint64(len(gotBits)) * 2)
		if err != nil {
			return err
		}
		workspace, err := memory.allocate(workspaceLimit)
		if err != nil {
			return err
		}
		if err := lib.Matmul(lt, plan, aPtr, bPtr, output, biasPtr, workspace, workspaceLimit, state.Stream); err != nil {
			return err
		}
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		return state.Driver.MemcpyDtoH(driver.Bytes(gotBits), output)
	})
	var maxDiff float64
	diffCount := 0
	for i := range want {
		got := dtype.BF16ToFloat32(gotBits[i])
		d := math.Abs(float64(got - want[i]))
		if d > 0 {
			diffCount++
			if d > maxDiff {
				maxDiff = d
			}
		}
	}
	t.Logf("PlanBF16GeluBias: diffs=%d/%d maxAbs=%g", diffCount, len(want), maxDiff)
	if maxDiff > 1e-4 {
		t.Fatalf("PlanBF16GeluBias maxAbs=%g > 1e-4", maxDiff)
	}
}
