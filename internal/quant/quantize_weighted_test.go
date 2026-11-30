//go:build integration

package quant

import (
	"bytes"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"overgo/internal/cuda/dynlib"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

func TestQuantizeWeightedMatchesPinnedGGML(t *testing.T) {
	path := os.Getenv("OVERGO_GGML_BASE_ORACLE")
	if path == "" {
		testskip.NotApplicable(t, "set OVERGO_GGML_BASE_ORACLE to pinned ggml-base shared library")
	}
	library := testcheck.Must(dynlib.Open(path))(t)
	defer library.Close()
	initialize := testcheck.Must(library.Find("ggml_quantize_init"))(t)
	values := quantizeOracleValues(256)
	weights := make([]float32, len(values))
	for index := range weights {
		weights[index] = 0.25 + float32((index*29)%37)/11
	}
	for _, dataType := range []dtype.Type{dtype.IQ2XXS, dtype.IQ2XS, dtype.IQ1S, dtype.IQ1M} {
		t.Run(dataType.String(), func(t *testing.T) {
			if result := initialize.Call(uintptr(dataType)); result != 0 {
				t.Fatalf("ggml_quantize_init result = %d", result)
			}
			got := testcheck.Must(QuantizeWeighted(dataType, values, weights))(t)
			want := make([]byte, len(got))
			function := testcheck.Must(library.Find("quantize_" + dataType.String()))(t)
			written := function.Call(
				uintptr(unsafe.Pointer(&values[0])),
				uintptr(unsafe.Pointer(&want[0])),
				1,
				256,
				uintptr(unsafe.Pointer(&weights[0])),
			)
			runtime.KeepAlive(values)
			runtime.KeepAlive(weights)
			runtime.KeepAlive(want)
			if int(written) != len(want) {
				t.Fatalf("oracle bytes = %d, want %d", written, len(want))
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("weighted bytes differ\n got: %x\nwant: %x", got, want)
			}
			t.Logf("SHA256 %s", hashHex(got))
		})
	}
}
