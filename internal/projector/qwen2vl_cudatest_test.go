//go:build cudatest

package projector

import (
	"overgo/internal/testutil"
	"testing"
)

func TestQwen2VLRunnerTinyFixtureCUDAMatchesCPU(t *testing.T) {
	path := testutil.TempGGUF(t, "mmproj.gguf", tinyQwen2VLMetadata(), nonzeroTinyQwen2VLTensors())
	qwenImageVideoParityCase[*qwen2VLRunner](t, "Qwen2-VL", path)
}
