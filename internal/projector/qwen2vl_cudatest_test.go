//go:build cudatest

package projector

import (
	"overgo/internal/gguftest"
	"testing"
)

func TestQwen2VLRunnerTinyFixtureCUDAMatchesCPU(t *testing.T) {
	path := gguftest.TempGGUF(t, "mmproj.gguf", tinyQwen2VLMetadata(), nonzeroTinyQwen2VLTensors())
	qwenImageVideoParityCase[*qwen2VLRunner](t, "Qwen2-VL", path)
}
