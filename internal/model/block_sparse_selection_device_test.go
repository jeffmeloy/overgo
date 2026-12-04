//go:build cudatest

package model_test

import (
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestFlashNextSparseAttentionCUDA(t *testing.T) {
	runFlashNextCUDA(t, model.RunFlashNextSparseAttention)
}

func TestFlashNextNGramCUDA(t *testing.T) {
	runFlashNextCUDA(t, model.RunFlashNextNGram)
}

func TestBlockSelectionChunksCUDA(t *testing.T) {
	runFlashNextCUDA(t, model.RunBlockSelectionChunks)
}

func runFlashNextCUDA(t *testing.T, check func(*testing.T, func([]*tensor.Tensor, map[*tensor.Tensor]reference.Value) (map[*tensor.Tensor]reference.Value, error))) {
	t.Helper()
	device := testcheck.Must(executor.New(0))(t)
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Error(err)
		}
	})
	check(t, func(outputs []*tensor.Tensor, feeds map[*tensor.Tensor]reference.Value) (map[*tensor.Tensor]reference.Value, error) {
		program, err := tensor.CompileProgram(outputs...)
		if err != nil {
			return nil, err
		}
		compiled, err := executor.CompileProgram(program)
		if err != nil {
			return nil, err
		}
		return device.ExecuteCompiled(t.Context(), compiled, feeds, nil)
	})
}
