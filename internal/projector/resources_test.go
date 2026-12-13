package projector

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

func openImageProjectorAs[T Projector](path string, options OpenOptions) (T, error) {
	return OpenAs[T](context.Background(), path, options)
}

// testSession compiles the prompt session for a hermetic runner fixture.
func testSession(t *testing.T, source Projector) modelapi.ProjectorSession {
	t.Helper()
	return testcheck.Must(NewSession(source))(t)
}

func TestOpenProjectorResourceClosesFileOnBuildFailure(t *testing.T) {
	path := gguftest.TempGGUF(t, "projector.gguf", nil, []gguf.TensorData{
		f32Tensor("weight", []uint64{1}, []float32{1}),
	})
	want := errors.New("build failed")
	var captured *gguf.File
	result, err := openProjectorResource(t.Context(), path, nil, func(file *gguf.File) (*gguf.File, error) {
		captured = file
		return nil, want
	})
	if result != nil || !errors.Is(err, want) {
		t.Fatalf("result/error = %v/%v", result, err)
	}
	info, ok := captured.Tensor("weight")
	if !ok {
		t.Fatal("captured file lost tensor catalog")
	}
	if err := captured.ReadTensorData(info, make([]byte, info.Size)); err == nil {
		t.Fatal("failed build left GGUF handle open")
	}
}

func TestOpenProjectorResourceRejectsCanceledContextBeforeOpen(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	called := false
	_, err := openProjectorResource(ctx, "missing.gguf", nil, func(*gguf.File) (struct{}, error) {
		called = true
		return struct{}{}, nil
	})
	if !errors.Is(err, context.Canceled) || called {
		t.Fatalf("error/build = %v/%t", err, called)
	}
}
