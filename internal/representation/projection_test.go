package representation

import (
	"reflect"
	"testing"

	"overgo/internal/testcheck"
)

func TestProjectPaddedF32BroadcastsProjectedZeroRow(t *testing.T) {
	projection := testcheck.Must(CompileTwoLayerProjectionF32(1, []float32{2}, []float32{0}, []float32{1}, []float32{3}))(t)
	got := testcheck.Must(ProjectPaddedF32([]float32{1}, 1, 3, projection, false))(t)
	if got[1] != got[2] || reflect.DeepEqual(got, []float32{0, 0, 0}) {
		t.Fatalf("projection = %v", got)
	}
}

func TestCompileTwoLayerProjectionF32RejectsGeometryMismatch(t *testing.T) {
	if _, err := CompileTwoLayerProjectionF32(2, []float32{1, 2}, []float32{1, 2}, []float32{1}, []float32{1}); err == nil {
		t.Fatal("expected projection geometry error")
	}
}

// TestCenteredProjectionPreservesCancellation checks that two large
// opposing products leave the small middle term and the target bias.
func TestCenteredProjectionPreservesCancellation(t *testing.T) {
	t.Parallel()
	p := CenteredProjection{Source: []float32{0, 1, 0}, Target: []float32{3}, Weight: []float32{4096, 1, -4096}}
	got := testcheck.Must(p.Project([]float32{4096, 2, 4096, 4096, 1, 4096}))(t)
	if !reflect.DeepEqual(got, []float32{4, 3}) {
		t.Fatalf("centered projection %v lost the unit contribution", got)
	}
}
