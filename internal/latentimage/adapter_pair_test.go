package latentimage

import (
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestAdapterPairRoundTripPreservesProjection checks rank-major export against
// asymmetric PEFT tensors, including a non-unit alpha and a full-file identity.
func TestAdapterPairRoundTripPreservesProjection(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	src := filepath.Join(dir, "source.safetensors")
	a, b := "p.lora_A.weight", "p.lora_B.weight"
	testcheck.NoError(t, safetensors.Save(src, map[string][]float32{a: {1, 2, 3, 4, 5, 6}, b: {1, -1, 2, -2, 3, -3, 4, -4}, "p.alpha": {3}}, map[string][]int{a: {2, 3}, b: {4, 2}, "p.alpha": {1}}, nil))
	id, down, up, err := ReadAdapterPair(src, "p")
	testcheck.NoError(t, err)
	if id != testcheck.Must(artifact.IdentifyFile(artifact.KindFile, src))(t) || !reflect.DeepEqual(down, [][]float64{{1, 2, 3}, {4, 5, 6}}) || !reflect.DeepEqual(up, [][]float64{{1.5, 3, 4.5, 6}, {-1.5, -3, -4.5, -6}}) {
		t.Fatal("wrong adapter, scale or orientation", id, down, up)
	}
	path := filepath.Join(dir, "export.safetensors")
	testcheck.NoError(t, SaveAdapterPair(path, "p", down, up))
	got, x, y, err := ReadAdapterPair(path, "p")
	testcheck.NoError(t, err)
	if got == id || !reflect.DeepEqual(x, down) || !reflect.DeepEqual(y, up) {
		t.Fatal("reloaded patch changed", got, x, y)
	}
	if _, _, _, err := ReadAdapterPair(path, "other"); err == nil {
		t.Fatal("read wrong site")
	}
	if err := SaveAdapterPair(path, "p", down, up[:1]); err == nil {
		t.Fatal("accepted ragged factors")
	}
}
