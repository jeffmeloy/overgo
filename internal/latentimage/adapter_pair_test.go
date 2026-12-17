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

// TestAdapterReplacementPreservesEveryOtherTensorAndScale checks that the
// exported pair replaces a teacher projection rather than adding to it.
func TestAdapterReplacementPreservesEveryOtherTensorAndScale(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	parent := filepath.Join(dir, "teacher.safetensors")
	values := map[string][]float32{
		"p.lora_A.weight": {1, 2, 3, 4, 5, 6}, "p.lora_B.weight": {1, -1, 2, -2}, "p.alpha": {3},
		"q.lora_A.weight": {4, 5, 6}, "q.lora_B.weight": {3, 2}, "q.alpha": {2},
		"video_embedder.weight": {1, 2, 3, 4, 5, 6, 7, 8},
	}
	shapes := map[string][]int{
		"p.lora_A.weight": {2, 3}, "p.lora_B.weight": {2, 2}, "p.alpha": {1},
		"q.lora_A.weight": {1, 3}, "q.lora_B.weight": {2, 1}, "q.alpha": {1},
		"video_embedder.weight": {2, 4},
	}
	testcheck.NoError(t, safetensors.Save(parent, values, shapes, map[string]string{"rank": "2", "alpha": "3", "control_channels": "depth"}))
	before := testcheck.Must(readMediaAdapter(parent))(t)
	patch := filepath.Join(dir, "patch.safetensors")
	down, up := [][]float64{{1, 2, 3}}, [][]float64{{-4, 5}}
	testcheck.NoError(t, SaveAdapterPair(patch, "p", down, up))
	edit := testcheck.Must(readMediaAdapter(patch))(t)
	type assembler interface {
		replacePair(*mediaAdapter, string, string) (artifact.ID, int, error)
	}
	replace, ok := any(before).(assembler)
	if !ok {
		t.Fatal("only a single-site patch can be exported, losing the control embedder")
	}
	out := filepath.Join(dir, "package")
	id, kept, err := replace.replacePair(edit, "p", out)
	testcheck.NoError(t, err)
	path := filepath.Join(out, filepath.Base(parent))
	loaded, x, y, err := ReadAdapterPair(path, "p")
	testcheck.NoError(t, err)
	if id != loaded || kept != 4 || !reflect.DeepEqual(x, down) || !reflect.DeepEqual(y, up) {
		t.Fatal("replacement lost or rescaled", id, loaded, kept, x, y)
	}
	_, _, other, err := ReadAdapterPair(path, "q")
	testcheck.NoError(t, err)
	if !reflect.DeepEqual(other, [][]float64{{6, 4}}) {
		t.Fatal("changed adjacent scale", other)
	}
	f := testcheck.Must(safetensors.OpenFile(path))(t)
	defer func() { testcheck.NoError(t, f.Close()) }()
	if len(f.Tensors) != 6 || !reflect.DeepEqual(testcheck.Must(safetensors.ReadF32(f.Tensors["video_embedder.weight"]))(t), values["video_embedder.weight"]) ||
		!reflect.DeepEqual(f.Metadata[filepath.Base(path)], map[string]string{"control_channels": "depth"}) {
		t.Fatal("lost control or advertised stale uniform rank", f.Metadata)
	}
	again, n, err := replace.replacePair(edit, "p", filepath.Join(dir, "repeat"))
	testcheck.NoError(t, err)
	if again != id || n != kept {
		t.Fatal("unstable assembly")
	}
	for _, bad := range []struct {
		patch *mediaAdapter
		site  string
	}{{before, "p"}, {edit, "q"}, {edit, "missing"}} {
		if _, _, err := replace.replacePair(bad.patch, bad.site, filepath.Join(dir, "refused")); err == nil {
			t.Fatal("accepted incompatible replacement", bad)
		}
	}
	testcheck.NoError(t, SaveAdapterPair(patch, "p", [][]float64{{1, 2}}, up))
	wrong := testcheck.Must(readMediaAdapter(patch))(t)
	for _, bad := range []*mediaAdapter{edit, wrong} {
		if _, _, err := replace.replacePair(bad, "p", filepath.Join(dir, "wrong")); err == nil {
			t.Fatal("accepted changed bytes or dimensions")
		}
	}
	if testcheck.Must(fileContent(parent))(t) != before.content {
		t.Fatal("wrote the original")
	}
}
