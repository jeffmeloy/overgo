package latentimage

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/heldfile"
	"overgo/internal/processmeasure"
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

// TestWeightTrialRequiresTheSameControlGraphAndEveryPair checks that a depth
// comparison uses the full control stack with only the chosen rank changed.
func TestWeightTrialRequiresTheSameControlGraphAndEveryPair(t *testing.T) {
	t.Parallel()
	spec := denoiserSpec()
	base := &safetensors.Source{Tensors: map[string]safetensors.Tensor{}}
	for name, shape := range testcheck.Must(RotaryWeightShapes(spec))(t) {
		base.Tensors[name] = safetensors.Tensor{Name: name, DType: "BF16", Shape: shape}
	}
	const site = "text_embedder.blocks.0.proj"
	makeAdapter := func(rank, other, channels, bias int, extra string) *mediaAdapter {
		shapes := map[string][]int{
			"video_embedder.weight": {spec.Hidden, channels}, "video_embedder.bias": {bias},
			site + adapterAKey: {rank, spec.Hidden}, site + adapterBKey: {spec.Hidden, rank},
			"layers.0.proj.q" + adapterAKey: {other, spec.Hidden}, "layers.0.proj.q" + adapterBKey: {spec.Hidden, other},
		}
		if extra != "" {
			shapes[extra+adapterAKey] = []int{1, spec.InChannels}
			shapes[extra+adapterBKey] = []int{spec.Hidden, 1}
		}
		values := map[string][]float32{}
		for name, shape := range shapes {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values[name] = make([]float32, n)
		}
		return testcheck.Must(readMediaAdapter(writeAdapter(t, "control", values, shapes)))(t)
	}
	type trial interface {
		depthGraph(TransformerSpec, *safetensors.Source, string) (artifact.ID, int, error)
	}
	width := 3 * spec.InChannels
	parent, ok := any(makeAdapter(2, 2, width, spec.Hidden, "")).(trial)
	if !ok {
		t.Fatal("a readable adapter can contain unused control weights or a wrong depth width")
	}
	id, channels, err := parent.depthGraph(spec, base, site)
	testcheck.NoError(t, err)
	if id.Kind() != artifact.KindProfile || channels != 2*spec.InChannels {
		t.Fatal("wrong control graph", id, channels)
	}
	for _, other := range []int{2, 1} {
		next := any(makeAdapter(1, other, width, spec.Hidden, "")).(trial)
		got, n, err := next.depthGraph(spec, base, site)
		testcheck.NoError(t, err)
		if (id == got) != (other == 2) || n != channels {
			t.Fatal("ignored a different projection or compared the chosen rank", other, id, got, n)
		}
	}
	for _, bad := range []*mediaAdapter{
		makeAdapter(1, 2, spec.InChannels, spec.Hidden, ""),
		makeAdapter(1, 2, width-1, spec.Hidden, ""),
		makeAdapter(1, 2, width, spec.Hidden-1, ""),
		makeAdapter(1, 2, width, spec.Hidden, "unbound"),
		makeAdapter(1, 2, width, spec.Hidden, "video_embedder"),
	} {
		if _, _, err := any(bad).(trial).depthGraph(spec, base, site); err == nil {
			t.Fatal("admitted a missing or malformed control binding", bad)
		}
	}
	if _, _, err := parent.depthGraph(spec, base, "missing"); err == nil {
		t.Fatal("absent target")
	}
	delete(base.Tensors, site+".weight")
	if _, _, err := parent.depthGraph(spec, base, site); err == nil {
		t.Fatal("accepted an incomplete generator")
	}
}

// TestAdapterReadsRejectChangedSource changes a factor without changing the
// file size or modification time. Fresh opens see the new weights while the old reader refuses them.
func TestAdapterReadsRejectChangedSource(t *testing.T) {
	// ReadUse counts all reads by this process, including cached pages.
	root := t.TempDir()
	path := filepath.Join(root, "source.safetensors")
	down := make([]float64, 1<<16)
	down[len(down)-1] = 1
	testcheck.NoError(t, SaveAdapterPair(path, "p", [][]float64{down}, [][]float64{{3, 4}}))
	info := testcheck.Must(os.Stat(path))(t)
	own := testcheck.Must(heldfile.Session.Own(root))(t)
	defer func() { testcheck.NoError(t, own()) }()
	a := testcheck.Must(readMediaAdapter(path))(t)
	defer func() { testcheck.NoError(t, a.release()) }()
	read := func() uint64 {
		use, measured, err := processmeasure.ReadUse()
		testcheck.NoError(t, err)
		if !measured {
			t.Fatal("missing process read counter")
		}
		return use.ReadBytes
	}
	before := read()
	src := testcheck.Must(a.checkedSource())(t)
	testcheck.NoError(t, src.Close())
	if n := read() - before; n >= uint64(info.Size()) {
		t.Fatalf("reopened adapter read %d bytes for a %d-byte checkpoint", n, info.Size())
	}
	if heldfile.RefusesWriters {
		testcheck.NoError(t, own())
	}
	f := testcheck.Must(os.OpenFile(path, os.O_WRONLY, 0))(t)
	testcheck.Must(f.WriteAt([]byte{0, 0}, info.Size()-2))(t)
	testcheck.NoError(t, f.Close())
	testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	current := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t)
	if current.String() == a.content {
		t.Fatal("fixture did not modify the file")
	}
	fresh := testcheck.Must(adapterCatalog(path, a))(t)
	defer func() { testcheck.NoError(t, fresh.release()) }()
	if fresh.content != current.String() {
		t.Fatal("reused the old adapter catalog after a same-size overwrite")
	}
	id, _, _, err := ReadAdapterPair(path, "p")
	testcheck.NoError(t, err)
	if id != current {
		t.Errorf("modified factors identified as %s, want %s", id, current)
	}
	if _, err := a.bf16Tensor(a.lowRank["p"].up); err == nil {
		t.Error("merged factors from a changed source")
	}
}

// TestDepthReplacementPreservesFusedQKV packages an unfused refiner patch
// beside a scaled joint-block pair whose up tensor supplies three inputs.
func TestDepthReplacementPreservesFusedQKV(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "transformer/config.json", `{"_class_name":"MOSSImageTransformer","num_layers":2,"dim":16,"ffn_dim":32,"num_heads":2,"text_dim":8,"latent_channels":4,"freq_dim":8,"rope_base":10000}`)
	spec := testcheck.Must(ReadRotaryTransformer(root))(t)
	shapes := map[string][]int{}
	for name, shape := range testcheck.Must(RotaryWeightShapes(spec))(t) {
		for _, d := range shape {
			shapes[name] = append(shapes[name], int(d))
		}
	}
	save := func(name string, shapes map[string][]int) string {
		t.Helper()
		values := map[string][]float32{}
		for key, shape := range shapes {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values[key] = make([]float32, n)
			values[key][0] = 5
		}
		path := filepath.Join(root, name+".safetensors")
		testcheck.NoError(t, safetensors.Save(path, values, shapes, nil))
		return path
	}
	save("transformer/model", shapes)
	const site = "text_embedder.blocks.0.proj"
	const fused = adapterPrefix + "layers.0.proj.qkv"
	h := spec.Hidden
	shapes = map[string][]int{
		"video_embedder.weight": {h, 3 * spec.InChannels}, "video_embedder.bias": {h},
		site + adapterAKey: {2, h}, site + adapterBKey: {h, 2},
		fused + adapterDownKey: {2, h}, fused + adapterUpKey: {3 * h, 2}, fused + adapterAlpha: {1},
	}
	patch := filepath.Join(root, "patch.safetensors")
	testcheck.NoError(t, SaveAdapterPair(patch, site, [][]float64{make([]float64, h)}, [][]float64{make([]float64, h)}))
	export := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, patch))(t)
	replace := func() (DepthAdapter, error) {
		t.Helper()
		parent := save("parent", shapes)
		teacher := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, parent))(t)
		return ReplaceAdapterPair(root, parent, patch, site, filepath.Join(t.TempDir(), "package"), teacher, export)
	}
	got := testcheck.Must(replace())(t)
	if got.Unchanged != 5 || got.Channels != 2*spec.InChannels || !got.Graph.Valid() {
		t.Fatalf("incomplete fused replacement %+v", got)
	}
	shapes["unused"+adapterAlpha] = []int{1}
	if _, err := replace(); err == nil {
		t.Fatal("accepted orphan alpha")
	}
	delete(shapes, "unused"+adapterAlpha)
	shapes[fused+adapterUpKey] = []int{3 * (h - 1), 2}
	if _, err := replace(); err == nil {
		t.Fatal("accepted a fused third of the wrong shape")
	}
}
