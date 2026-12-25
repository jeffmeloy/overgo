package latentimage

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestAMediaAdapterReadsItsThreeFormats holds the adapter reader (media-lora/unmerged) to the three formats the MOSS
// Ultra workflow's adapters use: a kohya pair with its alpha, scaled by alpha over its rank, under ComfyUI's
// diffusion_model. prefix; a PEFT pair, scaled by 1, with no alpha; a joint block's fused qkv pair, read as the graph's
// q, k and v, each a third of the up rows, its third's payload those rows, while a text embedder's fused qkv, which the
// graph reads fused, stays one; the full differences of a norm's weight and a bias; and a weight and bias named
// plainly, replaced outright at the file's shape. A tensor no format names, a pair missing a half, a full difference of
// a matrix, which no projection applies (SQA-440), and a file of no patch are refused.
func TestAMediaAdapterReadsItsThreeFormats(t *testing.T) {
	t.Parallel()
	up := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	path := writeAdapter(t, "formats", map[string][]float32{
		"diffusion_model.layers.0.proj.q.lora_down.weight":   make([]float32, 8),
		"diffusion_model.layers.0.proj.q.lora_up.weight":     make([]float32, 6),
		"diffusion_model.layers.0.proj.q.alpha":              {4},
		"layers.0.proj.o.lora_A.weight":                      make([]float32, 8),
		"layers.0.proj.o.lora_B.weight":                      make([]float32, 8),
		"diffusion_model.layers.1.proj.qkv.lora_down.weight": make([]float32, 8),
		"diffusion_model.layers.1.proj.qkv.lora_up.weight":   up,
		"text_embedder.blocks.0.qkv.lora_A.weight":           make([]float32, 8),
		"text_embedder.blocks.0.qkv.lora_B.weight":           make([]float32, 12),
		"diffusion_model.layers.0.norm1.diff":                make([]float32, 4),
		"diffusion_model.text_embedder.proj.diff_b":          make([]float32, 4),
	}, map[string][]int{
		"diffusion_model.layers.0.proj.q.lora_down.weight":   {2, 4},
		"diffusion_model.layers.0.proj.q.lora_up.weight":     {3, 2},
		"diffusion_model.layers.0.proj.q.alpha":              {},
		"layers.0.proj.o.lora_A.weight":                      {2, 4},
		"layers.0.proj.o.lora_B.weight":                      {4, 2},
		"diffusion_model.layers.1.proj.qkv.lora_down.weight": {2, 4},
		"diffusion_model.layers.1.proj.qkv.lora_up.weight":   {6, 2},
		"text_embedder.blocks.0.qkv.lora_A.weight":           {2, 4},
		"text_embedder.blocks.0.qkv.lora_B.weight":           {6, 2},
		"diffusion_model.layers.0.norm1.diff":                {4},
		"diffusion_model.text_embedder.proj.diff_b":          {4},
	})
	adapter := testcheck.Must(adapterCatalog(path, nil))(t)
	if q := adapter.lowRank["layers.0.proj.q"]; q.scale != 2 || q.rank != 2 || q.in != 4 || q.out != 3 || q.split {
		t.Errorf("the kohya pair reads %+v; want rank 2, scale alpha 4 over rank 2, 4 in and 3 out", q)
	}
	if o := adapter.lowRank["layers.0.proj.o"]; o.scale != 1 || o.rank != 2 || o.out != 4 {
		t.Errorf("the PEFT pair reads %+v; want rank 2, scale 1 and 4 out", o)
	}
	for index, projection := range []string{"q", "k", "v"} {
		third := adapter.lowRank["layers.1.proj."+projection]
		if !third.split || third.rows != 2 || third.from != uint64(2*index) || third.down != "diffusion_model.layers.1.proj.qkv.lora_down.weight" {
			t.Errorf("the fused qkv's %s reads %+v; want rows %d and %d of its up tensor beside its down", projection, third, 2*index, 2*index+1)
		}
	}
	if _, fused := adapter.lowRank["layers.1.proj.qkv"]; fused {
		t.Error("a joint block's fused qkv pair stayed fused, where the graph reads q, k and v apart")
	}
	if embedder := adapter.lowRank["text_embedder.blocks.0.qkv"]; embedder.split || embedder.out != 6 {
		t.Errorf("the text embedder's fused qkv reads %+v; want it whole, as the graph reads it", embedder)
	}
	if adapter.diffs["layers.0.norm1.weight"] != "diffusion_model.layers.0.norm1.diff" || adapter.diffs["text_embedder.proj.bias"] != "diffusion_model.text_embedder.proj.diff_b" {
		t.Errorf("the full differences read %v", adapter.diffs)
	}
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer source.Close()
	third := adapter.lowRank["layers.1.proj.k"]
	node := tensor.NewBuilder().Input(third.upInputName(), dtype.F32, tensor.MustShape(third.rank, third.rows))
	payload := testcheck.Must(testcheck.Must(new(weightBuffer).adapterPayload(source, node))(t)())(t)
	got := make([]float32, len(payload)/4)
	for index := range got {
		got[index] = math.Float32frombits(binary.LittleEndian.Uint32(payload[4*index:]))
	}
	if !slices.Equal(got, up[4:8]) {
		t.Errorf("the fused qkv's k third binds %v; want its up rows 2 and 3, %v", got, up[4:8])
	}

	for name, refused := range map[string]struct {
		tensors map[string][]float32
		shapes  map[string][]int
		says    string
	}{
		"a tensor of no form": {map[string][]float32{"video_embedder.scale": make([]float32, 4)}, map[string][]int{"video_embedder.scale": {2, 2}}, "no patch this reader applies"},
		"a half pair":         {map[string][]float32{"layers.0.proj.q.lora_A.weight": make([]float32, 4)}, map[string][]int{"layers.0.proj.q.lora_A.weight": {2, 2}}, "no up half"},
		"a matrix difference": {map[string][]float32{"diffusion_model.layers.0.proj.o.diff": make([]float32, 4)}, map[string][]int{"diffusion_model.layers.0.proj.o.diff": {2, 2}}, "which no projection applies"},
	} {
		if _, err := adapterCatalog(writeAdapter(t, strings.ReplaceAll(name, " ", "-"), refused.tensors, refused.shapes), nil); err == nil || !strings.Contains(err.Error(), refused.says) {
			t.Errorf("an adapter with %s read with %v; want a refusal saying %q", name, err, refused.says)
		}
	}
	// A weight or bias named plainly is replaced outright, as ComfyUI sets it, at the file's own shape, which may be
	// wider than the model's (moss-control's video_embedder, moss-ultra-sections/depth-control).
	replacing := testcheck.Must(adapterCatalog(writeAdapter(t, "replacing", map[string][]float32{
		"video_embedder.weight": make([]float32, 6), "video_embedder.bias": make([]float32, 2),
	}, map[string][]int{"video_embedder.weight": {2, 3}, "video_embedder.bias": {2}}), nil))(t)
	if weight := replacing.replaced["video_embedder.weight"]; weight.tensor != "video_embedder.weight" || !slices.Equal(weight.shape, []uint64{2, 3}) ||
		replacing.replaced["video_embedder.bias"].tensor != "video_embedder.bias" {
		t.Errorf("an adapter replacing the embedder reads %+v; want its weight at [2 3] and its bias", replacing.replaced)
	}
}

// writeAdapter writes an adapter file of the tensors under a test's directory.
func writeAdapter(t *testing.T, name string, tensors map[string][]float32, shapes map[string][]int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name+".safetensors")
	testcheck.NoError(t, safetensors.Save(path, tensors, shapes, nil))
	return path
}

// TestAnAbsentAdapterProbedIsNoted holds the lookup of a model's adapter to noting the file it asks for as a read of
// the data root, there or not (SQA-925): a covered run refused for an absent adapter had noted nothing, so the
// adapter's coming later left its credit carried.
func TestAnAbsentAdapterProbedIsNoted(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	if _, err := modelAdapter(filepath.Join(base, "models", "moss"), "style", nil); err == nil {
		t.Fatal("an absent adapter was read")
	}
	if noted, want := testcheck.Must(dataroot.ReadNotes(notes, base))(t), "models/moss/adapters/style.safetensors"; !slices.Contains(noted, want) {
		t.Errorf("the probe of the absent %s is not noted; the notes are %q", want, noted)
	}
}

// TestAdapterReadsRejectChangedSource changes a factor without changing the
// file size or modification time. Fresh opens see the new weights while the old reader refuses them.
func TestAdapterReadsRejectChangedSource(t *testing.T) {
	// ReadUse counts all reads by this process, including cached pages.
	root := t.TempDir()
	path := filepath.Join(root, "source.safetensors")
	down := make([]float32, 1<<16)
	down[len(down)-1] = 1
	const a1, b1 = "p" + adapterAKey, "p" + adapterBKey
	testcheck.NoError(t, safetensors.SaveTyped(path, map[string][]float32{a1: down, b1: {3, 4}}, map[string][]int{a1: {1, len(down)}, b1: {2, 1}},
		map[string]string{a1: "BF16", b1: "BF16"}, nil))
	info := testcheck.Must(os.Stat(path))(t)
	own := testcheck.Must(heldfile.Session.Own(root))(t)
	defer func() { testcheck.NoError(t, own()) }()
	a := testcheck.Must(adapterCatalog(path, nil))(t)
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
	if _, err := a.bf16Tensor(a.lowRank["p"].up); err == nil {
		t.Error("merged factors from a changed source")
	}
}
