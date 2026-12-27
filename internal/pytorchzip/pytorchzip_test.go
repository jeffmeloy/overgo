package pytorchzip

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/heldfile"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// pickleWriter builds a minimal torch state_dict pickle stream by hand.
type pickleWriter struct{ buf bytes.Buffer }

func (w *pickleWriter) op(b byte)    { w.buf.WriteByte(b) }
func (w *pickleWriter) raw(b []byte) { w.buf.Write(b) }
func (w *pickleWriter) str(s string) { w.op('X'); w.u32(uint32(len(s))); w.buf.WriteString(s) }
func (w *pickleWriter) global(m, n string) {
	w.op('c')
	w.buf.WriteString(m + "\n" + n + "\n")
}
func (w *pickleWriter) u32(v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	w.raw(b[:])
}
func (w *pickleWriter) int32v(v int32) { w.op('J'); w.u32(uint32(v)) }

// tensorEntry appends one named _rebuild_tensor_v2 REDUCE + dict pair items
// (caller wraps with MARK ... SETITEMS).
func (w *pickleWriter) tensorEntry(name, storageClass, storageKey string, storageSize, offset int64, shape, stride []int64) {
	w.str(name)
	w.global("torch._utils", "_rebuild_tensor_v2")
	w.op('(') // args
	// persistent id tuple: ("storage", Global, key, location, size)
	w.op('(')
	w.str("storage")
	w.global("torch", storageClass)
	w.str(storageKey)
	w.str("cpu")
	w.int32v(int32(storageSize))
	w.op('t')
	w.op('Q')
	w.int32v(int32(offset))
	w.op('(')
	for _, d := range shape {
		w.int32v(int32(d))
	}
	w.op('t')
	w.op('(')
	for _, s := range stride {
		w.int32v(int32(s))
	}
	w.op('t')
	w.op(0x89) // requires_grad = False
	w.op(')')  // backward hooks
	w.op('t')
	w.op('R')
}

func syntheticCheckpoint(t *testing.T, values []float32) (string, []byte) {
	t.Helper()
	var w pickleWriter
	w.op(0x80)
	w.op(2) // PROTO 2
	w.op('}')
	w.op('q')
	w.op(0)
	w.op('(')
	w.tensorEntry("w", "BFloat16Storage", "0", int64(len(values)), 0, []int64{2, 3}, []int64{3, 1})
	w.str("enabled")
	w.op(0x88) // NEWTRUE
	w.op('u')
	w.op('.')
	body := make([]byte, len(values)*2)
	for i, v := range values {
		binary.LittleEndian.PutUint16(body[i*2:], dtype.Float32ToBF16(v))
	}
	var archive bytes.Buffer
	zw := zip.NewWriter(&archive)
	pkl := testcheck.Must(zw.CreateHeader(&zip.FileHeader{Name: "archive/data.pkl", Method: zip.Deflate}))(t)
	if _, err := pkl.Write(w.buf.Bytes()); err != nil {
		t.Fatal(err)
	}
	storage := testcheck.Must(zw.CreateHeader(&zip.FileHeader{Name: "archive/data/0", Method: zip.Store}))(t)
	if _, err := storage.Write(body); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, zw.Close())
	path := filepath.Join(t.TempDir(), "synthetic.pth")
	testcheck.NoError(t, os.WriteFile(path, archive.Bytes(), 0o644))
	return path, w.buf.Bytes()
}

func TestSyntheticCheckpointRoundTrip(t *testing.T) {
	values := []float32{-2.5, 0, 1.25, 255, -0.375, 8}
	path, pickle := syntheticCheckpoint(t, values)
	catalog := testcheck.Must(ReadCatalog(path))(t)
	metas := catalog.Tensors
	if len(metas) != 1 || metas[0].Name != "w" || metas[0].DType != "BFloat16Storage" || metas[0].Numel != 6 {
		t.Fatalf("metas=%+v", metas)
	}
	if enabled, ok := catalog.Scalars["enabled"].(bool); !ok || !enabled {
		t.Fatalf("scalars=%v", catalog.Scalars)
	}
	bindings := testcheck.Must(CompileBindings(metas, []string{"w"}))(t)
	reader := testcheck.Must(Open(path))(t)
	defer reader.Close()
	got := testcheck.Must(reader.ReadBinding(bindings[0]))(t)
	for i, want := range values {
		if got[i] != want { // all values BF16-exact by construction
			t.Fatalf("value[%d]=%g want %g", i, got[i], want)
		}
	}
	// As stored: the same values unwidened, into the caller's storage when it
	// is long enough.
	kept := make([]uint16, len(values)+1)
	stored := testcheck.Must(reader.ReadBF16(bindings[0], kept))(t)
	if len(stored) != len(values) || &stored[0] != &kept[0] {
		t.Fatalf("%d stored values in storage of the reader's own, want %d in the caller's", len(stored), len(values))
	}
	for i, want := range values {
		if stored[i] != dtype.Float32ToBF16(want) {
			t.Fatalf("stored[%d]=%#04x want %#04x", i, stored[i], dtype.Float32ToBF16(want))
		}
	}
	rows := testcheck.Must(reader.ReadTensorRows(bindings[0], []int{1, 0}, 3))(t)
	wantRows := []float32{255, -0.375, 8, -2.5, 0, 1.25}
	for i, want := range wantRows {
		if rows[i] != want {
			t.Fatalf("row value[%d]=%g want %g", i, rows[i], want)
		}
	}
	// Truncated pickle must refuse, not panic.
	for cut := 1; cut < len(pickle); cut += 7 {
		if _, err := ParseCatalog(pickle[:cut]); err == nil {
			t.Fatalf("truncated pickle at %d parsed without error", cut)
		}
	}
	// A root tensor has no key. A dictionary with an empty key must
	// still fail, even when there is only one member.
	standalone := filepath.Join(t.TempDir(), "root.pt")
	testcheck.NoError(t, os.WriteFile(standalone, testutil.TorchTensor(t, "", "\x00\x00\x80\x3f"), 0600))
	root := testcheck.Must(ReadCatalog(standalone))(t)
	single := testcheck.Must(CompileBindings(root.Tensors, []string{"tensor"}))(t)
	r := testcheck.Must(Open(standalone))(t)
	defer r.Close()
	if sample := testcheck.Must(r.ReadBinding(single[0]))(t); len(sample) != 1 || sample[0] != 1 {
		t.Fatalf("standalone value %v", sample)
	}
	var empty pickleWriter
	empty.raw([]byte{0x80, 2, '}'})
	empty.tensorEntry("", Float32StorageClass(), "0", 1, 0, []int64{1}, []int64{1})
	empty.raw([]byte{'s', '.'})
	if _, err := ParseCatalog(empty.buf.Bytes()); err == nil {
		t.Fatal("accepted an unnamed dictionary member")
	}
}

// TestRecordNamesWhatAnArchiveRecords binds archive identity to full bytes
// through heldfile.Set: identical values name the same identity, changed
// payload bytes under the same file size name another identity, and a
// non-archive file is refused by ReadCatalog.
func TestRecordNamesWhatAnArchiveRecords(t *testing.T) {
	values := []float32{-2.5, 0, 1.25, 255, -0.375, 8}
	held := &heldfile.Set{}
	record := func(path string) string {
		t.Helper()
		return testcheck.Must(held.Identity(path))(t).String()
	}
	first, _ := syntheticCheckpoint(t, values)
	again, _ := syntheticCheckpoint(t, values)
	other, _ := syntheticCheckpoint(t, []float32{-2.5, 0, 1.25, 255, -0.375, 4})
	raw := testcheck.Must(os.ReadFile(first))(t)
	if info, err := os.Stat(other); err != nil || info.Size() != int64(len(raw)) {
		t.Fatalf("the checkpoint of another value is not the length of the first: %v", err)
	}
	if record(again) != record(first) || record(other) == record(first) {
		t.Fatalf("same=%t other=%t", record(again) == record(first), record(other) == record(first))
	}

	// Mutate the last stored value in place while keeping file length and ZIP directory identical.
	stored := make([]byte, 2)
	binary.LittleEndian.PutUint16(stored, dtype.Float32ToBF16(8))
	at := bytes.Index(raw, stored)
	if at < 0 || bytes.Count(raw, stored) != 1 {
		t.Fatalf("the stored value lies %d times in the file, want once", bytes.Count(raw, stored))
	}
	binary.LittleEndian.PutUint16(raw[at:], dtype.Float32ToBF16(4))
	testcheck.NoError(t, os.WriteFile(first, raw, 0o644))
	catalog := testcheck.Must(ReadCatalog(first))(t)
	bindings := testcheck.Must(CompileBindings(catalog.Tensors, []string{"w"}))(t)
	reader := testcheck.Must(Open(first))(t)
	defer reader.Close()
	got := testcheck.Must(reader.ReadBinding(bindings[0]))(t)
	if record(first) == record(again) || got[len(got)-1] != 4 {
		t.Fatalf("in-place mutation: moved=%t read=%g; want moved and 4", record(first) != record(again), got[len(got)-1])
	}

	plain := filepath.Join(t.TempDir(), "plain.pth")
	testcheck.NoError(t, os.WriteFile(plain, []byte("no archive"), 0o644))
	if _, err := ReadCatalog(plain); err == nil {
		t.Fatal("a file that is no archive was admitted by ReadCatalog")
	}
}

func TestCompressedStorageRefused(t *testing.T) {
	values := []float32{1, 2, 3, 4, 5, 6}
	path, _ := syntheticCheckpoint(t, values)
	raw := testcheck.Must(os.ReadFile(path))(t)
	// Rebuild with a DEFLATED storage entry: reader must refuse (offset reads
	// require stored bodies).
	var archive bytes.Buffer
	zr := testcheck.Must(zip.NewReader(bytes.NewReader(raw), int64(len(raw))))(t)
	zw := zip.NewWriter(&archive)
	for _, f := range zr.File {
		rc := testcheck.Must(f.Open())(t)
		dst := testcheck.Must(zw.CreateHeader(&zip.FileHeader{Name: f.Name, Method: zip.Deflate}))(t)
		if _, err := io.Copy(dst, rc); err != nil {
			t.Fatal(err)
		}
		rc.Close()
	}
	testcheck.NoError(t, zw.Close())
	compressed := filepath.Join(t.TempDir(), "compressed.pth")
	testcheck.NoError(t, os.WriteFile(compressed, archive.Bytes(), 0o644))
	if _, err := Open(compressed); err == nil || !strings.Contains(err.Error(), "compressed") {
		t.Fatalf("compressed storage accepted: %v", err)
	}
}
