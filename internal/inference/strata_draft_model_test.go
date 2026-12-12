//go:build modeltest

package inference

import (
	"bufio"
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// strataDraftModel is Flash-Next's MTP file under a model root, the file Strata's tools/mtp_rt.py reads.
var strataDraftModel = filepath.Join("Qwen3.8-Flash-Next", "unsloth-UD-IQ4_XS", "Qwen3.8-Flash-Next-MTP-q2_0.gguf")

// TestStrataDraftPackIsStratas holds the round's draft pack to Strata's own: made from Flash-Next's MTP file, its dense
// tensors (dense.txt's names, kinds, shapes and offsets, and dense.bin's bytes) and its experts' blobs (experts.bin's
// bytes, every chunk as the pack's upload writes it) are the rt pack's that mtp_rt.py wrote from the same file.
func TestStrataDraftPackIsStratas(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	rt := filepath.Join(roots.References(), "strata", "mtp", "rt")
	path := roots.ResolveModelPath(strataDraftModel)
	requireFlashNext(t, path, filepath.Join(rt, "dense.txt"))
	file := testcheck.Must(gguf.Open(path))(t)
	t.Cleanup(func() { file.Close() })
	dense, tensors, err := strataDraftDense(file)
	testcheck.NoError(t, err)
	reference := testcheck.Must(os.ReadFile(filepath.Join(rt, "dense.bin")))(t)
	index := testcheck.Must(os.Open(filepath.Join(rt, "dense.txt")))(t)
	defer index.Close()
	lines := 0
	scanner := bufio.NewScanner(index)
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) != 6 {
			continue
		}
		lines++
		number := func(i int) uint64 {
			value, err := strconv.ParseUint(fields[i], 10, 64)
			if err != nil {
				t.Fatalf("dense.txt: %q", scanner.Text())
			}
			return value
		}
		name, kind, rows, cols, offset, size := fields[0], fields[1], number(2), number(3), number(4), number(5)
		ours, found := tensors[name]
		if !found {
			t.Errorf("%s is not in the pack", name)
			continue
		}
		if ours.kind != kind || ours.rows != rows || ours.cols != cols || ours.offset != offset || ours.bytes != size {
			t.Errorf("%s: %s %d %d at %d, %d bytes, where Strata's is %s %d %d at %d, %d bytes", name, ours.kind, ours.rows,
				ours.cols, ours.offset, ours.bytes, kind, rows, cols, offset, size)
			continue
		}
		if !bytes.Equal(dense[offset:offset+size], reference[offset:offset+size]) {
			t.Errorf("%s's bytes differ from dense.bin's", name)
		}
	}
	if lines != len(tensors) {
		t.Errorf("the pack holds %d dense tensors, dense.txt %d", len(tensors), lines)
	}
	read, count, err := strataDraftExpertRead(file)
	testcheck.NoError(t, err)
	experts := testcheck.Must(os.Open(filepath.Join(rt, "experts.bin")))(t)
	defer experts.Close()
	if size := testcheck.Must(experts.Stat())(t).Size(); uint64(size) != uint64(count)*strataDraftBlobBytes() {
		t.Errorf("the file holds %d experts, where experts.bin is %d bytes", count, size)
	}
	pack := &strataDraftPack{expertsBase: 1}
	want := make([]byte, strataDraftExpertChunk*strataDraftBlobBytes())
	write := func(_ context.Context, writes []executor.DeviceBytes) error {
		offset := uint64(writes[0].Pointer - pack.expertsBase)
		if _, err := experts.ReadAt(want[:len(writes[0].Data)], int64(offset)); err != nil {
			return err
		}
		if !bytes.Equal(writes[0].Data, want[:len(writes[0].Data)]) {
			t.Errorf("the blobs at experts.bin offset %d differ from experts.bin's", offset)
		}
		return nil
	}
	testcheck.NoError(t, pack.writeExperts(context.Background(), count, write, read))
}
