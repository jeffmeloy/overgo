//go:build modeltest

package inference

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/testcheck"
)

// TestQwen4NGramTableReads reads Qwen4-35B-A3B's n-gram rows from the installed files and logs what they cost; where
// the model is not installed the check skips (requireFlashNext). It reads on the host only. The pinned recipe binds the folder,
// the spec read from the first shard is the fixture's, and the fixture's rows are the second shard's bytes at their
// offsets. Then, through the runner's reader (model.NGramCacheRows rows kept), it times decode steps of one token and a
// prefill, each first as read from the file (cold where the shard's pages were dropped before the run) and again from
// the reader's cache, a reader keeping none reading them from the page cache, and logs the process's resident memory
// before the reader, after it is made and after the reads.
func TestQwen4NGramTableReads(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	folder := roots.ResolveModelPath("Qwen4-35B-A3B")
	requireFlashNext(t, folder)
	var ref qwen4NGramReference
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("testdata/qwen4_ngram.json"))(t), &ref))
	recipe := testcheck.Must(model.OpenPinnedRecipe("Qwen4-35B-A3B", folder))(t)
	file := testcheck.Must(gguf.Open(recipe.Paths()[0]))(t)
	defer file.Close()
	spec := testcheck.Must(model.ReadSpec(file))(t)
	info, ok := file.Tensor("per_layer_token_embd.weight")
	if n := spec.NGram; !ok || info.Shard != recipe.TableShard() || n == nil || !slices.Equal(n.Multipliers, ref.Metadata.Multipliers) ||
		!slices.Equal(n.Offsets, ref.Metadata.Offsets) || !slices.Equal(n.VocabSizes, ref.Metadata.VocabSizes) || n.EOS != ref.Metadata.EOS {
		t.Fatalf("the files' table %+v and n-gram spec %+v are not the fixture's", info, spec.NGram)
	}
	for index, row := range ref.Rows {
		got := make([]byte, ref.Table.RowBytes)
		testcheck.NoError(t, file.ReadTensorRange(info, uint64(row)*ref.Table.RowBytes, got))
		if !bytes.Equal(got, ref.RowData[uint64(index)*ref.Table.RowBytes:uint64(index+1)*ref.Table.RowBytes]) {
			t.Fatalf("row %d of the file differs from the fixture's", row)
		}
	}

	random := rand.New(rand.NewPCG(uint64(spec.VocabularySize), uint64(len(ref.Rows))))
	tokens := func(count int) []uint32 {
		out := make([]uint32, count)
		for index := range out {
			out[index] = random.Uint32N(spec.VocabularySize)
		}
		return out
	}
	rowsOf := func(sequence []uint32) []uint32 {
		rows, _, err := spec.NGramRows(sequence, nil)
		testcheck.NoError(t, err)
		return rows
	}
	heads := len(spec.NGram.Offsets)
	// The sizes are the measurement's own, logged with it: 256 decode steps of one token, and one 4,096-token prefill.
	decode, prefill := rowsOf(tokens(256)), rowsOf(tokens(4096))
	before := residentBytes(t)
	reader := testcheck.Must(model.NewHostRows(file, info, model.NGramCacheRows))(t)
	defer reader.Close()
	made := residentBytes(t)
	timed := func(name string, reader *model.HostRows, rows []uint32, step int) {
		start := time.Now()
		for at := 0; at < len(rows); at += step {
			testcheck.Must(reader.Load(t.Context(), rows[at:min(at+step, len(rows))]))(t)
		}
		elapsed := time.Since(start)
		t.Logf("%s: %d rows in %d loads, %v, %.1f us a row, %.1f us a load", name, len(rows), (len(rows)+step-1)/step, elapsed,
			float64(elapsed.Microseconds())/float64(len(rows)), float64(elapsed.Microseconds())/float64((len(rows)+step-1)/step))
	}
	timed("decode from the file", reader, decode, heads)
	timed("decode from the reader's cache", reader, decode, heads)
	timed("prefill from the file", reader, prefill, len(prefill))
	timed("prefill from the reader's cache", reader, prefill, len(prefill))
	uncached := testcheck.Must(model.NewHostRows(file, info, 0))(t)
	defer uncached.Close()
	timed("decode from the page cache", uncached, decode, heads)
	timed("prefill from the page cache", uncached, prefill, len(prefill))
	t.Logf("resident memory: %d MiB before the reader, %d MiB once made, %d MiB after the reads; the cache keeps %d rows of %d bytes (%d MiB)",
		before>>20, made>>20, residentBytes(t)>>20, model.NGramCacheRows, ref.Table.RowBytes, model.NGramCacheRows*ref.Table.RowBytes>>20)
}

// residentBytes is the process's resident set as /proc/self/status gives it.
func residentBytes(t *testing.T) uint64 {
	t.Helper()
	for line := range strings.SplitSeq(string(testcheck.Must(os.ReadFile("/proc/self/status"))(t)), "\n") {
		if value, found := strings.CutPrefix(line, "VmRSS:"); found {
			var kib uint64
			testcheck.Must(fmt.Sscanf(strings.TrimSpace(value), "%d kB", &kib))(t)
			return kib << 10
		}
	}
	t.Fatal("no VmRSS in /proc/self/status")
	return 0
}
