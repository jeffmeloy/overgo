package inference

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// qwen4NGramReference is the recorded Qwen4-35B-A3B n-gram reference (testdata/qwen4_ngram.json): the hashing of
// huggingface/transformers' modeling_qwen4_exp.py at e0eb2810 run on the model's config.json, and the rows it selects
// read from the second Q8_0 shard and dequantized by gguf-py (internal/inference/testdata/record_qwen4_ngram.py). It holds what
// the upstream code derives from the config, the GGUF's own n-gram metadata, the table's shard header and place, two
// colliding contexts, the shard's edge rows, every row read with its bytes, and the cases, each a step's past history,
// tokens, per-head rows, next history and the SHA-256 of its rows' float32 values.
type qwen4NGramReference struct {
	Provenance struct {
		Recorder        string `json:"recorder"`
		RecoveredSHA256 string `json:"recovered_recorder_sha256"`
		Revision        string `json:"revision"`
	} `json:"provenance"`
	Upstream struct {
		LayerIndex  uint32   `json:"layer_index"`
		Multipliers []uint64 `json:"multipliers"`
		Offsets     []uint64 `json:"offsets"`
		VocabSizes  []uint64 `json:"vocab_sizes"`
		PaddedRows  uint64   `json:"padded_rows"`
		RowWidth    uint64   `json:"row_width"`
		Seed        uint64   `json:"seed"`
	} `json:"upstream"`
	Metadata struct {
		Layers        []uint32 `json:"ple.layers"`
		Size          uint32   `json:"ple.ngram_size"`
		HeadsPerOrder uint32   `json:"ple.heads_per_ngram"`
		ConvKernel    uint32   `json:"ple.conv_kernel"`
		EOS           uint32   `json:"ple.eos_token_id"`
		ImageToken    uint32   `json:"ple.image_token_id"`
		RowWidth      uint32   `json:"embedding_length_per_layer_input"`
		Multipliers   []uint64 `json:"ple.layer_multipliers"`
		Offsets       []uint64 `json:"ple.head_offsets"`
		VocabSizes    []uint64 `json:"ple.head_vocab_sizes"`
		Width         uint32   `json:"embedding_length"`
		Blocks        uint32   `json:"block_count"`
		Vocabulary    uint32   `json:"vocabulary"`
	} `json:"metadata"`
	Table struct {
		Shard      uint16 `json:"shard"`
		Path       string `json:"path"`
		Bytes      int64  `json:"bytes"`
		Header     string `json:"header"`
		DataOffset uint64 `json:"data_offset"`
		Rows       uint64 `json:"rows"`
		Width      uint64 `json:"width"`
		RowBytes   uint64 `json:"row_bytes"`
	} `json:"table"`
	Collisions []struct {
		Contexts [][]uint32 `json:"contexts"`
		Head     int        `json:"head"`
		Row      uint32     `json:"row"`
	} `json:"collisions"`
	Edges struct {
		Rows      []uint32 `json:"rows"`
		Embedding string   `json:"embedding_sha256"`
	} `json:"edges"`
	Rows    []uint32 `json:"rows"`
	RowData []byte   `json:"row_data"`
	Cases   []struct {
		Name      string     `json:"name"`
		Start     int        `json:"start"`
		Past      []uint32   `json:"past"`
		Tokens    []uint32   `json:"tokens"`
		Rows      [][]uint32 `json:"rows"`
		History   []uint32   `json:"history"`
		Embedding string     `json:"embedding_sha256"`
	} `json:"cases"`
}

// TestQwen4NGramRowsAndHistoryMatchReference holds Qwen4-35B-A3B's n-gram path, Flash-Next's own (model.Spec.NGramRows,
// the runner's row reader and history feed), to the upstream reference recorded from the real files:
//   - the GGUF's ple metadata is what the upstream code derives from config.json: the multipliers from its seed, the
//     prime head sizes and their offsets, the table's padded row count and the layer (ple_layer_ids is one-indexed);
//   - each step's per-head rows and next history equal upstream's for the whole sequence, for it in chunks (a chunk
//     shorter than the history, decode steps of one token) each continuing from the history the one before left, and
//     after a rollback to fewer tokens; the sequence crosses a turn's end and repeated ends, an image's tokens, token 0
//     and the vocabulary's last;
//   - the rows the runner feeds are upstream's rows of the table in the second shard, read at their offsets there, and
//     two contexts that collide in a head read the same row;
//   - the shard's edge rows read as recorded, its first, the first head's last and the second's first, the last a head
//     addresses and the last padding row, and a row past the table is refused, as is a history of another length or
//     outside the vocabulary;
//   - the rows are those of the shard the open bound: a file of other rows renamed over its path after the open is
//     not read.
//
// The shards are laid out from the fixture at the real sizes, the second with its recorded header and the recorded
// rows at their offsets, the first a stand-in of the second's tensor count.
func TestQwen4NGramRowsAndHistoryMatchReference(t *testing.T) {
	var ref qwen4NGramReference
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("testdata/qwen4_ngram.json"))(t), &ref))
	if ref.Provenance.Recorder != "internal/inference/testdata/record_qwen4_ngram.py" || ref.Provenance.Revision != "e0eb2810ac1b2caf6d082f247d8d37162ecf67a0" {
		t.Fatalf("unexpected Qwen4 provenance %+v", ref.Provenance)
	}
	source := testcheck.Must(os.ReadFile(filepath.Join("../..", ref.Provenance.Recorder)))(t)
	if fmt.Sprintf("%x", sha256.Sum256(source)) != ref.Provenance.RecoveredSHA256 {
		t.Fatal("the recovered Qwen4 recorder differs from its cited bytes")
	}
	up, meta := ref.Upstream, ref.Metadata
	if !slices.Equal(up.Multipliers, meta.Multipliers) || !slices.Equal(up.Offsets, meta.Offsets) || !slices.Equal(up.VocabSizes, meta.VocabSizes) ||
		len(meta.Layers) != 1 || up.LayerIndex != meta.Layers[0] || up.PaddedRows != ref.Table.Rows || up.RowWidth != uint64(meta.RowWidth) || up.RowWidth != ref.Table.Width {
		t.Fatalf("the GGUF's n-gram metadata %+v differs from what upstream derives: %+v", meta, up)
	}

	// The n-gram fields are the recorded file's; the blocks up to the n-gram layer stand in with one key head of one
	// stream, as the decode-session fixture's do, the plan binding the profile the rows are cut by.
	blocks := meta.Layers[0] + 1
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen4exp", BlockCount: blocks, ContextLength: meta.Size, EmbeddingLength: meta.Width, VocabularySize: meta.Vocabulary},
		AttentionSpec: model.AttentionSpec{KeyLength: 1, ValueLength: 1, HeadCountKV: 1}}
	spec.RecurrentLayers, spec.CompressRatios = make([]bool, blocks), slices.Repeat([]uint32{1}, int(blocks))
	spec.IndexerKeyLength, spec.IndexerTopK, spec.HyperConnectionCount = 1, 1, 1
	spec.NGram = &model.NGramSpec{Layer: meta.Layers[0], Size: meta.Size, HeadsPerOrder: meta.HeadsPerOrder, RowWidth: meta.RowWidth, ConvKernel: meta.ConvKernel,
		EOS: meta.EOS, ImageToken: meta.ImageToken, Multipliers: meta.Multipliers, Offsets: meta.Offsets, VocabSizes: meta.VocabSizes}

	first, second := layOutQwen4Table(t, &ref)
	file := testcheck.Must(gguf.Open(first))(t)
	t.Cleanup(func() { testcheck.NoError(t, file.Close()) })
	info, ok := file.Tensor("per_layer_token_embd.weight")
	if !ok || info.Shard != ref.Table.Shard || info.Type != gguf.DTypeQ8_0 || !slices.Equal(info.Extents(), []uint64{ref.Table.Width, ref.Table.Rows}) {
		t.Fatalf("the table is %+v, recorded in shard %d at %d by %d", info, ref.Table.Shard, ref.Table.Width, ref.Table.Rows)
	}
	// A file of other rows takes the shard's path after the open.
	replaced := writeQwen4Shard(t, &ref, second+".other", func(row []byte) {
		for at := range row {
			row[at] ^= 0xff
		}
	})
	testcheck.NoError(t, os.Rename(replaced, second))

	weights := model.Weights{NGramTokenEmbedding: &info}
	spec = testcheck.Must(fixtureModelPlan(spec, weights))(t).Spec()
	runner := &Runner{preparedModel: preparedModel{spec: spec, weights: weights, file: file}}
	t.Cleanup(func() { testcheck.NoError(t, runner.ngramRows.Close()) })
	whole := ref.Cases[0].Tokens
	var chained []uint32
	for _, c := range ref.Cases {
		t.Run(fmt.Sprintf("%s/%d", c.Name, c.Start), func(t *testing.T) {
			// The past is the history this code leaves after the sequence's first tokens, and a chunk's the one the chunk
			// before it left.
			if c.Start > 0 {
				_, kept, err := spec.NGramRows(whole[:c.Start], nil)
				testcheck.NoError(t, err)
				if !slices.Equal(kept, c.Past) || c.Name == "chunked" && !slices.Equal(chained, c.Past) {
					t.Fatalf("history after %d tokens is %v (the chunk before left %v), upstream %v", c.Start, kept, chained, c.Past)
				}
			}
			rows, next, err := spec.NGramRows(c.Tokens, c.Past)
			testcheck.NoError(t, err)
			if !slices.Equal(rows, slices.Concat(c.Rows...)) || !slices.Equal(next, c.History) {
				t.Fatalf("rows %v and history %v, upstream %v and %v", rows, next, c.Rows, c.History)
			}
			chained = next
			past := make([]float32, len(c.Past))
			for index, token := range c.Past {
				past[index] = float32(token)
			}
			feeds := map[*tensor.Tensor]reference.Value{}
			embedding, history, load, err := runner.planNGramGraphInputs(t.Context(), tensor.NewBuilder(), c.Tokens, past, feeds)
			testcheck.NoError(t, err)
			testcheck.NoError(t, load())
			if got := float32SHA256(feeds[embedding].Data); got != c.Embedding {
				t.Fatalf("the rows fed hash to %s, upstream's %s", got, c.Embedding)
			}
			for index, token := range c.History {
				if feeds[history].Data[index] != float32(token) {
					t.Fatalf("history fed %v, upstream %v", feeds[history].Data, c.History)
				}
			}
		})
	}

	t.Run("collisions", func(t *testing.T) {
		for _, collision := range ref.Collisions {
			var heads [][]uint32
			for _, context := range collision.Contexts {
				rows, _, err := spec.NGramRows(context, nil)
				testcheck.NoError(t, err)
				heads = append(heads, rows[len(rows)-len(meta.Offsets):])
			}
			if slices.Equal(collision.Contexts[0], collision.Contexts[1]) || heads[0][collision.Head] != collision.Row || heads[1][collision.Head] != collision.Row {
				t.Fatalf("contexts %v hash to %d and %d in head %d, upstream both %d", collision.Contexts, heads[0][collision.Head], heads[1][collision.Head], collision.Head, collision.Row)
			}
		}
	})
	t.Run("edges", func(t *testing.T) {
		value := testcheck.Must(runner.ngramRows.Load(t.Context(), ref.Edges.Rows))(t)
		if got := float32SHA256(value.Data); got != ref.Edges.Embedding {
			t.Fatalf("edge rows %v hash to %s, recorded %s", ref.Edges.Rows, got, ref.Edges.Embedding)
		}
		if _, err := runner.ngramRows.Load(t.Context(), []uint32{uint32(ref.Table.Rows)}); err == nil {
			t.Fatal("a row past the table was read")
		}
	})
	t.Run("history", func(t *testing.T) {
		for _, past := range [][]float32{{float32(meta.EOS)}, {float32(meta.EOS), float32(meta.Vocabulary)}, {float32(meta.EOS), 0.5}} {
			if _, _, _, err := runner.planNGramGraphInputs(t.Context(), tensor.NewBuilder(), whole[:1], past, map[*tensor.Tensor]reference.Value{}); err == nil {
				t.Fatalf("history %v accepted", past)
			}
		}
	})
}

// layOutQwen4Table writes the recipe's two shards at their names: the first a stand-in holding the split's tensor count
// less the table, the second the recorded header, the recorded rows at their offsets and the shard's real size.
func layOutQwen4Table(t *testing.T, ref *qwen4NGramReference) (first, second string) {
	t.Helper()
	directory := t.TempDir()
	second = writeQwen4Shard(t, ref, filepath.Join(directory, filepath.Base(ref.Table.Path)), func([]byte) {})
	header := testcheck.Must(gguf.Parse(bytes.NewReader(testcheck.Must(hex.DecodeString(ref.Table.Header))(t)), uint64(ref.Table.Bytes), gguf.DefaultOptions()))(t)
	count, _ := header.MetadataValue("split.tensors.count")
	metadata := []gguf.Metadata{
		{Key: "split.no", Value: gguf.Value{Type: gguf.ValueTypeUint16, Data: uint16(0)}},
		{Key: "split.count", Value: gguf.Value{Type: gguf.ValueTypeUint16, Data: ref.Table.Shard + 1}},
		{Key: "split.tensors.count", Value: count},
	}
	var tensors []gguf.TensorData
	for index := range int(count.Data.(int32)) - len(header.Tensors) {
		tensors = append(tensors, gguf.TensorData{Name: fmt.Sprintf("stand-in.%d", index), Shape: []uint64{1}, Type: dtype.F32, Data: bytes.NewReader(make([]byte, 4))})
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, gguf.Write(&encoded, metadata, tensors, gguf.WriteOptions{}))
	first = strings.Replace(second, fmt.Sprintf("-%05d-of-", ref.Table.Shard+1), "-00001-of-", 1)
	testcheck.NoError(t, os.WriteFile(first, encoded.Bytes(), 0o600))
	return first, second
}

// writeQwen4Shard writes the table's shard at path, each recorded row edited by edit.
func writeQwen4Shard(t *testing.T, ref *qwen4NGramReference, path string, edit func([]byte)) string {
	t.Helper()
	out := testcheck.Must(os.Create(path))(t)
	defer func() { testcheck.NoError(t, out.Close()) }()
	testcheck.Must(out.Write(testcheck.Must(hex.DecodeString(ref.Table.Header))(t)))(t)
	testcheck.NoError(t, out.Truncate(ref.Table.Bytes))
	if uint64(len(ref.RowData)) != uint64(len(ref.Rows))*ref.Table.RowBytes {
		t.Fatalf("%d bytes recorded for %d rows of %d", len(ref.RowData), len(ref.Rows), ref.Table.RowBytes)
	}
	for index, row := range ref.Rows {
		bytes := slices.Clone(ref.RowData[uint64(index)*ref.Table.RowBytes : uint64(index+1)*ref.Table.RowBytes])
		edit(bytes)
		testcheck.Must(out.WriteAt(bytes, int64(ref.Table.DataOffset+uint64(row)*ref.Table.RowBytes)))(t)
	}
	return path
}

// float32SHA256 is the SHA-256 of values as little-endian float32, the form the recorder hashes gguf-py's rows in.
func float32SHA256(values []float32) string {
	encoded := make([]byte, 0, 4*len(values))
	for _, value := range values {
		encoded = binary.LittleEndian.AppendUint32(encoded, math.Float32bits(value))
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}
