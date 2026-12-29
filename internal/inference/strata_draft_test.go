package inference

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"maps"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/testcheck"
)

// The resident load selects conversions before the device cache layout
// exists. Only recurrent layers need the two SSM projections.
func TestStrataRoundSharesResidentLoad(t *testing.T) {
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen4exp", BlockCount: 2, ContextLength: 16, EmbeddingLength: 4, VocabularySize: 1},
		AttentionSpec: model.AttentionSpec{KeyLength: 2, ValueLength: 2, HeadCountKV: 1}}
	spec.RecurrentLayers = []bool{true, false}
	spec.CompressRatios = []uint32{0, 4}
	spec.NGram = &model.NGramSpec{Size: 3, ConvKernel: 4}
	r := fixtureRunner(spec, model.Weights{Layers: make([]model.LayerWeights, 2)})
	r.file = &gguf.File{}
	r.card.strataRound = true
	h := heldForTest(r)
	// Missing resident stores must never cause another read after the
	// experts took the remaining device memory.
	r.qsaLayers = []bool{false, true}
	if _, err := h.openStrataRound(t.Context()); err == nil || !strings.Contains(err.Error(), "resident load") {
		t.Fatalf("eager round attempted a late load: %v", err)
	}
	// A lazy round still reads the actual file. An empty directory lets
	// us check every requested conversion without a card.
	r.card.strataRound = false
	r.qsaLayers = nil
	_, err := h.openStrataRound(t.Context())
	if err == nil {
		t.Fatal("missing conversions accepted")
	}
	for _, name := range []string{"blk.0.ssm_alpha", "blk.0.ssm_beta", "blk.1.ffn_gate_inp", "ple_value", "ple_conv1d"} {
		if !strings.Contains(err.Error(), name) {
			t.Errorf("missing conversion %s not reported: %v", name, err)
		}
	}
	if strings.Contains(err.Error(), "blk.1.ssm_") || h.strata != nil {
		t.Fatalf("invalid attention conversions or published partial round: %v", err)
	}
}

// strataDraftExpertWriter is the pack's expert upload: read fills a chunk's rows from the file, write places its blobs.
type strataDraftExpertWriter interface {
	writeExperts(ctx context.Context, experts int, write func(context.Context, []executor.DeviceBytes) error,
		read func(first int, gateUp, down []byte) error) error
}

// strataDraftReferenceBlobs is mtp_rt.py's blob_of placed by index: block b of interleaved slot s (gate row s / 2 or
// up row s / 2) puts its 16 codes at (s * 40 + b) * 16 and its two scale bytes, in the file's order, after every
// code; the down rows' codes follow the slots' codes, and their scales the slots' scales.
func strataDraftReferenceBlobs(gateUp, down []byte, count int) []byte {
	const codes = strataDraftQ20Bytes - strataDraftQ20Scale
	ff, h := strataRoundExpertFF, strataRoundEmbedding
	gateUpBlocks, downBlocks := h/strataDraftQ20Values, ff/strataDraftQ20Values
	slotBlocks, allBlocks := strataDraftGateUp*ff*gateUpBlocks, strataDraftGateUp*ff*gateUpBlocks+h*downBlocks
	blob := allBlocks * strataDraftQ20Bytes
	out := make([]byte, count*blob)
	place := func(blobBytes, source []byte, index int) { // index: the block's place among the blob's blocks
		copy(blobBytes[index*codes:][:codes], source[strataDraftQ20Scale:strataDraftQ20Bytes])
		copy(blobBytes[allBlocks*codes+index*strataDraftQ20Scale:][:strataDraftQ20Scale], source[:strataDraftQ20Scale])
	}
	for e := range count {
		blobBytes := out[e*blob:]
		rows := gateUp[e*slotBlocks*strataDraftQ20Bytes:]
		downs := down[e*h*downBlocks*strataDraftQ20Bytes:]
		for s := range strataDraftGateUp * ff {
			row := s / strataDraftGateUp
			if s%strataDraftGateUp == 1 {
				row += ff
			}
			for b := range gateUpBlocks {
				place(blobBytes, rows[(row*gateUpBlocks+b)*strataDraftQ20Bytes:], s*gateUpBlocks+b)
			}
		}
		for r := range h {
			for b := range downBlocks {
				place(blobBytes, downs[(r*downBlocks+b)*strataDraftQ20Bytes:], slotBlocks+r*downBlocks+b)
			}
		}
	}
	return out
}

// strataDraftRandomBytes is length seeded bytes: every byte differs from its neighbours often enough that a moved,
// swapped or stale byte shows.
func strataDraftRandomBytes(seed uint64, length uint64) []byte {
	random := rand.New(rand.NewPCG(seed, seed))
	out := make([]byte, length)
	for i := range out {
		out[i] = byte(random.Uint32())
	}
	return out
}

// strataDraftDenseFixture is a draft file of a norm (f32), a router (bf16, past one alignment), a Q8 projection whose
// every 32-value block holds 127 (so d is 1 and its codes are its values), an expert bank and the vocabulary, with the
// dense.bin mtp_rt.py writes from it: the norm plus one at 0, the router at 256, the projection at 768.
func strataDraftDenseFixture(t *testing.T) (*gguf.File, []byte) {
	t.Helper()
	bf16 := func(values []float32) []byte {
		out := make([]byte, len(values)*strataDraftBF16Bytes)
		for i, value := range values {
			binary.LittleEndian.PutUint16(out[i*strataDraftBF16Bytes:], uint16(math.Float32bits(value)>>strataDraftBF16Shift))
		}
		return out
	}
	norm, router, projection := make([]float32, 64), make([]float32, 3*64), make([]float32, 2*96)
	normBytes, want := make([]byte, 0, 4*len(norm)), make([]byte, 972)
	for i := range norm {
		norm[i] = float32(i)/8 - 2
		normBytes = binary.LittleEndian.AppendUint32(normBytes, math.Float32bits(norm[i]))
		binary.LittleEndian.PutUint32(want[4*i:], math.Float32bits(norm[i]+1))
	}
	for i := range router {
		router[i] = float32(i%41) - 20.5
	}
	copy(want[256:], bf16(router))
	for i := range projection {
		projection[i] = float32((i*37)%255 - 127)
		if i%strataDraftQ80Values == 0 {
			projection[i] = 127
		}
	}
	for b := range len(projection) / strataDraftQ80Values {
		block := want[768+b*strataDraftQ80Bytes:]
		binary.LittleEndian.PutUint16(block, 0x3C00) // fp16 1
		for i, value := range projection[b*strataDraftQ80Values:][:strataDraftQ80Values] {
			block[strataDraftF16Bytes+i] = byte(int8(value))
		}
	}
	tensor := func(name string, shape []uint64, kind gguf.DType, data []byte) gguf.TensorData {
		return gguf.TensorData{Name: name, Shape: shape, Type: kind, Data: bytes.NewReader(data)}
	}
	path := filepath.Join(t.TempDir(), "draft.gguf")
	testcheck.NoError(t, gguf.WriteFileExclusive(path, nil, []gguf.TensorData{
		tensor("mtp.layers.0.self_attn.q_proj.weight", []uint64{96, 2}, gguf.DTypeBF16, bf16(projection)),
		tensor("mtp.layers.0.mlp.experts.down_proj", []uint64{64}, gguf.DTypeF32, make([]byte, 256)),
		tensor("mtp.layers.0.input_layernorm.weight", []uint64{64}, gguf.DTypeF32, normBytes),
		tensor("mtp.draft_vocab", []uint64{4}, gguf.DTypeF32, make([]byte, 16)),
		tensor("mtp.layers.0.mlp.gate.weight", []uint64{64, 3}, gguf.DTypeBF16, bf16(router)),
	}, gguf.WriteOptions{}))
	file := testcheck.Must(gguf.Open(path))(t)
	t.Cleanup(func() { file.Close() })
	return file, want
}

// TestDraftPackingReusesBuffersAndPreservesPlanes holds dense.bin to mtp_rt.py's (each tensor converted at its aligned
// place, the padding zero, the experts and vocabulary left out) and the draft experts' packing to mtp_rt.py's blobs placed by
// index (codes and scales in their planes, scale bytes in the file's order), over a dirty caller-owned destination that
// keeps nothing of an earlier, longer pack and nothing past the chunk's tail is written; warm packing allocates
// nothing; and the upload reuses one destination for every chunk, reading the next chunk only after the previous
// chunk's write returned, and stopping at a failed write.
func TestDraftPackingReusesBuffersAndPreservesPlanes(t *testing.T) {
	file, wantDense := strataDraftDenseFixture(t)
	dense, tensors, err := strataDraftDense(file)
	testcheck.NoError(t, err)
	if !bytes.Equal(dense, wantDense) {
		t.Errorf("dense.bin is %d bytes unlike mtp_rt.py's %d: %x", len(dense), len(wantDense), dense)
	}
	wantTensors := map[string]strataDraftTensor{
		"input_layernorm.weight":  {kind: "f32", rows: 1, cols: 64, offset: 0, bytes: 256},
		"mlp.gate.weight":         {kind: "bf16", rows: 3, cols: 64, offset: 256, bytes: 384},
		"self_attn.q_proj.weight": {kind: "q8_0", rows: 2, cols: 96, offset: 768, bytes: 204},
	}
	if !maps.Equal(tensors, wantTensors) {
		t.Errorf("dense.txt is %v, where mtp_rt.py's is %v", tensors, wantTensors)
	}

	pack, owned := any(strataDraftBlobs).(func(destination, gateUp, down []byte, count int))
	if !owned {
		t.Fatal("strataDraftBlobs makes a new destination every chunk, where the packing writes the caller's")
	}
	blob := strataDraftBlobBytes()
	gateUpExpert := uint64(strataDraftGateUp*strataRoundExpertFF*(strataRoundEmbedding/strataDraftQ20Values)) * strataDraftQ20Bytes
	downExpert := blob - gateUpExpert
	const dirty = 0xA5
	destination := bytes.Repeat([]byte{dirty}, int(4*blob))
	for seed, count := range []int{3, 2} {
		rows := strataDraftRandomBytes(uint64(seed)+1, uint64(count)*gateUpExpert)
		downs := strataDraftRandomBytes(uint64(seed)+11, uint64(count)*downExpert)
		before := bytes.Clone(destination)
		pack(destination, rows, downs, count)
		if !bytes.Equal(destination[:uint64(count)*blob], strataDraftReferenceBlobs(rows, downs, count)) {
			t.Fatalf("%d experts packed over a used destination differ from mtp_rt.py's blobs", count)
		}
		if !bytes.Equal(destination[uint64(count)*blob:], before[uint64(count)*blob:]) {
			t.Fatalf("packing %d experts wrote past their blobs", count)
		}
	}
	rows, downs := make([]byte, gateUpExpert), make([]byte, downExpert)
	if allocations := testing.AllocsPerRun(3, func() { pack(destination, rows, downs, 1) }); allocations != 0 {
		t.Errorf("warm packing allocates %.0f times an expert, where it writes the caller's destination", allocations)
	}

	const base = driver.DevicePtr(1 << 20)
	uploader, uploads := any(&strataDraftPack{expertsBase: base}).(strataDraftExpertWriter)
	if !uploads {
		t.Fatal("the pack has no expert upload that reuses its host buffers")
	}
	const experts, tail = 2*strataDraftExpertChunk + 3, 2 * strataDraftExpertChunk // two whole chunks and a short one
	var reads, writes int
	var shared *byte
	inFlight := false
	chunks := map[int][2][]byte{}
	read := func(first int, rows, downs []byte) error {
		if inFlight {
			t.Errorf("chunk %d is read while the previous chunk's write has not returned", first)
		}
		reads++
		copy(rows, strataDraftRandomBytes(uint64(first)+100, uint64(len(rows))))
		copy(downs, strataDraftRandomBytes(uint64(first)+200, uint64(len(downs))))
		if first == 0 || first == tail {
			chunks[first] = [2][]byte{bytes.Clone(rows), bytes.Clone(downs)}
		}
		return nil
	}
	write := func(_ context.Context, copies []executor.DeviceBytes) error {
		inFlight = true
		defer func() { inFlight = false }()
		first := writes * strataDraftExpertChunk
		count := min(strataDraftExpertChunk, experts-first)
		writes++
		if len(copies) != 1 || copies[0].Pointer != base+driver.DevicePtr(uint64(first)*blob) ||
			uint64(len(copies[0].Data)) != uint64(count)*blob {
			t.Fatalf("write %d is not chunk %d's %d blobs at their place", writes, first, count)
		}
		if shared == nil {
			shared = &copies[0].Data[0]
		} else if shared != &copies[0].Data[0] {
			t.Errorf("chunk %d's blobs are a new buffer, where every chunk reuses the first's", first)
		}
		if source, kept := chunks[first]; kept &&
			!bytes.Equal(copies[0].Data, strataDraftReferenceBlobs(source[0], source[1], count)) {
			t.Errorf("chunk %d's uploaded blobs differ from mtp_rt.py's", first)
		}
		return nil
	}
	testcheck.NoError(t, uploader.writeExperts(context.Background(), experts, write, read))
	if reads != 3 || writes != 3 {
		t.Errorf("the upload read %d and wrote %d chunks of %d experts, where they are three", reads, writes, experts)
	}

	failed := errors.New("the transfer failed")
	reads, writes = 0, 0
	failing := func(context.Context, []executor.DeviceBytes) error { writes++; return failed }
	if err := uploader.writeExperts(context.Background(), experts, failing, read); !errors.Is(err, failed) || reads != 1 {
		t.Errorf("after a failed write the upload returned %v having read %d chunks, where it stops at the failure", err, reads)
	}
}
