package latentimage

import (
	"bytes"
	"encoding/binary"
	"math"
	"sync/atomic"
	"testing"

	"overgo/internal/comfyquant"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// countedReads is a tensor's payload in memory, counting the reads made of it.
type countedReads struct {
	data  []byte
	reads atomic.Int64
}

func (r *countedReads) ReadAt(destination []byte, offset int64) (int, error) {
	r.reads.Add(1)
	return bytes.NewReader(r.data).ReadAt(destination, offset)
}

// TestAConvRotWeightBindsThroughTheResidentPath holds the resident path's read of a ComfyUI ConvRot weight
// (residentPayload, the payload ResidentSession.Bind calls only for a weight it does not hold): a weight the file holds
// quantized under its own name, which the loader read as a plain tensor and refused, binds as its decoded bfloat16 rows,
// none of its values or scales read until the payload is called, so a second bind the session's cache answers decodes
// nothing; and a weight whose scales are two a row, which the loader admitted and read the wrong scales of, is refused
// from the header with neither its values nor its scales read.
func TestAConvRotWeightBindsThroughTheResidentPath(t *testing.T) {
	t.Parallel()
	const rows, columns = 2, comfyquant.Group
	record := []byte(`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`)
	quantized := make([]byte, rows*columns)
	for index := range quantized {
		quantized[index] = byte(int8(index%7 - 3))
	}
	scales := []float32{0.5, 0.25, 4, 8}
	scaleBytes := make([]byte, 4*len(scales))
	for index, scale := range scales {
		binary.LittleEndian.PutUint32(scaleBytes[4*index:], math.Float32bits(scale))
	}
	reads, tensors := map[string]*countedReads{}, map[string]safetensors.Tensor{}
	add := func(name, dataType string, shape []uint64, data []byte) {
		reads[name] = &countedReads{data: data}
		tensors[name] = testcheck.Must(safetensors.NewTensor(name, dataType, shape, reads[name], 0, int64(len(data))))(t)
	}
	add("held.weight", "I8", []uint64{rows, columns}, quantized)
	add("held.weight_scale", "F32", []uint64{rows, 1}, scaleBytes[:4*rows])
	add("held.comfy_quant", "U8", []uint64{uint64(len(record))}, record)
	add("wide.weight", "I8", []uint64{rows, columns}, quantized)
	add("wide.weight_scale", "F32", []uint64{rows, 2}, scaleBytes)
	add("wide.comfy_quant", "U8", []uint64{uint64(len(record))}, record)
	source := &safetensors.Source{Tensors: tensors}
	payloadReads := func(base string) int64 {
		return reads[base+".weight"].reads.Load() + reads[base+".weight_scale"].reads.Load()
	}

	b := tensor.NewBuilder()
	held := b.Input("held.weight", dtype.BF16, tensor.MustShape(columns, rows))
	payload := testcheck.Must(residentPayload(source, held))(t)
	if read := payloadReads("held"); read != 0 {
		t.Fatalf("resolving the weight made %d reads of its values and scales; a bind the cache answers would decode it again", read)
	}
	want := make([]uint16, rows*columns)
	for row := range rows {
		comfyquant.DecodeRow(want[row*columns:(row+1)*columns], quantized[row*columns:(row+1)*columns], scales[row], comfyquant.Group)
	}
	if got := testcheck.Must(payload())(t); !bytes.Equal(got, bf16Payload(want, dtype.BF16)) {
		t.Fatal("the weight held under its own name did not bind as its decoded rows")
	}

	var pass weightBuffer
	packed := b.Input("held.weight", dtype.I8ConvRot, tensor.MustShape(columns, rows))
	upload := testcheck.Must(pass.payload(source, packed))(t)
	raw := testcheck.Must(upload())(t)
	packedBytes := append(quantized, scaleBytes[:4*rows]...)
	if !bytes.Equal(raw, packedBytes) {
		t.Fatal("stored upload lost rows or scales")
	}
	clear(raw)
	again := testcheck.Must(upload())(t)
	if &again[0] != &raw[0] || !bytes.Equal(again, packedBytes) {
		t.Fatal("stored upload did not refill its own buffer")
	}

	wide := b.Input("wide.weight", dtype.BF16, tensor.MustShape(columns, rows))
	if _, err := residentPayload(source, wide); err == nil || payloadReads("wide") != 0 {
		t.Fatalf("a weight with two scales a row resolved with error %v after %d reads of its values and scales; want it refused from the header, unread", err, payloadReads("wide"))
	}
}

// TestResidentUploadsReuseBF16Storage checks the buffer borrowed for one synchronous
// upload at a time. Another binding pass must own its storage independently.
func TestResidentUploadsReuseBF16Storage(t *testing.T) {
	t.Parallel()
	var pass, other weightBuffer
	b := tensor.NewBuilder()
	prepare := func(buf *weightBuffer, name string, data []byte, words uint64) (func() ([]byte, error), *countedReads) {
		t.Helper()
		r := &countedReads{data: data}
		weight := testcheck.Must(safetensors.NewTensor(name, "BF16", []uint64{words}, r, 0, int64(words*2)))(t)
		src := &safetensors.Source{Tensors: map[string]safetensors.Tensor{name: weight}}
		node := b.Input(name+adapterPlace+"1", dtype.BF16, tensor.MustShape(words))
		return testcheck.Must(buf.adapterPayload(src, node))(t), r
	}
	// Leave an uneven tail across the parallel reads of a large matrix.
	data := bytes.Repeat([]byte{0, 128, 255, 127, 1, 0}, (1<<19)+1)
	large, a := prepare(&pass, "large", data, uint64(len(data)/2))
	small, bRead := prepare(&pass, "small", []byte{4, 3}, 1)
	if a.reads.Load() != 0 || bRead.reads.Load() != 0 {
		t.Fatal("binding read a weight before the session requested its payload")
	}
	first := testcheck.Must(large())(t)
	if a.reads.Load() <= 1 || !bytes.Equal(first, a.data) {
		t.Fatalf("large weight must load in parts with unchanged bytes, got %d reads", a.reads.Load())
	}
	next := testcheck.Must(small())(t)
	if !bytes.Equal(next, bRead.data) || &first[0] != &next[0] {
		t.Fatal("smaller upload must reuse the buffer with the exact payload length and bytes")
	}
	short, _ := prepare(&pass, "short", data[:len(data)-1], uint64(len(data)/2))
	if _, err := short(); err == nil {
		t.Fatal("truncated payload reused stale bytes")
	}
	another, _ := prepare(&other, "other", bRead.data, 1)
	independent := testcheck.Must(another())(t)
	if &independent[0] == &next[0] || !bytes.Equal(independent, bRead.data) {
		t.Fatal("another binding pass shared storage or changed the payload")
	}
}
