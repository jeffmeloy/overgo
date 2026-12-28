package gguf

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// Bind the entire file accepted by llama-gguf-hash --sha256, including its
// metadata and alignment, then compare both hashes printed by the reference.
// shan18/llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521, CPU Release.
// llama-gguf-hash SHA256 e0783e980ef5d03bfa05b90fe4edf75ccfa82c776cef5c6fd761bf0ccaaa2f75.
func checkPinnedGGUFHash(t *testing.T, data []byte, accepted, payload string) {
	t.Helper()
	if got := artifact.SHA256Hex(data); got != accepted {
		t.Fatalf("file differs from the accepted GGUF: %s, want %s", got, accepted)
	}
	file := testcheck.Must(Parse(bytes.NewReader(data), uint64(len(data)), DefaultOptions()))(t)
	got := testcheck.Must(file.Hash(HashOptions{SHA256: true, PerTensor: true}))(t)
	if len(got.Tensors) != 1 || got.Tensors[0].Name != "test.weight" || got.Tensors[0].Values.SHA256 != payload || got.Model.SHA256 != payload {
		t.Fatalf("got %+v, want test.weight and model SHA256 %s", got, payload)
	}
}

func TestWriterAcceptedByPinnedLlamaCPPGGUFHash(t *testing.T) {
	t.Parallel()
	var data bytes.Buffer
	payload := make([]byte, 18)
	for index := range payload {
		payload[index] = byte(index*23 + 7)
	}
	testcheck.NoError(t, Write(&data, []Metadata{
		StringMetadata("general.name", "Go writer oracle"),
		{Key: "test.values", Value: Value{Type: ValueTypeArray, ArrayType: ValueTypeInt32, Data: []int32{-1, 0, 1}}},
	}, []TensorData{{Name: "test.weight", Shape: []uint64{32}, Type: DTypeQ4_0, Data: bytes.NewReader(payload)}}, WriteOptions{}))
	checkPinnedGGUFHash(t, data.Bytes(),
		"2a119fbedf02da3b225631b204087b50e7bd55b6dc9742c49f02bb073c9d4c20",
		"6fbd37b47c0513e813821ec285c6ef3b572ce0e027699099f8c91c69f2f28f6d")
}

func TestQuantizerOutputAcceptedByPinnedLlamaCPPGGUFHash(t *testing.T) {
	t.Parallel()
	var sourceData, outputData bytes.Buffer
	testcheck.NoError(t, Write(&sourceData, nil, []TensorData{{
		Name: "test.weight", Shape: []uint64{32, 2}, Type: DTypeF32,
		Data: bytes.NewReader(float32Bytes(quantizeFixtureValues(64))),
	}}, WriteOptions{}))
	source := testcheck.Must(Parse(bytes.NewReader(sourceData.Bytes()), uint64(sourceData.Len()), DefaultOptions()))(t)
	testcheck.Must(source.QuantizeTo(&outputData, DTypeQ4_0, QuantizeOptions{}))(t)
	checkPinnedGGUFHash(t, outputData.Bytes(),
		"c5a58b0b136702b7bd34e38d1721cff744ba4d3fc3b261ff7823896b8502e45d",
		"27c47d42bec2ef43ca1a318c0ff865d21ead8fd1eb42bd6b012dcd1f43fa4c41")
}

// llama-gguf-split --merge go-split-00001-of-00003.gguf upstream-merged.gguf,
// same revision, binary SHA256 e15c6aef9d6c616286478941bb77a2adbd6c4ea6920171ee160d4a833d94a999.
// Compare the exact shards it consumed and the logical model it returned.
func TestSplitWriterAcceptedByPinnedLlamaCPPMerge(t *testing.T) {
	t.Parallel()
	var encoded bytes.Buffer
	tensors := make([]TensorData, 3)
	for index := range tensors {
		tensors[index] = TensorData{
			Name:  fmt.Sprintf("weight.%d", index),
			Shape: []uint64{1},
			Type:  DTypeF32,
			Data:  bytes.NewReader([]byte{byte(index + 1), 0, 0, 0}),
		}
	}
	testcheck.NoError(t, Write(&encoded, nil, tensors, WriteOptions{}))
	source := testcheck.Must(Parse(bytes.NewReader(encoded.Bytes()), uint64(encoded.Len()), DefaultOptions()))(t)
	prefix := filepath.Join(t.TempDir(), "go-split")
	testcheck.NoError(t, source.WriteSplit(func(index, count uint16) (io.WriteCloser, error) {
		return os.Create(formatSplitPath(prefix, index, count))
	}, SplitOptions{MaxTensors: 1}))
	for i, want := range []string{
		"1006912dcd53ddb408cbe02f9fe66269864204287e3e3de879544a0e50169b13",
		"622450f21bf9b4f2d430c0f1e0ec2224e440d6c94a899b4557e1d206ae139e9e",
		"ea68242195248e2ea2720a27d0e15f743dedf53fd403e2df33796738b58f482e",
	} {
		data := testcheck.Must(os.ReadFile(fmt.Sprintf("%s-%05d-of-00003.gguf", prefix, i+1)))(t)
		if got := artifact.SHA256Hex(data); got != want {
			t.Errorf("shard %d SHA256 %s, want %s", i+1, got, want)
		}
	}
	const capture = "testdata/upstream-merged.gguf"
	if got := artifact.SHA256Hex(testcheck.Must(os.ReadFile(capture))(t)); got != "0341c5e4ae391240646cbf8d2d263ce246ec24aee3f56d3bca0344b740835873" {
		t.Fatalf("upstream merge changed: %s", got)
	}
	// WriteTo drops split metadata (the upstream merge keeps split.count=0).
	for _, path := range []string{prefix + "-00001-of-00003.gguf", capture} {
		merged := testcheck.Must(Open(path))(t)
		defer merged.Close()
		var logical bytes.Buffer
		testcheck.NoError(t, merged.WriteTo(&logical, WriteOptions{}))
		if !bytes.Equal(logical.Bytes(), encoded.Bytes()) {
			t.Errorf("%s differs from the original three tensors", path)
		}
	}
}
