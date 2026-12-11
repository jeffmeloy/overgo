package gguf

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"path/filepath"
	"strings"
	"testing"
)

func TestWriterAcceptedByPinnedLlamaCPPGGUFHash(t *testing.T) {
	oracle := os.Getenv("OVERGO_GGUF_HASH_ORACLE")
	if oracle == "" {
		testskip.NotApplicable(t, "set OVERGO_GGUF_HASH_ORACLE to pinned llama-gguf-hash")
	}
	path := filepath.Join(t.TempDir(), "writer-oracle.gguf")
	destination, err := os.Create(path)
	testcheck.NoError(t, err)
	payload := make([]byte, 18)
	for index := range payload {
		payload[index] = byte(index*23 + 7)
	}
	err = Write(
		destination,
		[]Metadata{
			{
				Key: "general.name",
				Value: Value{
					Type: ValueTypeString,
					Data: "Go writer oracle",
				},
			},
			{
				Key: "test.values",
				Value: Value{
					Type:      ValueTypeArray,
					ArrayType: ValueTypeInt32,
					Data:      []int32{-1, 0, 1},
				},
			},
		},
		[]TensorData{{
			Name:  "test.weight",
			Shape: []uint64{32},
			Type:  DTypeQ4_0,
			Data:  bytes.NewReader(payload),
		}},
		WriteOptions{},
	)
	if closeErr := destination.Close(); err == nil {
		err = closeErr
	}
	testcheck.NoError(t, err)
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: oracle, Args: []string{"--sha256", path}, Dir: filepath.Dir(oracle)})
	if err != nil {
		t.Fatalf("pinned llama-gguf-hash rejected writer output: %v\n%s", err, output)
	}
	if !strings.Contains(string(output), "test.weight") {
		t.Fatalf("pinned llama-gguf-hash output omitted tensor:\n%s", output)
	}
}

func TestQuantizerOutputAcceptedByPinnedLlamaCPPGGUFHash(t *testing.T) {
	oracle := os.Getenv("OVERGO_GGUF_HASH_ORACLE")
	if oracle == "" {
		testskip.NotApplicable(t, "set OVERGO_GGUF_HASH_ORACLE to pinned llama-gguf-hash")
	}
	values := quantizeFixtureValues(64)
	var sourceData bytes.Buffer
	testcheck.NoError(t, Write(
		&sourceData,
		nil,
		[]TensorData{{
			Name:  "test.weight",
			Shape: []uint64{32, 2},
			Type:  DTypeF32,
			Data:  bytes.NewReader(float32Bytes(values)),
		}},
		WriteOptions{},
	))
	source := testcheck.Must(Parse(
		bytes.NewReader(sourceData.Bytes()),
		uint64(sourceData.Len()),
		DefaultOptions(),
	))(t)
	var outputData bytes.Buffer
	if _, err := source.QuantizeTo(
		&outputData,
		DTypeQ4_0,
		QuantizeOptions{},
	); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "quantizer-oracle.gguf")
	testcheck.NoError(t, os.WriteFile(path, outputData.Bytes(), 0o644))
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: oracle, Args: []string{"--sha256", path}, Dir: filepath.Dir(oracle)})
	if err != nil {
		t.Fatalf("pinned llama-gguf-hash rejected quantizer output: %v\n%s", err, output)
	}
	if !strings.Contains(string(output), "test.weight") {
		t.Fatalf("pinned llama-gguf-hash output omitted tensor:\n%s", output)
	}
}

func TestSplitWriterAcceptedByPinnedLlamaCPPMerge(t *testing.T) {
	oracle := os.Getenv("OVERGO_GGUF_SPLIT_ORACLE")
	if oracle == "" {
		testskip.NotApplicable(t, "set OVERGO_GGUF_SPLIT_ORACLE to pinned llama-gguf-split")
	}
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
	source, err := Parse(
		bytes.NewReader(encoded.Bytes()),
		uint64(encoded.Len()),
		DefaultOptions(),
	)
	testcheck.NoError(t, err)
	directory := t.TempDir()
	prefix := filepath.Join(directory, "go-split")
	err = source.WriteSplit(
		func(index, count uint16) (io.WriteCloser, error) {
			return os.Create(formatSplitPath(prefix, index, count))
		},
		SplitOptions{MaxTensors: 1},
	)
	testcheck.NoError(t, err)
	first := formatSplitPath(prefix, 0, 3)
	mergedPath := filepath.Join(directory, "upstream-merged.gguf")
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: oracle, Args: []string{"--merge", first, mergedPath}, Dir: filepath.Dir(oracle)})
	if err != nil {
		t.Fatalf("pinned llama-gguf-split rejected Go shards: %v\n%s", err, output)
	}
	merged := testcheck.Must(Open(mergedPath))(t)
	defer merged.Close()
	if len(merged.Tensors) != len(tensors) {
		t.Fatalf("upstream merged %d tensors, want %d", len(merged.Tensors), len(tensors))
	}
}
