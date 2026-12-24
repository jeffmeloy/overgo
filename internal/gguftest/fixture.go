// Package gguftest holds GGUF test fixture writers kept out of internal/testutil so
// tests of GGUF/model packages do not pull in internal/artifact or internal/dataroot (SQA-628).
package gguftest

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// Metadata constructs a GGUF metadata entry of valueType holding data.
func Metadata(key string, valueType gguf.ValueType, data any) gguf.Metadata {
	return gguf.Metadata{Key: key, Value: gguf.Value{Type: valueType, Data: data}}
}

// Array constructs a GGUF metadata entry holding data, an array of element.
func Array(key string, element gguf.ValueType, data any) gguf.Metadata {
	return gguf.Metadata{Key: key, Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: element, Data: data}}
}

// WriteGGUF writes a GGUF file with metadata and tensors at path.
func WriteGGUF(t testing.TB, path string, metadata []gguf.Metadata, tensors []gguf.TensorData) {
	t.Helper()
	file, err := os.Create(path)
	testcheck.NoError(t, err)
	if err := gguf.Write(file, metadata, tensors, gguf.WriteOptions{}); err != nil {
		_ = file.Close()
		t.Fatal(err)
	}
	testcheck.NoError(t, file.Close())
}

// TempGGUF writes a GGUF fixture named name into t.TempDir() and returns its path.
func TempGGUF(t testing.TB, name string, metadata []gguf.Metadata, tensors []gguf.TensorData) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	WriteGGUF(t, path, metadata, tensors)
	return path
}
