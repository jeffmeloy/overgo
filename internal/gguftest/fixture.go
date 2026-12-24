// Package gguftest holds GGUF test fixture writers kept out of internal/testutil so
// tests of GGUF/model packages do not pull in internal/artifact or internal/dataroot (SQA-628).
package gguftest

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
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

// Entries is architecture's metadata, written as keys each followed by its value, after general.architecture where
// architecture is named. A key that starts with a dot is the architecture's own. A value's GGUF type is its Go type's,
// and a number written bare is the usual one: an integer a uint32, a float a float32. A gguf.Metadata among them is
// taken as it is, for an entry whose declared type is not its value's. The list has no spare capacity, as a literal has
// none, so two appends to it do not share an array.
func Entries(architecture string, entries ...any) []gguf.Metadata {
	var list []gguf.Metadata
	if architecture != "" {
		list = append(list, Metadata("general.architecture", gguf.ValueTypeString, architecture))
	}
	key, keyed := "", false
	for _, entry := range entries {
		switch ready, isEntry := entry.(gguf.Metadata); {
		case keyed:
			list, keyed = append(list, Entry(key, entry)), false
		case isEntry:
			list = append(list, ready)
		default:
			key, keyed = entry.(string), true
			if strings.HasPrefix(key, ".") {
				key = architecture + key
			}
		}
	}
	if keyed {
		panic("gguftest.Entries: " + key + " has no value")
	}
	return slices.Clip(list)
}

// Entry is key's entry holding value under the GGUF type of value's Go type (Entries).
func Entry(key string, value any) gguf.Metadata {
	switch value := value.(type) {
	case int:
		return Metadata(key, gguf.ValueTypeUint32, uint32(value))
	case float64:
		return Metadata(key, gguf.ValueTypeFloat32, float32(value))
	case uint32:
		return Metadata(key, gguf.ValueTypeUint32, value)
	case float32:
		return Metadata(key, gguf.ValueTypeFloat32, value)
	case string:
		return Metadata(key, gguf.ValueTypeString, value)
	case bool:
		return Metadata(key, gguf.ValueTypeBool, value)
	case int32:
		return Metadata(key, gguf.ValueTypeInt32, value)
	case uint64:
		return Metadata(key, gguf.ValueTypeUint64, value)
	case []string:
		return Array(key, gguf.ValueTypeString, value)
	case []int32:
		return Array(key, gguf.ValueTypeInt32, value)
	case []uint32:
		return Array(key, gguf.ValueTypeUint32, value)
	case []uint64:
		return Array(key, gguf.ValueTypeUint64, value)
	case []float32:
		return Array(key, gguf.ValueTypeFloat32, value)
	case []bool:
		return Array(key, gguf.ValueTypeBool, value)
	}
	panic(fmt.Sprintf("gguftest.Entry: %s holds a %T, whose GGUF type is not known from it", key, value))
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
