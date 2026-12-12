package gguf

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"reflect"
	"testing"

	"overgo/internal/testcheck"
)

// everyValueTypeFixture encodes everyValueType with one tensor, so its
// directory holds every scalar and array width a GGUF field can take.
func everyValueTypeFixture(t *testing.T, extra ...Metadata) []byte {
	t.Helper()
	var encoded bytes.Buffer
	testcheck.NoError(t, Write(
		&encoded,
		append(everyValueType(), extra...),
		[]TensorData{{Name: "w", Shape: []uint64{4}, Type: DTypeF32, Data: bytes.NewReader(make([]byte, 16))}},
		WriteOptions{},
	))
	return encoded.Bytes()
}

// A directory cut short anywhere, whether the declared size says so or the
// source ends early, fails as a short read naming the field it was reading;
// only a cut in the padding after the directory leaves it readable.
func TestParseTruncatedAtEveryDirectoryByteFailsAsAShortRead(t *testing.T) {
	t.Parallel()
	for name, data := range map[string][]byte{"fixture": buildFixture(t), "every value type": everyValueTypeFixture(t)} {
		file := testcheck.Must(Parse(bytes.NewReader(data), uint64(len(data)), DefaultOptions()))(t)
		directoryEnd := -1
		for cut := range int(file.DataOffset) {
			_, short := Parse(bytes.NewReader(data[:cut]), uint64(len(data)), DefaultOptions())
			if short == nil {
				directoryEnd = cut
				break
			}
			_, declared := Parse(bytes.NewReader(data[:cut]), uint64(cut), DefaultOptions())
			for _, err := range []error{declared, short} {
				if !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("%s cut at %d: error = %v, want a short read", name, cut, err)
				}
			}
			if declared.Error() != short.Error() {
				t.Fatalf("%s cut at %d: declared-size error %q differs from short-source error %q", name, cut, declared, short)
			}
		}
		if directoryEnd < 0 || uint64(directoryEnd)+file.Alignment <= file.DataOffset {
			t.Fatalf("%s: directory ends at %d, data at %d with alignment %d", name, directoryEnd, file.DataOffset, file.Alignment)
		}
	}
}

// Fixed-width fields decode in place from the read buffer: a run of them
// costs its result slice only, however long it is, and a string array costs
// one owned string per entry.
func TestParseAllocatesOnlyWhatItReturns(t *testing.T) {
	runs := func(count int) []Metadata {
		strings := make([]string, count)
		for index := range strings {
			strings[index] = fmt.Sprintf("token-%d", index)
		}
		ramp := func(index int) uint64 { return uint64(index)*0x9e3779b97f4a7c15 + 1 }
		u16, i32, f32, u64, i8, flags := make([]uint16, count), make([]int32, count), make([]float32, count),
			make([]uint64, count), make([]int8, count), make([]bool, count)
		for index := range count {
			value := ramp(index)
			u16[index], i32[index], f32[index] = uint16(value), int32(value), float32(int32(value))
			u64[index], i8[index], flags[index] = value, int8(value), value&1 == 1
		}
		array := func(key string, valueType ValueType, data any) Metadata {
			return Metadata{Key: key, Value: Value{Type: ValueTypeArray, ArrayType: valueType, Data: data}}
		}
		return []Metadata{
			array("run.u16", ValueTypeUint16, u16), array("run.i32", ValueTypeInt32, i32),
			array("run.f32", ValueTypeFloat32, f32), array("run.u64", ValueTypeUint64, u64),
			array("run.i8", ValueTypeInt8, i8), array("run.bool", ValueTypeBool, flags),
			array("run.strings", ValueTypeString, strings),
		}
	}
	allocations := func(count int) int {
		extra := runs(count)
		data := everyValueTypeFixture(t, extra...)
		var file *File
		allocs := testing.AllocsPerRun(1, func() {
			file = testcheck.Must(Parse(bytes.NewReader(data), uint64(len(data)), DefaultOptions()))(t)
		})
		for _, item := range append(everyValueType(), extra...) {
			if got, ok := file.MetadataValue(item.Key); !ok || !reflect.DeepEqual(got, item.Value) {
				t.Fatalf("metadata %q = %#v, want %#v", item.Key, got, item.Value)
			}
		}
		return int(allocs)
	}
	// The long run spans more than one read buffer of eight-byte fields.
	few, many := 16, 2*directoryReadBufferBytes/8
	if small, large := allocations(few), allocations(many); large-small != many-few {
		t.Fatalf("parse allocations grew from %d to %d over %d more entries per run, want one per owned string",
			small, large, many-few)
	}
}
