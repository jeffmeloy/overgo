package binaryschema

import (
	"encoding/binary"
	"hash"
	"math"
	"sync"
)

const (
	// BitsPerByte is the bit width of Go's byte and supported wire bytes.
	BitsPerByte = 8
	// Uint8Bytes is the storage width of an unsigned 8-bit scalar.
	Uint8Bytes = 1
	// Uint16Bytes is the storage width of an unsigned 16-bit scalar.
	Uint16Bytes = 2
	// Uint32Bytes is the storage width of an unsigned 32-bit scalar.
	Uint32Bytes = 4
	// Uint64Bytes is the storage width of an unsigned 64-bit scalar.
	Uint64Bytes = 8
	// Width32Bits is the bit width of a 32-bit scalar.
	Width32Bits = Uint32Bytes * BitsPerByte
	// Width64Bits is the bit width of a 64-bit scalar.
	Width64Bits = Uint64Bytes * BitsPerByte
	// ByteValueCount is the number of distinct byte values.
	ByteValueCount = 1 << BitsPerByte
	// BinaryRadix is the base of binary textual encoding.
	BinaryRadix = 2
	// OctalRadix is the base of octal textual encoding.
	OctalRadix = 8
	// DecimalRadix is the base of decimal textual encoding.
	DecimalRadix = 10
	// HexRadix is the base of hexadecimal textual encoding.
	HexRadix = 16
	// NibbleBits is the bit width of one hexadecimal digit.
	NibbleBits = BitsPerByte / 2
	// NibbleMask isolates the low nibble of a byte.
	NibbleMask = 1<<NibbleBits - 1
)

// Fixed: byte order for fixed-width scalar storage.
type Fixed struct {
	Order binary.ByteOrder
}

var LittleEndian = Fixed{Order: binary.LittleEndian}

func (s Fixed) Uint16(data []byte) uint16 {
	return s.Order.Uint16(data)
}

func (s Fixed) Uint32(data []byte) uint32 {
	return s.Order.Uint32(data)
}

func (s Fixed) Uint64(data []byte) uint64 {
	return s.Order.Uint64(data)
}

// Float32 decodes one IEEE 754 binary32 value in the fixed schema's byte order.
func (s Fixed) Float32(data []byte) float32 {
	return math.Float32frombits(s.Uint32(data))
}

func (s Fixed) PutUint16(data []byte, value uint16) {
	s.Order.PutUint16(data, value)
}

func (s Fixed) PutUint32(data []byte, value uint32) {
	s.Order.PutUint32(data, value)
}

func (s Fixed) PutUint64(data []byte, value uint64) {
	s.Order.PutUint64(data, value)
}

// HashUint64 adds value to digest as its Uint64Bytes little-endian bytes.
func HashUint64(digest hash.Hash, value uint64) {
	var encoded [Uint64Bytes]byte
	binary.LittleEndian.PutUint64(encoded[:], value)
	_, _ = digest.Write(encoded[:])
}

func (s Fixed) Float32s(values []float32) []byte {
	data := make([]byte, len(values)*Uint32Bytes)
	for index, value := range values {
		s.PutUint32(data[index*Uint32Bytes:], math.Float32bits(value))
	}
	return data
}

// ReadPayload fills a weight with disjoint positioned reads. Eight reads
// above 2 MiB cut Klein and Qwen3 payload time from 1.29 to 0.25 seconds.
// The callback must support simultaneous reads in arbitrary order.
func ReadPayload(dst []byte, read func(uint64, []byte) error) error {
	const readers = 8
	if len(dst) < 2<<20 {
		return read(0, dst)
	}
	var group sync.WaitGroup
	var errs [readers]error
	stride := len(dst) / readers
	for i := range readers {
		group.Go(func() {
			start, end := i*stride, (i+1)*stride
			if i == readers-1 {
				end = len(dst)
			}
			errs[i] = read(uint64(start), dst[start:end:end])
		})
	}
	group.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
