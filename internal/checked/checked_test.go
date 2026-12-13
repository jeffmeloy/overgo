package checked

import (
	"math"
	"testing"

	"overgo/internal/testcheck"
)

func TestSuffix(t *testing.T) {
	values := []int{1, 2, 3}
	got, ok := Suffix(values, 2)
	if !ok || len(got) != 2 || got[0] != 2 || got[1] != 3 {
		t.Fatalf("suffix=%v ok=%v", got, ok)
	}
	if _, ok := Suffix(values, 4); ok {
		t.Fatal("accepted oversized suffix")
	}
	if got, err := SuffixExact(values, 2); err != nil || len(got) != 2 {
		t.Fatalf("exact suffix=%v err=%v", got, err)
	}
	if _, err := SuffixExact(values, -1); err == nil {
		t.Fatal("accepted negative exact suffix")
	}
}

func TestPrefix(t *testing.T) {
	values := []int{1, 2, 3}
	got, ok := Prefix(values, 2)
	if !ok || len(got) != 2 || got[1] != 2 {
		t.Fatalf("prefix = %v, %t", got, ok)
	}
	if _, ok := Prefix(values, 4); ok {
		t.Fatal("oversized prefix accepted")
	}
}

func TestLength(t *testing.T) {
	testcheck.NoError(t, Length(make([]float32, 6), 2, 3))
	if err := Length(make([]float32, 5), 2, 3); err == nil {
		t.Fatal("accepted mismatched storage")
	}
}

func TestRows(t *testing.T) {
	if rows, err := Rows(make([]float32, 6), 3); err != nil || rows != 2 {
		t.Fatalf("rows=%d err=%v", rows, err)
	}
	if _, err := Rows(make([]float32, 5), 3); err == nil {
		t.Fatal("accepted unaligned rows")
	}
}

func TestCheckedArithmetic(t *testing.T) {
	const signedValue int64 = 7
	if value, ok := Uint64(signedValue); !ok || value != uint64(signedValue) {
		t.Fatalf("unsigned conversion = %d, %v", value, ok)
	}
	if _, ok := Uint64(-signedValue); ok {
		t.Fatal("negative conversion accepted")
	}
	if value, ok := Add64(1, 2, 3); !ok || value != 6 {
		t.Fatalf("sum = %d, %v", value, ok)
	}
	if _, ok := Add64(math.MaxUint64, 1); ok {
		t.Fatal("overflowing sum accepted")
	}
	if value, ok := Mul64(7, 8); !ok || value != 56 {
		t.Fatalf("product = %d, %v", value, ok)
	}
	if value, ok := DivExact64(56, 8); !ok || value != 7 {
		t.Fatalf("quotient = %d, %v", value, ok)
	}
	if _, ok := DivExact64(7, 0); ok {
		t.Fatal("zero divisor accepted")
	}
	if _, ok := DivExact64(7, 2); ok {
		t.Fatal("inexact quotient accepted")
	}
	if value, ok := DivExactInt(56, 8); !ok || value != 7 {
		t.Fatalf("integer quotient = %d, %v", value, ok)
	}
	if _, ok := DivExactInt(-1, 1); ok {
		t.Fatal("negative dividend accepted")
	}
	if _, ok := Mul64(math.MaxUint64, 2); ok {
		t.Fatal("overflowing product accepted")
	}
	if value, ok := MulInt(7, 8); !ok || value != 56 {
		t.Fatalf("integer product = %d, %v", value, ok)
	}
	if _, ok := MulInt(-1, 2); ok {
		t.Fatal("negative integer product accepted")
	}
	if value, ok := Align(33, 32); !ok || value != 64 {
		t.Fatalf("alignment = %d, %v", value, ok)
	}
	if value, ok := RoundUpMultiple(5, 5); !ok || value != 5 {
		t.Fatalf("round-up exact multiple = %d, %v", value, ok)
	}
	if value, ok := RoundUpMultiple(6, 5); !ok || value != 10 {
		t.Fatalf("round-up multiple = %d, %v", value, ok)
	}
	if _, ok := RoundUpMultiple(1, 0); ok {
		t.Fatal("zero round-up multiple accepted")
	}
}

func TestUnitInterval64(t *testing.T) {
	for _, value := range []float64{0, 0.5, 1} {
		if !UnitInterval64(value) {
			t.Fatalf("unit interval rejected %g", value)
		}
	}
	for _, value := range []float64{-0.1, 1.1, math.NaN(), math.Inf(1)} {
		if UnitInterval64(value) {
			t.Fatalf("unit interval accepted %g", value)
		}
	}
}

// TestAllFinite32IsFinite32OfEach: a slice is all finite exactly when Finite32 holds for each value, for every sign
// and exponent with the mantissas at the edges and the middle of their range, alone and among finite values at every
// position; an empty slice is all finite.
func TestAllFinite32IsFinite32OfEach(t *testing.T) {
	if !AllFinite32(nil) {
		t.Fatal("an empty slice is not all finite")
	}
	const signs, exponents = 2, 256
	for sign := range uint32(signs) {
		for exponent := range uint32(exponents) {
			for _, mantissa := range []uint32{0, 1, 0x400000, 0x7fffff} {
				value := math.Float32frombits(sign<<31 | exponent<<23 | mantissa)
				want := Finite32(value)
				for position := range 3 {
					values := []float32{1, -2, 3}
					values[position] = value
					if got := AllFinite32(values); got != want {
						t.Fatalf("AllFinite32 of %#x at %d = %v, want %v", math.Float32bits(value), position, got, want)
					}
				}
				if got := AllFinite32([]float32{value}); got != want {
					t.Fatalf("AllFinite32 of %#x alone = %v, want %v", math.Float32bits(value), got, want)
				}
			}
		}
	}
}
