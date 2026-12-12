// Package pyrepr writes values as CPython's repr writes them, for documents
// and messages that must match what a Python reference wrote byte for byte.
package pyrepr

import (
	"math"
	"strconv"
	"strings"

	"overgo/internal/binaryschema"
)

// Python's repr writes a float in fixed notation when its decimal exponent is
// from -4 up to, and not including, 16.
const (
	fixedFrom  = -4
	fixedBelow = 16
)

// Float writes a float as Python's repr does: nan, inf and -inf by name, and
// otherwise the shortest digits that read back as the same float, in fixed
// notation with a fraction always shown when the decimal exponent is from -4
// up to, and not including, 16, and in exponent notation outside that.
func Float(value float64) string {
	switch {
	case math.IsNaN(value):
		return "nan"
	case math.IsInf(value, 1):
		return "inf"
	case math.IsInf(value, -1):
		return "-inf"
	}
	scientific := strconv.FormatFloat(value, 'e', -1, binaryschema.Width64Bits)
	_, exponentText, _ := strings.Cut(scientific, "e")
	if exponent, _ := strconv.Atoi(exponentText); exponent < fixedFrom || exponent >= fixedBelow {
		return scientific
	}
	fixed := strconv.FormatFloat(value, 'f', -1, binaryschema.Width64Bits)
	if strings.Contains(fixed, ".") {
		return fixed
	}
	return fixed + ".0"
}
