package pyrepr

import (
	"math"
	"testing"
)

// TestFloatMatchesPythonsRepr holds Float to what CPython 3.13's repr wrote
// for each value: the cases the three formatters it replaces were held to
// (the credit-g requests, Jinja templates and the calibration port's
// messages), and the edges of the format: shortest round-trip digits, the
// exponent thresholds at 1e16 and 1e-4 from both sides, negative zero,
// infinities and nan, the extreme finite values, and integers as floats.
func TestFloatMatchesPythonsRepr(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		value float64
		want  string
	}{
		{3, "3.0"},
		{2.562648, "2.562648"},
		{0, "0.0"},
		{math.Copysign(0, -1), "-0.0"},
		{0.0001, "0.0001"},
		{0.00009999, "9.999e-05"},
		{0.00001234, "1.234e-05"},
		{1e-06, "1e-06"},
		{-1e-05, "-1e-05"},
		{123456.789012, "123456.789012"},
		{1e15, "1000000000000000.0"},
		{9999999999999998, "9999999999999998.0"},
		{1 << 53, "9007199254740992.0"},
		{1e16, "1e+16"},
		{123456789012345680, "1.2345678901234568e+17"},
		{1e22, "1e+22"},
		{1e100, "1e+100"},
		{1.5e300, "1.5e+300"},
		{math.MaxFloat64, "1.7976931348623157e+308"},
		{math.SmallestNonzeroFloat64, "5e-324"},
		{0.1, "0.1"},
		{0.30000000000000004, "0.30000000000000004"},
		{0.5, "0.5"},
		{-1.5, "-1.5"},
		{math.Inf(1), "inf"},
		{math.Inf(-1), "-inf"},
		{math.NaN(), "nan"},
	} {
		if got := Float(test.value); got != test.want {
			t.Errorf("Float(%v) = %q, want %q", test.value, got, test.want)
		}
	}
}
