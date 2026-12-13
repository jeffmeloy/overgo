package trainingprogram

import (
	"math"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestRateReadsThePlansParameterCount pins the rate Qwen2.5-0.5B runs at, from every parameter of its plan, its frozen
// lexical table among them, against the higher rate of counting only what it trains, which held out worse (OptimizerPolicy).
func TestRateReadsThePlansParameterCount(t *testing.T) {
	t.Parallel()
	// The judged rate is recorded to four significant digits: the rate holds to half its last digit.
	const plan, recorded = 494032768, "6.078e-06"
	measured := testcheck.Must(strconv.ParseFloat(recorded, 64))(t)
	mantissa, exponent, _ := strings.Cut(recorded, "e")
	_, digits, _ := strings.Cut(mantissa, ".")
	power := testcheck.Must(strconv.Atoi(exponent))(t)
	config := testcheck.Must(BuiltinOptimizerPolicy().Config(plan))(t)
	if math.Abs(config.BaseLearningRate-measured) > math.Pow10(power-len(digits))/2 {
		t.Fatalf("the plan's rate = %g, want the %g that was judged", config.BaseLearningRate, measured)
	}
}
