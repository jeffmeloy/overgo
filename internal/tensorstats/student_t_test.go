package tensorstats

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestStudentTQuantileIsThePublishedTable holds Student's quantiles to NIST/SEMATECH's published table of the t
// distribution's critical values (testdata/student_t_critical_values.json, its rows from one to a hundred degrees at
// six probabilities from 0.90 to 0.999), each printed rounded to the table's decimals: a quantile lies within half a
// unit of the last printed place of the value printed for it.
func TestStudentTQuantileIsThePublishedTable(t *testing.T) {
	var table struct {
		Source        string    `json:"source"`
		Decimals      int       `json:"decimals"`
		Probabilities []float64 `json:"probabilities"`
		Rows          []struct {
			Freedom int       `json:"freedom"`
			Values  []float64 `json:"values"`
		} `json:"rows"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join("testdata", "student_t_critical_values.json")))(t), &table))
	printed := half * math.Pow(10, -float64(table.Decimals))
	if table.Source == "" || len(table.Rows) == 0 {
		t.Fatalf("the published table names no source or holds no rows")
	}
	for _, row := range table.Rows {
		if len(row.Values) != len(table.Probabilities) {
			t.Fatalf("the table's row at %d degrees holds %d values for %d probabilities", row.Freedom, len(row.Values), len(table.Probabilities))
		}
		for index, p := range table.Probabilities {
			if got := StudentTQuantile(p, row.Freedom); math.Abs(got-row.Values[index]) > printed {
				t.Errorf("StudentTQuantile(%g, %d) = %.6f, want the table's %.3f within %g", p, row.Freedom, got, row.Values[index], printed)
			}
		}
	}
}

// TestStudentTIsItsClosedForms holds Student's t distribution to the closed forms of its first degrees (the special
// cases every reference tabulates), each derived apart from the sum the package takes: one degree is the Cauchy
// distribution, 1/2 + atan(t)/π, two are 1/2 + t/(2√(2+t²)), three are 1/2 + (u/(1+u²) + atan(u))/π at u = t/√3, four
// are 1/2 + (3/8)(t/√(1+t²/4))(1 − t²/(12(1+t²/4))), and five are 1/2 + (u/(1+u²)(1 + 2/(3(1+u²))) + atan(u))/π at
// u = t/√5, which reach the odd and the even sum's second terms. Each quantile at one and two degrees is its closed
// form, tan(π(p − 1/2)) and (2p − 1)√(2/(4p(1 − p))), within the roundings over the density there, and at every degree
// to sixty-four the distribution of the quantile is p again and the quantile of 1 − p its negation. Both computations'
// float64 roundings bound each difference, on probabilities whose terms sum to at most one.
func TestStudentTIsItsClosedForms(t *testing.T) {
	forms := map[int]func(float64) float64{
		1: func(t float64) float64 { return half + math.Atan(t)/math.Pi },
		2: func(t float64) float64 { return half + t/(2*math.Sqrt(2+t*t)) },
		3: func(t float64) float64 {
			u := t / math.Sqrt(3)
			return half + (u/(1+u*u)+math.Atan(u))/math.Pi
		},
		4: func(t float64) float64 {
			x := 1 + t*t/4
			return half + 3.0/8*(t/math.Sqrt(x))*(1-t*t/(12*x))
		},
		5: func(t float64) float64 {
			u := t / math.Sqrt(5)
			x := 1 + u*u
			return half + (u/x*(1+2/(3*x))+math.Atan(u))/math.Pi
		},
	}
	// Each side rounds fewer than thirty-two times at five degrees: the sum's square root, quotient, arctangent, sine
	// and cosine, two terms of three products each and the halves on one side, the closed form's on the other.
	const roundings = 32
	points := []float64{-40, -6.5, -2.015, -1, -0.25, 0, 0.125, 0.7, 1.533, 2.132, 3.365, 12.5, 300}
	for freedom, form := range forms {
		got, want := make([]float64, len(points)), make([]float64, len(points))
		for index, point := range points {
			got[index], want[index] = StudentT(point, freedom), form(point)
		}
		testcheck.RequireRounded(t, "StudentT at the closed form's degrees", got, want, 0, roundings, 1)
	}
	probabilities := []float64{0.0125, 0.25, half, 0.8, 0.9, 0.95, 0.975, 0.99, 0.999}
	// quantiles are the closed-form quantiles at one and two degrees, each with its density, the distribution's slope.
	quantiles := map[int]struct{ quantile, density func(float64) float64 }{
		1: {func(p float64) float64 { return math.Tan(math.Pi * (p - half)) }, func(t float64) float64 { return 1 / (math.Pi * (1 + t*t)) }},
		2: {func(p float64) float64 { return (2*p - 1) * math.Sqrt(2/(4*p*(1-p))) }, func(t float64) float64 { return math.Pow(2+t*t, -1.5) }},
	}
	for freedom, form := range quantiles {
		for _, p := range probabilities {
			got, want := StudentTQuantile(p, freedom), form.quantile(p)
			// The bisection stops where the distribution's roundings no longer order its midpoint: their error, the
			// closed form's and the code's together, divided by the slope there, beside the closed form's own error.
			bound := testcheck.MixedRoundingBound(0, 2*roundings, 1)/form.density(want) + testcheck.MixedRoundingBound(0, roundings, math.Abs(want))
			if math.Abs(got-want) > bound {
				t.Errorf("StudentTQuantile(%g, %d) = %.17g, want %.17g within %g", p, freedom, got, want, bound)
			}
		}
	}
	for freedom := 1; freedom <= 64; freedom++ {
		for _, p := range probabilities {
			quantile := StudentTQuantile(p, freedom)
			if mirrored := StudentTQuantile(1-p, freedom); mirrored != -quantile {
				t.Errorf("StudentTQuantile(%g, %d) = %g and at %g %g, want its negation", p, freedom, quantile, 1-p, mirrored)
			}
			bound := testcheck.MixedRoundingBound(0, roundings+2*freedom, 1)
			if got := StudentT(quantile, freedom); math.Abs(got-p) > bound {
				t.Errorf("StudentT(StudentTQuantile(%g, %d)) = %.17g, want %g within %g", p, freedom, got, p, bound)
			}
		}
	}
}
