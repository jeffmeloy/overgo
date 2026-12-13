package tensorstats

import (
	"math"
	"slices"
	"testing"
)

// TestPairedLossIsBoundAgainstAFixedLimit estimates paired losses and judges and sizes them.
//
// One group is the paired t test: losses 1, 2, 3 and 6 read a mean of 3, a spread of √(14/3) over 3 degrees and a
// standard error of half that. Two orders whose losses alternate a quarter and a half about none read the same
// estimate, spread and standard error with 3 added to one order and taken from the other, as an arm that runs second
// faster by 3 does, while the same losses as one group spread past 3. No groups, one trial, or an order without a trial
// have no estimate.
//
// The bounds sit Student's quantile at the confidence and the estimate's degrees, times its standard error, either side
// of the estimate: the upper below the limit holds it, the lower above it breaks it, and between them neither, however
// near the estimate.
//
// The trials are the fewest the published t table (NIST/SEMATECH 1.3.6.7.2, testdata/student_t_critical_values.json, which TestStudentTQuantileIsThePublishedTable holds the quantiles to) says
// resolve the limit. At 0.95 confidence and 0.90 power, a spread of 1 and a limit of 1 take 12 trials in two orders,
// (1.812 + 1.372)/√12 = 0.919 at 10 degrees against (1.860 + 1.397)/√10 = 1.030 at 8; a limit of 2 takes 6,
// (2.132 + 1.533)/√6 = 1.496 against (2.920 + 1.886)/√4 = 2.403; and a limit of 1.5 takes 6 in one order,
// (2.015 + 1.476)/√6 = 1.425 against (2.132 + 1.533)/√5 = 1.639. No spread takes the fewest trials with a degree of
// freedom, 2 in one order and 4 in two. Across limits and spreads the trials are the fewest that hold, more spread
// never takes fewer and a wider limit never more. Only a confidence or power above one half and below one is a valid
// level.
func TestPairedLossIsBoundAgainstAFixedLimit(t *testing.T) {
	single, ok := EstimateLoss([]float64{1, 2, 3, 6})
	if want := math.Sqrt(14.0 / 3); !ok || single.Loss != 3 || single.Deviation != want || single.StandardError != want/2 || single.Freedom != 3 {
		t.Errorf("one group of 1, 2, 3 and 6 = %+v, %t, want a mean of 3, a spread of %g over 3 degrees and half that its standard error", single, ok, want)
	}
	even, odd := []float64{0.5, -0.5, 0.25, -0.25}, []float64{-0.5, 0.5, -0.25, 0.25}
	shift := func(losses []float64, by float64) []float64 {
		shifted := slices.Clone(losses)
		for index := range shifted {
			shifted[index] += by
		}
		return shifted
	}
	balanced, _ := EstimateLoss(even, odd)
	ordered, ok := EstimateLoss(shift(even, 3), shift(odd, -3))
	if !ok || ordered != balanced || ordered.Freedom != 6 {
		t.Errorf("two orders, the arm run second 3 faster = %+v, %t, want %+v, as without the order effect", ordered, ok, balanced)
	}
	if pooled, _ := EstimateLoss(slices.Concat(shift(even, 3), shift(odd, -3))); pooled.Deviation <= 3 {
		t.Errorf("the same losses as one group spread %g, want past the order effect of 3", pooled.Deviation)
	}
	for name, orders := range map[string][][]float64{"no groups": nil, "one trial": {{1}}, "an empty order": {{1, 2}, {}}} {
		if estimate, ok := EstimateLoss(orders...); ok {
			t.Errorf("%s = %+v, want no estimate", name, estimate)
		}
	}

	reach := StudentTQuantile(0.95, single.Freedom) * single.StandardError
	for name, test := range map[string]struct {
		limit        float64
		held, broken bool
	}{
		"a limit past the upper bound":   {single.Loss + 2*reach, true, false},
		"a limit below the lower bound":  {single.Loss - 2*reach, false, true},
		"a limit just past the estimate": {single.Loss + reach/2, false, false},
	} {
		bound := BoundLoss(single, test.limit, 0.95)
		if bound.Upper != single.Loss+reach || bound.Lower != single.Loss-reach || bound.Limit != test.limit || bound.Held != test.held || bound.Broken != test.broken {
			t.Errorf("%s: BoundLoss = %+v, want bounds %g either side of %g, held %t and broken %t", name, bound, reach, single.Loss, test.held, test.broken)
		}
	}

	for name, test := range map[string]struct {
		limit, deviation float64
		orders, want     int
	}{
		"a limit of 1 in two orders":  {1, 1, 2, 12},
		"a limit of 2 in two orders":  {2, 1, 2, 6},
		"a limit of 1.5 in one order": {1.5, 1, 1, 6},
		"no spread in one order":      {1, 0, 1, 2},
		"no spread in two orders":     {1, 0, 2, 4},
	} {
		if got := NoninferiorityTrials(test.limit, test.deviation, 0.95, 0.90, test.orders); got != test.want {
			t.Errorf("%s: NoninferiorityTrials = %d, want %d", name, got, test.want)
		}
	}
	// holds is whether trials in orders orders resolve limit at deviation, as NoninferiorityTrials defines it.
	holds := func(trials, orders int, limit, deviation float64) bool {
		freedom := trials - orders
		return freedom > 0 && (StudentTQuantile(0.95, freedom)+StudentTQuantile(0.8, freedom))*deviation/math.Sqrt(float64(trials)) <= limit
	}
	for _, orders := range []int{1, 2} {
		previous := 0
		for _, deviation := range []float64{0.05, 0.2, 0.5, 1, 3} {
			wider := math.MaxInt
			for _, limit := range []float64{0.1, 0.33, 1, 2.5} {
				trials := NoninferiorityTrials(limit, deviation, 0.95, 0.8, orders)
				if trials%orders != 0 || !holds(trials, orders, limit, deviation) || holds(trials-orders, orders, limit, deviation) || trials > wider {
					t.Errorf("NoninferiorityTrials(%g, %g, 0.95, 0.8, %d) = %d, want the fewest multiple of %d that holds, no more than a narrower limit's %d", limit, deviation, orders, trials, orders, wider)
				}
				wider = trials
			}
			if spread := NoninferiorityTrials(0.33, deviation, 0.95, 0.8, orders); spread < previous {
				t.Errorf("a spread of %g in %d orders takes %d trials, fewer than a smaller spread's %d", deviation, orders, spread, previous)
			} else {
				previous = spread
			}
		}
	}
	for level, want := range map[float64]bool{0.5: false, 1: false, 0.95: true, 0.8: true, 0.25: false} {
		if ValidLevel(level) != want {
			t.Errorf("ValidLevel(%g) = %t, want %t", level, !want, want)
		}
	}
}
