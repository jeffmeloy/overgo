package tensorstats

// The non-inferiority of a candidate to a control from paired trials: whether it loses no more than a practical limit
// fixed in advance (BoundLoss, the one-sided confidence bounds on the mean paired loss EstimateLoss reads), and how many
// trials a control-only (A/A) calibration's spread takes to tell (NoninferiorityTrials, the paired non-inferiority
// sample size), both with Student's quantiles (StudentTQuantile). Nothing here knows what is measured: a loss is the
// control's reading less the candidate's where more of it is better, the reverse where less is, and the limit is the
// caller's, fixed before the trials, so no spread the trials read can widen it.

import "math"

// LossEstimate is a mean paired loss read from trials (EstimateLoss): the mean of each order's mean loss, the spread of the losses
// within the orders, the estimate's standard error, and the degrees of freedom the spread leaves, the trials less one
// for each order.
type LossEstimate struct {
	Loss          float64
	Deviation     float64
	StandardError float64
	Freedom       int
}

// EstimateLoss estimates the mean paired loss of trials grouped by the order each ran its arms in: one group for trials whose
// order does not vary, or one for each order a design alternates, as an AB/BA crossover's two. The estimate is the mean
// of the groups' means, so what running first or second does to a trial, which moves the orders' means oppositely,
// leaves it; the spread is the root of each loss's squared distance from its own group's mean, pooled over the trials
// less one for each group, so that order effect stays out of it too; and the standard error is the spread over the
// count of groups times the root of the sum of each group's reciprocal count, the spread over the root of the trials
// where the groups are as large. With one group these are the paired t test's mean, standard deviation and standard
// error. Groups without a trial in each, or with no degree of freedom left, have no estimate.
func EstimateLoss(orders ...[]float64) (LossEstimate, bool) {
	trials := 0
	for _, order := range orders {
		trials += len(order)
	}
	estimate := LossEstimate{Freedom: trials - len(orders)}
	if len(orders) == 0 || estimate.Freedom <= 0 {
		return LossEstimate{}, false
	}
	var squares, reciprocals float64
	for _, order := range orders {
		if len(order) == 0 {
			return LossEstimate{}, false
		}
		mean := 0.0
		for _, loss := range order {
			mean += loss / float64(len(order))
		}
		for _, loss := range order {
			squares += (loss - mean) * (loss - mean)
		}
		estimate.Loss += mean / float64(len(orders))
		reciprocals += 1 / float64(len(order))
	}
	estimate.Deviation = math.Sqrt(squares / float64(estimate.Freedom))
	estimate.StandardError = estimate.Deviation / float64(len(orders)) * math.Sqrt(reciprocals)
	return estimate, true
}

// LossBound is an estimate judged against a limit (BoundLoss): the limit, the one-sided lower and upper confidence bounds on the
// mean loss, and whether the upper lies below the limit (Held: the candidate loses less than it) or the lower above it
// (Broken: the candidate loses more). Neither is too little evidence to tell, which retains the incumbent.
type LossBound struct {
	Limit  float64
	Lower  float64
	Upper  float64
	Held   bool
	Broken bool
}

// BoundLoss bounds the mean loss estimate reads (EstimateLoss) at a one-sided confidence, Student's quantile at confidence and
// the estimate's degrees of freedom times its standard error either side of it, and judges each bound against limit.
func BoundLoss(estimate LossEstimate, limit, confidence float64) LossBound {
	reach := StudentTQuantile(confidence, estimate.Freedom) * estimate.StandardError
	bound := LossBound{Limit: limit, Lower: estimate.Loss - reach, Upper: estimate.Loss + reach}
	bound.Held, bound.Broken = bound.Upper < limit, bound.Lower > limit
	return bound
}

// NoninferiorityTrials is the fewest trials, as many in each of orders groups (EstimateLoss), at which a candidate whose losses spread as a
// control-only calibration's did (deviation, EstimateLoss's Deviation of control against control) and whose true loss is none
// holds limit (BoundLoss) with chance power: the upper bound sits t(confidence) standard errors above the estimate, and the
// estimate sits t(power) standard errors below its truth or less with chance power, so the trials n are the fewest
// with (t(confidence, ν) + t(power, ν)) · deviation / √n at most limit, ν = n − orders and t Student's quantile, the
// paired non-inferiority sample size with Student's quantiles in place of the normal's. The trials grow as either
// quantile or the spread does and shrink as the limit grows; no spread moves the limit. They are found by doubling the
// trials an order past the fewest that hold and bisecting back, so their cost grows with them. A limit above none and a
// confidence and a power each a ValidLevel are the caller's.
func NoninferiorityTrials(limit, deviation, confidence, power float64, orders int) int {
	// holds reports whether each reaches trials an order hold limit.
	holds := func(each int) bool {
		trials := each * orders
		freedom := trials - orders
		return freedom > 0 && (StudentTQuantile(confidence, freedom)+StudentTQuantile(power, freedom))*
			deviation/math.Sqrt(float64(trials)) <= limit
	}
	short, enough := 0, 1
	for !holds(enough) {
		short, enough = enough, 2*enough
	}
	for enough-short > 1 {
		if middle := short + (enough-short)/2; holds(middle) {
			enough = middle
		} else {
			short = middle
		}
	}
	return enough * orders
}

// ValidLevel reports whether level is a confidence or power that decides something: above the chance Student's
// distribution reaches at zero, its median, where a bound sits on the estimate itself and says no more than a coin, and
// below one, where it sits nowhere.
func ValidLevel(level float64) bool {
	return level > StudentT(0, 1) && level < 1
}
