package tensorstats

import (
	"cmp"
	"math"
	"slices"
)

// RankAgreement is how alike two scorings of the same units order them (KendallTauB).
type RankAgreement struct {
	// Units is how many units both scorings score.
	Units int
	// Tau is Kendall's tau-b: the pairs of units both scorings order alike less the pairs they order apart, over the
	// geometric mean of the pairs each scoring does not tie. 1 is every pair ordered alike, -1 every pair reversed.
	Tau float64
	// Noise is Tau's standard error by the jackknife: each unit left out in turn, the spread of the taus of the rest,
	// scaled by (Units-1)/Units. It assumes nothing of how the scores are distributed and draws nothing, so it asks for
	// no count of draws and no seed. Zero where leaving a unit out leaves either scoring tied throughout, so the rest
	// has no tau.
	Noise float64
}

// orderedPairs counts pairs of units by how two scorings order them: alike, apart, tied by the first or by the second
// (a pair either ties is neither alike nor apart), and in all.
type orderedPairs struct {
	alike, apart, tiedFirst, tiedSecond, all int
}

// count adds one pair, across and down being how the first and the second scoring order it (cmp.Compare).
func (pairs *orderedPairs) count(across, down int) {
	pairs.all++
	switch {
	case across == 0 || down == 0:
		if across == 0 {
			pairs.tiedFirst++
		}
		if down == 0 {
			pairs.tiedSecond++
		}
	case across == down:
		pairs.alike++
	default:
		pairs.apart++
	}
}

// without is the pairs less those of one unit: the pairs of the units left when it is left out.
func (pairs orderedPairs) without(unit orderedPairs) orderedPairs {
	return orderedPairs{
		alike: pairs.alike - unit.alike, apart: pairs.apart - unit.apart,
		tiedFirst: pairs.tiedFirst - unit.tiedFirst, tiedSecond: pairs.tiedSecond - unit.tiedSecond, all: pairs.all - unit.all,
	}
}

// tau is Kendall's tau-b of the pairs; false where either scoring ties every one of them.
func (pairs orderedPairs) tau() (float64, bool) {
	untied := float64(pairs.all-pairs.tiedFirst) * float64(pairs.all-pairs.tiedSecond)
	if untied == 0 {
		return 0, false
	}
	return float64(pairs.alike-pairs.apart) / math.Sqrt(untied), true
}

// KendallTauB is the rank agreement of two scorings of the same units, first[i] and second[i] scoring unit i: each
// pair of units counted once, and each unit's own pairs kept, so the tau of the units left as each is left out, for
// the jackknife's noise, is the whole's less that unit's pairs. ok is false where the two score unlike counts of
// units, a score is NaN, or either scoring ties every pair, so no tau is defined.
func KendallTauB(first, second []float64) (agreement RankAgreement, ok bool) {
	units := len(first)
	if units != len(second) || slices.ContainsFunc(first, math.IsNaN) || slices.ContainsFunc(second, math.IsNaN) {
		return RankAgreement{}, false
	}
	var whole orderedPairs
	each := make([]orderedPairs, units)
	for at := range units {
		for other := at + 1; other < units; other++ {
			across, down := cmp.Compare(first[at], first[other]), cmp.Compare(second[at], second[other])
			whole.count(across, down)
			each[at].count(across, down)
			each[other].count(across, down)
		}
	}
	tau, defined := whole.tau()
	if !defined {
		return RankAgreement{}, false
	}
	agreement = RankAgreement{Units: units, Tau: tau}
	rest := make([]float64, units)
	var sum float64
	for at, unit := range each {
		left, defined := whole.without(unit).tau()
		if !defined {
			return agreement, true
		}
		rest[at] = left
		sum += left
	}
	agreement.Noise = jackknifeError(rest, sum)
	return agreement, true
}

// jackknifeError is the jackknife's standard error of a statistic from its values with each unit left out in turn,
// rest, and their sum.
func jackknifeError(rest []float64, sum float64) float64 {
	units := float64(len(rest))
	mean := sum / units
	var spread float64
	for _, left := range rest {
		spread += (left - mean) * (left - mean)
	}
	return math.Sqrt((units - 1) / units * spread)
}
