package tensorstats

import (
	"cmp"
	"math"
	"slices"
	"testing"
)

// scoredAlike is Kendall's tau-b of two scorings counted from its definition, apart from KendallTauB: the sum over
// pairs of the product of the signs of their differences, over the geometric mean of the pairs neither scoring ties;
// false where either ties every pair.
func scoredAlike(first, second []float64) (float64, bool) {
	sign := func(value float64) int {
		switch {
		case value > 0:
			return 1
		case value < 0:
			return -1
		}
		return 0
	}
	var concordance, pairs, tiedFirst, tiedSecond int
	for at := range first {
		for other := range first[:at] {
			across, down := sign(first[at]-first[other]), sign(second[at]-second[other])
			concordance += across * down
			pairs++
			if across == 0 {
				tiedFirst++
			}
			if down == 0 {
				tiedSecond++
			}
		}
	}
	untied := float64(pairs-tiedFirst) * float64(pairs-tiedSecond)
	if untied == 0 {
		return 0, false
	}
	return float64(concordance) / math.Sqrt(untied), true
}

// TestKendallTauB holds the rank agreement of two scorings to Kendall's tau-b counted from its definition and to its
// jackknife error computed by leaving each unit out and counting the rest again.
//
// SciPy's documented example (scipy.stats.kendalltau: x = 12, 2, 1, 12, 2 and y = 1, 4, 7, 1, 0) orders 2 pairs alike
// and 6 apart, ties 2 pairs by x and 1 by y, of 10, so its tau-b is -4 over the root of 8 times 9, the -0.4714 SciPy
// prints. Every pair of scorings of up to five units over three levels, ties throughout, reads the tau its pairs give
// and the noise its units left out give, the noise zero where a unit left out leaves the rest without a tau. Unlike
// counts of units, a NaN score, one unit and a scoring tied throughout define no tau.
func TestKendallTauB(t *testing.T) {
	t.Parallel()
	scipy, ok := KendallTauB([]float64{12, 2, 1, 12, 2}, []float64{1, 4, 7, 1, 0})
	if !ok || scipy.Units != 5 || scipy.Tau != -4/math.Sqrt(8*9) {
		t.Fatalf("SciPy's example reads %+v (%t), want tau-b -4/sqrt(72) on 5 units", scipy, ok)
	}
	const levels = 3
	for units := range 6 {
		var scorings [][]float64
		for code := range int(math.Pow(levels, float64(units))) {
			scoring := make([]float64, units)
			for at := range scoring {
				scoring[at] = float64(code % levels)
				code /= levels
			}
			scorings = append(scorings, scoring)
		}
		for _, first := range scorings {
			for _, second := range scorings {
				got, ok := KendallTauB(first, second)
				tau, defined := scoredAlike(first, second)
				if ok != defined || ok && (got.Tau != tau || got.Units != units) {
					t.Fatalf("%v against %v reads %+v (%t), want tau %v (%t) on %d units", first, second, got, ok, tau, defined, units)
				}
				if !ok {
					continue
				}
				rest, everyDefined := make([]float64, units), true
				var sum float64
				for at := range units {
					left, leftDefined := scoredAlike(slices.Delete(slices.Clone(first), at, at+1), slices.Delete(slices.Clone(second), at, at+1))
					rest[at], sum, everyDefined = left, sum+left, everyDefined && leftDefined
				}
				var noise float64
				if everyDefined {
					mean := sum / float64(units)
					var spread float64
					for _, left := range rest {
						spread += (left - mean) * (left - mean)
					}
					noise = math.Sqrt(float64(units-1) / float64(units) * spread)
				}
				if got.Noise != noise {
					t.Fatalf("%v against %v reads noise %v, want %v from its units left out in turn", first, second, got.Noise, noise)
				}
			}
		}
	}
	for _, undefined := range [][2][]float64{
		{{1, 2}, {1, 2, 3}}, {{1, math.NaN()}, {1, 2}}, {{1}, {1}}, {{2, 2, 2}, {1, 2, 3}},
	} {
		if got, ok := KendallTauB(undefined[0], undefined[1]); ok {
			t.Errorf("%v against %v reads %+v, want no tau", undefined[0], undefined[1], got)
		}
	}
}

// TestKendallTauBDepthLevels compares each occupied depth bin and its
// leave-one-pixel-out counts with direct enumeration, including joint ties.
func TestKendallTauBDepthLevels(t *testing.T) {
	t.Parallel()
	type counter interface {
		byLevel([]float64, []float64) []orderedPairs
	}
	var whole orderedPairs
	count, ok := any(&whole).(counter)
	if !ok {
		t.Fatal("full depth maps still require one comparison per pixel pair")
	}
	x, y := make([]float64, 2048), make([]float64, 2048)
	for i := range x {
		x[i] = float64(i % 256)
		y[i] = float64((i*i + i/512) % 256)
	}
	bins := count.byLevel(x, y)
	if len(bins) != 256*256 {
		t.Fatal("expected one counter per pair of byte levels", len(bins))
	}
	var total orderedPairs
	each := make([]orderedPairs, len(x))
	for i := range x {
		for j := range x[:i] {
			a, b := cmp.Compare(x[i], x[j]), cmp.Compare(y[i], y[j])
			total.count(a, b)
			each[i].count(a, b)
			each[j].count(a, b)
		}
	}
	if whole != total {
		t.Fatal("wrong concordance or tie counts", whole, total)
	}
	var sum float64
	rest := make([]float64, len(x))
	for i, pairs := range each {
		if got := bins[int(x[i])*256+int(y[i])]; got != pairs {
			t.Fatal("wrong counts at", i, got, pairs)
		}
		rest[i], _ = total.without(pairs).tau()
		sum += rest[i]
	}
	tau, _ := total.tau()
	got, ok := KendallTauB(x, y)
	if !ok || got.Tau != tau || got.Noise != jackknifeError(rest, sum) || got.Units != len(x) {
		t.Fatal("changed depth rank or jackknife", got)
	}
	for _, v := range []float64{-1, 0.5, 256, math.Inf(1)} {
		y[len(y)-1] = v
		var rejected orderedPairs
		if any(&rejected).(counter).byLevel(x, y) != nil || rejected != (orderedPairs{}) {
			t.Fatalf("rounded %v or leaked counts into the general scorer", v)
		}
		got, ok = KendallTauB(y, x)
		want, defined := scoredAlike(y, x)
		if !ok || !defined || got.Tau != want {
			t.Fatal("changed general rank", v, got, want)
		}
	}
	const pixels = 1024 * 1024
	first, second := make([]float64, pixels), make([]float64, pixels)
	for i := range first {
		first[i] = float64(i % 256)
		second[i] = 255 - first[i]
	}
	if r, ok := KendallTauB(first, second); !ok || r.Units != pixels || r.Tau != -1 || r.Noise != 0 {
		t.Fatal("lost depth pairs above 32 bits", r)
	}
	clear(second)
	if _, ok := KendallTauB(first, second); ok {
		t.Fatal("constant depth defined a rank")
	}
}
