package main

import (
	"slices"
	"testing"

	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
)

// carried is a matched comparison's entry drawn anew, with each measure's own history carried over from earlier, the
// document's entry for the same request before the refresh. Readings that changed leave the ones the measure was
// frozen on as Prior, and Prior moves up only to readings that beat it outright, so a slow fall cannot walk away
// from the freeze one refresh at a time. A measure that was owed keeps the Prior it had, and none where it never
// froze or where its readings are now counted differently, as when one session's became several sessions' (SQA-994).
// The refresh of the scorecard's document passes every entry through it (holdMatchedReferences).
func carried(newer, earlier scorecard.WorkflowReference) scorecard.WorkflowReference {
	if newer.Matched == nil || earlier.Matched == nil {
		return newer
	}
	comparison := *newer.Matched
	comparison.Measures = slices.Clone(comparison.Measures)
	for i, m := range comparison.Measures {
		for _, before := range earlier.Matched.Measures {
			// Readings of another count were taken another way, one session against several, and rank differently.
			if before.Name != m.Name || before.Start != m.Start || len(before.Native) != len(m.Native) {
				continue
			}
			m.Prior = before.Prior
			// Readings beat the ones held outright when none of them is worse than any of those.
			beat := !slices.ContainsFunc(before.Native, func(reading float64) bool {
				return slices.ContainsFunc(before.Prior, func(held float64) bool {
					advantage, _ := before.Direction.Advantage(reading, held)
					return advantage < 0
				})
			})
			if !slices.Equal(m.Native, before.Native) && before.Owed() == "" && beat {
				m.Prior = before.Native
			}
			comparison.Measures[i] = m
		}
	}
	newer.Matched = &comparison
	return newer
}

// TestAMatchedRefreshKeepsTheReadingsThatFrozeIt refreshes a matched comparison's readings five times over, as
// -update-matched does from newer draws, and reads what each measure is held to afterwards. The readings a measure
// froze on outlive the refresh that replaces them, a fall cannot replace them, and only readings that beat them
// outright and stood through a refresh take their place. A measure that never froze is held to nothing of its own.
func TestAMatchedRefreshKeepsTheReadingsThatFrozeIt(t *testing.T) {
	t.Parallel()
	stock := []float64{1436, 1440, 1451}
	entry := func(warm, overlapping []float64) scorecard.WorkflowReference {
		measure := func(name string, native []float64) scorecard.MatchedMeasure {
			return scorecard.MatchedMeasure{Name: name, Unit: "ms", Direction: runrecord.DirectionMinimize, Native: native, Reference: stock}
		}
		return scorecard.WorkflowReference{Model: "fixture-still", Variant: "fixed", Matched: &scorecard.MatchedComparison{
			Measures: []scorecard.MatchedMeasure{measure("warm", warm), measure("save", overlapping)},
		}}
	}
	froze, fell, beat, near := []float64{1338, 1347, 1352}, []float64{1500, 1510, 1520}, []float64{1300, 1301, 1302}, []float64{1299, 1301, 1303}
	held := entry(froze, []float64{1430, 1445, 1460})
	for i, step := range []struct {
		warm, prior []float64
		why         string
	}{
		{froze, nil, "the same readings hold a measure to nothing new"},
		{fell, froze, "newer readings leave the ones that froze the measure"},
		{beat, froze, "a fall never becomes what the measure is held to"},
		{near, beat, "readings that beat the held ones outright, and stood through a refresh, take their place"},
		{froze, beat, "readings that only overlap the ones held do not replace them"},
	} {
		held = carried(entry(step.warm, []float64{1431 + float64(i), 1445, 1460}), held)
		if warm := held.Matched.Measures[0]; !slices.Equal(warm.Prior, step.prior) || !slices.Equal(warm.Native, step.warm) {
			t.Fatalf("refresh %d holds warm %v to %v, want %v: %s", i, warm.Native, warm.Prior, step.prior, step.why)
		}
		if save := held.Matched.Measures[1]; len(save.Prior) != 0 {
			t.Fatalf("refresh %d holds a measure that never froze to %v", i, save.Prior)
		}
	}
}
