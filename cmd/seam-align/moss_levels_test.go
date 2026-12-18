package main

import (
	"fmt"
	"testing"

	"overgo/internal/evaluation"
	"overgo/internal/pilot"
	"overgo/internal/testcheck"
)

// TestNativeDifficultyKeepsPairedUncertainty confirms that two directions count as one independent comparison.
func TestNativeDifficultyKeepsPairedUncertainty(t *testing.T) {
	t.Parallel()
	var panel pilot.MOSSDevelopment
	var cases []evaluation.GeneratedAnswerCase
	right := map[string]bool{}
	for i := range 2 * evaluation.GroupedGainRule().FewestFamilies {
		name := fmt.Sprint(i)
		panel.Draws = append(panel.Draws, pilot.DevelopmentDraw{Family: fmt.Sprint(i / 2), Seed: uint64(i / 2), Item: evaluation.TIFAItem{ID: name}})
		for _, kind := range []string{"photo", "spatial"} {
			cases = append(cases, evaluation.GeneratedAnswerCase{Name: name + kind, Group: name})
			right[name+kind] = kind == "photo"
		}
	}
	proposed := []pilot.ProgressionLevel{{Name: "photo"}, {Name: "spatial"}, {Name: "both"}}
	observed := testcheck.Must(panel.Difficulty(cases, right))(t)
	levels := testcheck.Must(observed.Progression(proposed))(t)
	if observed.PhotoToSpatial != 1.0/32 || observed.SpatialToBoth != 1 || len(levels) != 2 || levels[0].Name != "photo" || levels[1].Name != "both" {
		t.Fatalf("independent families %+v %v", observed, levels)
	}
	right["0spatial"], right["1spatial"] = true, true
	observed = testcheck.Must(panel.Difficulty(cases, right))(t)
	levels = testcheck.Must(observed.Progression(proposed))(t)
	if observed.PhotoToSpatial != 1.0/16 || observed.Both != 2 || len(levels) != 1 || levels[0].Name != "both" {
		t.Fatalf("a tie should merge levels %+v %v", observed, levels)
	}
	delete(right, "1photo")
	right["unexpected"] = false
	if _, err := panel.Difficulty(cases, right); err == nil {
		t.Fatal("replacement question admitted")
	}
	right["1photo"] = true
	delete(right, "unexpected")
	panel.Draws[1].Seed++
	if _, err := panel.Difficulty(cases, right); err == nil {
		t.Fatal("mismatched seed admitted")
	}
}
