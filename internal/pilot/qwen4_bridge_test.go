package pilot

import (
	"testing"

	"overgo/internal/testcheck"
)

func TestBridgeAuditRequiresDiscriminationAndPredeclaredTieRule(t *testing.T) {
	t.Parallel()
	cases := []SliceCase{{Protected: true, Swaps: "second"}, {Swaps: "first"}}
	native := PilotReading{Arm: "native", Cases: []PilotVerdict{{Family: "one", Spatial: true}, {Family: "one"}}}
	candidate := PilotReading{Arm: "cached-native", Cases: []PilotVerdict{{Family: "one"}, {Family: "one", Spatial: true}}}
	protected := testcheck.Must(pairedPilotVerdict(cases, native, candidate, "protected-spatial"))(t)
	if protected.Losses != 1 || protected.Wins != 0 || protected.Ties != 0 {
		t.Fatal("floor-level photo hid a loss", protected)
	}
	joint := testcheck.Must(pairedPilotVerdict(cases, native, candidate, "joint"))(t)
	spatial := testcheck.Must(pairedPilotVerdict(cases, native, candidate, "swaps"))(t)
	if joint.Ties != 2 || spatial.Gained() || spatial.Wins != 1 || spatial.Losses != 1 || spatial.Media != 1 {
		t.Fatal("tie credited as gain or relation pair split", joint, spatial)
	}
}

// TestImageObjectivesKeepFullTIFAAndExcludeFloorQuestions checks the
// decisions separately from the published all-question denominator.
func TestImageObjectivesKeepFullTIFAAndExcludeFloorQuestions(t *testing.T) {
	t.Parallel()
	cases := []SliceCase{{Swaps: "right", Protected: true}, {Swaps: "left", Protected: true}}
	arms := make([]PilotReading, 0, 5)
	for _, name := range []string{"native", "matched-2b", "matched-4b", "published-format", "cached-native"} {
		r := PilotReading{Arm: name, Cases: []PilotVerdict{{Family: "pair", Spatial: true}, {Family: "pair"}}}
		r.countAnswers()
		arms = append(arms, r)
	}
	edited := &arms[4]
	check := func(photo, spatial bool, total int, eligible bool) {
		t.Helper()
		edited.Cases[1].Photo, edited.Cases[1].Spatial = photo, spatial
		edited.countAnswers()
		got := testcheck.Must(screenBridge(cases, arms, pilotCost{}))(t)
		if got.MayAudit != eligible || got.Questions != 4 || got.TIFA["native"] != 1 || got.TIFA[edited.Arm] != total || got.Protected.Losses != 0 {
			t.Fatal("changed eligibility or question total", got)
		}
	}
	check(false, false, 1, false)
	check(true, false, 2, false)
	check(false, true, 2, true)
	check(true, true, 3, true)
	arms[1].Cases[1].Spatial = true
	arms[1].countAnswers()
	check(true, true, 3, false)
}
