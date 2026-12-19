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
