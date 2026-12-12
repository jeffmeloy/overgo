package plan

import "testing"

// TestACheckBuiltForTheDeviceIsOnTheCardOrRefused holds the one rule for the build tags that give a step's check the
// card: a check built with the device tests' tag, cudatest, is on the card as a modeltest or integration one is, in
// either spelling of -tags and beside other tags, so its landing takes the card's turn and runs it with
// CardCheckSetting. exact-pins-by-environment/executor-pins named a -tags=cudatest check that OnTheCard read as a host
// check: the landing ran it off the card and the test refused to reach the card without OVERGO_CUDA_TEST=1. A tag that
// reaches no card (wholetree) and a hand-typed setting stay off it, and a device check is still barred from the real
// data, which only the cycle's tags read (BarredFromData).
func TestACheckBuiltForTheDeviceIsOnTheCardOrRefused(t *testing.T) {
	t.Parallel()
	for _, verify := range []string{
		`go test -tags=cudatest ./internal/cuda/executor -count=1 -run "^TestPinReuseRequiresMatchingNumericalInputs$"`,
		"go test -tags cudatest ./internal/cuda/executor -run '^TestA$'",
		"go test ./internal/p -run '^TestB$' && go test -tags=wholetree,cudatest ./internal/cuda/executor -run '^TestA$'",
		"go test -tags modeltest ./internal/p -run '^TestA$'",
		"go test -tags=integration ./internal/p -run '^TestA$'",
	} {
		if !OnTheCard(verify) {
			t.Errorf("OnTheCard(%q) = false; a check built with a device tag runs on the card", verify)
		}
		if !(Step{Verify: verify}).NeedsTheCard() {
			t.Errorf("NeedsTheCard(%q) = false; a check on the card needs it", verify)
		}
	}
	for _, verify := range []string{
		"go test -tags=wholetree ./internal/p -run '^TestA$'",
		CardCheckSetting + " go test ./internal/p -run '^TestB$'",
		"go test ./internal/p -run '^TestCudatest$'",
	} {
		if OnTheCard(verify) {
			t.Errorf("OnTheCard(%q) = true; it builds no device tag", verify)
		}
	}
	if !BarredFromData("cudatest") || BarredFromData("cudatest,modeltest") {
		t.Error("BarredFromData: a cudatest build must stay barred from the real data and a modeltest one admitted")
	}
}
