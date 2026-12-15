package main

import (
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/quietmachine"
)

// TestRunVerifyPassesTheMachineToItsCheck checks both commands before the
// landing judge. A holder's own marker must reach each shell as the held flag.
func TestRunVerifyPassesTheMachineToItsCheck(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "shared")
	check := `test "$` + quietmachine.HeldEnvironment + `" = shared`
	step := plan.Step{ID: "do", Verify: check + " && echo held-by-verifier && false",
		VerificationBatch: &plan.VerificationBatch{Checkpoints: []plan.VerificationCheckpoint{{ID: "first", Verify: check}}}}
	err := runVerify(plan.Item{ID: "fixture"}, step)
	if err == nil || !strings.Contains(err.Error(), "held-by-verifier") || strings.Contains(err.Error(), "checkpoint first") {
		t.Fatalf("the checkpoint or verifier did not inherit the hold: %v", err)
	}
}

func TestRunVerifyRejectsSkippedGoTest(t *testing.T) {
	t.Parallel()
	item := plan.Item{ID: "gate"}
	step := plan.Step{
		ID:     "skip",
		Verify: "go test ../../internal/testevidence/testdata/skipfixture -count=1 -v",
	}
	err := runVerify(item, step)
	if err == nil {
		t.Fatal("skipped go test passed plan verification")
	}
	if !strings.Contains(err.Error(), "VACUOUS") {
		t.Fatalf("runVerify error = %v, want vacuous evidence refusal", err)
	}
}

func TestRunVerifyRejectsSkippedBatchMemberBeforeParent(t *testing.T) {
	t.Parallel()
	item := plan.Item{ID: "audio"}
	step := plan.Step{
		ID: "dataset", Verify: "true",
		VerificationBatch: &plan.VerificationBatch{Checkpoints: []plan.VerificationCheckpoint{{
			ID: "source", Verify: "go test ../../internal/testevidence/testdata/skipfixture -run . -count=1 -v",
		}}},
	}
	if err := runVerify(item, step); err == nil || !strings.Contains(err.Error(), "checkpoint source") || !strings.Contains(err.Error(), "VACUOUS") {
		t.Fatalf("parent verifier credited skipped batch member: %v", err)
	}
}
