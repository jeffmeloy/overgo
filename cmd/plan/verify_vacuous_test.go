package main

import (
	"os"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/envsetting"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestVerifyHoldsModelScratch checks the checkpoint and parent before the
// landing judge. A different temporary volume turns model links into symlinks
// whose canonical targets fall outside their staged inventory.
func TestVerifyHoldsModelScratch(t *testing.T) {
	root, session, module := t.TempDir(), t.TempDir(), t.TempDir()
	t.Setenv(dataroot.Env, root)
	t.Setenv(quietmachine.HeldEnvironment, "shared")
	for _, key := range []string{"TMPDIR", "GOTMPDIR", "TEMP", "TMP"} {
		t.Setenv(key, session)
	}
	folder := testcheck.Must(landing.HoldGateTemp(nil))(t)
	t.Setenv("WANT_GATE_TEMP", folder.Dir())
	t.Setenv("WANT_PARENT_TURNS", os.Getenv(envsetting.TurnEnvironment))
	testcheck.NoError(t, folder.Release())
	t.Chdir(module)
	testcheck.WriteTextFile(t, module, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, module, "stage_test.go", `package fixture
import ("os"; "testing")
func TestStage(t *testing.T) {
	if os.Getenv("`+envsetting.TurnEnvironment+`") != os.Getenv("WANT_PARENT_TURNS") {
		t.Fatal("host scratch fixture took a device turn")
	}
	for _, name := range []string{"TMPDIR", "GOTMPDIR", "TEMP", "TMP"} {
		if os.Getenv(name) != os.Getenv("WANT_GATE_TEMP") { t.Fatal(name, os.Getenv(name)) }
	}
	if err := os.Link("go.mod", t.TempDir()+"/model"); err != nil { t.Fatal(err) }
}
`)
	// Check scratch in the shell as well as the child. This is a host
	// filesystem fixture. The plain device group has its own isolated
	// turn in TestVerifyHoldsOneTurnForCUDAOnly.
	const check = `test "$TMPDIR" = "$WANT_GATE_TEMP" && go test -count=1 -tags=modeltest . -run '^TestStage$'`
	step := plan.Step{ID: "do", Verify: check + " && echo finished && false",
		VerificationBatch: &plan.VerificationBatch{Checkpoints: []plan.VerificationCheckpoint{{ID: "model", Verify: check}}}}
	err := runVerify(plan.Item{ID: "fixture"}, step)
	if err == nil || !strings.Contains(err.Error(), "finished") || os.TempDir() != session {
		t.Fatalf("model check did not inherit private scratch or leaked its settings: %v", err)
	}
}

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
		Verify: "go test ../../internal/testevidence/testdata/skipfixture/skip_test.go -count=1 -v",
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
			ID: "source", Verify: "go test ../../internal/testevidence/testdata/skipfixture/skip_test.go -run . -count=1 -v",
		}}},
	}
	if err := runVerify(item, step); err == nil || !strings.Contains(err.Error(), "checkpoint source") || !strings.Contains(err.Error(), "VACUOUS") {
		t.Fatalf("parent verifier credited skipped batch member: %v", err)
	}
}
