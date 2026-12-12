package main

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAFailedPhaseKeepsItsCause holds a measurement's record to why a phase that failed ended (SQA-704): the Linux
// baseline's preflight of 2026-12-08 refused three cells, and its record kept no cause, so the plan said only that
// preflight did not pass. A preflight that fails keeps, in its phase of the run's record, the cause its command wrote,
// the refused cell named; a phase that passes keeps none.
func TestAFailedPhaseKeepsItsCause(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	run := &runRecorder{trunk: trunkAt(t, root)}
	run.begin("0123456789abcdef0123456789abcdef01234567")
	const refused = "validate -run -preflight: 1 of 2 cell(s) would be refused: model.safetensors training-proof: no route grounds it"
	err := measurePhases(filepath.Join(t.TempDir(), "cycle.json"), "key", io.Discard, func() error { return nil }, run, func(environment []string, arguments ...string) error {
		if strings.Join(arguments, " ") != "-run -preflight" {
			return nil
		}
		for _, entry := range environment {
			if path, found := strings.CutPrefix(entry, clioptions.ErrorFileEnvironment+"="); found {
				testcheck.NoError(t, os.WriteFile(path, []byte(refused), 0o600))
			}
		}
		return errors.New("exit status 1")
	})
	if err == nil {
		t.Fatal("a cycle whose preflight failed passed")
	}
	kept, read, err := plan.ReadMeasurementRun(trunkAt(t, root))
	if err != nil || !read || len(kept.Phases) != 1 || kept.Phases[0].Passed || !strings.Contains(kept.Phases[0].Cause, "model.safetensors training-proof: no route grounds it") {
		t.Fatalf("the run's record kept %+v (%v); want the preflight's phase failed with the cell it refused as its cause", kept.Phases, err)
	}
}
