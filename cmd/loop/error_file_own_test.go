package main

import (
	"io"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/clioptions"
)

// TestEachMeasurementWritesItsOwnErrorFile holds each measurement's phases to an error file of its own: named by the
// process alone, two measurements in one process, as the loop's tests run them side by side, shared one, and a phase's
// start removed the other's cause before it was read (TestAFailedPhaseKeepsItsCause, refused at the gate on 2026-12-09).
func TestEachMeasurementWritesItsOwnErrorFile(t *testing.T) {
	t.Parallel()
	var named []string
	for range 2 {
		_ = measurePhases(filepath.Join(t.TempDir(), "cycle.json"), "key", io.Discard, func() error { return nil }, nil, func(environment []string, arguments ...string) error {
			for _, entry := range environment {
				if path, found := strings.CutPrefix(entry, clioptions.ErrorFileEnvironment+"="); found && strings.Join(arguments, " ") == "-run -preflight" {
					named = append(named, path)
				}
			}
			return nil
		})
	}
	if len(named) != 2 || named[0] == named[1] {
		t.Fatalf("two measurements named their error files %v; want one each, apart", named)
	}
}
