// Package testutil gates long probes and holds the card's turn for a timing.
package testutil

import (
	"errors"
	"os"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/processcontrol"
	"overgo/internal/testskip"
)

// probeEnvironmentVariable gates LONG host-reference experiment probes
// (multi-minute composition and optimizer experiments). They are not device
// tests: the cuda lane's bounded per-package runs must never inherit them,
// so they answer to their own switch.
const probeEnvironmentVariable = "OVERGO_PROBE_TEST"

// requireEnvironment gates a test lane on one opt-in environment variable.
func requireEnvironment(t testing.TB, variable, lane string) {
	t.Helper()
	if os.Getenv(variable) == "" {
		// Inapplicable wherever the variable is unset, so a complete run
		// classifies the skip and the package still earns its receipt.
		testskip.NotApplicable(t, "set "+variable+"=1 to run "+lane)
	}
}

// RequireProbe gates a long-running experiment probe: it runs only under
// OVERGO_PROBE_TEST=1, keeping multi-minute host-reference experiments out of
// the cuda lane's bounded package runs.
func RequireProbe(t testing.TB) {
	t.Helper()
	requireEnvironment(t, probeEnvironmentVariable, "long experiment probes")
}

// HoldCardTurn runs work while holding the device's whole-card turn, keeping model-timing tests decoupled from
// internal/landing. A timing holds the quiet machine alone around it (workflowclock.TimedQuietly), which keeps every
// landing's tests off the machine while it times; the test turn it had also held is gone (no-test-turn, SQA-732).
func HoldCardTurn(purpose string, work func() error) error {
	cardName, err := driver.CardTurnOf(0)
	if err != nil {
		return err
	}
	releaseCard, err := processcontrol.TakeCard(cardName, 0, purpose, os.Stderr)
	if err != nil {
		return err
	}
	return errors.Join(work(), releaseCard())
}
