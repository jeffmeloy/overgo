//go:build !windows

package processcontrol

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"overgo/internal/testcheck"
)

// TestUnixLocksMeetAcrossDifferentTMPDIR holds SQA-553: Unix machine-wide resource locks, turns, and card share
// marks live in one fixed machine-wide directory rather than os.TempDir(), so processes launched with distinct
// TMPDIR values meet the same locks, holders, and share marks.
func TestUnixLocksMeetAcrossDifferentTMPDIR(t *testing.T) {
	pid := os.Getpid()
	resourceName := fmt.Sprintf("overgo-test-tmpdir-res-%d", pid)
	turnName := fmt.Sprintf("overgo-test-tmpdir-turn-%d", pid)
	cardName := fmt.Sprintf("overgo-test-tmpdir-card-%d", pid)

	dirA := t.TempDir()
	dirB := t.TempDir()

	t.Setenv("TMPDIR", dirA)
	releaseRes := testcheck.Must(HoldResource(resourceName))(t)
	t.Cleanup(func() { _ = releaseRes() })

	releaseTurn := testcheck.Must(TakeTurn(turnName, "holder-in-tmpdir-a", nil))(t)
	t.Cleanup(func() { _ = releaseTurn() })

	testcheck.NoError(t, ShareCard(cardName, true))
	t.Cleanup(func() { _ = ShareCard(cardName, false) })

	// Switch TMPDIR to a completely different directory as an independent session/command sees.
	t.Setenv("TMPDIR", dirB)

	if releaseSecond, err := HoldResource(resourceName); !errors.Is(err, ErrResourceBusy) {
		if releaseSecond != nil {
			_ = releaseSecond()
		}
		t.Fatalf("HoldResource under second TMPDIR returned err=%v; want ErrResourceBusy", err)
	}

	holder, held, err := turnHolder(turnName)
	if err != nil || !held || holder.Purpose != "holder-in-tmpdir-a" {
		t.Fatalf("turnHolder under second TMPDIR returned (%+v, held=%t, err=%v); want purpose holder-in-tmpdir-a", holder, held, err)
	}

	shared := testcheck.Must(CardShared(cardName))(t)
	if !shared {
		t.Fatal("CardShared under second TMPDIR returned false; want true")
	}
}
