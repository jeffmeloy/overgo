//go:build !windows

package processcontrol

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestUnixLocksMeetAcrossDifferentTMPDIR holds SQA-553: Unix machine-wide resource locks, turns, and card parts
// live in one fixed machine-wide directory rather than os.TempDir(), so processes launched with distinct
// TMPDIR values meet the same locks and holders.
func TestUnixLocksMeetAcrossDifferentTMPDIR(t *testing.T) {
	pid := os.Getpid()
	resourceName := fmt.Sprintf("overgo-test-tmpdir-res-%d", pid)
	turnName := fmt.Sprintf("overgo-test-tmpdir-turn-%d", pid)
	cardName := fmt.Sprintf("%stest-tmpdir-card-%d", CardTurnPrefix, pid)

	dirA := t.TempDir()
	dirB := t.TempDir()

	t.Setenv("TMPDIR", dirA)
	releaseRes := testcheck.Must(HoldResource(resourceName))(t)
	t.Cleanup(func() { _ = releaseRes() })

	releaseTurn := testcheck.Must(TakeTurn(turnName, "holder-in-tmpdir-a", nil))(t)
	t.Cleanup(func() { _ = releaseTurn() })

	releaseCard, shared, err := TakeCardShare(cardName, "card-holder-in-tmpdir-a", nil)
	testcheck.NoError(t, err)
	if !shared {
		t.Fatal("TakeCardShare did not take a dynamic share")
	}
	t.Cleanup(func() { _ = releaseCard() })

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

	cardHolder, cardHeld, err := turnHolder(cardName)
	if err != nil || !cardHeld || !strings.Contains(cardHolder.Purpose, "card-holder-in-tmpdir-a") {
		t.Fatalf("turnHolder(%s) under second TMPDIR returned (%+v, held=%t, err=%v); want card-holder-in-tmpdir-a", cardName, cardHolder, cardHeld, err)
	}
}
