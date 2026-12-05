//go:build !windows

package processcontrol

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestUnixLocksMeetAcrossDifferentTMPDIR holds SQA-553: Unix machine-wide resource locks, turns, and card parts
// live in one fixed machine-wide directory rather than os.TempDir(), so processes launched with distinct
// TMPDIR values meet the same locks and holders.
func TestUnixLocksMeetAcrossDifferentTMPDIR(t *testing.T) {
	const (
		resourceName = "overgo-test-tmpdir-res"
		turnName     = "overgo-test-tmpdir-turn"
		cardName     = CardTurnPrefix + "test-tmpdir-card"
	)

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

// TestHeldTurnRecordsPrunesDeadTurnRecords holds SQA-636: scanning turns or members prunes records and member files
// belonging to dead processes, and releasing a per-PID attempt turn leaves none of its files behind.
func TestHeldTurnRecordsPrunesDeadTurnRecords(t *testing.T) {
	const deadPID uint32 = 1 << 30
	name := AttemptTurnPrefix + "dead-prune-test"
	recordPath := testcheck.Must(unixLockPath(name, unixTurnRecordSuffix))(t)
	lockPath := testcheck.Must(unixLockPath(name, unixTurnLockSuffix))(t)
	txPath := testcheck.Must(unixLockPath(name, ".tx.lock"))(t)
	resPath := testcheck.Must(unixLockPath(name, ".res.lock"))(t)
	partPath := testcheck.Must(unixLockPath(name, unixPartToken+"0"))(t)
	dir := testcheck.Must(unixResourceDir())(t)
	holderPath := filepath.Join(dir, fmt.Sprintf("%s%s%d.1", unixResourceHash(name), unixHolderToken, deadPID))
	waiterPath := filepath.Join(dir, fmt.Sprintf("%s%s%d.2", unixResourceHash(name), unixWaiterToken, deadPID))
	refusedPath := filepath.Join(dir, fmt.Sprintf("%s%s%d", unixResourceHash(name), unixRefusedToken, deadPID))
	otherCard := CardTurnPrefix + "dead-entry-prune-test"
	otherHolderPath := filepath.Join(dir, fmt.Sprintf("%s%s%d.1", unixResourceHash(otherCard), unixHolderToken, deadPID))
	otherRefusedPath := filepath.Join(dir, fmt.Sprintf("%s%s%d", unixResourceHash(otherCard), unixRefusedToken, deadPID))

	payload := testcheck.Must(json.Marshal(turnRecord{Name: name, Process: deadPID, Purpose: "dead test", Since: time.Now()}))(t)
	testcheck.NoError(t, os.WriteFile(recordPath, payload, 0o600))
	for _, path := range []string{lockPath, txPath, resPath, partPath, holderPath, waiterPath, refusedPath, otherHolderPath, otherRefusedPath} {
		testcheck.NoError(t, os.WriteFile(path, nil, 0o600))
	}

	held := testcheck.Must(heldTurnRecords(AttemptTurnPrefix))(t)
	for _, record := range held {
		if record.Name == name {
			t.Fatalf("dead turn %q was returned as live", name)
		}
	}
	for _, path := range []string{recordPath, lockPath, txPath, resPath, partPath, holderPath, waiterPath, refusedPath, otherHolderPath, otherRefusedPath} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("dead turn file %s survived heldTurnRecords scan: err=%v", path, err)
		}
	}

	liveAttempt := AttemptTurnPrefix + "live-cleanup-test"
	release := testcheck.Must(TakeTurn(liveAttempt, "live cleanup test", nil))(t)
	testcheck.NoError(t, release())
	for _, suffix := range []string{unixTurnRecordSuffix, unixTurnLockSuffix, ".tx.lock", ".res.lock"} {
		path := testcheck.Must(unixLockPath(liveAttempt, suffix))(t)
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("ended attempt turn file %s survived release: err=%v", path, err)
		}
	}
}
