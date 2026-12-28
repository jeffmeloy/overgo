// Package trainingdatatest checks licenses for local training fixtures.
package trainingdatatest

import (
	"os"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// Licensed requires the expected license in the source dataset card.
func Licensed(t testing.TB, card, license string) {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(dataroot.ReadPath(card)))(t)
	header, _, ok := strings.Cut(strings.TrimPrefix(strings.ReplaceAll(string(raw), "\r\n", "\n"), "---\n"), "\n---\n")
	if !ok || (!strings.Contains("\n"+header+"\n", "\nlicense: "+license+"\n") && !strings.Contains("\n"+header+"\n", "\nlicense:\n- "+license+"\n")) {
		t.Fatalf("%s has no %s declaration", card, license)
	}
}
