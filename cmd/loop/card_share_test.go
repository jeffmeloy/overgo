package main

import (
	"strings"
	"testing"
)

// TestShareCardFlagRemoved verifies SQA-548: card sharing is dynamic and the manual -share-card
// switch is no longer accepted by cmd/loop.
func TestShareCardFlagRemoved(t *testing.T) {
	t.Parallel()
	err := run([]string{"-share-card", "on"})
	if err == nil || !strings.Contains(err.Error(), "flag provided but not defined: -share-card") {
		t.Fatalf("run(-share-card on) = %v, want flag-not-defined error", err)
	}
}
