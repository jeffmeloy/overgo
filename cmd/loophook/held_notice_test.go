package main

import (
	"strings"
	"testing"
)

// TestTheHeldNoticeSaysWhatACommitTakes holds the notice a session sent away is given to what a landing commits: the
// files its steps list, refusing an ordinary step with no file list (SQA-562).
func TestTheHeldNoticeSaysWhatACommitTakes(t *testing.T) {
	t.Parallel()
	said := strings.Join(strings.Fields(heldNotice("one")), " ")
	if !strings.Contains(said, "A commit takes the files its steps list (an ordinary step with no file list is refused)") || strings.Contains(said, "whole tree") {
		t.Fatalf("a session sent away is told %q; want it told that a commit takes only the files its steps list", said)
	}
}
