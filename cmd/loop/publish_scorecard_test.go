package main

import (
	"errors"
	"slices"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAPublishedScorecardFilesItsGaps verifies that the loop's publication runs as a run the loop started, which
// cmd/validate publishes for, and files the gaps of what it published at the commit it measured, and that a
// publication that fails files nothing.
func TestAPublishedScorecardFilesItsGaps(t *testing.T) {
	t.Parallel()
	var given []string
	filed := ""
	file := func(commit string) error {
		filed = commit
		return nil
	}
	testcheck.NoError(t, publishThenFile("abc123", func(environment []string) error {
		given = environment
		return nil
	}, file))
	if !slices.Contains(given, plan.PublishedByTheLoopEnvironment+"=1") || filed != "abc123" {
		t.Fatalf("the publication was given %q and filed the gaps of %q, want the loop's mark and abc123", given, filed)
	}
	filed = ""
	if err := publishThenFile("abc123", func([]string) error { return errors.New("not published") }, file); err == nil || filed != "" {
		t.Fatalf("a publication that failed returned %v and filed the gaps of %q, want an error and nothing filed", err, filed)
	}
}
