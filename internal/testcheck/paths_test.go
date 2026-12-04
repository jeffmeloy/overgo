package testcheck

import (
	"path/filepath"
	"testing"
)

// TestFixturePathResolvesWholePath verifies FixturePath accepts a whole
// "fixtures/..." path without duplicating the fixtures directory prefix.
func TestFixturePathResolvesWholePath(t *testing.T) {
	t.Parallel()
	got := FixturePath(t, "fixtures/example/sample.json")
	want := filepath.Join(RepoRoot(t), "fixtures", "example", "sample.json")
	if got != want {
		t.Fatalf("FixturePath(whole) = %q, want %q", got, want)
	}
}
