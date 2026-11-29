package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/repoanalysis"
	"overgo/internal/testcheck"
)

// TestDeadReferencesAreReported holds the session-start scan to what prose
// names: a repository path or a test the tree no longer holds is reported
// once, one that exists is not, and a prefix, a template, a number and a
// one-letter placeholder are not references.
func TestDeadReferencesAreReported(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for name, content := range map[string]string{
		"cmd/tool/main.go":           "package main\n",
		"internal/present/x.go":      "package present\n",
		"internal/present/x_test.go": "package present\n\nimport \"testing\"\n\nfunc TestAlive(t *testing.T) {}\n",
	} {
		path := filepath.Join(root, filepath.FromSlash(name))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	}
	text := "Run cmd/tool, not cmd/gone. Read internal/present/x.go, not internal/absent/y.go (internal/absent/y.go twice). " +
		"TestAlive holds it; TestGone did. The TestAli* prefix, cmd/<name>, docs/29.6 MB and cmd/x are no references."
	got := repoanalysis.DeadReferences(root, map[string]string{"note": text})
	if want := []string{"note: TestGone", "note: cmd/gone", "note: internal/absent/y.go"}; !slices.Equal(got, want) {
		t.Fatalf("dead references = %q, want %q", got, want)
	}
}

// TestMemoryIsFoundForACheckoutOfAnyName holds the session-start scan to the folder Claude keeps a checkout's memory
// under, whatever the checkout is named: every character of its path that is no letter or digit is a dash there. A
// checkout named with an underscore was looked for under a name no folder has, so memory that grew rules beside
// skill.md was never named for it.
func TestMemoryIsFoundForACheckoutOfAnyName(t *testing.T) {
	t.Parallel()
	for path, folder := range map[string]string{
		`C:\Users\someone\overgo`:      "C--Users-someone-overgo",
		`C:\Users\someone\overgo_page`: "C--Users-someone-overgo-page",
		"/home/someone/over.go work":   "-home-someone-over-go-work",
	} {
		if got := memoryFolder(path); got != folder {
			t.Errorf("the memory of %s is looked for under %s, want %s", path, got, folder)
		}
	}
}
