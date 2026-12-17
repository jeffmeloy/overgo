package landing

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestDerivationRunsNoClaimTest checks the command and the candidate visible to verification.
// A generator used to run claim tests, changing the environment and rewriting compatibility.json.
func TestDerivationRunsNoClaimTest(t *testing.T) {
	t.Parallel()
	const generator = `package main

import (
	"os"
	"strings"
)

func main() {
	if strings.Join(os.Args[1:], " ") != "-update -claims" { panic(os.Args) }
	for _, path := range []string{"docs/api_manifest.json", "docs/COMPATIBILITY.md", "docs/TRAINING_COMPATIBILITY.md"} {
		if err := os.WriteFile(path, []byte("generated"), 0o644); err != nil { panic(err) }
	}
}
`
	f := newRowFixture(t, map[string]string{"cmd/api-manifest/main.go": generator, "compatibility.json": "original", "notes.txt": "base"})
	f.write("notes.txt", "changed")
	l := f.candidate()
	fixAndDerive(t, l)
	for path, want := range map[string]string{"docs/api_manifest.json": "generated", "docs/COMPATIBILITY.md": "generated", "docs/TRAINING_COMPATIBILITY.md": "generated", "compatibility.json": "original"} {
		if got := string(testcheck.Must(os.ReadFile(filepath.Join(l.tree, path)))(t)); got != want || f.git("show", l.candidate+":"+path) != want {
			t.Fatalf("candidate %s holds %q, want %q in the tree and the commit", path, got, want)
		}
	}
}

func fixAndDerive(t *testing.T, l *landing) {
	t.Helper()
	testcheck.NoError(t, l.fix(t.Context()))
	if len(l.derived) != 0 {
		t.Fatal("fix already ran generators before rules, form and vet")
	}
	for _, stage := range l.checks() {
		if stage.name == "derive" {
			testcheck.NoError(t, l.checkOut(t.Context()))
			testcheck.NoError(t, stage.run(t.Context()))
			testcheck.NoError(t, l.checkOut(t.Context()))
			return
		}
	}
	t.Fatal("missing derivation stage")
}
