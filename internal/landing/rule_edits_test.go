package landing

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryRuleRefusalFixesOrPrintsItsEdit holds each refusal of the rules stage to the edit that clears it: from Oct
// 31 to Nov 7 a refusal said what was wrong and left the fix to be guessed. A refusal whose edit is a change to write
// names the line and the words, and is cleared by writing them. Coverage documents no longer pin bytes in the rules
// stage (SQA-579), and per-landing consolidation count refusals are gone (SQA-595).
func TestEveryRuleRefusalFixesOrPrintsItsEdit(t *testing.T) {
	t.Parallel()
	// refused takes the fixture's dirty tree as row/do's landing and returns its rules refusal, which names an edit.
	refused := func(fixture *repoFixture, want string) string {
		t.Helper()
		err := fixture.candidate().rules(t.Context())
		if err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), "edit") {
			t.Fatalf("the rules stage ended as %v, want a refusal naming %q and its edit", err, want)
		}
		return err.Error()
	}

	unpinned := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	digest := sha256.Sum256([]byte("base\n"))
	unpinned.write("docs/verification/a-coverage.json", `{"inputs": {"a.txt": "`+hex.EncodeToString(digest[:])+`"}}`+"\n")
	unpinned.git("add", "-A")
	unpinned.git("commit", "-q", "-m", "a coverage document")
	unpinned.write("a.txt", "changed\n")
	testcheck.NoError(t, unpinned.candidate().rules(t.Context()))

	naming := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	naming.write("internal/p/p.go", emptyPackage+"\nfunc LoadUrl() {}\n")
	if refusal := refused(naming, "initialism"); !strings.Contains(refusal, "internal/p/p.go:3") || !strings.Contains(refusal, "LoadURL") {
		t.Fatalf("the naming refusal lacks a line or correction: %s", refusal)
	}
	naming.write("internal/p/p.go", emptyPackage+"\nfunc LoadURL() {}\n")
	testcheck.NoError(t, naming.candidate().rules(t.Context()))
}
