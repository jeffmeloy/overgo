package landing

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestPreflightNamesPinnedBytes holds the surface check to naming, before the
// commit, a planned change to bytes a record pins -- a coverage input (read
// with CRLF line ends normalized), a document whose digest a validate
// acceptance test passes as a literal -- with the pinning record, and to
// naming nothing for unpinned or unchanged files, nor for a source the
// capacity record was measured with, which it holds as history
// (capacity-record-history).
func TestPreflightNamesPinnedBytes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	digest := func(text string) string { sum := sha256.Sum256([]byte(text)); return hex.EncodeToString(sum[:]) }
	coverage := `{"Scope": "fixture", "Inputs": {"internal/a/a_test.go": "` + digest("package a // pinned\n") + `", "internal/d/d_test.go": "` + digest("package d\n") + `"}}`
	writeModule(t, root, map[string]string{
		"internal/a/a_test.go":                    "package a // edited\n",
		"internal/b/b_test.go":                    "package b\n",
		"internal/c/harness_test.go":              "package c // edited\n",
		"internal/d/d_test.go":                    "package d\r\n",
		"docs/verification/fixture-coverage.json": coverage,
		"docs/image_video_capacity.json":          `{"source_files": {"internal/c/harness_test.go": {"evidence": "e", "sha256": "` + digest("package c // measured\n") + `"}}}`,
		"cmd/validate/accepted_fixture_test.go":   "package main\nfunc TestFixture(t *testing.T) { requireAcceptedDocument(t, root, \"docs/verification/fixture-coverage.json\", \"" + digest("the reviewed document") + "\", nil) }\n",
	})
	stale := testcheck.Must(stalePins(root, []string{"internal/a/a_test.go", "internal/b/b_test.go", "internal/c/harness_test.go", "internal/d/d_test.go", "docs/verification/fixture-coverage.json"}))(t)
	want := []string{
		"docs/verification/fixture-coverage.json (pinned by cmd/validate/accepted_fixture_test.go; edit: sed -i s/",
		"internal/a/a_test.go (pinned by docs/verification/fixture-coverage.json; edit: sed -i s/" + digest("package a // pinned\n") + "/" +
			digest("package a // edited\n") + "/ docs/verification/fixture-coverage.json, or else git checkout HEAD -- internal/a/a_test.go",
	}
	if len(stale) != len(want) || !strings.HasPrefix(stale[0], want[0]) || !strings.HasPrefix(stale[1], want[1]) {
		t.Fatalf("stale pins %q, want them to open %q", stale, want)
	}
	if stale, err := stalePins(root, []string{"internal/b/b_test.go"}); err != nil || len(stale) != 0 {
		t.Fatalf("an unpinned change named %q (%v)", stale, err)
	}
}

// TestAPinRefusalPrintsItsWholeChain holds the pin refusal to the whole chain an edit sets off (pin-chain/do): a change
// to a source a coverage document pins is refused with the edit to the document and, at once, the edit the document's
// new bytes need in the cmd/validate test that pins it in turn; made, the two leave no pin stale. The refusal had named
// the document's edit alone, and that edit was refused on the next attempt, twice for cuda-synthetic on 2026-11-14.
func TestAPinRefusalPrintsItsWholeChain(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	digest := func(text string) string { sum := sha256.Sum256([]byte(text)); return hex.EncodeToString(sum[:]) }
	pinned, source := digest("package a // pinned\n"), digest("package a // edited\n")
	coverage := `{"Scope": "fixture", "Inputs": {"internal/a/a_test.go": "` + pinned + `"}}`
	accepted := "package main\nfunc TestFixture(t *testing.T) { requireAcceptedDocument(t, root, \"docs/verification/fixture-coverage.json\", \"" +
		digest(coverage) + "\", nil) }\n"
	writeModule(t, root, map[string]string{
		"internal/a/a_test.go":                    "package a // edited\n",
		"docs/verification/fixture-coverage.json": coverage,
		"cmd/validate/accepted_fixture_test.go":   accepted,
	})
	edited := strings.ReplaceAll(coverage, pinned, source)
	stale := testcheck.Must(stalePins(root, []string{"internal/a/a_test.go"}))(t)
	want := []string{
		"internal/a/a_test.go (pinned by docs/verification/fixture-coverage.json; edit: sed -i s/" + pinned + "/" + source +
			"/ docs/verification/fixture-coverage.json, or else git checkout HEAD -- internal/a/a_test.go",
		"docs/verification/fixture-coverage.json (pinned by cmd/validate/accepted_fixture_test.go, once the edit to it above is made; edit: sed -i s/" +
			digest(coverage) + "/" + digest(edited) + "/ cmd/validate/accepted_fixture_test.go)",
	}
	if len(stale) != len(want) || !strings.HasPrefix(stale[0], want[0]) || stale[1] != want[1] {
		t.Fatalf("a change whose pinning record is itself pinned is refused with %q, want the two edits %q", stale, want)
	}
	writeModule(t, root, map[string]string{
		"docs/verification/fixture-coverage.json": edited,
		"cmd/validate/accepted_fixture_test.go":   strings.ReplaceAll(accepted, digest(coverage), digest(edited)),
	})
	if again, err := stalePins(root, []string{"internal/a/a_test.go", "docs/verification/fixture-coverage.json", "cmd/validate/accepted_fixture_test.go"}); err != nil || len(again) != 0 {
		t.Fatalf("the change with both edits made is refused with %q (%v), want no pin stale", again, err)
	}
}

// TestFixRewritesStalePinChainWithoutWideningStepFiles holds SQA-558: when a
// step edits a file whose bytes a coverage document pins and a validate test
// pins that document in turn, the fix stage rewrites the whole pin chain,
// admits the rewritten records into the candidate without widening the step's
// files list, clears the rules stage, and records each updated pin in the
// commit message.
func TestFixRewritesStalePinChainWithoutWideningStepFiles(t *testing.T) {
	t.Parallel()
	digest := func(text string) string { sum := sha256.Sum256([]byte(text)); return hex.EncodeToString(sum[:]) }
	baseSrc := "package a\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {}\n"
	editedSrc := "package a\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) { _ = 1 }\n"
	coverage := `{"Scope": "fixture", "Inputs": {"internal/a/a_test.go": "` + digest(baseSrc) + `"}}` + "\n"
	accepted := "package main\n\nimport \"testing\"\n\nfunc TestFixture(t *testing.T) { requireAcceptedDocument(t, root, \"docs/verification/fixture-coverage.json\", \"" +
		digest(coverage) + "\", nil) }\n"
	fixture := newRowFixture(t, map[string]string{
		"internal/a/a_test.go":                    baseSrc,
		"docs/verification/fixture-coverage.json": coverage,
		"cmd/validate/main.go":                    "package main\n\nfunc main() {}\n",
		"cmd/validate/accepted_fixture_test.go":   accepted,
	})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"internal/a"}
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "pinned baseline")
	fixture.write("internal/a/a_test.go", editedSrc)

	l := fixture.candidate()
	l.Log = &bytes.Buffer{}
	testcheck.NoError(t, l.fix(t.Context()))
	testcheck.NoError(t, l.checkOut(t.Context()))
	testcheck.NoError(t, l.rules(t.Context()))

	wantCoverage := strings.ReplaceAll(coverage, digest(baseSrc), digest(editedSrc))
	gotCoverage := string(testcheck.Must(os.ReadFile(filepath.Join(fixture.repo, "docs/verification/fixture-coverage.json")))(t))
	if gotCoverage != wantCoverage {
		t.Fatalf("coverage document =\n%s\nwant:\n%s", gotCoverage, wantCoverage)
	}
	wantAccepted := strings.ReplaceAll(accepted, digest(coverage), digest(wantCoverage))
	gotAccepted := string(testcheck.Must(os.ReadFile(filepath.Join(fixture.repo, "cmd/validate/accepted_fixture_test.go")))(t))
	if gotAccepted != wantAccepted {
		t.Fatalf("accepted test =\n%s\nwant:\n%s", gotAccepted, wantAccepted)
	}
	for _, wantPath := range []string{"internal/a/a_test.go", "docs/verification/fixture-coverage.json", "cmd/validate/accepted_fixture_test.go"} {
		if !slices.Contains(l.paths, wantPath) {
			t.Errorf("ship set %v missing %s", l.paths, wantPath)
		}
	}
	message := l.message()
	if !strings.Contains(message, "Updated pins:") || !strings.Contains(message, "docs/verification/fixture-coverage.json") || !strings.Contains(message, "cmd/validate/accepted_fixture_test.go") {
		t.Fatalf("commit message omitted updated pins:\n%s", message)
	}
}
