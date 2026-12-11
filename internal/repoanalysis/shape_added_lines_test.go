package repoanalysis

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestShapeChecksJudgeTheLinesAChangeAdds verifies that the eight repoanalysis
// code-shape checks hold no stored ceiling constants, leave pre-existing
// instances untouched (even when an unrelated line of the same file changes),
// and refuse new instances added in a diff against HEAD.
func TestShapeChecksJudgeTheLinesAChangeAdds(t *testing.T) {
	t.Parallel()
	// Verify none of the five shape-check files keep stored ceiling constants.
	for _, filename := range []string{
		"call_value_test.go",
		"error_check_test.go",
		"store_opening_test.go",
		"local_forwarders_test.go",
		"production_repeats_test.go",
	} {
		data := testcheck.Must(os.ReadFile(filename))(t)
		for _, banned := range []string{
			"valueThenCheckCeiling",
			"threeLineCheckCeiling",
			"threeLineStoreCeiling",
			"forwarderCeiling",
			"repeatCeiling",
			"parameterCeiling",
			"surfaceRepeatCeiling",
			"surfaceParameterCeiling",
			"fellUnder(",
		} {
			if strings.Contains(string(data), banned) {
				t.Errorf("%s still holds stored ceiling reference %q", filename, banned)
			}
		}
	}

	// Build a real git repository with pre-existing test-shape violations at HEAD.
	repo := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.com", "GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.com")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	baseTest := `package p

import "testing"

func TestPreexisting(t *testing.T) {
	t.Parallel()
	v, err := load()
	testcheck.NoError(t, err)
	_ = v
	if err := run(); err != nil {
		t.Fatal(err)
	}
	store, err := overgodb.Open(t.TempDir())
	testcheck.NoError(t, err)
	defer store.Close()
}
`
	testcheck.WriteTextFile(t, repo, "internal/p/p_test.go", baseTest)
	runGit("init", "-q")
	runGit("add", "-A")
	runGit("commit", "-q", "-m", "base with preexisting instances")

	// Clean checkout: whole-tree counts are non-zero, added violations are zero.
	added := readAddedLines(t, repo)
	if total, hit := scanGoFiles(t, repo, added, true, valueThenCheckLines); total != 2 || len(hit) != 0 {
		t.Fatalf("clean tree value_then_check = (%d total, %d added), want (2, 0)", total, len(hit))
	}
	if total, hit := scanGoFiles(t, repo, added, true, threeLineCheckLines); total != 1 || len(hit) != 0 {
		t.Fatalf("clean tree three_line_check = (%d total, %d added), want (1, 0)", total, len(hit))
	}
	if total, hit := scanGoFiles(t, repo, added, true, threeLineStoreLines); total != 1 || len(hit) != 0 {
		t.Fatalf("clean tree three_line_store = (%d total, %d added), want (1, 0)", total, len(hit))
	}

	// Editing an unrelated line (such as a build tag on line 1) must not charge pre-existing code.
	testcheck.WriteTextFile(t, repo, "internal/p/p_test.go", "// unrelated comment\n"+baseTest)
	added = readAddedLines(t, repo)
	if _, hit := scanGoFiles(t, repo, added, true, valueThenCheckLines); len(hit) != 0 {
		t.Fatalf("unrelated edit charged pre-existing value_then_check: %v", hit)
	}
	if _, hit := scanGoFiles(t, repo, added, true, threeLineCheckLines); len(hit) != 0 {
		t.Fatalf("unrelated edit charged pre-existing three_line_check: %v", hit)
	}
	if _, hit := scanGoFiles(t, repo, added, true, threeLineStoreLines); len(hit) != 0 {
		t.Fatalf("unrelated edit charged pre-existing three_line_store: %v", hit)
	}

	// Re-indenting pre-existing code under a wrapper gofmt indents it in must not charge it.
	testcheck.WriteTextFile(t, repo, "internal/p/p_test.go", strings.Replace(baseTest, "\tif err := run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n",
		"\t{\n\t\tif err := run(); err != nil {\n\t\t\tt.Fatal(err)\n\t\t}\n\t}\n", 1))
	added = readAddedLines(t, repo)
	if total, hit := scanGoFiles(t, repo, added, true, threeLineCheckLines); total != 1 || len(hit) != 0 {
		t.Fatalf("re-indented three_line_check = (%d total, %d added), want (1, 0)", total, len(hit))
	}

	// Adding new instances in a diff IS caught.
	testcheck.WriteTextFile(t, repo, "internal/p/p_test.go", baseTest+`
func TestAdded(t *testing.T) {
	t.Parallel()
	x, err := load()
	testcheck.NoError(t, err)
	_ = x
	if err := run(); err != nil {
		t.Fatal(err)
	}
	st, err := overgodb.Create(t.TempDir())
	testcheck.NoError(t, err)
	defer st.Close()
}
`)
	added = readAddedLines(t, repo)
	if total, hit := scanGoFiles(t, repo, added, true, valueThenCheckLines); total != 4 || len(hit) != 2 {
		t.Fatalf("added value_then_check = (%d total, %d added), want (4, 2)", total, len(hit))
	}
	if total, hit := scanGoFiles(t, repo, added, true, threeLineCheckLines); total != 2 || len(hit) != 1 {
		t.Fatalf("added three_line_check = (%d total, %d added), want (2, 1)", total, len(hit))
	}
	if total, hit := scanGoFiles(t, repo, added, true, threeLineStoreLines); total != 2 || len(hit) != 1 {
		t.Fatalf("added three_line_store = (%d total, %d added), want (2, 1)", total, len(hit))
	}

	// Production repeat and local-forwarder checks: pre-existing bodies pass with
	// empty added lines, and a group overlapping added lines is caught.
	repeats, repeatsLinked := linkedPackages(t, repeatFixture(t))
	skeletons := productionBodies(repeats, repeatsLinked, func(string) bool { return false })
	groups, _ := bodyRepeatGroups(skeletons, 0)
	if len(groups) != 1 {
		t.Fatalf("repeat fixture groups = %d, want 1", len(groups))
	}
	empty := addedLineSet{}
	if slices.ContainsFunc(groups[0].sites, func(site bodySite) bool { return empty.hasAny(site.file, site.startLine, site.endLine) }) {
		t.Fatal("empty addedLineSet falsely flagged pre-existing repeat group")
	}
	onlySecond := addedLineSet{
		filepath.ToSlash(groups[0].sites[1].file): {lines: map[int]bool{groups[0].sites[1].startLine: true}},
	}
	if !slices.ContainsFunc(groups[0].sites, func(site bodySite) bool { return onlySecond.hasAny(site.file, site.startLine, site.endLine) }) {
		t.Fatal("added repeat body was not flagged by addedLineSet")
	}
}
