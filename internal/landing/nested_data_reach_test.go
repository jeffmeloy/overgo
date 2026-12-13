package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestADataFileBeneathAPackageOwesWhatMayReadIt: package norm's test TestCorpus reads its corpus at
// testdata/corpus.txt and its archive at testdata/blob.bin, and its NOTES.md, prose, names the corpus; package check
// reads that note, so it may follow it to the corpus; package tok imports norm and its test TestTok runs norm's code,
// reading neither file.
const (
	nestedNorm  = "package norm\n\n// NFC normalizes.\nfunc NFC(s string) string { return s }\n"
	nestedNotes = "# Normalization\n\nThe corpus is retained at `testdata/corpus.txt`.\n"
	nestedCheck = "package check\n\nimport \"os\"\n\n// Notes reads the normalization notes.\nfunc Notes() ([]byte, error) { return os.ReadFile(\"internal/norm/NOTES.md\") }\n"
	nestedTok   = "package tok\n\nimport \"fixture/internal/norm\"\n\n// Tok tokenizes.\nfunc Tok(s string) string { return norm.NFC(s) }\n"
	nestedTests = "//go:build cudatest\n\npackage norm\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" +
		"func TestCorpus(t *testing.T) {\n\t_, _ = os.ReadFile(\"testdata/corpus.txt\")\n\t_, _ = os.ReadFile(\"testdata/blob.bin\")\n\t_ = NFC(\"\")\n}\n"
)

// TestADataFileBeneathAPackageOwesWhatMayReadIt holds the one rule over records (CurrentTestsAt) to what a data file in a
// directory of no Go beneath a package owes where the document census measures it but cannot prove its readers, as a
// prose note a package reads names it, which that package may follow: its readers and the packages that may read it
// (census.known), not every test whose binary links the package it lies beneath, as the lanes' package reach reads it
// (moved-code-reach: e8eee2345 moved unicodenorm's NormalizationTest corpus, which its own tests read and NFC.md names,
// and the cuda lane owed 444 of its 494 tests; over the 300 trunk commits to d4e5ee82c such files owed 23.7 of 263.1
// recorded hours alone, moved declarations at most 3.3). So a change to the corpus, or its move with its reader and the
// note that names it, owes TestCorpus and the note's reader's TestNotes, not TestTok, which only ran norm's code; and an
// archive beneath testdata, which the census measures as every file beneath testdata whatever its kind, owes its reader
// TestCorpus alone (testdata-reach: its package reach had owed TestTok too).
func TestADataFileBeneathAPackageOwesWhatMayReadIt(t *testing.T) {
	// Serial: the data root is set to one of the test's own.
	t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", "internal/norm/norm.go": nestedNorm, "internal/norm/norm_cuda_test.go": nestedTests,
		"internal/norm/NOTES.md": nestedNotes, "internal/norm/testdata/corpus.txt": "a\n", "internal/norm/testdata/blob.bin": "\x00\x01",
		"internal/check/check.go": nestedCheck, "internal/check/check_cuda_test.go": "//go:build cudatest\n\npackage check\n\nimport \"testing\"\n\n" +
			"func TestNotes(t *testing.T) { _, _ = Notes() }\n",
		"internal/tok/tok.go": nestedTok, "internal/tok/tok_cuda_test.go": "//go:build cudatest\n\npackage tok\n\nimport \"testing\"\n\n" +
			"func TestTok(t *testing.T) { _ = Tok(\"\") }\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	// executed are the tests by package directory, each with the functions its pass executed.
	executed := map[string]map[string][]string{
		"internal/norm":  {"TestCorpus": {"internal/norm/norm.go NFC"}},
		"internal/check": {"TestNotes": {"internal/check/check.go Notes"}},
		"internal/tok":   {"TestTok": {"internal/tok/tok.go Tok", "internal/norm/norm.go NFC"}},
	}
	key := func(directory, test string) string { return plan.PassedTest("fixture/"+directory, test) }
	for directory, tests := range executed {
		for test, functions := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key(directory, test): {Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key(directory, test): {Functions: functions, Commit: base, Machine: machine}}))
		}
	}
	for _, row := range []struct {
		name           string
		edits          map[string]string
		added, deleted []string
		owed           []string
	}{
		{name: "nothing"},
		{name: "a corpus a prose note a package reads names", edits: map[string]string{"internal/norm/testdata/corpus.txt": "b\n"},
			owed: []string{"TestCorpus", "TestNotes"}},
		{name: "the corpus moved, with its reader and the note", edits: map[string]string{
			"internal/norm/norm_cuda_test.go":       strings.Replace(nestedTests, "testdata/corpus.txt", "testdata/v16/corpus.txt", 1),
			"internal/norm/NOTES.md":                strings.Replace(nestedNotes, "testdata/corpus.txt", "testdata/v16/corpus.txt", 1),
			"internal/norm/testdata/v16/corpus.txt": "a\n"},
			added: []string{"internal/norm/testdata/v16/corpus.txt"}, deleted: []string{"internal/norm/testdata/corpus.txt"},
			owed: []string{"TestCorpus", "TestNotes"}},
		{name: "an archive of a kind beneath testdata alone", edits: map[string]string{"internal/norm/testdata/blob.bin": "\x00\x02"},
			owed: []string{"TestCorpus"}},
	} {
		t.Run(row.name, func(t *testing.T) {
			t.Cleanup(func() {
				git("reset", "-q")
				git("checkout", "-q", "--", ".")
				git("clean", "-fdq")
			})
			for _, path := range slices.Sorted(maps.Keys(row.edits)) {
				testcheck.WriteTextFile(t, root, path, row.edits[path])
			}
			for _, path := range row.added {
				git("add", "-N", path)
			}
			for _, path := range row.deleted {
				testcheck.NoError(t, os.Remove(filepath.Join(root, filepath.FromSlash(path))))
			}
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			var owed []string
			for directory, tests := range executed {
				for test := range tests {
					if !current("cuda", "./"+directory, key(directory, test)) {
						owed = append(owed, test)
					}
				}
			}
			if slices.Sort(owed); !slices.Equal(owed, row.owed) {
				t.Errorf("the change makes %v owed; want %v", owed, row.owed)
			}
		})
	}
}
