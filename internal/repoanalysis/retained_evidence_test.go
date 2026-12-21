package repoanalysis

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

const retainedPrefix = "references/retained-evidence/"

var retainedDocuments = []string{
	"cmd/benchmark/testdata/packed_tf32_paired.json",
	"cmd/evaluate/testdata/precision_evidence.json",
	"docs/verification/gemma-native-precision.json",
}

// retainedIndex reads sha256sum's plain text format. Only flat, unambiguous names
// are valid, including on a case-insensitive checkout.
func retainedIndex(data string) (map[string]string, error) {
	index := make(map[string]string)
	for line := range strings.Lines(data) {
		digest, name, ok := strings.Cut(strings.TrimSuffix(line, "\n"), "  ")
		if !ok || !artifact.ValidHexDigest(digest) || name == "" || name == "." || name == ".." ||
			strings.Trim(name, "abcdefghijklmnopqrstuvwxyz0123456789-_.") != "" || index[name] != "" {
			return nil, fmt.Errorf("invalid or ambiguous retained evidence %q", line)
		}
		index[name] = digest
	}
	if len(index) == 0 {
		return nil, fmt.Errorf("empty retained evidence index")
	}
	return index, nil
}

func checkRetainedFile(path, digest string) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Mode()&0o333 != 0 {
		return fmt.Errorf("%s must be a read-only, non-executable file", path)
	}
	id, err := artifact.IdentifyFile(artifact.KindFile, path)
	if err != nil {
		return err
	}
	if id.DigestHex() != digest {
		return fmt.Errorf("%s has digest %s, want %s", path, id.DigestHex(), digest)
	}
	return nil
}

func readRetainedIndex(t *testing.T) map[string]string {
	t.Helper()
	data := testcheck.Must(os.ReadFile("testdata/retained-evidence.sha256"))(t)
	return testcheck.Must(retainedIndex(string(data)))(t)
}

func retainedCitations(t *testing.T) map[string]bool {
	t.Helper()
	// These two sources belong to historical landings. The cost overlay's
	// indirect inputs are resolved from its original bytes by the model test.
	cited := map[string]bool{"zzcensus-main.go": true, "zzfixture-main.go": true}
	for _, path := range retainedDocuments {
		data := string(testcheck.Must(os.ReadFile(filepath.Join("../..", path)))(t))
		parts := strings.Split(data, retainedPrefix)
		if len(parts) == 1 {
			t.Errorf("%s has no retained sources", path)
		}
		for _, part := range parts[1:] {
			end := strings.IndexAny(part, " ,:;)\"\n")
			if end < 1 {
				t.Fatalf("%s contains an invalid retained citation", path)
			}
			cited[part[:end]] = true
		}
	}
	return cited
}

// TestRetainedEvidenceIndexResolvesCitations checks citations without requiring a live data root.
func TestRetainedEvidenceIndexResolvesCitations(t *testing.T) {
	t.Parallel()
	index, cited := readRetainedIndex(t), retainedCitations(t)
	for name := range cited {
		if index[name] == "" {
			t.Errorf("missing retained evidence for %s", name)
		}
	}
	for name := range index {
		if !cited[name] && !strings.HasPrefix(name, "gemma-packed-tf32-") {
			t.Errorf("uncited retained evidence %s", name)
		}
	}
	const digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	const valid = digest + "  sample\n"
	for _, bad := range []string{"", valid + valid, "invalid  sample", digest + "  ../sample", digest + "  /sample", digest + "  A", digest + "  a\\b"} {
		if _, err := retainedIndex(bad); err == nil {
			t.Errorf("accepted index %q", bad)
		}
	}
	path := filepath.Join(t.TempDir(), "sample")
	if checkRetainedFile(path, digest) == nil {
		t.Fatal("missing file accepted")
	}
	testcheck.NoError(t, os.WriteFile(path, []byte("abc"), 0o444))
	testcheck.NoError(t, checkRetainedFile(path, digest))
	if checkRetainedFile(path, strings.Repeat("0", 64)) == nil {
		t.Fatal("changed bytes accepted")
	}
}

// scratchCitation distinguishes provenance from runtime paths and negative cases.
func scratchCitation(path, line string) bool {
	line = strings.ReplaceAll(line, "\\", "/")
	if !strings.Contains(line, "tmp/") && !strings.Contains(line, "scratch/") &&
		!strings.Contains(line, "overgo_lead/") && !strings.Contains(line, "/home/") {
		return false
	}
	if strings.HasSuffix(path, ".go") {
		if _, comment, ok := strings.Cut(line, "//"); ok {
			line = comment
		} else if !strings.Contains(line, "Recorder:") && !strings.Contains(line, "Source:") && !strings.Contains(line, "Provenance:") {
			return false
		}
	}
	// A reviewer can name the live log that reproduced a defect. It is
	// diagnostic input, never a source for a verification result.
	field := strings.TrimSpace(line)
	if strings.HasPrefix(field, "\"command\":") || path == "docs/sqa_findings.json" && strings.HasPrefix(field, "\"input\":") {
		return false
	}
	for _, field := range strings.FieldsFunc(line, func(r rune) bool { return strings.ContainsRune(" \t\r\n\"'(),:;`", r) }) {
		if strings.HasPrefix(field, "tmp/<") {
			continue
		}
		if strings.Contains("/"+field, "/tmp/") || strings.Contains("/"+field, "/scratch/") || strings.Contains("/"+field, "/overgo_lead/") {
			return true
		}
		if strings.HasPrefix(field, "/home/") && !strings.Contains(field, "/overgo_data/inputs/") {
			// Read logs name the monitored directories themselves. A file
			// beneath one still needs retained provenance.
			_, name, found := strings.Cut(field, "/overgo_data/")
			trees, _ := dataroot.Inputs()
			if !found || !slices.Contains(trees, name) {
				return true
			}
		}
	}
	return false
}

// TestNoTrackedFileCitesUnversionedScratch keeps the migrated sources and new citations recoverable.
func TestNoTrackedFileCitesUnversionedScratch(t *testing.T) {
	t.Parallel()
	const root = "../.."
	added := readAddedLines(t, root)
	for _, name := range append(retainedDocuments, "docs/verification/test-data-origins.json",
		"internal/composition/testdata/moss_donor_requests.json", "internal/inference/testdata/qwen4_ngram.json",
		"internal/composition/grouped_capture_test.go", "internal/inference/qwen4_ngram_test.go") {
		added[name] = fileAddedLines{all: true}
	}
	for path := range added {
		if recorderSources[path] != "" || path == recordedEulerSource {
			continue
		}
		data := testcheck.Must(os.ReadFile(filepath.Join(root, path)))(t)
		if bytes.IndexByte(data, 0) >= 0 {
			continue
		}
		for i, line := range bytes.Split(data, []byte("\n")) {
			if added.has(path, i+1) && scratchCitation(path, string(line)) {
				t.Errorf("%s:%d cites unversioned scratch, retain and cite its bytes", path, i+1)
			}
		}
	}
	for _, example := range []string{"tmp/run/a", "../overgo_lead/a", "/home/user/log", "scratch/result",
		"/home/user/overgo_data/models/file", "/home/user/overgo_data/scratch", "/home/user/tmp/overgo_data/models"} {
		if !scratchCitation("origin.json", example) || !scratchCitation("test.go", "// recorded by "+example) ||
			scratchCitation("test.go", `reject("`+example+`")`) {
			t.Errorf("misclassified %q", example)
		}
	}
	const report = `"input": "reproduced in tmp/run/a"`
	if scratchCitation("docs/sqa_findings.json", report) || !scratchCitation("docs/verification/run.json", report) {
		t.Fatal("only a live review can cite a scratch input")
	}
	if scratchCitation("test.go", `os.Create("tmp/run/out")`) || scratchCitation("origin.json", "/home/user/overgo_data/inputs/model") ||
		scratchCitation("read.json", "/home/user/overgo_data/models") || scratchCitation("read.json", "/home/user/overgo_data/datasets") {
		t.Fatal("refused a runtime path or input")
	}
}
