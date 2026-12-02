package repoanalysis

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type retainedPublicationEntry struct {
	Name          string        `json:"name"`
	Specification string        `json:"specification"`
	Record        artifact.ID   `json:"record"`
	Preserve      []artifact.ID `json:"preserve"`
}

// TestRetainedModelPublications verifies that every docs/verification/*-retained.json
// specification on disk is declared in docs/verification/retained_publications.json
// with unique names and evidence IDs (moved from cmd/validate per SQA-596 so
// cmd/validate does not glob docs/verification and replays from Go's test cache).
func TestRetainedModelPublications(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)
	var fixtures []retainedPublicationEntry
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, "docs/verification/retained_publications.json"), &fixtures))
	if len(fixtures) == 0 {
		t.Fatal("retained publication denominator is empty")
	}
	paths := testcheck.Must(filepath.Glob(filepath.Join(root, "docs/verification/*-retained.json")))(t)
	declared := map[string]bool{}
	for _, p := range paths {
		declared[filepath.Base(p)] = true
	}
	names, records := map[string]bool{}, map[artifact.ID]bool{}
	for _, fixture := range fixtures {
		if fixture.Name == "" || names[fixture.Name] || records[fixture.Record] || fixture.Record.Kind() != artifact.KindEvidence || !filepath.IsLocal(fixture.Specification) || !declared[fixture.Specification] {
			t.Fatalf("retained publication fixture %q (%s) is invalid, duplicated, or missing on disk", fixture.Name, fixture.Specification)
		}
		delete(declared, fixture.Specification)
		names[fixture.Name], records[fixture.Record] = true, true
		for _, id := range fixture.Preserve {
			if id.Kind() != artifact.KindEvidence {
				t.Fatalf("retained predecessor %s of %q is not evidence", id, fixture.Name)
			}
		}
	}
	if len(declared) != 0 {
		t.Fatalf("retained publication specification(s) on disk have no fixture entry: %v", declared)
	}
}
