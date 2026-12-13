package repoanalysis

import (
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/testcheck"
)

type goldensKeptManifest struct {
	Campaign string `json:"campaign"`
	Kept     string `json:"kept"`
	Goldens  []struct {
		Name   string `json:"name"`
		SHA256 string `json:"sha256"`
	} `json:"goldens"`
}

// testDataOrigins is docs/verification/test-data-origins.json: for each record of test data, how its data is
// obtained (named sources), re-created (a tool the repository keeps and the commit it ran at), kept as a golden still
// needed before parity (a script docs/verification/goldens-kept.json keeps), its bytes kept (each artifact it names, a
// file under a folder of the data root's references), re-made by an open row, or recorded in the record's own bytes.
type testDataOrigins struct {
	Records []struct {
		Path      string   `json:"path"`
		Obtained  []string `json:"obtained"`
		Recreated *struct {
			Tool   string `json:"tool"`
			Commit string `json:"commit"`
		} `json:"recreated"`
		Golden string `json:"golden"`
		Kept   *struct {
			Folder string            `json:"folder"`
			Files  map[string]string `json:"files"`
		} `json:"kept"`
		RemadeBy string `json:"remade_by"`
		Recorded string `json:"recorded"`
	} `json:"records"`
}

// artifactIDs are the stored artifacts a JSON document names by their ids (kind:sha256:digest) in its strings, each
// once, in the order it names them.
func artifactIDs(document []byte) []artifact.ID {
	var ids []artifact.ID
	for part := range strings.SplitSeq(string(document), `"`) {
		if strings.Contains(part, ":sha256:") {
			if id, err := artifact.ParseID(part); err == nil && !slices.Contains(ids, id) {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

// TestEveryTestsDataNamesItsOrigin holds every record of test data that names a stored artifact (a JSON file under a
// testdata folder or fixtures) to declaring how its data is had again (data-origin, moved from cmd/validate per
// SQA-596 so cmd/validate replays from Go's test cache on unrelated edits).
func TestEveryTestsDataNamesItsOrigin(t *testing.T) {
	t.Parallel()
	repo := filepath.Join("..", "..")
	read := func(path string, target any) {
		t.Helper()
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, filepath.FromSlash(path))))(t), target))
	}
	var origins testDataOrigins
	read("docs/verification/test-data-origins.json", &origins)
	var kept goldensKeptManifest
	read("docs/verification/goldens-kept.json", &kept)
	plan := readPlanRows(t, repo)
	goldens, rows := map[string]bool{}, map[string]bool{}
	for _, golden := range kept.Goldens {
		goldens[golden.Name] = true
	}
	for _, item := range plan.Items {
		rows[item.ID] = true
	}
	declared := map[string]bool{}
	for _, record := range origins.Records {
		declared[record.Path] = true
		if _, err := os.Stat(filepath.Join(repo, filepath.FromSlash(record.Path))); err != nil {
			t.Errorf("%s declares an origin for data that is not there: %v", record.Path, err)
		}
		if len(record.Obtained) == 0 && record.Recreated == nil && record.Golden == "" && record.Kept == nil && record.RemadeBy == "" && record.Recorded == "" {
			t.Errorf("%s declares no origin", record.Path)
		}
		if slices.Contains(record.Obtained, "") {
			t.Errorf("%s names an empty source", record.Path)
		}
		if recreated := record.Recreated; recreated != nil {
			if _, err := os.Stat(filepath.Join(repo, filepath.FromSlash(recreated.Tool))); err != nil {
				t.Errorf("%s is re-created by %s, which the repository does not keep: %v", record.Path, recreated.Tool, err)
			}
			if _, err := gitauthority.Query(t.Context(), repo, "cat-file", "-e", recreated.Commit+"^{commit}"); err != nil {
				t.Errorf("%s is re-created at %s, a commit Git does not hold: %v", record.Path, recreated.Commit, err)
			}
		}
		if record.Golden != "" && !goldens[record.Golden] {
			t.Errorf("%s names the golden %s, which goldens-kept.json does not keep", record.Path, record.Golden)
		}
		if record.RemadeBy != "" && !rows[record.RemadeBy] {
			t.Errorf("%s is re-made by %s, which the plan does not hold open", record.Path, record.RemadeBy)
		}
	}
	for _, root := range []string{"internal", "cmd", "fixtures"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(repo, root), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || filepath.Ext(path) != ".json" {
				return err
			}
			relative := filepath.ToSlash(testcheck.Must(filepath.Rel(repo, path))(t))
			if root != "fixtures" && !strings.Contains(relative, "/testdata/") {
				return nil
			}
			if !declared[relative] && len(artifactIDs(testcheck.Must(os.ReadFile(path))(t))) > 0 {
				t.Errorf("%s names stored artifacts and declares no origin in docs/verification/test-data-origins.json", relative)
			}
			return nil
		}))
	}
}

// planRows is the plan document as the repository's rules read it: each row's id and its steps' ids and checks. A rule
// reads it here rather than through internal/plan, so an edit to the plan's code reruns no lane through these tests.
type planRows struct {
	Items []struct {
		ID    string `json:"id"`
		Steps []struct {
			ID     string `json:"id"`
			Verify string `json:"verify"`
		} `json:"steps"`
	} `json:"items"`
}

// readPlanRows reads the plan of the checkout at root.
func readPlanRows(t *testing.T, root string) planRows {
	t.Helper()
	var rows planRows
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(root, "docs", "plan.json")))(t), &rows))
	return rows
}
