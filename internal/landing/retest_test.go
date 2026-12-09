package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAChangeLandsBeforeItsReachedGPUTests verifies slow-tests-after-commit/do:
// a landing runs the GPU tests of packages it directly edits before committing,
// while reached GPU/model tests in non-edited packages are deferred to the
// post-commit re-test runner (noting deferredRetestMarker) without excluding
// anything from reach.
func TestAChangeLandsBeforeItsReachedGPUTests(t *testing.T) {
	previous := lanes
	t.Cleanup(func() { lanes = previous })
	lanes = []lane{
		{
			name:    "models",
			tags:    CycleTags,
			find:    func(string) ([]string, error) { return []string{"./shared", "./consumer"}, nil },
			command: []string{"test", "-json", "-p=1", "-timeout=0"},
		},
	}

	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                          "module overgo\n\ngo 1.26\n",
		"shared/shared.go":                "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 1 }\n",
		"shared/shared_test.go":           "package shared\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) { if Value() != 1 { t.Fatal(Value()) } }\n",
		"consumer/consumer.go":            "package consumer\n\nimport \"overgo/shared\"\n\n// Read returns shared.Value.\nfunc Read() int { return shared.Value() }\n",
		"consumer/consumer_model_test.go": "//go:build modeltest\n\npackage consumer\n\nimport \"testing\"\n\nfunc TestConsumerModel(t *testing.T) { if Read() == 2 { t.Fatal(\"post-commit failure\") } }\n",
	})
	planDoc := plan.Plan{
		Campaign: "retest",
		Lane:     "master-lead",
		Items: []plan.Item{{
			ID:    "row",
			Title: "row",
			Steps: []plan.Step{{
				ID:     "do",
				Title:  "do",
				Verify: "go test ./shared -count=1 -run '^TestValue$'",
				Files:  []string{"shared", "docs/plan.json"},
			}},
		}},
	}
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "docs"), 0o755))
	testcheck.NoError(t, plan.Save(filepath.Join(repo, filepath.FromSlash(plan.Path)), planDoc))
	// The change is read against the commit it is made on, as every landing's is.
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")

	// Edit shared (which consumer's modeltest reaches): consumer's GPU test is
	// deferred to the post-commit re-test rather than blocking the commit.
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "shared", "shared.go"),
		[]byte("package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "shared", "shared_test.go"),
		[]byte("package shared\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) { if Value() != 2 { t.Fatal(Value()) } }\n"), 0o600))

	l := &landing{
		Options: Options{Repo: repo, Ref: "row/do", Log: &bytes.Buffer{}},
		paths:   []string{"shared/shared.go", "shared/shared_test.go"},
		details: map[string]string{},
	}
	resolved, skipped, err := l.resolveLanes(t.Context())
	testcheck.NoError(t, err)
	if len(resolved) != 0 {
		t.Fatalf("non-edited GPU consumer ran pre-commit: resolved=%+v", resolved)
	}
	if !slices.Contains(skipped, "models") {
		t.Fatalf("expected models in skipped when all reached packages are deferred; got %v", skipped)
	}
	if len(l.deferredLanes) == 0 || !strings.Contains(l.deferredLanes[0], "models 1 reached packages") {
		t.Fatalf("deferredLanes = %v; want models 1 reached packages", l.deferredLanes)
	}
	testcheck.NoError(t, l.lanes(t.Context()))
	if !strings.Contains(l.details["lanes"], deferredRetestMarker) {
		t.Fatalf("lanes detail %q missing %q", l.details["lanes"], deferredRetestMarker)
	}

	// Directly editing consumer leaves its own GPU test to the re-test as well: a landing runs no lane on the card
	// (landings-leave-the-card, 2026-12-08).
	direct := &landing{
		Options: Options{Repo: repo, Ref: "row/do", Log: &bytes.Buffer{}},
		paths:   []string{"consumer/consumer.go"},
		details: map[string]string{},
	}
	directResolved, _, err := direct.resolveLanes(t.Context())
	testcheck.NoError(t, err)
	if len(directResolved) != 0 || len(direct.deferredLanes) == 0 {
		t.Fatalf("direct edit of GPU package resolved=%+v, leaving %v; want ./consumer left to the re-test", directResolved, direct.deferredLanes)
	}
}
