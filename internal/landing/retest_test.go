package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAChangeLandsBeforeItsReachedGPUTests verifies slow-tests-after-commit/do:
// a landing runs the GPU tests of packages it directly edits before committing,
// while reached GPU/model tests in non-edited packages are deferred to the
// post-commit re-test runner (noting DeferredRetestMarker) without excluding
// anything from reach.
func TestAChangeLandsBeforeItsReachedGPUTests(t *testing.T) {
	previous := lanes
	t.Cleanup(func() { lanes = previous })
	lanes = []lane{
		{
			name: "models",
			tags: CycleTags,
			find: func(string) ([]string, error) { return []string{"./shared", "./consumer"}, nil },
			command: func(string) []string {
				return []string{"test", "-json", "-p=1", "-timeout=0"}
			},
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
	if len(l.deferredLanes) == 0 || !strings.Contains(l.deferredLanes[0], "models 1 of 1 reached packages") {
		t.Fatalf("deferredLanes = %v; want models 1 of 1 reached packages", l.deferredLanes)
	}
	testcheck.NoError(t, l.lanes(t.Context()))
	if !strings.Contains(l.details["lanes"], DeferredRetestMarker) {
		t.Fatalf("lanes detail %q missing %q", l.details["lanes"], DeferredRetestMarker)
	}

	// Directly editing consumer runs consumer's own GPU test pre-commit.
	direct := &landing{
		Options: Options{Repo: repo, Ref: "row/do", Log: &bytes.Buffer{}},
		paths:   []string{"consumer/consumer.go"},
		details: map[string]string{},
	}
	directResolved, _, err := direct.resolveLanes(t.Context())
	testcheck.NoError(t, err)
	if len(directResolved) != 1 || !slices.Equal(directResolved[0].packages, []string{"./consumer"}) {
		t.Fatalf("direct edit of GPU package resolved=%+v; want ./consumer pre-commit", directResolved)
	}
}

// TestARedRetestAdmitsOnlyItsFix verifies slow-tests-after-commit/do: while
// lanes_verdict.json records a red post-commit re-test, an unrelated landing is
// refused, while a change reaching the failing package is admitted and runs the
// failing package pre-commit.
func TestARedRetestAdmitsOnlyItsFix(t *testing.T) {
	previous := lanes
	t.Cleanup(func() { lanes = previous })
	lanes = []lane{
		{
			name: "models",
			tags: CycleTags,
			find: func(string) ([]string, error) { return []string{"./shared", "./consumer", "./unrelated"}, nil },
			command: func(string) []string {
				return []string{"test", "-json", "-p=1", "-timeout=0"}
			},
		},
	}

	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                          "module overgo\n\ngo 1.26\n",
		"shared/shared.go":                "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 1 }\n",
		"consumer/consumer.go":            "package consumer\n\nimport \"overgo/shared\"\n\n// Read returns shared.Value.\nfunc Read() int { return shared.Value() }\n",
		"consumer/consumer_model_test.go": "//go:build modeltest\n\npackage consumer\n\nimport \"testing\"\n\nfunc TestConsumerModel(t *testing.T) { _ = Read() }\n",
		"unrelated/unrelated.go":          "package unrelated\n\n// Other returns an unrelated value.\nfunc Other() int { return 1 }\n",
	})
	testcheck.NoError(t, WriteLanesVerdict(repo, LanesVerdict{
		Commit: "deadbeef1234567890",
		Rows:   []string{"row"},
		Passed: false,
		Failed: []string{"overgo/consumer: TestConsumerModel"},
		Error:  "exit status 1",
		Ended:  time.Now(),
	}))

	// Unrelated edit is refused while the newest re-test is red.
	unrelated := &landing{
		Options: Options{Repo: repo, Ref: "other/do"},
		paths:   []string{"unrelated/unrelated.go"},
	}
	err := unrelated.checkRedRetest()
	if err == nil || !strings.Contains(err.Error(), "deadbeef1234") || !strings.Contains(err.Error(), "overgo/consumer: TestConsumerModel") {
		t.Fatalf("unrelated landing under red re-test got err=%v; want refusal naming deadbeef1234 and overgo/consumer: TestConsumerModel", err)
	}

	// Edit to shared (which reaches consumer) is admitted and pulls consumer pre-commit.
	fixShared := &landing{
		Options: Options{Repo: repo, Ref: "fix/do", Log: &bytes.Buffer{}},
		paths:   []string{"shared/shared.go"},
		details: map[string]string{},
	}
	if err := fixShared.checkRedRetest(); err != nil {
		t.Fatalf("fix reaching red package was wrongly refused: %v", err)
	}
	resolved, _, err := fixShared.resolveLanes(t.Context())
	testcheck.NoError(t, err)
	if len(resolved) != 1 || !slices.Equal(resolved[0].packages, []string{"./consumer"}) {
		t.Fatalf("fix reaching red package resolved=%+v; want ./consumer pre-commit to prove the fix", resolved)
	}

	// Plan-only edits are still admitted so a fix row can be recorded.
	planOnly := &landing{
		Options: Options{Repo: repo, Ref: PlanOnlyRef},
		paths:   []string{plan.Path},
	}
	if err := planOnly.checkRedRetest(); err != nil {
		t.Fatalf("plan-only edit under red re-test was refused: %v", err)
	}

	// Once a green verdict is recorded, unrelated landings resume.
	testcheck.NoError(t, WriteLanesVerdict(repo, LanesVerdict{
		Commit: "cafebabe1234567890",
		Rows:   []string{"fix"},
		Passed: true,
		Ended:  time.Now(),
	}))
	if err := unrelated.checkRedRetest(); err != nil {
		t.Fatalf("unrelated landing after green re-test was refused: %v", err)
	}
}
