package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/finding"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAPathLeftOutOfAStepIsFiledAsAFinding verifies SQA-533: when a scoped
// landing leaves out modified paths outside its step's file list, each path is
// filed once while open under a cross-OS -clean check (not duplicated on later
// landings), and a landing with no store logs that it could not file them.
func TestAPathLeftOutOfAStepIsFiledAsAFinding(t *testing.T) {
	t.Parallel()
	fixture := newCheckedFixture(t, map[string]string{
		"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n",
		"internal/q/q.go": "package q\n\nfunc b() string { return \"base\" }\n",
	}, shippedCheck)
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"internal/p"}
		document.Items = append(document.Items, plan.Item{
			ID: "row2", Title: "second row",
			Steps: []plan.Step{{ID: "do", Title: "second", Verify: "grep -q second internal/p/p.go", Files: []string{"internal/p"}}},
		})
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "scoped steps")

	// Seed a local OvergoDB store inside the fixture repository (ignored by git
	// so the store itself is never treated as a dirty file to commit).
	fixture.write(".gitignore", "overgodb-store/\novergodb-store.lock\n")
	fixture.git("add", ".gitignore")
	fixture.git("commit", "-q", "-m", "ignore local store")
	storeDir := filepath.Join(fixture.repo, "overgodb-store")
	seed := overgodbtest.Create(t, storeDir)
	testcheck.NoError(t, seed.Close())

	// Modify both an in-scope file (internal/p/p.go) and an out-of-scope file (internal/q/q.go).
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	fixture.write("internal/q/q.go", "package q\n\nfunc b() string { return \"deferred\" }\n")

	var log bytes.Buffer
	message := []byte("Land scoped p\n\nCause: p needed a change.\nPredicted effect: first-output holds.\n")
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &log}))(t)
	if landed == "" {
		t.Fatal("expected scoped landing to succeed")
	}
	if !strings.Contains(log.String(), "filed finding ") || !strings.Contains(log.String(), "internal/q/q.go") {
		t.Fatalf("landing log did not report filed finding for internal/q/q.go:\n%s", log.String())
	}

	// A second scoped landing leaving the same dirty internal/q/q.go out must not file a duplicate.
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n// second\n")
	var secondLog bytes.Buffer
	testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row2/do", Message: message, Log: &secondLog}))(t)
	if !strings.Contains(secondLog.String(), "already has open finding") {
		t.Fatalf("second landing did not deduplicate open finding for internal/q/q.go:\n%s", secondLog.String())
	}

	// Read back committed findings from the store: exactly one open finding for internal/q/q.go.
	reader := overgodbtest.OpenReadOnly(t, storeDir)
	result := testcheck.Must(reader.Query(t.Context(), overgodb.Query{
		Kind: artifact.KindEvidence, MaxResults: 100, Projection: overgodb.ProjectArtifacts,
	}))(t)
	var findings []finding.Document
	for _, descriptor := range result.Artifacts {
		if descriptor.MediaType != finding.MediaType {
			continue
		}
		content, ok, err := artifact.ReadContent(t.Context(), reader, descriptor.ID)
		testcheck.NoError(t, err)
		if !ok {
			continue
		}
		findings = append(findings, testcheck.Must(finding.Parse(content.Data))(t))
	}
	if len(findings) != 1 {
		t.Fatalf("stored findings count = %d, want 1 (no duplicates): %+v", len(findings), findings)
	}
	if findings[0].Status != finding.StatusOpen || !strings.Contains(findings[0].Title, "internal/q/q.go") ||
		findings[0].FailableCheck != "go run ./cmd/finding -clean internal/q/q.go" {
		t.Fatalf("filed finding = %+v; want open finding with cross-OS -clean check", findings[0])
	}
}

// TestLeftOutLogsWhenNoStoreExists verifies SQA-533: when no OvergoDB store is
// found for a checkout, fileLeftOut logs that it could not file the left-out
// paths instead of returning silently.
func TestLeftOutLogsWhenNoStoreExists(t *testing.T) {
	dataDir := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(dataDir, "overgodb-store"), 0o700))
	t.Setenv(dataroot.Env, dataDir)
	fixture := newCheckedFixture(t, map[string]string{
		"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n",
		"internal/q/q.go": "package q\n\nfunc b() string { return \"base\" }\n",
	}, shippedCheck)
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"internal/p"}
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "scoped step without store")

	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	fixture.write("internal/q/q.go", "package q\n\nfunc b() string { return \"deferred\" }\n")

	var log bytes.Buffer
	message := []byte("Land scoped p\n\nCause: p needed a change.\nPredicted effect: first-output holds.\n")
	testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &log}))(t)
	if !strings.Contains(log.String(), "no OvergoDB store found") || !strings.Contains(log.String(), "internal/q/q.go") {
		t.Fatalf("landing log did not report missing store for internal/q/q.go:\n%s", log.String())
	}
}
