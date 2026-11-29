package landing

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/finding"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAPathLeftOutOfAStepIsFiledAsAFinding verifies that when a scoped landing
// commits its step's files while leaving out modified paths outside that step's
// file list, the landing files a typed open finding in the checkout's OvergoDB
// store naming the step and every left-out path.
func TestAPathLeftOutOfAStepIsFiledAsAFinding(t *testing.T) {
	t.Parallel()
	fixture := newCheckedFixture(t, map[string]string{
		"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n",
		"internal/q/q.go": "package q\n\nfunc b() string { return \"base\" }\n",
	}, shippedCheck)
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"internal/p"}
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "scoped step")

	// Seed a local OvergoDB store inside the fixture repository (ignored by git
	// so the store itself is never treated as a dirty file to commit).
	fixture.write(".gitignore", "overgodb-store/\n")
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

	// Read back the committed finding from the checkout's OvergoDB store.
	reader := overgodbtest.OpenReadOnly(t, storeDir)
	result := testcheck.Must(reader.Query(t.Context(), overgodb.Query{
		Kind: artifact.KindEvidence, MaxResults: 100, Projection: overgodb.ProjectArtifacts,
	}))(t)
	var found *finding.Document
	for _, descriptor := range result.Artifacts {
		if descriptor.MediaType != finding.MediaType {
			continue
		}
		content, ok, err := artifact.ReadContent(t.Context(), reader, descriptor.ID)
		testcheck.NoError(t, err)
		if !ok {
			continue
		}
		doc := testcheck.Must(finding.Parse(content.Data))(t)
		found = &doc
		break
	}
	if found == nil {
		t.Fatalf("expected an open finding in %s for left-out path internal/q/q.go, found none", storeDir)
	}
	if found.Status != finding.StatusOpen || !strings.Contains(found.Title, "row/do") || !strings.Contains(found.Title, "internal/q/q.go") {
		t.Fatalf("filed finding = %+v; want open finding naming row/do and internal/q/q.go", *found)
	}
}
