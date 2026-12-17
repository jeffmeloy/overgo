package dataset

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCandidateReleaseSealsMembershipAndRoleViews checks isolation before either consumer sees records.
func TestCandidateReleaseSealsMembershipAndRoleViews(t *testing.T) {
	t.Parallel()
	source := testutil.ArtifactID(t, artifact.KindDataset, "candidate")
	rows := []RelatedRecord{{"eval-only", []string{"prompt"}}, {"copy", []string{"prompt", "passage"}}, {"continuation", []string{"passage"}}}
	for i := range 64 {
		rows = append(rows, RelatedRecord{ID: fmt.Sprintf("training-%d", i)})
	}
	held := []string{"eval-only"}
	first := testcheck.Must(SealCandidate(source, rows, held, nil))(t)
	if v := first.Views["eval"]; v.Families != 1 || v.Records != 3 {
		t.Fatalf("lost held relatives %+v", v)
	}
	if data := string(testcheck.Must(json.Marshal(first))(t)); strings.Contains(data, "training-") || strings.Contains(data, "eval-only") {
		t.Fatal("report disclosed records")
	}
	for _, role := range []string{SliceViewFit, SliceViewDevelopment} {
		id := first.Views[role].Membership
		view := testcheck.Must(first.View(role, id))(t)
		testcheck.NoError(t, view.ValidateIdentity())
		for _, row := range view.Records {
			if testcheck.Must(FamilyView(row.Group))(t) != role || !strings.HasPrefix(row.ID, "training-") {
				t.Fatalf("wrong record in %s: %v", role, row)
			}
		}
		view.Records[0].ID = "changed"
		testcheck.NoError(t, testcheck.Must(first.View(role, id))(t).ValidateIdentity())
	}
	for _, role := range []string{SliceViewAudit, SliceViewComparison, "eval", "", "search"} {
		if _, err := first.View(role, first.Views[role].Membership); err == nil {
			t.Fatalf("opened %q", role)
		}
	}
	if _, err := first.View(SliceViewFit, first.Views[SliceViewDevelopment].Membership); err == nil {
		t.Fatal("cross-wired membership")
	}
	original := first.Views[SliceViewDevelopment]
	first.Views[SliceViewDevelopment] = first.Views[SliceViewAudit]
	if _, err := first.View(SliceViewDevelopment, original.Membership); err == nil {
		t.Fatal("opened a role after its declared membership was replaced")
	}
	first.Views[SliceViewDevelopment] = original
	for _, row := range testcheck.Must(GroupRelated(rows))(t) {
		view := testcheck.Must(FamilyView(row.Group))(t)
		_, err := SealCandidate(source, rows, held, []string{row.ID})
		allowed := strings.HasPrefix(row.ID, "training-") && (view == SliceViewFit || view == SliceViewDevelopment)
		if (err == nil) != allowed {
			t.Fatalf("explored %s in %s: %v", row.ID, view, err)
		}
	}
	slices.Reverse(rows)
	if testcheck.Must(SealCandidate(source, rows, held, nil))(t).Split != first.Split {
		t.Fatal("order changed membership")
	}
	changed := testutil.ArtifactID(t, artifact.KindDataset, "other")
	other := testcheck.Must(SealCandidate(changed, rows, held, nil))(t)
	if other.Split == first.Split {
		t.Fatal("reused another source")
	}
	if _, err := other.View(SliceViewFit, first.Views[SliceViewFit].Membership); err == nil {
		t.Fatal("reused stale fit")
	}
	for _, ids := range [][]string{nil, {"absent"}} {
		if _, err := SealCandidate(source, rows, ids, nil); err == nil {
			t.Fatal("accepted missing evaluation records")
		}
	}
	if _, err := SealCandidate(source, rows[len(rows)-3:], held, nil); err == nil {
		t.Fatal("accepted incomplete partitions")
	}
}

// TestHandoffRejectsReusedConsumerRuns checks every pair of distinct consumer protocols.
func TestHandoffRejectsReusedConsumerRuns(t *testing.T) {
	t.Parallel()
	h := Handoff{Release: testutil.ArtifactID(t, artifact.KindDataset, "mixed")}
	runs := []*artifact.ID{&h.Retrieval, &h.Continuation, &h.Greedy, &h.MOSS}
	for i, run := range runs {
		*run = testutil.ArtifactID(t, artifact.KindRun, fmt.Sprint(i))
	}
	testcheck.Must(h.Content())(t)
	for i, run := range runs {
		original := *run
		for _, other := range runs[:i] {
			*run = *other
			if _, err := h.Content(); err == nil {
				t.Errorf("accepted a reused consumer run %s for role %d", *run, i)
			}
		}
		*run = original
	}
}
