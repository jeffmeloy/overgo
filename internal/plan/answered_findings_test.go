package plan

import (
	"fmt"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestARewrittenFindingIsUnansweredAgain holds the fall-through to findings the lead has not answered as they now read
// (triage-current, SQA-630). Only implemented and declined answers cover a finding while they match its text digest;
// deferred answers do not hide a finding, rewritten findings reopen until answered again, and an answer with no digest
// answers nothing.
func TestARewrittenFindingIsUnansweredAgain(t *testing.T) {
	t.Parallel()
	answer := func(action, actual string) string {
		return fmt.Sprintf(`{"action": %q, "answered": %q}`, action, openFinding{Actual: actual}.answeredAs())
	}
	filed := func(actual, triage string) []string {
		t.Helper()
		register := fmt.Sprintf(`{"findings": [
			{"id": "SQA-1", "actual": %q},
			{"id": "SQA-2", "actual": "not answered yet"}],
			"master_lead_triage": {"findings": {%s}}}`, actual, triage)
		return testcheck.Must(FindingsToFile(Plan{Campaign: "fixture"}, []byte(register)))(t)
	}
	unanswered := "SQA-2: not answered yet"
	for _, action := range []string{triageImplemented, triageDeclined} {
		if got := filed("as first written", `"SQA-1": `+answer(action, "as first written")); !slices.Equal(got, []string{unanswered}) {
			t.Errorf("a finding answered %s: filed %q, want only the unanswered %q", action, got, unanswered)
		}
	}
	if got := filed("as first written", `"SQA-1": `+answer("deferred", "as first written")); !slices.Equal(got, []string{"SQA-1: as first written", unanswered}) {
		t.Errorf("a finding marked deferred: filed %q, want both findings (deferral deleted)", got)
	}
	rewritten := "SQA-1: as the review rewrote it"
	if got := filed("as the review rewrote it", `"SQA-1": `+answer(triageImplemented, "as first written")); !slices.Equal(got, []string{rewritten, unanswered}) {
		t.Errorf("a finding rewritten after its answer: filed %q, want it again, %q, beside %q", got, rewritten, unanswered)
	}
	if got := filed("as the review rewrote it", `"SQA-1": `+answer(triageImplemented, "as the review rewrote it")); !slices.Equal(got, []string{unanswered}) {
		t.Errorf("a rewritten finding answered again: filed %q, want only %q", got, unanswered)
	}
	if got := filed("as first written", `"SQA-1": {"action": "implemented"}`); len(got) != 2 {
		t.Errorf("an answer naming no text: filed %q, want both findings", got)
	}
}

// TestStampTriageAnswersStampsAddedAndEditedEntries verifies SQA-567: adding or
// editing a triage entry stamps the finding's exact digest automatically even
// when answered is omitted or wrong, while leaving untouched stale entries
// alone so a review rewrite still re-opens its finding.
func TestStampTriageAnswersStampsAddedAndEditedEntries(t *testing.T) {
	t.Parallel()
	oldDigest := openFinding{Actual: "old text"}.answeredAs()
	base := []byte(fmt.Sprintf(`{"findings": [
		{"id": "SQA-1", "actual": "rewritten text"},
		{"id": "SQA-2", "actual": "new defect"}],
		"master_lead_triage": {"findings": {
			"SQA-1": {"action": "implemented", "answered": %q}
		}}}`, oldDigest))
	candidate := []byte(fmt.Sprintf(`{"findings": [
		{"id": "SQA-1", "actual": "rewritten text"},
		{"id": "SQA-2", "actual": "new defect"}],
		"master_lead_triage": {"findings": {
			"SQA-1": {"action": "implemented", "answered": %q},
			"SQA-2": {"action": "implemented", "answered": "wrongdigest"}
		}}}`, oldDigest))

	stamped, changed, err := StampTriageAnswers(base, candidate)
	testcheck.NoError(t, err)
	if !changed {
		t.Fatal("StampTriageAnswers reported changed=false; want SQA-2 stamped")
	}
	filed := testcheck.Must(FindingsToFile(Plan{Campaign: "fixture"}, stamped))(t)
	if want := []string{"SQA-1: rewritten text"}; !slices.Equal(filed, want) {
		t.Fatalf("after stamping, FindingsToFile = %v; want only untouched rewritten SQA-1 (%v)", filed, want)
	}
}
