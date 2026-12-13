package landing

import (
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
	"overgo/internal/worklease"
)

// TestALandingRefusesWhatDispatchWouldPass lands as a worker over a plan whose first row is ready, whose second waits
// on it and whose third is another lane's. The second and the third are refused, and the trunk does not move. A step
// the owner's decision holds is refused to the lead too, alone or in a batch after its ready sibling (SQA-816). Under a
// recorded stop the ready row is refused too. Once the stop is resumed, it lands.
func TestALandingRefusesWhatDispatchWouldPass(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{".gitignore": ".overgo-runtime/\n", "a.txt": "base\n", "p/p.go": "// Package p is a fixture.\npackage p\n"})
	step := func(after ...string) []plan.Step {
		return []plan.Step{{ID: "do", Title: "do", Verify: "true", Files: []string{"a.txt", "p"}, DependsOn: after}}
	}
	testcheck.NoError(t, plan.Save(fixture.planPath(), plan.Plan{Campaign: "fixture", Items: []plan.Item{
		{ID: "row", Title: "row", Steps: step()},
		{ID: "later", Title: "later", Steps: step("row/do")},
		{ID: "lane", Title: "lane", Steps: step()},
		{ID: "pair", Title: "pair", Steps: []plan.Step{{ID: "free", Title: "free", Verify: "true", Files: []string{"a.txt", "p"}},
			{ID: "held", Title: "held", Verify: "true", Files: []string{"a.txt", "p"}}}},
	}, Decisions: []plan.Decision{{ID: "scope", Question: "Which scope?", Options: []string{"a", "b"}, Recommendation: "a",
		Blocks: []string{"pair/held"}, Asked: "2026-12-13", OwnersAct: plan.OwnersActScopeChange}}}))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "plan of four rows")
	fixture.write("a.txt", "changed\n")
	request := plan.DispatchRequest{Role: "fixture-lead", Worker: "fixture-worker", Mode: plan.ExecutionInteractive}
	lead := plan.DispatchRequest{Role: "fixture-lead", Mode: plan.ExecutionInteractive}
	landAs := func(reference string, request *plan.DispatchRequest) error {
		t.Helper()
		var log strings.Builder
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: reference, Log: &log, Dispatch: request,
			Message: []byte(reference + ": change\n\nCause: a fixture change.\nPredicted effect: first-output holds.\n")})
		return err
	}
	land := func(reference string) error { t.Helper(); return landAs(reference, &request) }
	head := fixture.git("rev-parse", "HEAD")
	for _, refused := range []string{"later/do", "lane/do"} {
		if err := land(refused); err == nil || !strings.Contains(err.Error(), refused) {
			t.Fatalf("landing %s, which dispatch would not give, ended as %v, want it refused naming it", refused, err)
		}
	}
	for _, refused := range []string{"pair/held", "pair/free,pair/held"} {
		if err := landAs(refused, &lead); err == nil || !strings.Contains(err.Error(), plan.DispatchWithheld+" pair/held") {
			t.Fatalf("the lead's landing of %s, while the owner's decision holds pair/held, ended as %v, want it refused naming pair/held", refused, err)
		}
	}
	event := plan.ControlEvent{Kind: "stop", Lane: worklease.UnassignedRole, Worker: "stop-worker", Worktree: fixture.repo,
		Mode: plan.ExecutionAll, ReasonCode: "requested", Detail: "asked to stop", CodeCommit: head}
	stopped := testcheck.Must(plan.RecordStop(t.Context(), event))(t)
	if err := land("row/do"); err == nil || !strings.Contains(err.Error(), "stop") {
		t.Fatalf("landing row/do under a recorded stop ended as %v, want it refused for the stop", err)
	}
	if now := fixture.git("rev-parse", "HEAD"); now != head {
		t.Fatalf("a refused landing moved the trunk to %s from %s", now, head)
	}
	event.Kind, event.ReasonCode, event.Detail, event.Previous = "resume", "resume", "resumed", stopped.ID
	if _, err := plan.RecordStop(t.Context(), event); err != nil {
		t.Fatal(err)
	}
	if err := land("row/do"); err != nil {
		t.Fatalf("landing row/do, the step dispatch gives, once the stop is resumed: %v", err)
	}
}
