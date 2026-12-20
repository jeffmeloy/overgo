package landing

import (
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// rowChangeFixture is a checkout whose plan holds row/do, ready to land, later/do, whose check is "false", and
// waits/do, which awaits later/do, with a Go package for the stages to read, on a history in which earlier/do landed;
// land lands named under a message that ends with extra.
func rowChangeFixture(t *testing.T) (*repoFixture, func(named, extra string) error) {
	t.Helper()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "p/p.go": "// Package p is a fixture.\npackage p\n"})
	testcheck.NoError(t, plan.Save(fixture.planPath(), plan.Plan{Campaign: "fixture", Items: []plan.Item{
		{ID: "row", Title: "row", Steps: []plan.Step{{ID: "do", Title: "row", Verify: "true", Files: []string{"a.txt", "p"}}}},
		{ID: "later", Title: "later", Steps: []plan.Step{{ID: "do", Title: "later", Verify: "false", Files: []string{"a.txt", "p"}}}},
		{ID: "waits", Title: "waits", Steps: []plan.Step{{ID: "do", Title: "waits", Verify: "false", Files: []string{"a.txt", "p"}, DependsOn: []string{"later/do"}}}},
	}}))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "plan of three rows\n\n"+plan.LandedRowTrailer+": earlier/do")
	return fixture, func(named, extra string) error {
		t.Helper()
		var log strings.Builder
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: named, Log: &log, Approvals: fixture.approves(),
			Message: []byte(named + ": change\n\nCause: a fixture change.\nPredicted effect: first-output holds.\n" + extra)})
		return err
	}
}

// editPlan rewrites the fixture's plan through edit.
func editPlan(t *testing.T, fixture *repoFixture, edit func(*plan.Plan)) {
	t.Helper()
	document := testcheck.Must(plan.Load(fixture.planPath()))(t)
	edit(&document)
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
}

// TestALandingThatDeletesARowNamesIt lands row/do with later/do removed from the plan: a message that does not name the
// removed step is refused and the trunk stays. One that names it is refused while waits/do still awaits it, and so is
// a reference no step and no Landed-Row trailer answers to, a misspelling; with waits/do moved to the steps that carry
// the work, one of them landed before, it lands with a trailer naming the removed step (SQA-816).
func TestALandingThatDeletesARowNamesIt(t *testing.T) {
	t.Parallel()
	fixture, land := rowChangeFixture(t)
	fixture.write("a.txt", "changed\n")
	awaiting := func(prerequisites ...string) {
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items = []plan.Item{document.Items[0], document.Items[len(document.Items)-1]}
			document.Items[1].Steps[0].DependsOn = prerequisites
		})
	}
	awaiting("later/do")
	head := fixture.git("rev-parse", "HEAD")
	if err := land("row/do", ""); err == nil || !strings.Contains(err.Error(), "later/do") {
		t.Fatalf("a landing that removes later/do without naming it ended as %v, want it refused naming the step", err)
	}
	const retired = "Plan: later/do is retired, since the fixture needs it no more.\n"
	if err := land("row/do", retired); err == nil || !strings.Contains(err.Error(), "still awaits later/do") {
		t.Fatalf("a landing that retires later/do while waits/do awaits it ended as %v, want it refused naming the step", err)
	}
	awaiting("row/do", "earlier/od")
	if err := land("row/do", retired); err == nil || !strings.Contains(err.Error(), "still awaits earlier/od") {
		t.Fatalf("a landing whose plan awaits the misspelled earlier/od ended as %v, want it refused naming it", err)
	}
	if now := fixture.git("rev-parse", "HEAD"); now != head {
		t.Fatalf("the refused landing moved the trunk to %s from %s", now, head)
	}
	awaiting("row/do", "earlier/do")
	if err := land("row/do", retired); err != nil {
		t.Fatalf("the landing that names the step it removes: %v", err)
	}
	if body := fixture.git("log", "-1", "--format=%B"); !strings.Contains(body, retiredRowTrailer+": later/do") {
		t.Fatalf("the commit that removed later/do holds no trailer naming it:\n%s", body)
	}
}
