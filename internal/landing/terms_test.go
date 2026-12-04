package landing

import (
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// Sources of the fixture package a landing grows: nothing, one function, and
// a second beside it.
const (
	emptyPackage = "package p\n"
	oneFunction  = emptyPackage + "\nfunc a() string { return \"a\" }\n"
	twoFunctions = oneFunction + "\nfunc b() string { return a() + a() }\n"
)

// commitPlan commits document as the fixture's plan.
func (f *sliceFixture) commitPlan(document plan.Plan) {
	f.t.Helper()
	if err := plan.Save(f.planPath(), document); err != nil {
		f.t.Fatal(err)
	}
	f.git("add", "-A")
	f.git("commit", "-q", "-m", "plan")
}

// rowPlan is a plan of one row, with the steps named, each checked by the command beside it.
func rowPlan(steps ...[2]string) plan.Plan {
	row := plan.Item{ID: "row", Title: "row"}
	for _, step := range steps {
		row.Steps = append(row.Steps, plan.Step{ID: step[0], Title: step[0], Verify: step[1], Files: []string{"a.txt", "b.txt", "docs", "internal", "p", "q"}})
	}
	return plan.Plan{Campaign: "fixture", Items: []plan.Item{row}}
}

// TestChangeIsJudgedByCarriedCheckAndWritesChangedCheck holds that an open step
// is judged by the check in the plan its landing carries (SQA-624), with the
// check's old and new text written in the landing commit's Changed-Check
// trailer, while the undo run still refuses a check that passes without the
// change.
func TestChangeIsJudgedByCarriedCheckAndWritesChangedCheck(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	edited := rowPlan([2]string{"do", "true"}, [2]string{"file", "true"})
	testcheck.NoError(t, plan.Save(fixture.planPath(), edited))
	fixture.write("internal/p/p.go", oneFunction)

	// A retyped check that passes without the change is judged as carried and refused by undo.
	weak := fixture.candidateOf("row/do")
	weak.Log = io.Discard
	if !slices.Equal(weak.verifiers, []string{"true"}) {
		t.Fatalf("a change that retypes its row's check is judged by %q, want the carried check", weak.verifiers)
	}
	if err := weak.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a retyped check that passes without the change ended as %v, want undo refusal", err)
	}
	if err := weak.rules(ctx); err != nil {
		t.Errorf("a feature's growth: %v, %q, want it admitted with no count refusal", err, weak.details["rules"])
	}
	added := fixture.candidateOf("row/file")
	added.Log = io.Discard
	if err := added.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a step added with a check that passes without the change: %v", err)
	}

	// A retyped check that fails without the change lands in the same commit and writes Changed-Check.
	const carriedCheck = "grep -q 'func a()' internal/p/p.go"
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", carriedCheck})))
	l := fixture.candidateOf("row/do")
	l.Log = io.Discard
	if !slices.Equal(l.verifiers, []string{carriedCheck}) {
		t.Fatalf("a change that retypes its row's check is judged by %q, want %q", l.verifiers, carriedCheck)
	}
	if err := l.verify(ctx); err != nil {
		t.Fatalf("the carried check failed: %v", err)
	}
	if _, err := l.commit(ctx); err != nil {
		t.Fatalf("commit with carried check: %v", err)
	}
	wantTrailer := `Changed-Check: row/do: "false" -> "` + carriedCheck + `"`
	if body := fixture.git("log", "-1", "--format=%B"); !strings.Contains(body, wantTrailer) {
		t.Fatalf("the landed commit does not record %q:\n%s", wantTrailer, body)
	}
}

// TestANewRowLandsWithItsWork: a row new in a change lands with it, judged by its own check and count, and its check, which
// fails on the commit the change builds on, passes with the change, so no row need be filed in a commit of its own.
// TestAnAddedStepIsProvedAsAnyStepIs holds a step a change adds to the proof every step has, the undo run's
// (undo-every-check/added): the added-check run ran an added step's check on the commit the change builds on, so a step
// filed a commit earlier escaped it, and what it alone proved was a change of tests alone failing its new check where
// the check's test did not yet exist. A change of tests alone that adds a step whose check passes on that commit lands,
// its undo run saying it touches no production Go.
func TestAnAddedStepIsProvedAsAnyStepIs(t *testing.T) {
	t.Parallel()
	held := "package p\n\nimport \"testing\"\n\nfunc TestHeld(t *testing.T) { t.Parallel() }\n"
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, "internal/p/p_test.go": held})
	fixture.commitPlan(rowPlan([2]string{"do", "true"}))
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", "true"}, [2]string{"added", "go test ./internal/p -run '^TestHeld$' -count=1"})))
	fixture.write("internal/p/p_test.go", strings.Replace(held, "t.Parallel() }", "t.Parallel()\n}", 1))
	l := fixture.candidateOf("row/added")
	l.Log = io.Discard
	if err := l.verify(t.Context()); err != nil || !slices.Equal(l.undone, []string{"none run: the change touches no production Go"}) {
		t.Errorf("a change of tests alone adding a step whose check passes before it ended as %v, its undo %q", err, l.undone)
	}
}

func TestANewRowLandsWithItsWork(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	fixture.commitPlan(rowPlan([2]string{"later", "true"}))
	document := rowPlan([2]string{"later", "true"})
	document.Items = append(document.Items, plan.Item{
		ID: "new", Title: "new",
		Steps: []plan.Step{{ID: "do", Title: "new", Verify: "grep -q 'func a()' internal/p/p.go", Files: []string{"internal/p"}}},
	})
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.write("internal/p/p.go", oneFunction)
	fixture.write("internal/p/marker", "here\n")
	l := fixture.candidateOf("new/do")
	l.Log = io.Discard
	if err := l.rules(ctx); err != nil {
		t.Fatalf("a new row's rules check failed: %v", err)
	}
	if err := l.verify(ctx); err != nil {
		t.Fatalf("a new row's check: %v", err)
	}
	if _, err := l.commit(ctx); err != nil {
		t.Fatal(err)
	}
	landed := testcheck.Must(plan.Load(fixture.planPath()))(t)
	if slices.ContainsFunc(landed.Items, func(item plan.Item) bool { return item.ID == "new" }) {
		t.Fatal("the new row stayed in the plan its landing published")
	}
}

// TestAFilingBesideTheFindingsRegisterIsAFiling holds a change to the plan and to the findings register a review left
// uncommitted to a filing: it lands a step the plan's edit adds, by the check that edit gives it, and its commit
// carries the register. The same edit with code beside it answers to a check that must fail without the change, as any added step does.
func TestAFilingBesideTheFindingsRegisterIsAFiling(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, findingsRegister: "{}\n"})
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", "false"}, [2]string{"file", "true"})))
	fixture.write(findingsRegister, "{\"findings\": [\"SQA-1\"]}\n")
	fixture.write("internal/p/p.go", oneFunction)
	carrying := fixture.candidateOf("row/file")
	carrying.Log = io.Discard
	if err := carrying.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a step that carries code, with a check that passes without it: %v", err)
	}

	fixture.write("internal/p/p.go", emptyPackage)
	filing := fixture.candidateOf("row/file")
	if !slices.Equal(filing.verifiers, []string{"true"}) {
		t.Fatalf("a filing beside the findings register is checked by %q, want the check its plan gives the step", filing.verifiers)
	}
	if _, err := filing.commit(ctx); err != nil {
		t.Fatal(err)
	}
	if held := fixture.git("show", "HEAD:"+findingsRegister); !strings.Contains(held, "SQA-1") {
		t.Errorf("the filing's commit holds the register as %q, want the review's findings", held)
	}
}

// TestLandingStampsFindingAnswerDigestsAutomatically verifies SQA-567: a
// landing that adds a master_lead_triage answer without typing a digest (or
// with a mismatched digest) has the exact finding digest stamped onto both the
// committed register and the working copy so the finding is immediately
// recognized as answered.
func TestLandingStampsFindingAnswerDigestsAutomatically(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	baseRegister := `{"findings": [{"id": "SQA-9", "actual": "stale digest"}]}` + "\n"
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, findingsRegister: baseRegister})
	fixture.write(findingsRegister, `{"findings": [{"id": "SQA-9", "actual": "stale digest"}], "master_lead_triage": {"findings": {"SQA-9": {"action": "implemented"}}}}`+"\n")

	if _, err := fixture.candidate().commit(ctx); err != nil {
		t.Fatal(err)
	}
	committed := []byte(fixture.git("show", "HEAD:"+findingsRegister))
	if filed := testcheck.Must(plan.FindingsToFile(plan.Plan{Campaign: "fixture"}, committed))(t); len(filed) != 0 {
		t.Fatalf("after commit stamped digest, FindingsToFile = %v; want empty (SQA-9 answered)", filed)
	}
	working := []byte(fixture.read(findingsRegister))
	if !strings.Contains(string(working), `"answered":`) {
		t.Fatalf("working copy of %s lacks stamped answered digest:\n%s", findingsRegister, working)
	}
}
