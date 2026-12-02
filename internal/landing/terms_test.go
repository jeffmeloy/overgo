package landing

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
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

// packageNodes counts the production nodes of the fixture package holding source.
func packageNodes(t *testing.T, source string) int {
	t.Helper()
	snapshot := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"internal/p/p.go": []byte(source)}))(t)
	return writtenNodes(snapshot, false)
}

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

// consolidationPlan is rowPlan's row as a consolidation that may add count nodes.
func consolidationPlan(count int, steps ...[2]string) plan.Plan {
	document := rowPlan(steps...)
	document.Items[0].Class, document.Items[0].Budget = plan.ClassConsolidation, plan.Budget{Nodes: count, Reason: "the fixture's count"}
	return document
}

// TestChangeIsJudgedByTheTermsItStartedWith holds a change to the check its row
// had at the commit it builds on. A change that carries code and also replaces
// its own step's check with one that passes, and adds a step, is checked by the
// earlier check, its growth recorded and held to no count, and the step it
// added answers to a check that must fail without the change. The same edit to
// the plan alone lands by the plan it holds, which is how a row is filed and
// its terms changed; and the code then lands under the terms that landing left.
// A consolidation's count is held as it started (TestItemsGrowthIsChargedAcrossItsLandings).
func TestChangeIsJudgedByTheTermsItStartedWith(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	grown := packageNodes(t, oneFunction) - packageNodes(t, emptyPackage)
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	edited := rowPlan([2]string{"do", "true"}, [2]string{"file", "true"})
	testcheck.NoError(t, plan.Save(fixture.planPath(), edited))
	fixture.write("internal/p/p.go", oneFunction)

	l := fixture.candidateOf("row/do")
	if !slices.Equal(l.verifiers, []string{"false"}) {
		t.Fatalf("a change that edits its row's check is judged by %q, want the check of the commit it builds on", l.verifiers)
	}
	if err := l.verify(ctx); err == nil {
		t.Error("a change passed the check it wrote for itself")
	}
	if err := l.rules(ctx); err != nil || !strings.HasPrefix(l.details["rules"], fmt.Sprintf("production %+d nodes, ", grown)) {
		t.Errorf("a feature's growth: %v, %q, want it recorded and held to no count", err, l.details["rules"])
	}
	added := fixture.candidateOf("row/file")
	added.Log = io.Discard
	if err := added.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a step added with a check that passes without the change: %v", err)
	}

	// The plan's edit alone is judged by the plan it holds, and files the terms.
	fixture.write("internal/p/p.go", emptyPackage)
	filing := fixture.candidateOf("row/file")
	if !slices.Equal(filing.verifiers, []string{"true"}) {
		t.Fatalf("a change to the plan alone is checked by %q, want the check its plan gives the step", filing.verifiers)
	}
	if _, err := filing.commit(ctx); err != nil {
		t.Fatal(err)
	}
	fixture.write("internal/p/p.go", oneFunction)
	l = fixture.candidateOf("row/do")
	if !slices.Equal(l.verifiers, []string{"true"}) {
		t.Fatalf("after its terms landed, the change is judged by the check %q, want the filed check", l.verifiers)
	}
	if err := l.rules(ctx); err != nil {
		t.Fatalf("the change did not pass under the terms a landing before it filed: %v", err)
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
	grown := packageNodes(t, oneFunction) - packageNodes(t, emptyPackage)
	fixture.commitPlan(rowPlan([2]string{"later", "true"}))
	document := rowPlan([2]string{"later", "true"})
	document.Items = append(document.Items, plan.Item{
		ID: "new", Title: "new", Class: plan.ClassConsolidation, Budget: plan.Budget{Nodes: grown, Reason: "the new row's count"},
		Steps: []plan.Step{{ID: "do", Title: "new", Verify: "test -f internal/p/marker", Files: []string{"internal/p"}}},
	})
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.write("internal/p/p.go", oneFunction)
	fixture.write("internal/p/marker", "here\n")
	l := fixture.candidateOf("new/do")
	l.Log = io.Discard
	if err := l.rules(ctx); err != nil {
		t.Fatalf("a new row's own count did not admit its work: %v", err)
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

// TestItemsGrowthIsChargedAcrossItsLandings records against a consolidation's
// count the whole of what its landings add. A consolidation whose count is
// what its first two steps add has each landing's growth taken from it: the
// plan the first publishes carries what is left, and the second leaves none; a
// change that raises its own count is held to the count it started with. What
// a landing removes comes back to the count, and rows landed together share
// theirs, the remainder staying with the first the plan still holds.
func TestItemsGrowthIsChargedAcrossItsLandings(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	first := packageNodes(t, oneFunction) - packageNodes(t, emptyPackage)
	second := packageNodes(t, twoFunctions) - packageNodes(t, oneFunction)
	count := first + second
	steps := [][2]string{{"do", "true"}, {"later", "true"}, {"last", "true"}, {"end", "true"}}
	fixture.commitPlan(consolidationPlan(count, steps...))
	left := func(commit string) int {
		t.Helper()
		published, err := plan.Parse([]byte(fixture.git("cat-file", "blob", commit+":"+plan.Path)))
		if err != nil || len(published.Items) != 1 {
			t.Fatalf("the landed plan = %+v, %v", published.Items, err)
		}
		return published.Items[0].Budget.Nodes
	}

	fixture.write("internal/p/p.go", oneFunction)
	l := fixture.candidateOf("row/do")
	if err := l.rules(ctx); err != nil {
		t.Fatalf("the first step's growth was refused: %v", err)
	}
	commit, err := l.commit(ctx)
	testcheck.NoError(t, err)
	if got := left(commit); got != count-first {
		t.Fatalf("after a landing that added %d of %d nodes the plan gives the row %d, want %d", first, count, got, count-first)
	}

	// The second raises its own count, which holds it to none but the one it started with.
	fixture.write("internal/p/p.go", twoFunctions)
	raised := consolidationPlan(10*count, steps[1:]...)
	raised.Items[0].Budget.Reason = "the change's own raise"
	testcheck.NoError(t, plan.Save(fixture.planPath(), raised))
	l = fixture.candidateOf("row/later")
	if err := l.rules(ctx); err != nil || !strings.Contains(l.details["rules"], fmt.Sprintf("of the %d its row may add", count-first)) {
		t.Fatalf("the second step's growth of %d with %d left: %v, %q, want it admitted by the count it started with", second, count-first, err, l.details["rules"])
	}
	if commit, err = l.commit(ctx); err != nil {
		t.Fatal(err)
	}
	if got := left(commit); got != 0 {
		t.Fatalf("after a landing that took the rest of the count the plan gives the row %d, want 0", got)
	}

	// A landing that removes code returns what it removed to the count.
	fixture.write("internal/p/p.go", emptyPackage)
	l = fixture.candidateOf("row/last")
	testcheck.NoError(t, l.rules(ctx))
	if commit, err = l.commit(ctx); err != nil {
		t.Fatal(err)
	}
	if got := left(commit); got != count {
		t.Fatalf("after a landing that removed the %d nodes the two added the plan gives the row %d, want %d", first+second, got, count)
	}

	// Rows landed together are admitted by the sum of their counts, and the
	// first of them the plan still holds is charged: each row's count is the
	// one it started with, whatever the change wrote, and a row not landed is
	// left as the change has it.
	row := func(id string, count int) plan.Item {
		return plan.Item{ID: id, Class: plan.ClassConsolidation, Budget: plan.Budget{Nodes: count}}
	}
	together := &landing{Options: Options{Ref: "gone/do,first/do,other/do"},
		terms:    plan.Plan{Items: []plan.Item{row("gone", 4), row("first", 6), row("other", 3), row("aside", 2)}},
		advanced: plan.Plan{Items: []plan.Item{row("first", 100), row("other", 100), row("aside", 7)}}}
	had := together.charge(5)
	var counts []int
	for _, item := range together.advanced.Items {
		counts = append(counts, item.Budget.Nodes)
	}
	if had != 13 || !slices.Equal(counts, []int{1, 3, 7}) {
		t.Fatalf("rows of 4, 6 and 3 nodes landed together with 5 added: %d between them before, and the plan gives %v; want 13, then the first row still open charged to 1, the other its own 3, and the row not landed untouched", had, counts)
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
