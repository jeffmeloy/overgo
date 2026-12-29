package landing

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTrunkCheckoutFollowsWithItsOwnChangesKept holds the trunk's own
// checkout to following a commit made from another worktree with what the
// lead has uncommitted there kept.
//
// The lead has three things uncommitted: the working plan, in which it has
// retitled a row and reworded the reason of the first row's count, the line
// beside the count the commit changes, where a merge of the plan as text
// does not merge; a file the commit does not touch; and a file of its own
// that git does not hold. A worktree's commit, of the first of a row's two
// steps, lands. The checkout is then on it: it holds the commit's file, the
// lead's file and the lead's own file as they were, and its working plan is
// the lead's with the commit's change made to it, the step gone, the row's
// count less what the commit added, and the retitled row still retitled,
// where the plan the commit published has the row as it was. What is
// uncommitted there is the lead's three things and nothing else, and nothing
// is left beside the plan. The lead then commits from the checkout as it
// always has, its retitling and its files with its row.
//
// What cannot be kept refuses the commit before the trunk moves, by name,
// with the checkout as it was: an uncommitted change of the lead's to a file
// the commit changes, and a working plan the commit's row cannot be taken
// from, the lead having removed it. A follow that cannot keep the lead's plan
// beside the checkout's leaves the lead's plan as it was.
func TestTrunkCheckoutFollowsWithItsOwnChangesKept(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	const packaged = "// Package p is the fixture.\npackage p\n"
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "docs/notes.txt": "base\n", "internal/p/p.go": packaged})
	fixture.git("branch", "-M", "trunk")
	// The repository's files are the bytes git holds, as this repository's are: a checkout rewrites none.
	fixture.git("config", "core.autocrlf", "false")
	row := func(id string, steps ...string) plan.Item {
		item := plan.Item{ID: id, Title: id}
		for _, step := range steps {
			verify := "true"
			switch id + "/" + step {
			case "first/do":
				verify = "test -f internal/p/a.go"
			case "second/do":
				verify = "grep -q 'worktree' internal/p/p.go"
			}
			item.Steps = append(item.Steps, plan.Step{ID: step, Title: step, Verify: verify, Files: []string{"a.txt", "docs", "internal"}})
		}
		return item
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{row("first", "do", "later"), row("second", "do"), row("third", "do")}})
	linked := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "linked")}
	fixture.git("worktree", "add", "-q", "--detach", linked.repo, "HEAD")
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	land := func(checkout *repoFixture, reference string) (string, error) {
		return Run(ctx, Options{Repo: checkout.repo, Ref: reference, Message: message, Log: io.Discard})
	}
	holds := heldFile
	// working edits the lead's working plan in place, uncommitted.
	working := func(edit func(*plan.Plan)) {
		t.Helper()
		document := testcheck.Must(plan.Load(fixture.planPath()))(t)
		edit(&document)
		testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	}
	trunk := func() string { return fixture.git("rev-parse", "refs/heads/trunk") }
	const fileOne, retitled, leads, notes = "internal/p/a.go", "second, as the lead has it", "the lead's\n", "docs/own.txt"

	// The lead's three things, uncommitted.
	working(func(document *plan.Plan) {
		document.Items[1].Title = retitled
	})
	fixture.write("a.txt", leads)
	fixture.write(notes, leads)

	linked.write(fileOne, oneFunction)
	first, err := land(linked, "first/do")
	if err != nil || trunk() != first || fixture.git("rev-parse", "HEAD") != first {
		t.Fatalf("the worktree's commit = %q with the trunk at %s (%v), want it landed with the lead's changes uncommitted beside it", first, trunk(), err)
	}
	followed, err := plan.Load(fixture.planPath())
	if err != nil || len(followed.Items) != 3 || len(followed.Items[0].Steps) != 1 || followed.Items[0].Steps[0].ID != "later" || followed.Items[1].Title != retitled {
		t.Fatalf("the lead's working plan after the commit is %+v (%v); want the first row's step gone and the second row as the lead retitled it", followed.Items, err)
	}
	if published := fixture.git("show", first+":"+plan.Path); strings.Contains(published, retitled) || !strings.Contains(published, `"later"`) {
		t.Fatalf("the commit published the plan %s, want the row as the trunk had it and not the lead's retitling", published)
	}
	if holds(fixture, fileOne) != oneFunction || holds(fixture, "a.txt") != leads || holds(fixture, notes) != leads {
		t.Fatalf("the checkout holds %q, %q and %q; want the commit's file and the lead's two as they were", holds(fixture, fileOne), holds(fixture, "a.txt"), holds(fixture, notes))
	}
	if uncommitted := fixture.git("status", "--porcelain", "--untracked-files=all"); uncommitted != "M a.txt\n M docs/plan.json\n?? "+notes {
		t.Fatalf("the checkout has uncommitted %q, want the lead's file, its plan and its own file and nothing else", uncommitted)
	}
	if _, err := os.Stat(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.PlanAside.Name())); !os.IsNotExist(err) {
		t.Fatalf("the lead's plan is still kept beside the checkout's (%v)", err)
	}
	// The lead commits from the checkout as it always has.
	third, err := land(fixture, "third/do")
	if err != nil || trunk() != third || fixture.git("status", "--porcelain") != "" || !strings.Contains(fixture.git("show", third+":"+plan.Path), retitled) {
		t.Fatalf("the lead's own commit = %q (%v) with uncommitted %q; want it landed with its retitling and its files", third, err, fixture.git("status", "--porcelain"))
	}

	// What cannot be kept refuses the commit before the trunk moves.
	fixture.write("internal/p/p.go", packaged+"\n// the lead's line\n")
	linked.write("internal/p/p.go", packaged+"\n// the worktree's line\n")
	if _, err := land(linked, "second/do"); err == nil || !strings.Contains(err.Error(), "uncommitted changes of its own to files second/do also changes: internal/p/p.go") {
		t.Fatalf("a commit that changes a file the lead has changed = %v, want it refused naming the file", err)
	}
	if trunk() != third || !strings.Contains(holds(fixture, "internal/p/p.go"), "the lead's line") || !strings.Contains(holds(linked, "internal/p/p.go"), "the worktree's line") {
		t.Fatalf("after the refusal the trunk is at %s, the lead's file %q and the worktree's %q; want the trunk unmoved and both as they were", trunk(), holds(fixture, "internal/p/p.go"), holds(linked, "internal/p/p.go"))
	}
	fixture.write("internal/p/p.go", packaged)
	working(func(document *plan.Plan) {
		document.Items = append(document.Items[:1:1], document.Items[len(document.Items):]...)
	})
	removed := holds(fixture, plan.Path)
	if _, err := land(linked, "second/do"); err == nil || !strings.Contains(err.Error(), "holds an edited plan that second/do cannot be applied to") {
		t.Fatalf("a commit of a row the lead's working plan no longer holds = %v, want it refused for the plan", err)
	}
	if trunk() != third || holds(fixture, plan.Path) != removed {
		t.Fatalf("after the refusal the trunk is at %s and the lead's plan changed %t; want the trunk unmoved and the plan as the lead left it", trunk(), holds(fixture, plan.Path) != removed)
	}

	// A follow that cannot keep the lead's plan beside the checkout's leaves the lead's plan as it was.
	fixture.git("checkout", "--", plan.Path)
	working(func(document *plan.Plan) { document.Items[0].Title = retitled })
	kept := holds(fixture, plan.Path)
	testcheck.NoError(t, os.Mkdir(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.PlanAside.Name()), 0o700))
	if _, err := land(linked, "second/do"); err == nil || holds(fixture, plan.Path) != kept {
		t.Fatalf("a follow that could not keep the lead's plan = %v with the plan changed %t, want it refused and the plan as the lead left it", err, holds(fixture, plan.Path) != kept)
	}
}

// Exercise the actual commit and the lead's independently edited plan.
func TestLandingTrialOutcome(t *testing.T) {
	t.Parallel()
	f := newRowFixture(t, map[string]string{"a.txt": "before\n", "internal/p/p.go": emptyPackage, ".gitignore": "overgodb-store*\n"})
	d := rowPlan([2]string{"qualify", "true"}, [2]string{"sealed", "true"})
	d.Items[0].Steps[0].RequiresWin = true
	d.Items[0].Steps[1].DependsOn = []string{"row/qualify"}
	d.Items = append(d.Items, plan.Item{ID: "work", Steps: []plan.Step{{ID: "last", Title: "not entered", Verify: "true", DependsOn: []string{"row/sealed"}}, {ID: "ready", Title: "independent", Verify: "true"}}})
	f.commitPlan(d)
	testcheck.NoError(t, overgodbtest.Create(t, filepath.Join(f.repo, "overgodb-store")).Close())
	options := Options{Repo: f.repo, Ref: "row/qualify", Log: io.Discard}
	land := func(result string) (string, error) {
		t.Helper()
		options.Message = []byte("Test one candidate\n\nTrial-Result: row/qualify " + result + "\nPredicted effect: measure qualification.\n")
		return Run(t.Context(), options)
	}
	f.write("a.txt", "attempt\n")
	for _, invalid := range []string{"unknown", "stop extra", "stop\nTrial-Result: row/qualify positive", "stop\nTrial-Result: row/other positive"} {
		if _, err := land(invalid); err == nil {
			t.Fatalf("accepted trial result %q", invalid)
		}
	}
	options.Ref = "row/qualify,row/sealed"
	if _, err := land("negative"); err == nil || !strings.Contains(err.Error(), "prerequisite") {
		t.Fatalf("batch advanced after loss: %v", err)
	}
	options.Ref = "row/qualify"
	attempt := testcheck.Must(land("stop"))(t)
	body := f.git("log", "-1", "--format=%B", attempt)
	if !strings.Contains(body, "Trial-Row: row/qualify") || !strings.Contains(body, "Trial-Evidence: ") || strings.Contains(body, "Landed-Row: row/qualify") {
		t.Fatalf("trial credited as completion: %s", body)
	}
	if got := plan.DispatchOf(testcheck.Must(plan.Load(f.planPath()))(t)); got.Step != "qualify" {
		t.Fatalf("dispatch after stop: %+v", got)
	}
	held := testcheck.Must(os.ReadFile(f.planPath()))(t)
	l := landing{Options: options, head: attempt, candidate: attempt}
	testcheck.NoError(t, l.row(t.Context()))
	working := strings.Replace(string(held), "sealed", "later", 1)
	followed := testcheck.Must(l.followedPlan([]byte(working), held))(t)
	if got := plan.DispatchOf(followed); got.Step != "qualify" || followed.Items[0].Steps[1].ID != "later" {
		t.Fatalf("follow lost trial or concurrent edit: %+v", followed.Items)
	}
	l.Message = []byte("Trial-Result: row/qualify negative\n")
	testcheck.NoError(t, l.row(t.Context()))
	if got := plan.DispatchOf(l.advanced); got.Item != "work" || got.Step != "ready" {
		t.Fatalf("a negative trial should leave only independent work: %+v", got)
	}
	if _, err := l.followedPlan([]byte(working), held); err == nil {
		t.Fatal("lost a concurrent change to an unentered step")
	}
	independent := strings.Replace(string(held), "independent", "revised", 1)
	kept := testcheck.Must(l.followedPlan([]byte(independent), held))(t)
	if len(kept.Items) != 1 || len(kept.Items[0].Steps) != 1 || kept.Items[0].Steps[0].Title != "revised" || len(kept.Retired) != 0 {
		t.Fatalf("lost independent work or replayed a retirement: %+v", kept)
	}
	weakened := strings.Replace(string(held), `"requires_win": true`, `"requires_win": false`, 1)
	if _, err := l.followedPlan([]byte(weakened), held); err == nil || !strings.Contains(err.Error(), "requires a win") {
		t.Fatalf("concurrent edit released a required loss: %v", err)
	}
	f.write("a.txt", "winner\n")
	won := testcheck.Must(land("positive"))(t)
	if !strings.Contains(f.git("log", "-1", "--format=%B", won), "Landed-Row: row/qualify") || plan.DispatchOf(testcheck.Must(plan.Load(f.planPath()))(t)).Step != "sealed" {
		t.Fatal("positive trial did not release the next step")
	}
}
