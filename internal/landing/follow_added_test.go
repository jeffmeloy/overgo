package landing

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAWorktreesAddedRowLandsBesideTheLeadsEditedPlan holds the trunk's checkout to following a commit from another
// worktree whose plan adds to the tip's while the checkout's own plan is edited (follow-added/do). The lead has
// retired a row and not committed it: its working plan holds the retirement and no such row. A merge of another line
// lands from a worktree as a row the worktree's plan adds, a decision added beside it. The trunk is then the merge,
// and the checkout is on it with the other line's file: its working plan is the lead's still, the row retired and the
// retirement uncommitted, with the decision added and no row of the merge's, where the plan the merge published has
// the retired row as the tip had it. A row of two steps the next commit adds, landing its first, is then in the lead's
// plan with the step that is left, after the row it follows in the commit's plan. What cannot be made to the lead's
// plan again is refused before the trunk moves, the plan as the lead left it: a commit that also retitles a row of the
// tip's, and one that adds a row the lead's plan holds under the same name.
func TestAWorktreesAddedRowLandsBesideTheLeadsEditedPlan(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.git("branch", "-M", "trunk")
	// The repository's files are the bytes git holds, as this repository's are: a checkout rewrites none.
	fixture.git("config", "core.autocrlf", "false")
	row := func(id string, steps ...string) plan.Item {
		item := plan.Item{ID: id, Title: id}
		for _, step := range steps {
			item.Steps = append(item.Steps, plan.Step{ID: step, Title: step, Verify: "true", Files: []string{"a.txt", "internal"}})
		}
		return item
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{row("first", "do"), row("second", "do")}})
	outside := t.TempDir()
	linked, other := &repoFixture{t: t, repo: filepath.Join(outside, "linked")}, &repoFixture{t: t, repo: filepath.Join(outside, "other")}
	fixture.git("worktree", "add", "-q", "--detach", linked.repo, "HEAD")
	// Another line: a commit of its own on a branch of its own.
	fixture.git("worktree", "add", "-q", "-b", "side", other.repo, "HEAD")
	other.write("side.txt", "the other line's\n")
	other.git("add", "-A")
	other.git("commit", "-q", "-m", "the other line's commit")
	side := other.git("rev-parse", "HEAD")

	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	land := func(reference string) (string, error) {
		return Run(ctx, Options{Repo: linked.repo, Ref: reference, Message: message, Log: io.Discard, Approvals: linked.approves()})
	}
	// edit writes a checkout's working plan in place, uncommitted.
	edit := func(checkout *repoFixture, change func(*plan.Plan)) { editPlan(t, checkout, change) }
	ids := func(items []plan.Item) string {
		var named []string
		for _, item := range items {
			named = append(named, item.ID)
		}
		return strings.Join(named, " ")
	}
	trunk := func() string { return fixture.git("rev-parse", "refs/heads/trunk") }
	const retired = "the lead retired it"
	asked := plan.Decision{ID: "asked", Question: "Which of the two?", Options: []string{"one", "other"}, Recommendation: "one", Asked: "2026-11-29"}

	// The lead's edit, uncommitted: a row retired.
	edit(fixture, func(document *plan.Plan) {
		document.Items = document.Items[:1]
		document.Retired = append(document.Retired, plan.Retirement{Row: "second", Reason: retired})
	})
	base := trunk()
	linked.git("merge", "-q", "--no-ff", "--no-commit", side)
	edit(linked, func(document *plan.Plan) {
		document.Items = append(document.Items, row("joined", "do"))
		document.Decisions = append(document.Decisions, asked)
	})
	merged, err := land("joined/do")
	if err != nil || trunk() != merged || fixture.git("rev-parse", "HEAD") != merged {
		t.Fatalf("the worktree's merge = %q with the trunk at %s (%v), want it landed beside the lead's edited plan", merged, trunk(), err)
	}
	if parents := fixture.git("rev-list", "--parents", "-n", "1", merged); parents != merged+" "+base+" "+side {
		t.Fatalf("the landed merge's parents = %q, want the tip %s then the other line's %s", parents, base, side)
	}
	followed, err := plan.Load(fixture.planPath())
	if err != nil || ids(followed.Items) != "first" || len(followed.Retired) != 1 || followed.Retired[0].Reason != retired || len(followed.Decisions) != 1 || followed.Decisions[0].ID != asked.ID {
		t.Fatalf("the lead's working plan after the merge holds the rows %q, the retirements %+v and the decisions %+v (%v); want its one row, its retirement uncommitted still, and the decision the merge added", ids(followed.Items), followed.Retired, followed.Decisions, err)
	}
	published := testcheck.Must(plan.Parse([]byte(fixture.git("show", merged+":"+plan.Path))))(t)
	if ids(published.Items) != "first second" || len(published.Retired) != 0 || len(published.Decisions) != 1 {
		t.Fatalf("the merge published the rows %q, the retirements %+v and the decisions %+v; want the tip's two rows, no retirement of the lead's and the decision", ids(published.Items), published.Retired, published.Decisions)
	}
	if heldFile(fixture, "side.txt") != "the other line's\n" || fixture.git("status", "--porcelain", "--untracked-files=all") != "M docs/plan.json" {
		t.Fatalf("the checkout holds the other line's file as %q with uncommitted %q; want the file and the lead's plan alone uncommitted", heldFile(fixture, "side.txt"), fixture.git("status", "--porcelain", "--untracked-files=all"))
	}
	if _, err := os.Stat(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.PlanAside.Name())); !os.IsNotExist(err) {
		t.Fatalf("the lead's plan is still kept beside the checkout's (%v)", err)
	}

	// A row of two steps the commit adds, its first landed: the step left is the lead's to see, where the commit has it.
	edit(linked, func(document *plan.Plan) {
		document.Items = slices.Insert(document.Items, 1, row("added", "do", "later"))
	})
	linked.write("a.txt", "the worktree's\n")
	second, err := land("added/do")
	if err != nil || trunk() != second {
		t.Fatalf("the commit of an added row's first step = %q with the trunk at %s (%v), want it landed", second, trunk(), err)
	}
	followed, err = plan.Load(fixture.planPath())
	if err != nil || ids(followed.Items) != "first added" || len(followed.Items[1].Steps) != 1 || followed.Items[1].Steps[0].ID != "later" || len(followed.Retired) != 1 {
		t.Fatalf("the lead's working plan after it holds the rows %q, %+v, and the retirements %+v (%v); want the added row after the first with its later step, and the retirement still", ids(followed.Items), followed.Items, followed.Retired, err)
	}

	// What cannot be made to the lead's plan again is refused before the trunk moves.
	kept := heldFile(fixture, plan.Path)
	refused := func(why string, change func(*plan.Plan), reference, want string) {
		t.Helper()
		before := heldFile(linked, plan.Path)
		edit(linked, change)
		linked.write("a.txt", why+"\n")
		if _, err := land(reference); err == nil || !strings.Contains(err.Error(), "holds an edited plan that "+reference+" cannot be applied to") || !strings.Contains(err.Error(), want) {
			t.Fatalf("a commit that %s = %v, want it refused for the plan, saying %q", why, err, want)
		}
		if trunk() != second || heldFile(fixture, plan.Path) != kept {
			t.Fatalf("after the refusal of a commit that %s the trunk is at %s and the lead's plan changed %t; want the trunk unmoved and the plan as the lead left it", why, trunk(), heldFile(fixture, plan.Path) != kept)
		}
		testcheck.NoError(t, os.WriteFile(linked.planPath(), []byte(before), 0o600))
	}
	refused("adds a row and retitles one of the tip's", func(document *plan.Plan) {
		document.Items[0].Title = "first, as the worktree has it"
		document.Items = append(document.Items, row("more", "do"))
	}, "more/do", "the commit edits the plan itself")
	edit(fixture, func(document *plan.Plan) { document.Items = append(document.Items, row("more", "do")) })
	kept = heldFile(fixture, plan.Path)
	refused("adds a row the lead's plan holds under the same name", func(document *plan.Plan) {
		document.Items = append(document.Items, row("more", "do"))
	}, "more/do", "the commit adds the row more, which the edited plan holds too")
}
