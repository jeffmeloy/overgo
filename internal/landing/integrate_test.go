package landing

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestWorktreeCandidateIsIntegratedOntoTheTrunk holds a commit from a linked
// worktree to the trunk as it stands when the commit's turn comes.
//
// Two worktrees begin at one commit of the trunk, each with a row that may
// add one function's nodes and no more. The first lands its file: the trunk
// is its commit, the worktree is on it, and the trunk's own checkout has
// followed, holding the file and a plan without the row, with nothing left
// uncommitted. The lead then commits, on the trunk, another check for the
// second row: one that passes only on a tree that holds the first's file.
//
// The second, still on the commit it began at, lands its own file. It is
// brought up to the trunk first and says so; it is checked on the tree the
// first left and by the check that tree's plan holds, which fails on the
// tree it was written on and under the plan it was written against; it is
// charged its own file and not the first's, which its count could not pay
// for; its commit's parent is the lead's; and both checkouts hold both files
// after it, the trunk's with nothing uncommitted.
//
// A change the trunk cannot take is refused with nothing moved. The first
// worktree, now behind, writes the second's file otherwise: the commit is
// refused naming the file, before any check, with the worktree where it was.
// And with a change of the lead's own uncommitted in the trunk's checkout to
// a file a commit changes, the commit is refused naming the checkout, the
// trunk unmoved and the lead's change as it was; put aside, the commit lands
// and the trunk's checkout follows it. A worktree whose history shares no
// commit with the trunk's is refused: nothing says what its change is against.
func TestWorktreeCandidateIsIntegratedOntoTheTrunk(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	const packaged = "// Package p is the fixture.\npackage p\n"
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "internal/p/p.go": packaged})
	fixture.git("branch", "-M", "trunk")
	// The repository's files are the bytes git holds, as this repository's are: a checkout rewrites none.
	fixture.git("config", "core.autocrlf", "false")
	row := func(id, check string) plan.Item {
		return plan.Item{ID: id, Title: id,
			Steps: []plan.Step{{ID: "do", Title: id, Verify: check, Files: []string{"a.txt", "internal"}}}}
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{row("first", "test -f internal/p/a.go"), row("second", "false"), row("third", "true")}})
	base := fixture.git("rev-parse", "HEAD")
	outside := t.TempDir()
	one, two := &repoFixture{t: t, repo: filepath.Join(outside, "one")}, &repoFixture{t: t, repo: filepath.Join(outside, "two")}
	for _, linked := range []*repoFixture{one, two} {
		fixture.git("worktree", "add", "-q", "--detach", linked.repo, base)
	}
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	// land commits a checkout's change for a row and returns the commit, what the commit said, and its refusal.
	land := func(checkout *repoFixture, reference string) (string, string, error) {
		var said strings.Builder
		landed, err := Run(ctx, Options{Repo: checkout.repo, Ref: reference, Message: message, Log: &said})
		return landed, said.String(), err
	}
	holds := heldFile
	rows := func(checkout *repoFixture) (ids []string) {
		t.Helper()
		document := testcheck.Must(plan.Load(checkout.planPath()))(t)
		for _, item := range document.Items {
			ids = append(ids, item.ID)
		}
		return ids
	}
	const fileOne, fileTwo = "internal/p/a.go", "internal/p/b.go"
	sourceTwo := strings.ReplaceAll(oneFunction, "a()", "b()")

	// The first lands: the trunk is its commit and the trunk's checkout follows.
	one.write(fileOne, oneFunction)
	first, _, err := land(one, "first/do")
	if err != nil || first == "" || fixture.git("rev-parse", "refs/heads/trunk") != first || one.git("rev-parse", "HEAD") != first || fixture.git("rev-parse", first+"^") != base {
		t.Fatalf("the first worktree's commit = %q (%v), want it the trunk's tip, on the commit both began at", first, err)
	}
	if holds(fixture, fileOne) != oneFunction || strings.Join(rows(fixture), ",") != "second,third" || fixture.git("status", "--porcelain") != "" {
		t.Fatalf("after the first commit the trunk's checkout holds %q of the file, the rows %v and uncommitted %q; want the file, the row gone and nothing uncommitted", holds(fixture, fileOne), rows(fixture), fixture.git("status", "--porcelain"))
	}

	// The lead gives the second row a check only the first's tree passes.
	document := testcheck.Must(plan.Load(fixture.planPath()))(t)
	document.Items[0].Steps[0].Verify = "test -f " + fileOne + " && test -f " + fileTwo
	fixture.commitPlan(document)
	leads := fixture.git("rev-parse", "HEAD")

	// The second lands from the commit it began at.
	two.write(fileTwo, sourceTwo)
	second, said, err := land(two, "second/do")
	if err != nil || second == "" || !strings.Contains(said, "brought the trunk") {
		t.Fatalf("the second worktree's commit = %q after saying %q (%v), want it brought up to the trunk and landed by the check and the count the trunk's plan holds", second, said, err)
	}
	if fixture.git("rev-parse", "refs/heads/trunk") != second || two.git("rev-parse", "HEAD") != second || fixture.git("rev-parse", second+"^") != leads {
		t.Fatalf("the second commit %s is on %s with the trunk at %s, want it the trunk's tip on the lead's %s", second, fixture.git("rev-parse", second+"^"), fixture.git("rev-parse", "refs/heads/trunk"), leads)
	}
	for name, checkout := range map[string]*repoFixture{"the trunk's checkout": fixture, "the second worktree": two} {
		if holds(checkout, fileOne) != oneFunction || holds(checkout, fileTwo) != sourceTwo || strings.Join(rows(checkout), ",") != "third" || checkout.git("status", "--porcelain") != "" {
			t.Fatalf("after the second commit %s holds %q and %q, the rows %v and uncommitted %q; want both files, the third row alone and nothing uncommitted", name, holds(checkout, fileOne), holds(checkout, fileTwo), rows(checkout), checkout.git("status", "--porcelain"))
		}
	}
	if changed := fixture.git("diff-tree", "-r", "--name-only", leads, second); changed != "docs/plan.json\n"+fileTwo && changed != fileTwo+"\ndocs/plan.json" {
		t.Fatalf("the second commit changes %q, want its own file and its row's removal", changed)
	}

	// The first worktree, now behind, writes the second's file otherwise.
	one.write(fileTwo, strings.ReplaceAll(sourceTwo, `"a"`, `"other"`))
	mine := holds(one, fileTwo)
	if _, _, err := land(one, "third/do"); err == nil || !strings.Contains(err.Error(), fileTwo) || !strings.Contains(err.Error(), "also changes") {
		t.Fatalf("a change to a file the trunk changed otherwise = %v, want it refused naming %s", err, fileTwo)
	}
	if one.git("rev-parse", "HEAD") != first || holds(one, fileTwo) != mine || fixture.git("rev-parse", "refs/heads/trunk") != second {
		t.Fatalf("the refused worktree is on %s holding %q with the trunk at %s; want it where it was, on %s", one.git("rev-parse", "HEAD"), holds(one, fileTwo), fixture.git("rev-parse", "refs/heads/trunk"), first)
	}
	testcheck.NoError(t, os.Remove(filepath.Join(one.repo, filepath.FromSlash(fileTwo))))

	// The lead has a change of its own, uncommitted, to a file the commit changes.
	fixture.write("a.txt", "the lead's\n")
	one.write("a.txt", "the first worktree's\n")
	if _, _, err := land(one, "third/do"); err == nil || !strings.Contains(err.Error(), "uncommitted changes of its own to files third/do also changes: a.txt") {
		t.Fatalf("a commit the trunk's checkout cannot follow = %v, want it refused for the lead's uncommitted change", err)
	}
	if fixture.git("rev-parse", "refs/heads/trunk") != second || holds(fixture, "a.txt") != "the lead's\n" || holds(one, "a.txt") != "the first worktree's\n" || one.git("rev-parse", "HEAD") != second {
		t.Fatalf("after the refusal the trunk is at %s, its checkout's file %q and the worktree's %q on %s; want the trunk unmoved, both files as they were, and the worktree brought up to %s", fixture.git("rev-parse", "refs/heads/trunk"), holds(fixture, "a.txt"), holds(one, "a.txt"), one.git("rev-parse", "HEAD"), second)
	}
	fixture.write("a.txt", "base\n")
	third, _, err := land(one, "third/do")
	if err != nil || fixture.git("rev-parse", "refs/heads/trunk") != third || holds(fixture, "a.txt") != "the first worktree's\n" || fixture.git("status", "--porcelain") != "" {
		t.Fatalf("with the lead's change put aside the commit = %q (%v) and the trunk's checkout holds %q with %q uncommitted; want it landed and followed", third, err, holds(fixture, "a.txt"), fixture.git("status", "--porcelain"))
	}

	// A worktree on a history of its own, which shares no commit with the trunk's.
	two.git("checkout", "-q", "--orphan", "apart")
	two.write("a.txt", "committed apart\n")
	two.git("add", "-A")
	two.git("commit", "-q", "-m", "apart")
	two.write("a.txt", "a change on it\n")
	if _, _, err := land(two, "third/do"); err == nil || !strings.Contains(err.Error(), "shares 0 nearest commits") || fixture.git("rev-parse", "refs/heads/trunk") != third {
		t.Fatalf("a commit from a worktree on a history of its own = %v with the trunk at %s, want it refused and the trunk at %s", err, fixture.git("rev-parse", "refs/heads/trunk"), third)
	}
}

// TestCleanCandidateCommitsOnlyItsDiff holds a delegate's committed change, in a worktree of its own, to landing under
// a step that lists its directory with no commit of the plan first (SQA-775). The delegate began on a commit of the
// trunk, renamed one file of internal/p, deleted another and committed; the trunk moved on since, and its checkout
// holds the lead's own uncommitted edits in that same directory, one to a tracked file and one new file. The landing
// takes the change from its base whole, both paths of the rename and the deletion, onto the trunk's tip as the next
// commit, and the trunk's checkout follows it with the lead's edits byte for byte as they were, still uncommitted.
func TestCleanCandidateCommitsOnlyItsDiff(t *testing.T) {
	t.Parallel()
	const (
		renamed = "// Package p is the fixture.\npackage p\n\nfunc old() string { return \"old\" }\n"
		deleted = "package p\n\nfunc gone() string { return \"gone\" }\n"
		kept    = "package p\n\nfunc kept() string { return \"kept\" }\n"
		lead    = "package p\n\nfunc kept() string { return \"the lead's\" }\n"
		stray   = "package p\n\nfunc stray() string { return \"the lead's own\" }\n"
	)
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "cmd/x/x.go": "package main\n\nfunc main() {}\n",
		"internal/p/old.go": renamed, "internal/p/gone.go": deleted, "internal/p/kept.go": kept})
	fixture.git("branch", "-M", "trunk")
	fixture.git("config", "core.autocrlf", "false")
	step := func(id, check string) plan.Step {
		return plan.Step{ID: id, Title: id, Verify: check, Files: []string{"internal/p"}}
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{
		step("do", "test -f internal/p/new.go && test ! -e internal/p/old.go")}}}})
	base := fixture.git("rev-parse", "HEAD")
	candidate := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "candidate")}
	fixture.git("worktree", "add", "-q", "--detach", candidate.repo, base)
	candidate.git("mv", "internal/p/old.go", "internal/p/new.go")
	candidate.git("rm", "-q", "internal/p/gone.go")
	candidate.git("commit", "-q", "-m", "the delegate's change")

	// The trunk moves on, and its checkout holds the lead's own edits in the candidate's directory.
	fixture.write("a.txt", "moved\n")
	fixture.git("commit", "-q", "-a", "-m", "the trunk moves on")
	moved := fixture.git("rev-parse", "HEAD")
	fixture.write("internal/p/kept.go", lead)
	fixture.write("internal/p/stray.go", stray)
	dirty := fixture.git("status", "--porcelain")

	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	landed, err := Run(t.Context(), Options{Repo: candidate.repo, Ref: "row/do", Message: message, Log: io.Discard})
	if err != nil || landed == "" || fixture.git("rev-parse", "refs/heads/trunk") != landed || fixture.git("rev-parse", landed+"^") != moved {
		t.Fatalf("the delegate's committed change = %q (%v), want it landed as the next commit on the trunk's %.12s", landed, err, moved)
	}
	want := []string{"docs/plan.json", "internal/p/gone.go", "internal/p/new.go", "internal/p/old.go"}
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--no-renames", "--name-only", moved, landed)); !slices.Equal(changed, want) {
		t.Fatalf("the landed commit changes %v, want %v: both sides of the rename, the deletion and the step's removal", changed, want)
	}
	if heldFile(fixture, "internal/p/new.go") != renamed || heldFile(fixture, "internal/p/old.go") != "" || heldFile(fixture, "internal/p/gone.go") != "" {
		t.Fatal("the trunk's checkout did not follow the rename and the deletion")
	}
	if heldFile(fixture, "internal/p/kept.go") != lead || heldFile(fixture, "internal/p/stray.go") != stray || fixture.git("status", "--porcelain") != dirty {
		t.Fatalf("the trunk's checkout holds %q uncommitted after the landing, want the lead's edits %q as they were", fixture.git("status", "--porcelain"), dirty)
	}
}

// TestCleanWorktreeWidensItsStepInOneCommit holds a worktree's change that writes past its step's list to landing in
// one commit (SQA-791): from 2026-12-11 to 12 such a change was refused, and six landings each waited on a plan-only
// commit of their own that listed the files first. A delegate's worktree, begun on the trunk, adds a file under the
// directory its step lists and edits one in cmd/x, which the step does not list, and commits; the trunk's checkout
// holds the lead's own uncommitted edits meanwhile, one in cmd/x and one at the root. The landing is the trunk's next
// commit and the only one: it holds the change whole and the plan, records the step's list old and new in
// Changed-Files, and the lead's edits stay in the checkout as they were; its check is judged with the widened file's
// production restored too, as a list widened in the plan was. A worktree's step that lists no files lands its change
// the same way, its list widened from none. The same change made in the trunk's own checkout, beside the lead's edits
// and left unstaged, takes only what its step lists: there the change is what the index stages, and nothing widens.
func TestCleanWorktreeWidensItsStepInOneCommit(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "cmd/x/x.go": "package main\n\nfunc main() {}\n",
		"internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.git("branch", "-M", "trunk")
	fixture.git("config", "core.autocrlf", "false")
	step := func(id, check string, files ...string) plan.Step {
		return plan.Step{ID: id, Title: id, Verify: check, Files: files}
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{
		step("wide", "test -f internal/p/q.go && grep -q println cmd/x/x.go", "internal/p"), step("open", "test -f internal/z/z.go"),
		step("here", "test -f internal/p/r.go", "internal/p")}}}})
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	const edited = "package main\n\nfunc main() { println() }\n"

	// The delegate's worktree commits a change beyond its step's list; the lead edits the trunk's checkout meanwhile.
	before := fixture.git("rev-parse", "HEAD")
	wide := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "wide")}
	fixture.git("worktree", "add", "-q", "--detach", wide.repo, before)
	wide.write("internal/p/q.go", "package p\n")
	wide.write("cmd/x/x.go", edited)
	wide.git("add", "-A")
	wide.git("commit", "-q", "-m", "a change beyond its step")
	fixture.write("cmd/x/lead.go", "package main\n\nfunc lead() {}\n")
	fixture.write("a.txt", "the lead's\n")
	dirty := fixture.git("status", "--porcelain")
	landed, err := Run(t.Context(), Options{Repo: wide.repo, Ref: "row/wide", Message: message, Log: io.Discard})
	if err != nil || landed == "" || fixture.git("rev-parse", "refs/heads/trunk") != landed || fixture.git("rev-list", "--count", before+".."+landed) != "1" {
		t.Fatalf("the worktree's change beyond its step = %q (%v), want it the one commit on the trunk past %.12s", landed, err, before)
	}
	// The clone was written on an older commit of the trunk: its change is merged onto the trunk's tip three ways, its
	// commits squashed into the one commit, whose one parent is the tip.
	if parents := strings.Fields(fixture.git("rev-list", "--parents", "-n1", landed)); !slices.Equal(parents, []string{landed, before}) {
		t.Fatalf("the landed commit has the parents %v, want the trunk's tip %.12s alone", parents, before)
	}
	want := []string{"cmd/x/x.go", "docs/plan.json", "internal/p/q.go"}
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); !slices.Equal(changed, want) {
		t.Fatalf("the landed commit changes %v, want %v: the change whole and the step's removal", changed, want)
	}
	if said := fixture.git("log", "-1", "--format=%B", landed); !strings.Contains(said, `Changed-Files: row/wide: "internal/p" -> "internal/p, cmd/x/x.go"`) {
		t.Fatalf("the landed commit says\n%s\nwant the step's list recorded old and new in Changed-Files", said)
	}
	if heldFile(fixture, "cmd/x/x.go") != edited || fixture.git("status", "--porcelain") != dirty {
		t.Fatalf("the trunk's checkout holds %q uncommitted after the landing, want the change followed and the lead's edits %q as they were", fixture.git("status", "--porcelain"), dirty)
	}

	// A worktree's step that lists no files takes the worktree's change, its list widened from none.
	before = landed
	open := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "open")}
	fixture.git("worktree", "add", "-q", "--detach", open.repo, before)
	open.write("internal/z/z.go", "// Package z is the fixture.\npackage z\n")
	landed, err = Run(t.Context(), Options{Repo: open.repo, Ref: "row/open", Message: message, Log: io.Discard})
	if err != nil || fixture.git("rev-list", "--count", before+".."+landed) != "1" ||
		!strings.Contains(fixture.git("log", "-1", "--format=%B", landed), `Changed-Files: row/open: "none" -> "internal/z/z.go"`) {
		t.Fatalf("a worktree's change under a step that lists no files = %q (%v), want it one commit with its list recorded", landed, err)
	}

	// The same kind of change in the trunk's own checkout, beside the lead's edits, takes only what its step lists.
	before = landed
	fixture.write("internal/p/r.go", "package p\n")
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println(1) }\n")
	landed, err = Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/here", Message: message, Log: io.Discard})
	if err != nil || fixture.git("rev-list", "--count", before+".."+landed) != "1" {
		t.Fatalf("the trunk's checkout's change = %q (%v), want it one commit", landed, err)
	}
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); !slices.Equal(changed, []string{"docs/plan.json", "internal/p/r.go"}) {
		t.Fatalf("the trunk's checkout's commit changes %v, want only its step's file and the plan: no unlisted edit taken", changed)
	}
	if said := fixture.git("log", "-1", "--format=%B", landed); strings.Contains(said, "Changed-Files") {
		t.Fatalf("the trunk's checkout's commit says\n%s\nwant no list widened", said)
	}
	if heldFile(fixture, "cmd/x/lead.go") == "" || heldFile(fixture, "a.txt") != "the lead's\n" {
		t.Fatal("the lead's edits left the trunk's checkout")
	}
}

// TestALinkedWorktreeLandingKeepsItsStateInTheTrunk holds every lock, record and helper worktree a landing from a
// linked worktree keeps to the trunk's checkout (SQA-792): a confirmed landing, a refused one and a refused preflight
// from a linked worktree each record their run in the trunk's landing_waits.json, naming the worktree, the refusals in
// its landing_refusals.json, and check their candidate in its landing-candidate-0, while the linked worktree's process
// state holds nothing beside its ignore rule and the lock of its own plan (authoritylock), and git registers no
// worktree inside it. Landings from linked worktrees had kept all of it in each worktree, apart from the trunk's.
func TestALinkedWorktreeLandingKeepsItsStateInTheTrunk(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.git("branch", "-M", "trunk")
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{
		{ID: "do", Title: "do", Verify: "test -f internal/p/q.go", Files: []string{"internal/p"}},
		{ID: "bad", Title: "bad", Verify: "test -f internal/p/never.go", Files: []string{"internal/p"}}}}}})
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	linked := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "linked")}
	fixture.git("worktree", "add", "-q", "--detach", linked.repo, fixture.git("rev-parse", "HEAD"))

	linked.write("internal/p/q.go", "package p\n")
	if landed, err := Run(t.Context(), Options{Repo: linked.repo, Ref: "row/do", Message: message, Log: io.Discard}); err != nil || landed == "" {
		t.Fatalf("the linked worktree's landing = %q (%v), want it landed", landed, err)
	}
	linked.write("internal/p/r.go", "package p\n")
	for _, preflight := range []bool{true, false} {
		if _, err := Run(t.Context(), Options{Repo: linked.repo, Ref: "row/bad", Message: message, Log: io.Discard, Preflight: preflight}); err == nil {
			t.Fatalf("the linked worktree's landing of a failing check (preflight %t) landed, want it refused", preflight)
		}
	}

	state := filepath.Join(fixture.repo, processlock.StateDirectory)
	var runs []map[string]any
	var refusals []Refusal
	ranErr := jsonfile.Decode(filepath.Join(state, processlock.LandingWaits.Name()), &runs)
	refusedErr := jsonfile.Decode(filepath.Join(state, processlock.LandingRefusals.Name()), &refusals)
	worktree := testcheck.Must(pathidentity.Canonical(linked.repo))(t)
	if ranErr != nil || refusedErr != nil || len(runs) != 3 || slices.ContainsFunc(runs, func(run map[string]any) bool { return run["worktree"] != worktree }) ||
		len(refusals) != 2 || refusals[0].Reference != "row/bad" {
		t.Fatalf("the trunk's records hold the runs %v (%v) and the refusals %+v (%v), want the linked worktree's 3 runs, each naming it, and its 2 refusals of row/bad", runs, ranErr, refusals, refusedErr)
	}
	if _, err := os.Stat(filepath.Join(state, processlock.LandingCandidate.Name("0"), ".git")); err != nil {
		t.Fatalf("the trunk's process state holds no candidate worktree: %v", err)
	}
	var kept []string
	for _, entry := range testcheck.Must(os.ReadDir(filepath.Join(linked.repo, processlock.StateDirectory)))(t) {
		if name := entry.Name(); name != processlock.StateIgnore.Name() && name != processlock.GateLock.Name() {
			kept = append(kept, name)
		}
	}
	if nested := filepath.Join(linked.repo, processlock.StateDirectory); len(kept) != 0 || strings.Contains(fixture.git("worktree", "list", "--porcelain"), nested) {
		t.Fatalf("the linked worktree keeps %v in its process state, and git lists\n%s\nwant nothing of a landing kept or registered under %s", kept, fixture.git("worktree", "list", "--porcelain"), nested)
	}
}

// TestALandingTakesACleanRefDirectly holds a delegate's change, committed in a clone of its own, to landing from its
// ref in one commit with no patch applied to the trunk's checkout and no plan-only commit before it (SQA-804): 63 of
// 123 commits in a day were plan-only, since the lead applied each delegate's patch to the trunk's checkout, where no
// list widened, and committed the step's files first. The delegate clones the trunk, adds a file under the directory
// its step lists and edits one in cmd/x, which the step does not list, and commits on a branch; the trunk moves on
// meanwhile, and its checkout holds the lead's own edits: one unstaged, one staged and one untracked, in cmd/x beside the
// change. Landed from <clone>:<branch>, the change is the trunk's next commit and the only one: it holds the change
// whole and the plan, records the step's list old and new in Changed-Files, and the checkout follows with the lead's
// edits as they were, the staged one still staged; the landing's worktree and fetched ref are gone, and a preflight
// from the same ref before it had passed and moved nothing. A ref the trunk's
// repository holds lands the same way, here one fetched into refs/landing/ by hand.
func TestALandingTakesACleanRefDirectly(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "b.txt": "base\n", "cmd/x/x.go": "package main\n\nfunc main() {}\n",
		"internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.git("branch", "-M", "trunk")
	fixture.git("config", "core.autocrlf", "false")
	step := func(id, check string) plan.Step {
		return plan.Step{ID: id, Title: id, Verify: check, Files: []string{"internal/p"}}
	}
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{
		step("do", "test -f internal/p/q.go && grep -q println cmd/x/x.go"), step("again", "test -f internal/p/r.go")}}}})
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	const edited = "package main\n\nfunc main() { println() }\n"

	// The delegate's clone commits a change beyond its step's list on a branch; the trunk moves on meanwhile.
	clone := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "clone")}
	fixture.git("clone", "-q", "--shared", fixture.repo, clone.repo)
	clone.git("switch", "-q", "-c", "delegate")
	clone.write("internal/p/q.go", "package p\n")
	clone.write("cmd/x/x.go", edited)
	clone.git("add", "-A")
	clone.git("commit", "-q", "-m", "a change beyond its step")
	fixture.write("internal/p/lead.txt", "the lead's committed note\n")
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the trunk moves on")
	before := fixture.git("rev-parse", "HEAD")
	fixture.write("a.txt", "the lead's unstaged\n")
	fixture.write("b.txt", "the lead's staged\n")
	fixture.git("add", "b.txt")
	fixture.write("cmd/x/lead.go", "package main\n\nfunc lead() {}\n")
	dirty := fixture.git("status", "--porcelain")

	leftBehind := func() {
		t.Helper()
		if refs := fixture.git("for-each-ref", "refs/landing/row"); refs != "" {
			t.Fatalf("the landing left its fetched ref: %s", refs)
		}
		for line := range strings.Lines(fixture.git("worktree", "list", "--porcelain")) {
			if strings.HasPrefix(line, "worktree ") && filepath.Base(strings.TrimSpace(line)) == fromDirectory {
				t.Fatalf("the landing left its worktree registered: %s", line)
			}
		}
	}
	// A preflight from the ref checks the change brought up to the trunk, commits nothing and leaves no ref or worktree
	// behind, so the landing of the same row after it fetches afresh.
	if landed, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", From: clone.repo + ":delegate", Message: message, Log: io.Discard, Preflight: true}); err != nil || landed != "" ||
		fixture.git("rev-parse", "trunk") != before || fixture.git("status", "--porcelain") != dirty {
		t.Fatalf("a preflight from the clone's ref = %q (%v), want it passed with nothing moved", landed, err)
	}
	leftBehind()
	landed, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", From: clone.repo + ":delegate", Message: message, Log: io.Discard})
	if err != nil || landed == "" || fixture.git("rev-parse", "refs/heads/trunk") != landed || fixture.git("rev-list", "--count", before+".."+landed) != "1" {
		t.Fatalf("the clone's change = %q (%v), want it the one commit on the trunk past %.12s", landed, err, before)
	}
	want := []string{"cmd/x/x.go", "docs/plan.json", "internal/p/q.go"}
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); !slices.Equal(changed, want) {
		t.Fatalf("the landed commit changes %v, want %v: the change whole and the step's removal", changed, want)
	}
	if said := fixture.git("log", "-1", "--format=%B", landed); !strings.Contains(said, `Changed-Files: row/do: "internal/p" -> "internal/p, cmd/x/x.go"`) {
		t.Fatalf("the landed commit says\n%s\nwant the step's list recorded old and new in Changed-Files", said)
	}
	if heldFile(fixture, "cmd/x/x.go") != edited || fixture.git("status", "--porcelain") != dirty || fixture.git("diff", "--cached", "--name-only") != "b.txt" {
		t.Fatalf("the trunk's checkout holds %q uncommitted after the landing, want the change followed and the lead's edits %q as they were, b.txt still staged", fixture.git("status", "--porcelain"), dirty)
	}
	leftBehind()

	// A ref the trunk's repository holds, fetched there by hand, lands the same way and is left where it was.
	before = landed
	clone.write("internal/p/r.go", "package p\n")
	clone.git("add", "-A")
	clone.git("commit", "-q", "-m", "the next change")
	fixture.git("fetch", "-q", clone.repo, "delegate:refs/landing/manual")
	landed, err = Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/again", From: "refs/landing/manual", Message: message, Log: io.Discard})
	if err != nil || fixture.git("rev-list", "--count", before+".."+landed) != "1" || heldFile(fixture, "internal/p/r.go") != "package p\n" {
		t.Fatalf("a change from a ref the trunk holds = %q (%v), want it one commit the checkout follows", landed, err)
	}
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); !slices.Equal(changed, []string{"docs/plan.json", "internal/p/r.go"}) {
		t.Fatalf("the second commit changes %v, want only what the ref added since the trunk took the first", changed)
	}
	if fixture.git("rev-parse", "refs/landing/manual") == "" || fixture.git("status", "--porcelain") != dirty {
		t.Fatal("the landing removed a ref it did not fetch, or touched the lead's edits")
	}
	leftBehind()

	// Each refusal names its cause and the command that comes next, is recorded, and leaves the trunk, its checkout, its
	// refs and its worktrees as they were.
	branch := func(name string, orphan bool, files map[string]string) string {
		t.Helper()
		clone.git("switch", "-q", "trunk")
		if orphan {
			clone.git("switch", "-q", "--orphan", name)
		} else {
			clone.git("switch", "-q", "-c", name)
		}
		for path, content := range files {
			clone.write(path, content)
		}
		clone.git("add", "-A")
		clone.git("commit", "-q", "-m", name)
		return clone.repo + ":" + name
	}
	planned := branch("planned", false, map[string]string{plan.Path: "{}\n", "internal/p/s.go": "package p\n"})
	contested := branch("contested", false, map[string]string{"internal/p/lead.txt": "the delegate's note\n"})
	apart := branch("apart", true, map[string]string{"a.txt": "apart\n"})
	clone.write("internal/p/stray.go", "package p\n")
	trunk := fixture.git("rev-parse", "trunk")
	for _, refused := range []struct{ reference, from, cause, next string }{
		{PlanOnlyRef, planned, "names no step", "go run ./cmd/loop -land plan"},
		{"row/again", clone.repo, "holds uncommitted changes, internal/p/stray.go", "commit them there or put them aside"},
		{"row/again", "refs/landing/none", "names no commit", "<clone directory>:<branch>"},
		{"row/again", apart, "shares 0 nearest commits", "git rebase refs/heads/trunk"},
		{"row/again", planned, "changes docs/plan.json since", "go run ./cmd/loop -land plan"},
		{"row/again", contested, "files this change also changes: internal/p/lead.txt", "git rebase"},
	} {
		// The clone is clean for every refusal after its own.
		if refused.from == "refs/landing/none" {
			testcheck.NoError(t, os.Remove(filepath.Join(clone.repo, "internal", "p", "stray.go")))
		}
		started := len(testcheck.Must(ReadRefusals(trunkAt(t, fixture.repo)))(t))
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: refused.reference, From: refused.from, Message: message, Log: io.Discard})
		if err == nil || !strings.Contains(err.Error(), refused.cause) || !strings.Contains(err.Error(), refused.next) {
			t.Fatalf("a landing of %s from %s = %v, want it refused naming %q and %q", refused.reference, refused.from, err, refused.cause, refused.next)
		}
		if recorded := testcheck.Must(ReadRefusals(trunkAt(t, fixture.repo)))(t); len(recorded) != started+1 || recorded[started].Cause == "" {
			t.Fatalf("the refusal of %s from %s was not recorded with its cause: %+v", refused.reference, refused.from, recorded)
		}
		if fixture.git("rev-parse", "trunk") != trunk || fixture.git("status", "--porcelain") != dirty || fixture.git("for-each-ref", "refs/landing/row") != "" {
			t.Fatalf("the refusal of %s from %s moved the trunk, touched its checkout or left its ref", refused.reference, refused.from)
		}
		leftBehind()
	}
}

func TestGeneratedConflictsAreDerived(t *testing.T) {
	t.Parallel()
	const generator = `package main

import "os"

func main() {
	a, _ := os.ReadFile("a.txt")
	b, _ := os.ReadFile("b.txt")
	os.WriteFile("docs/api_manifest.json", append(a, b...), 0o644)
}
`
	const output = "docs/api_manifest.json"
	for _, mixed := range []bool{true, false} {
		f := newCheckedFixture(t, map[string]string{
			"cmd/api-manifest/main.go": generator, output: "base\n",
			"a.txt": "base\n", "b.txt": "base\n",
		}, "grep -q candidate a.txt && grep -q trunk b.txt")
		f.git("branch", "-M", "trunk")
		f.git("switch", "-q", "-c", "candidate")
		f.write("a.txt", "candidate\n")
		f.write(output, "stale candidate\n")
		f.git("commit", "-qam", "candidate")
		f.git("switch", "-q", "trunk")
		f.write("b.txt", "trunk\n")
		f.write(output, "stale trunk\n")
		if mixed {
			f.write("a.txt", "contested\n")
		}
		f.git("commit", "-qam", "trunk moves")
		tip := f.git("rev-parse", "HEAD")
		commit, err := Run(t.Context(), Options{Repo: f.repo, Ref: "row/do", From: "candidate", Log: io.Discard,
			Message: []byte("Regenerate the manifest\n\nCause: concurrent changes.\nPredicted effect: first-output holds.\n")})
		if mixed {
			if err == nil || !strings.Contains(err.Error(), "a.txt") || !strings.Contains(err.Error(), output) ||
				commit != "" || f.git("rev-parse", "HEAD") != tip || f.git("status", "--porcelain") != "" {
				t.Fatalf("mixed conflict should leave the trunk untouched: %q, %v", commit, err)
			}
			continue
		}
		if err != nil || commit == "" || f.git("show", "HEAD:"+output) != "candidate\ntrunk" ||
			f.git("show", "candidate:"+output) != "stale candidate" || f.git("status", "--porcelain") != "" {
			t.Fatalf("expected output derived from both inputs, got %q, %v, manifest %q", commit, err, f.read(output))
		}
	}
}
