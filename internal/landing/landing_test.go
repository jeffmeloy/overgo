package landing

import (
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// newRowFixture commits a module whose plan holds one open row, row/do,
// whose check passes.
func newRowFixture(t *testing.T, stub map[string]string) *repoFixture {
	t.Helper()
	return newCheckedFixture(t, stub, "true")
}

// shippedCheck is the check of a fixture whose change makes internal/p's a() return "shipped": it fails with that
// production restored, as the undo run asks of every check (undo-every-check/every-kind), where true passes either way.
const shippedCheck = "grep -q shipped internal/p/p.go"

// shippedOnTheCard is shippedCheck as a step's check on the card (plan.OnTheCard), the one stage a landing holds the
// card's turn for, run over shippedModelTest.
const shippedOnTheCard = "go test -tags modeltest ./internal/p -count=1 -run '^TestShipped$'"

// shippedModelTest is the card test of a fixture whose change makes internal/p's a() return "shipped".
const shippedModelTest = "//go:build modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestShipped(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n"

// laneFixtureTest is the test a fixture lane runs in its package, as every lane runs its package's tests one by one.
const laneFixtureTest = "package p\n\nimport \"testing\"\n\nfunc TestP(t *testing.T) {}\n"

// newCheckedFixture is newRowFixture with its row's check named and its step
// scoped to the top-level paths present in stub (or plan.Path when stub is empty).
func newCheckedFixture(t *testing.T, stub map[string]string, check string) *repoFixture {
	t.Helper()
	fixture := newRepoFixture(t, stub)
	fixture.git("config", "user.name", "fixture")
	fixture.git("config", "user.email", "fixture@example.com")
	var files []string
	for p := range stub {
		top, _, _ := strings.Cut(filepath.ToSlash(p), "/")
		if top != "" && !slices.Contains(files, top) {
			files = append(files, top)
		}
	}
	slices.Sort(files)
	if len(files) == 0 {
		files = []string{plan.Path}
	}
	document := plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row",
		Steps: []plan.Step{{ID: "do", Title: "row", Verify: check, Files: files}}}}}
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "plan")
	return fixture
}

func (f *repoFixture) planPath() string {
	return filepath.Join(f.repo, filepath.FromSlash(plan.Path))
}

// candidate takes the dirty tree as a landing of row/do at HEAD takes it.
func (f *repoFixture) candidate() *landing { return f.candidateOf("row/do") }

// candidateOf takes the dirty tree as a landing of the named steps at HEAD takes it.
func (f *repoFixture) candidateOf(reference string) *landing {
	f.t.Helper()
	l := &landing{home: trunkAt(f.t, f.repo), Options: Options{Repo: f.repo, Ref: reference, Message: []byte("change"), Log: io.Discard},
		scratch: f.t.TempDir(), details: map[string]string{}}
	// A stage that took a worktree for the candidate gives it back, as a landing does as it ends.
	f.t.Cleanup(func() {
		if l.treeHeld != nil {
			testcheck.NoError(f.t, l.treeHeld())
		}
	})
	if err := l.parents(f.t.Context()); err != nil {
		f.t.Fatal(err)
	}
	if err := l.shipSet(f.t.Context()); err != nil {
		f.t.Fatal(err)
	}
	return l
}

// hook installs the reference-transaction hook, which git runs as a ref
// moves: script runs where the publication's compare-and-set does, as a
// worker writing into the tree at that moment would.
func (f *repoFixture) hook(script string) {
	f.t.Helper()
	path := filepath.Join(f.repo, ".git", "hooks", "reference-transaction")
	if err := os.WriteFile(path, []byte("#!/bin/sh\n[ \"$1\" = prepared ] || exit 0\n"+script), 0o755); err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(func() { os.Remove(path) })
}

func (f *repoFixture) read(name string) string {
	f.t.Helper()
	data, err := os.ReadFile(filepath.Join(f.repo, filepath.FromSlash(name)))
	if err != nil {
		f.t.Fatal(err)
	}
	return string(data)
}

// TestLandingCompletesSeveralSteps holds a landing that names several steps, joined by commas, to
// one gate run over one candidate: each step must be open in the plan and each step's check must
// pass, the consolidations' counts add up, one commit removes every named step and leaves the
// others, and the commit carries a Landed-Row trailer for each; a step named twice or not open,
// or one whose check fails, refuses the whole landing.
func TestLandingCompletesSeveralSteps(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	document := plan.Plan{Campaign: "fixture", Items: []plan.Item{
		{ID: "row", Title: "row",
			Steps: []plan.Step{{ID: "do", Title: "row", Verify: "true", Files: []string{"a.txt"}}, {ID: "later", Title: "later", Verify: "true", Files: []string{"a.txt"}}}},
		{ID: "other", Title: "other",
			Steps: []plan.Step{{ID: "do", Title: "other", Verify: "true", Files: []string{"a.txt"}}}},
		{ID: "failing", Title: "failing",
			Steps: []plan.Step{{ID: "do", Title: "failing", Verify: "false", Files: []string{"a.txt"}}}},
	}}
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "plan of several rows")
	fixture.write("a.txt", "changed\n")

	l := fixture.candidateOf("row/do,other/do")
	if len(l.verifiers) != 1 {
		t.Fatalf("their checks are %q, want the one shared check run once", l.verifiers)
	}
	testcheck.NoError(t, l.verify(t.Context()))
	commit, err := l.commit(t.Context())
	if err != nil {
		t.Fatalf("two steps did not land together: %v", err)
	}
	message := fixture.git("show", "-s", "--format=%B", commit)
	for _, want := range []string{plan.LandedRowTrailer + ": row/do", plan.LandedRowTrailer + ": other/do"} {
		if !strings.Contains(message, want) {
			t.Errorf("the landing's message %q lacks the trailer %q", message, want)
		}
	}
	published, err := plan.Parse([]byte(fixture.git("cat-file", "blob", commit+":"+plan.Path)))
	if err != nil || len(published.Items) != 2 || published.Items[0].ID != "row" || len(published.Items[0].Steps) != 1 || published.Items[0].Steps[0].ID != "later" || published.Items[1].ID != "failing" {
		t.Fatalf("the landed plan = %+v (%v), want both named steps removed and the rest left", published.Items, err)
	}

	// One failing check refuses the landing, and a step named twice or not open never starts one.
	fixture.write("a.txt", "again\n")
	if failing := fixture.candidateOf("row/later,failing/do"); failing.verify(t.Context()) == nil {
		t.Error("a landing of a step whose check fails passed its verify stage")
	}
	for name, reference := range map[string]string{"a step twice": "row/later,row/later", "a step not in the plan": "row/later,other/gone", "no step": "row"} {
		if _, err := rows(reference); err == nil {
			if l := (&landing{Options: Options{Repo: fixture.repo, Ref: reference}}); l.parents(t.Context()) == nil && l.shipSet(t.Context()) == nil {
				t.Errorf("%s: %q was accepted", name, reference)
			}
		}
	}
}

// TestAChangedCheckOrCountIsWrittenInTheCommit: a change that weakens a row's check or sets a consolidation's count is free
// to, and its commit says so, old beside new; a row it adds has nothing to compare, and a row it leaves alone says
// nothing.
func TestAChangedCheckOrCountIsWrittenInTheCommit(t *testing.T) {
	t.Parallel()
	row := func(id, verify string) plan.Item {
		return plan.Item{ID: id, Title: id,
			Steps: []plan.Step{{ID: "do", Title: id, Verify: verify, Files: []string{"a.txt"}}}}
	}
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	document := plan.Plan{Campaign: "fixture", Items: []plan.Item{row("weakened", "go test ./strict"), row("untouched", "true")}}
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "plan of two rows")
	document.Items[0].Steps[0].Verify = "true"
	document.Items = append(document.Items, row("added", "true"))
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.write("a.txt", "changed\n")
	message := fixture.candidateOf("weakened/do").message()
	want := `Changed-Check: weakened/do: "go test ./strict" -> "true"`
	if !strings.Contains(message, want) {
		t.Fatalf("the commit does not say %q:\n%s", want, message)
	}
	for line := range strings.Lines(message) {
		if strings.HasPrefix(line, "Changed-") && (strings.Contains(line, "untouched") || strings.Contains(line, "added")) {
			t.Fatalf("the commit's trailer %q speaks of a row whose terms did not change:\n%s", line, message)
		}
	}
}

// TestLandingFixRegeneratesTheAPIManifest holds the fix stage to the
// derived API manifest: a Go change regenerates it strictly inside the
// candidate worktree so the live checkout is untouched before commit, while
// the regenerated file joins the candidate and ship set and reaches the live
// checkout once committed (SQA-563).
func TestLandingFixRegeneratesTheAPIManifest(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{
		"cmd/api-manifest/main.go": "package main\n\nimport \"os\"\n\nfunc main() { os.WriteFile(\"docs/api_manifest.json\", []byte(\"regenerated\\n\"), 0o644) }\n",
		"internal/p/p.go":          "package p\n",
	})
	fixture.write("internal/p/p.go", "// Package p is the fixture.\npackage p\n")
	l := fixture.candidate()
	testcheck.NoError(t, l.fix(t.Context()))
	if _, err := os.Stat(filepath.Join(fixture.repo, "docs", "api_manifest.json")); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("the live checkout gained docs/api_manifest.json before commit (%v)", err)
	}
	if !slices.Contains(l.paths, "docs/api_manifest.json") {
		t.Fatalf("the ship set after the fix stage = %q, want the regenerated manifest in it", l.paths)
	}
	if manifest := fixture.git("cat-file", "blob", l.candidate+":docs/api_manifest.json"); manifest != "regenerated" {
		t.Fatalf("the candidate after the fix stage holds manifest %q, want the regenerated one", manifest)
	}
	commit := testcheck.Must(l.commit(t.Context()))(t)
	if committed := fixture.git("cat-file", "blob", commit+":docs/api_manifest.json"); committed != "regenerated" {
		t.Fatalf("the committed manifest = %q, want regenerated", committed)
	}
	if data := fixture.read("docs/api_manifest.json"); data != "regenerated\n" {
		t.Fatalf("the live checkout manifest after commit = %q, want regenerated", data)
	}
}

// TestLandingPublishesTheCheckedCandidate holds the commit to the candidate
// the checks validated: a file changed or added after the candidate is taken,
// or while the commit publishes, stays out of it, left as edited, and the
// commit holds the candidate's bytes and its plan advanced past the row, onto
// the HEAD the landing found.
func TestLandingPublishesTheCheckedCandidate(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	fixture.write("a.txt", "checked\n")
	l := fixture.candidate()
	if !slices.Equal(l.verifiers, []string{"true"}) {
		t.Fatalf("the row's checks = %q, want the candidate plan's", l.verifiers)
	}
	fixture.write("a.txt", "edited after the candidate\n")
	fixture.write("b.txt", "added after the candidate\n")
	fixture.hook("echo late > a.txt\n")
	commit, err := l.commit(t.Context())
	if err != nil {
		t.Fatalf("the checked candidate did not land: %v", err)
	}
	if landed := fixture.git("show", commit+":a.txt"); landed != "checked" {
		t.Fatalf("landed a.txt = %q, want the checked bytes", landed)
	}
	if parent := fixture.git("rev-parse", commit+"^"); parent != l.head {
		t.Fatalf("landed onto %s, want the HEAD the landing found, %s", parent, l.head)
	}
	if published, err := plan.Parse([]byte(fixture.git("cat-file", "blob", commit+":"+plan.Path))); err != nil || len(published.Items) != 0 {
		t.Fatalf("the landed plan = %+v, %v; want the row advanced", published.Items, err)
	}
	if status := fixture.git("status", "--porcelain"); status != "M a.txt\n?? b.txt" {
		t.Fatalf("status after the landing = %q, want the late edit and the added file alone, uncommitted", status)
	}
}

// TestLandingLeavesAConcurrentPlanEditAlone holds a landing to writing the
// plan only where it holds what the landing read: a publication that fails
// leaves a plan edited meanwhile as edited, a HEAD that moved refuses the
// compare-and-set with the row still in the plan, and a commit that lands
// over a plan its change cannot be made to leaves it as written, its commit
// said beside the failure.
func TestLandingLeavesAConcurrentPlanEditAlone(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	original := fixture.read(plan.Path)
	fixture.write("a.txt", "checked\n")
	l := fixture.candidate()

	fixture.hook("echo edited > " + plan.Path + "\nexit 1\n")
	if _, err := l.commit(t.Context()); err == nil {
		t.Fatal("a refused publication reported success")
	}
	if held := fixture.read(plan.Path); held != "edited\n" {
		t.Fatalf("a failed publication overwrote the plan edited meanwhile with %q", held)
	}
	if now := fixture.git("rev-parse", "HEAD"); now != l.head {
		t.Fatalf("a refused publication moved HEAD to %s", now)
	}

	fixture.write(plan.Path, original)
	testcheck.NoError(t, os.Remove(filepath.Join(fixture.repo, ".git", "hooks", "reference-transaction")))
	fixture.git("commit", "-q", "--allow-empty", "-m", "moved")
	moved := fixture.git("rev-parse", "HEAD")
	if _, err := l.commit(t.Context()); err == nil {
		t.Fatal("a publication onto a HEAD that moved reported success")
	}
	if now := fixture.git("rev-parse", "HEAD"); now != moved {
		t.Fatalf("a refused compare-and-set moved HEAD from %s to %s", moved, now)
	}
	if held := fixture.read(plan.Path); held != original {
		t.Fatalf("a refused publication took the row from the plan: %q", held)
	}

	l = fixture.candidate()
	fixture.hook("echo edited > " + plan.Path + "\n")
	commit, err := l.commit(t.Context())
	if err == nil || commit == "" || !strings.Contains(err.Error(), "left as written") {
		t.Fatalf("a landing over a plan its change cannot be made to = %q, %v; want the commit and the failure", commit, err)
	}
	if held := fixture.read(plan.Path); held != "edited\n" {
		t.Fatalf("a landed commit overwrote the plan edited meanwhile with %q", held)
	}
}

// TestARowFiledDuringALandingStays holds a landing over a plan written while it ran, a row filed into it as the
// measurement loop files its gaps, to landing with no failure, the filed row kept and the landed row advanced: such a
// plan was left for the lead to reconcile, and the landing read as refused (SQA-697).
func TestARowFiledDuringALandingStays(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	filed := testcheck.Must(plan.Parse([]byte(fixture.read(plan.Path))))(t)
	filed.Items = append(filed.Items, plan.Item{ID: "gap", Title: "gap", Steps: []plan.Step{{ID: "close", Title: "gap", Verify: "true", Files: []string{plan.Path}}}})
	written := filepath.Join(t.TempDir(), "filed.json")
	testcheck.NoError(t, plan.Save(written, filed))
	fixture.write("a.txt", "checked\n")
	l := fixture.candidate()
	// The row is filed once, at the commit's first reference update: the reset after it updates ORIG_HEAD.
	fixture.hook("[ -e " + written + ".filed ] || { cp " + written + " " + plan.Path + " && touch " + written + ".filed; }\n")
	commit, err := l.commit(t.Context())
	if err != nil || commit == "" {
		t.Fatalf("a landing over a plan a row was filed into meanwhile = %q, %v; want it landed with no failure", commit, err)
	}
	left := testcheck.Must(plan.Parse([]byte(fixture.read(plan.Path))))(t)
	if len(left.Items) != 1 || left.Items[0].ID != "gap" {
		t.Fatalf("the plan left = %+v, want the filed row alone, the landed row advanced", left.Items)
	}
}

// TestProgressSeesALandedMerge holds a landing over a merge in progress to
// the merge: its head joins HEAD as a parent and the merge ends.
func TestProgressSeesALandedMerge(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n"})
	side := fixture.git("commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "side")
	fixture.git("merge", "-q", "--no-ff", "--no-commit", side)
	fixture.write("a.txt", "merged\n")
	l := fixture.candidate()
	commit, err := l.commit(t.Context())
	if err != nil {
		t.Fatalf("the merge did not land: %v", err)
	}
	if parents := fixture.git("rev-list", "--parents", "-n", "1", commit); parents != commit+" "+l.head+" "+side {
		t.Fatalf("the landed merge's parents = %q, want HEAD then %s", parents, side)
	}
	if _, err := os.Stat(filepath.Join(fixture.repo, ".git", "MERGE_HEAD")); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("the landed merge left the merge in progress: %v", err)
	}
}
