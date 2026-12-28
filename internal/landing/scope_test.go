package landing

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestALandingCommitsOnlyItsStepsFiles holds a landing to the files its steps list: on 2026-11-08 another session's
// untracked document in the lead's checkout stopped every landing for forty minutes, since a landing took the whole
// folder though each step names what it may change. A landing of a step that lists its files commits those, its tests
// among them, with the plan; a changed file and an untracked one the step does not list stay where they are, outside
// the commit, and the landing names them; and a step that lists nothing takes the whole tree as before.
func TestALandingCommitsOnlyItsStepsFiles(t *testing.T) {
	t.Parallel()
	taken := func(fixture *repoFixture) (*landing, string) {
		t.Helper()
		var output bytes.Buffer
		l := &landing{Options: Options{Repo: fixture.repo, Ref: "row/do", Log: &output}, scratch: t.TempDir(), details: map[string]string{}}
		testcheck.NoError(t, l.parents(t.Context()))
		testcheck.NoError(t, l.shipSet(t.Context()))
		return l, output.String()
	}
	committed := func(fixture *repoFixture, l *landing) []string {
		return strings.Fields(fixture.git("ls-tree", "-r", "--name-only", l.candidate))
	}
	fixture := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n", "internal/y/y.go": "package y\n"})
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "a step that lists its files")

	fixture.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	fixture.write("cmd/x/x_test.go", "package main\n")
	fixture.write("internal/y/y.go", "package y\n\nfunc y() {}\n")
	fixture.write("docs/another_sessions_plan.md", "# not this step's\n")
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Rationale = "noted" })
	l, output := taken(fixture)
	files := committed(fixture, l)
	if !slices.Contains(files, "cmd/x/x_test.go") || slices.Contains(files, "docs/another_sessions_plan.md") ||
		fixture.git("show", l.candidate+":internal/y/y.go") != "package y" || fixture.git("show", l.candidate+":cmd/x/x.go") != "package main\n\nfunc main() {}" {
		t.Fatalf("the commit holds %v, want the step's files changed and nothing else", files)
	}
	if !strings.Contains(output, "outside the commit") || !strings.Contains(output, "internal/y/y.go") || !strings.Contains(output, "docs/another_sessions_plan.md") {
		t.Fatalf("the landing said\n%s\nwant the paths it left out named", output)
	}
	if fixture.read("docs/another_sessions_plan.md") != "# not this step's\n" || fixture.read("internal/y/y.go") != "package y\n\nfunc y() {}\n" {
		t.Fatal("a path outside the commit was changed")
	}

	open := newRowFixture(t, map[string]string{"internal/y/y.go": "package y\n"})
	editPlan(t, open, func(document *plan.Plan) { document.Items[0].Steps[0].Files = nil })
	open.git("add", plan.Path)
	open.git("commit", "-q", "-m", "step without explicit files")
	open.write("internal/y/y.go", "package y\n\nfunc y() {}\n")
	unscoped := &landing{Options: Options{Repo: open.repo, Ref: "row/do", Log: io.Discard}, scratch: t.TempDir(), details: map[string]string{}}
	testcheck.NoError(t, unscoped.parents(t.Context()))
	err := unscoped.shipSet(t.Context())
	if err == nil || !strings.Contains(err.Error(), "lists no files") || !strings.Contains(err.Error(), "go run ./cmd/loop -land row/do -from") ||
		strings.Contains(err.Error(), "setfiles") || strings.Contains(err.Error(), "git add") {
		t.Fatalf("a step that lists no files gave %v; want a refusal naming the landing from a clean ref, and no plan -setfiles or git add", err)
	}
	// Staged, the change is still not told from another session's staged edits, and is refused the same way.
	open.git("add", "internal/y/y.go")
	if err := unscoped.shipSet(t.Context()); err == nil || !strings.Contains(err.Error(), "lists no files") {
		t.Fatalf("a staged change under a step that lists no files gave %v; want it refused, the index being shared", err)
	}
}

// TestALandingDeletesAFileAtEveryStage holds a scoped landing to a change that deletes a tracked file: on 2026-11-09
// loop-proof/greedy-admission deleted a test, the format stage's capture staged it as gone, and the derive stage's capture,
// naming it again, matched nothing ("pathspec did not match any files"). Every capture, as each stage takes one, stages
// the deletion, and the candidate holds the file no more.
func TestALandingDeletesAFileAtEveryStage(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n", "cmd/x/old_test.go": "package main\n"})
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "a step that lists its files")
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	testcheck.NoError(t, os.Remove(filepath.Join(fixture.repo, "cmd", "x", "old_test.go")))
	l := &landing{Options: Options{Repo: fixture.repo, Ref: "row/do", Log: io.Discard}, scratch: t.TempDir(), details: map[string]string{}}
	testcheck.NoError(t, l.parents(t.Context()))
	for stage := range 2 {
		if err := l.shipSet(t.Context()); err != nil {
			t.Fatalf("capture %d of a change that deletes a file: %v", stage+1, err)
		}
	}
	if files := fixture.git("ls-tree", "-r", "--name-only", l.candidate); strings.Contains(files, "old_test.go") || !strings.Contains(files, "cmd/x/x.go") {
		t.Fatalf("the candidate holds %q, want the deleted file gone and the edited one kept", files)
	}
}

// TestALandingTakesWhatItsGeneratorsDerive holds the scope to the change's own work: on 2026-11-08
// media-user-size/preset-record added exported names, the landing regenerated docs/api_manifest.json from them, and
// the scope refused the manifest the landing had written itself. A file a generator of the repository derives is taken
// beside the step's files as the derive stage derives it from the candidate, never as the checkout held it
// (derive-always/do); the same file in a repository with no such generator is no part of the step, and stays outside
// the commit.
func TestALandingTakesWhatItsGeneratorsDerive(t *testing.T) {
	t.Parallel()
	for _, generated := range []bool{true, false} {
		files := map[string]string{"cmd/x/x.go": "package main\n", "docs/api_manifest.json": "{}\n"}
		if generated {
			files["cmd/api-manifest/main.go"] = "package main\n\nimport \"os\"\n\nfunc main() { os.WriteFile(\"docs/api_manifest.json\", []byte(\"{\\\"derived\\\": true}\\n\"), 0o644) }\n"
		}
		fixture := newRowFixture(t, files)
		editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "a step that lists its files")
		fixture.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
		fixture.write("docs/api_manifest.json", "{\"binaries\": []}\n")
		l := &landing{home: trunkAt(t, fixture.repo), Options: Options{Repo: fixture.repo, Ref: "row/do", Log: io.Discard}, scratch: t.TempDir(), details: map[string]string{}}
		testcheck.NoError(t, l.parents(t.Context()))
		testcheck.NoError(t, l.shipSet(t.Context()))
		if held := fixture.git("show", l.candidate+":docs/api_manifest.json"); held != "{}" {
			t.Errorf("with the manifest's generator %t, the candidate took the checkout's manifest %q before anything was derived", generated, held)
		}
		fixAndDerive(t, l)
		want := map[bool]string{true: "{\"derived\": true}", false: "{}"}[generated]
		if held := fixture.git("show", l.candidate+":docs/api_manifest.json"); held != want {
			t.Errorf("with the manifest's generator %t, the candidate after the derive stage holds the manifest %q, want %q", generated, held, want)
		}
	}
}

// TestWideningAStepsFilesLandsInTheSameCommit holds a change that needs a file its step does not list to landing in
// one commit from a clean ref, its step's list widened by what the change writes (SQA-804, after SQA-611): such a
// change had been refused naming plan -setfiles, and its list was committed first in a plan-only commit of its own, 18
// of them in a day. A delegate's clone changes cmd/x to call a function it adds to internal/y, which the step does not
// list, while another session has an edit staged in the trunk's checkout and a note untracked there. Landed with -from,
// the change is the one commit past HEAD, with internal/y/y.go, the step's list recorded old and new in its message
// and Changed-Files trailer, its check judged with the widened file restored too, and the other session's edits as they
// were, the staged one still staged. In the trunk's own checkout, whose index is shared, the scope stays the step's
// list: a change there lands without the other session's staged path, which stays staged, and what the landing says
// of the path it left out names the landing from a clean ref, never plan -setfiles or git add.
func TestWideningAStepsFilesLandsInTheSameCommit(t *testing.T) {
	t.Parallel()
	// The module is overgo's, whose import paths the rule that an export has a consumer reads.
	fixture := newRowFixture(t, map[string]string{
		"go.mod":          "module overgo\n\ngo 1.26\n",
		"cmd/x/x.go":      "package main\n\nfunc main() {}\n",
		"internal/y/y.go": "package y\n",
	})
	fixture.commitPlan(plan.Plan{Campaign: "fixture", Items: []plan.Item{{ID: "row", Title: "row", Steps: []plan.Step{
		{ID: "do", Title: "do", Verify: "grep -q Name internal/y/y.go", Files: []string{"cmd/x"}},
		{ID: "here", Title: "here", Verify: "grep -q 'y.Name(), 1' cmd/x/x.go", Files: []string{"cmd/x"}},
	}}}})
	clone := &repoFixture{t: t, repo: filepath.Join(t.TempDir(), "clone")}
	fixture.git("clone", "-q", "--shared", fixture.repo, clone.repo)
	clone.write("internal/y/y.go", "package y\n\n// Name is what x prints.\nfunc Name() string { return \"y\" }\n")
	clone.write("cmd/x/x.go", "package main\n\nimport \"overgo/internal/y\"\n\nfunc main() { println(y.Name()) }\n")
	clone.git("commit", "-q", "-am", "a change beyond its step")
	fixture.write("docs/readme.md", "another session's staged edit\n")
	fixture.git("add", "docs/readme.md")
	fixture.write("internal/y/notes.md", "another session's note\n")
	dirty, before := fixture.git("status", "--porcelain"), fixture.git("rev-parse", "HEAD")
	message := []byte("Change the fixture\n\nCause: the fixture needs internal/y.\nPredicted effect: first-output holds.\n")

	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", From: clone.repo, Message: message, Log: io.Discard}))(t)
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); fixture.git("rev-list", "--count", before+".."+landed) != "1" ||
		!slices.Equal(changed, []string{"cmd/x/x.go", plan.Path, "internal/y/y.go"}) {
		t.Fatalf("the clone's change landed as %.12s changing %v, want one commit past %.12s of the change and the plan alone", landed, changed, before)
	}
	landedMsg := fixture.git("log", "-1", "--format=%B", landed)
	for _, want := range []string{
		`row/do's files set from cmd/x to cmd/x, internal/y/y.go`,
		`Changed-Files: row/do: "cmd/x" -> "cmd/x, internal/y/y.go"`,
		"internal/y/y.go restored",
	} {
		if !strings.Contains(landedMsg, want) {
			t.Fatalf("landing message missing %q:\n%s", want, landedMsg)
		}
	}
	if status := fixture.git("status", "--porcelain"); status != dirty || fixture.git("diff", "--cached", "--name-only") != "docs/readme.md" {
		t.Fatalf("after the landing the checkout holds %q uncommitted, want the other session's edits %q as they were, its edit still staged", status, dirty)
	}

	// In the trunk's own checkout the scope stays the list, whatever another session stages beside the change.
	before = landed
	fixture.write("internal/y/y.go", "package y\n\n// Name is what x prints.\nfunc Name() string { return \"why\" }\n\n// Other is what x prints next.\nfunc Other() int { return 1 }\n")
	fixture.write("cmd/x/x.go", "package main\n\nimport \"overgo/internal/y\"\n\nfunc main() { println(y.Name(), y.Other()) }\n")
	_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/here", Message: message, Log: io.Discard, Preflight: true})
	if err == nil || !strings.Contains(err.Error(), "left out") || !strings.Contains(err.Error(), "go run ./cmd/loop -land row/here -from") ||
		strings.Contains(err.Error(), "setfiles") || strings.Contains(err.Error(), "git add") {
		t.Fatalf("a change needing a path its step does not list ended as %v, want it refused naming the path and the landing from a clean ref, and no plan -setfiles or git add", err)
	}
	fixture.write("cmd/x/x.go", "package main\n\nimport \"overgo/internal/y\"\n\nfunc main() { println(y.Name(), 1) }\n")
	var said strings.Builder
	landed = testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/here", Message: message, Log: &said}))(t)
	if changed := strings.Fields(fixture.git("diff-tree", "-r", "--name-only", before, landed)); !slices.Equal(changed, []string{"cmd/x/x.go", plan.Path}) {
		t.Fatalf("the trunk checkout's landing changes %v, want its step's file and the plan alone", changed)
	}
	if fixture.git("diff", "--cached", "--name-only") != "docs/readme.md" || strings.Contains(fixture.git("log", "-1", "--format=%B", landed), "Changed-Files") {
		t.Fatal("the trunk checkout's landing unstaged the other session's edit or widened its step")
	}
	if !strings.Contains(said.String(), "internal/y/y.go") || !strings.Contains(said.String(), "go run ./cmd/loop -land row/here -from") ||
		strings.Contains(said.String(), "setfiles") || strings.Contains(said.String(), "git add") {
		t.Fatalf("the landing said\n%s\nwant the paths it left out named with the landing from a clean ref, and no plan -setfiles or git add", said.String())
	}
}

// TestPlanOnlyLandingNeedsNoPlaceholderStep holds SQA-615: a change to docs/plan.json and
// docs/sqa_findings.json lands with PlanOnlyRef ("plan") or an empty ref without naming a
// placeholder step, leaves unrelated dirty files untouched outside the commit, records the
// plan delta under "Plan, since the last landing:", validates the plan, and refuses an empty
// plan-only landing.
func TestPlanOnlyLandingNeedsNoPlaceholderStep(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"cmd/x/x.go": "package main\n"})

	// Empty plan-only landing with only an unrelated dirty code file is refused.
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: PlanOnlyRef, Log: io.Discard}); err == nil || !strings.Contains(err.Error(), "no changes") {
		t.Fatalf("empty plan-only landing = %v, want refusal for no plan/register changes", err)
	}

	// Filing a step in docs/plan.json and updating docs/sqa_findings.json lands via PlanOnlyRef
	// without touching cmd/x/x.go and without naming a placeholder step.
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items = append(document.Items, plan.Item{
			ID:    "filed-row",
			Title: "Filed row",
			Steps: []plan.Step{{ID: "do", Title: "Do filed work", Verify: "true", Files: []string{"cmd/x"}}},
		})
	})
	fixture.write(findingsRegister, `{"findings":[]}`+"\n")
	owner := Options{Repo: fixture.repo, Ref: PlanOnlyRef, Log: io.Discard, HoldScope: true, Dispatch: &plan.DispatchRequest{Mode: plan.ExecutionInteractive}}
	for _, attempt := range []struct{ ref, mode string }{{"", plan.ExecutionInteractive}, {PlanOnlyRef, plan.ExecutionUnattended}, {"row/do", plan.ExecutionInteractive}} {
		restricted := owner
		restricted.Ref = attempt.ref
		restricted.Dispatch = &plan.DispatchRequest{Mode: attempt.mode}
		if _, err := Run(t.Context(), restricted); err == nil || !strings.Contains(err.Error(), "adds filed-row/do") {
			t.Fatalf("%q in %s mode should refuse a new row, got %v", attempt.ref, attempt.mode, err)
		}
	}
	landed := testcheck.Must(Run(t.Context(), owner))(t)
	changed := strings.Fields(fixture.git("diff-tree", "--no-commit-id", "--name-only", "-r", landed))
	if !slices.Equal(changed, []string{plan.Path, findingsRegister}) {
		t.Fatalf("plan-only commit touched %v, want [%s %s]", changed, plan.Path, findingsRegister)
	}
	if fixture.read("cmd/x/x.go") != "package main\n\nfunc main() {}\n" {
		t.Fatal("unrelated dirty file was altered by plan-only landing")
	}
	msg := fixture.git("log", "-1", "--format=%B", landed)
	if strings.Contains(msg, plan.LandedRowTrailer+":") {
		t.Fatalf("plan-only commit unexpectedly wrote a %s trailer:\n%s", plan.LandedRowTrailer, msg)
	}
	if !strings.Contains(msg, "Plan, since the last landing:") || !strings.Contains(msg, "filed-row/do filed: Do filed work") {
		t.Fatalf("plan-only commit message missing plan delta:\n%s", msg)
	}

	// Empty Ref also lands a plan-only change, and a malformed plan is still refused.
	validPlan := fixture.read(plan.Path)
	fixture.write(plan.Path, "{not valid json\n")
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "", Log: io.Discard}); err == nil {
		t.Fatal("malformed plan was accepted by plan-only landing")
	}
	fixture.write(plan.Path, validPlan)
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Campaign = "next-campaign"
	})
	second := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "", Log: io.Discard}))(t)
	if !strings.Contains(fixture.git("log", "-1", "--format=%B", second), "the campaign is now: next-campaign") {
		t.Fatalf("second plan-only landing missing campaign delta")
	}
}
