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
	taken := func(fixture *sliceFixture) (*landing, string) {
		t.Helper()
		var output bytes.Buffer
		l := &landing{Options: Options{Repo: fixture.repo, Ref: "row/do", Log: &output}, scratch: t.TempDir(), details: map[string]string{}}
		testcheck.NoError(t, l.parents(t.Context()))
		testcheck.NoError(t, l.shipSet(t.Context()))
		return l, output.String()
	}
	committed := func(fixture *sliceFixture, l *landing) []string {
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
	if err == nil || !strings.Contains(err.Error(), "lists no files") || !strings.Contains(err.Error(), "plan -setfiles") {
		t.Fatalf("a step that lists no files gave %v; want refusal requiring explicit files via plan -setfiles", err)
	}
}

// TestALandingDeletesAFileAtEveryStage holds a scoped landing to a change that deletes a tracked file: on 2026-11-09
// loop-proof/greedy-admission deleted a test, the format stage's capture staged it as gone, and the fix stage's capture,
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
// beside the step's files as the fix stage derives it from the candidate, never as the checkout held it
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
		l := &landing{Options: Options{Repo: fixture.repo, Ref: "row/do", Log: io.Discard}, scratch: t.TempDir(), details: map[string]string{}}
		testcheck.NoError(t, l.parents(t.Context()))
		testcheck.NoError(t, l.shipSet(t.Context()))
		if held := fixture.git("show", l.candidate+":docs/api_manifest.json"); held != "{}" {
			t.Errorf("with the manifest's generator %t, the candidate took the checkout's manifest %q before anything was derived", generated, held)
		}
		testcheck.NoError(t, l.fix(t.Context()))
		want := map[bool]string{true: "{\"derived\": true}", false: "{}"}[generated]
		if held := fixture.git("show", l.candidate+":docs/api_manifest.json"); held != want {
			t.Errorf("with the manifest's generator %t, the candidate after the fix stage holds the manifest %q, want %q", generated, held, want)
		}
	}
}

// TestAFailedLandingNamesThePathsItLeftOut holds a landing that left out what its change needs to saying so: on
// 2026-11-08 seven steps were retired and filed again because their lists left out a directory the change needed, and
// since a landing commits only its steps' files such a change fails a check that names no path. A change to cmd/x calls
// a function it adds to internal/y, which the step does not list: the refusal names internal/y/y.go and the plan
// -setfiles command that lists internal/y, and once the plan lists it the change lands with it.
func TestAFailedLandingNamesThePathsItLeftOut(t *testing.T) {
	t.Parallel()
	// The module is overgo's, whose import paths the rule that an export has a consumer reads.
	fixture := newCheckedFixture(t, map[string]string{"go.mod": "module overgo\n\ngo 1.26\n", "cmd/x/x.go": "package main\n\nfunc main() {}\n", "internal/y/y.go": "package y\n"}, "grep -q Name internal/y/y.go")
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "a step that lists its files")
	fixture.write("internal/y/y.go", "package y\n\n// Name is what x prints.\nfunc Name() string { return \"y\" }\n")
	fixture.write("cmd/x/x.go", "package main\n\nimport \"overgo/internal/y\"\n\nfunc main() { println(y.Name()) }\n")
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: io.Discard, Preflight: true})
	command := `go run ./cmd/plan -setfiles -files cmd/x,internal/y -reason "the change needs internal/y" row do`
	if err == nil || !strings.Contains(err.Error(), "left out internal/y/y.go") || !strings.Contains(err.Error(), command) {
		t.Fatalf("the landing ended as %v, want it refused naming internal/y/y.go and %s", err, command)
	}
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x", "internal/y"} })
	fixture.git("add", plan.Path)
	fixture.git("commit", "-q", "-m", "widen row/do files")
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: io.Discard}))(t)
	if !strings.Contains(fixture.git("show", landed+":internal/y/y.go"), "func Name") {
		t.Fatal("once the plan listed internal/y, the landing did not take it")
	}
}

// TestWideningAStepsFilesLandsInTheSameCommit holds SQA-611: a landing commits the files the plan
// it carries gives its step and records old and new lists in its own commit message and
// Changed-Files trailer, while the step's verify check stays judged by HEAD's plan.
func TestWideningAStepsFilesLandsInTheSameCommit(t *testing.T) {
	t.Parallel()
	fixture := newCheckedFixture(t, map[string]string{
		"go.mod":          "module overgo\n\ngo 1.26\n",
		"cmd/x/x.go":      "package main\n\nfunc main() {}\n",
		"internal/y/y.go": "package y\n",
	}, "grep -q Name internal/y/y.go")
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"cmd/x"}
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "initial narrow files")

	// Widening row/do's files in docs/plan.json admits internal/y/y.go in the same landing
	// and records both old and new lists in the commit message and Changed-Files trailer.
	fixture.write("internal/y/y.go", "package y\n\n// Name is what x prints.\nfunc Name() string { return \"y\" }\n")
	fixture.write("cmd/x/x.go", "package main\n\nimport \"overgo/internal/y\"\n\nfunc main() { println(y.Name()) }\n")
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"cmd/x", "internal/y"}
	})
	message := []byte("Change the fixture\n\nCause: the fixture needs internal/y.\nPredicted effect: first-output holds.\n")
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: io.Discard}))(t)
	if !strings.Contains(fixture.git("show", landed+":internal/y/y.go"), "func Name") {
		t.Fatal("widening row/do's files in the same landing did not take internal/y/y.go")
	}
	landedMsg := fixture.git("log", "-1", "--format=%B", landed)
	for _, want := range []string{
		`row/do's files set from cmd/x to cmd/x, internal/y`,
		`Changed-Files: row/do: "cmd/x" -> "cmd/x, internal/y"`,
	} {
		if !strings.Contains(landedMsg, want) {
			t.Fatalf("landing message missing %q:\n%s", want, landedMsg)
		}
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
			Class: plan.ClassConsolidation,
			Steps: []plan.Step{{ID: "do", Title: "Do filed work", Verify: "true", Files: []string{"cmd/x"}}},
		})
	})
	fixture.write(findingsRegister, `{"findings":[]}`+"\n")
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: PlanOnlyRef, Log: io.Discard}))(t)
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
