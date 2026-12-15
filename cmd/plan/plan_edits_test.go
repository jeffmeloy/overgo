package main

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/worklease"
)

// planCommandEnvironment marks a child process a test started as the plan
// command.
const planCommandEnvironment = "OVERGO_PLAN_TEST_COMMAND"

// editCheck is the check the fixture steps carry. An edit runs no check, so
// each test asserts the file it would leave is absent.
const editCheck = "touch check-ran"

// TestMain runs the tests, or, in a child a test started as the plan command,
// the command: its own main over the arguments it was started with, so the
// flags a test gives are the flags the command registers and parses, in the
// order Go's flag parsing takes them.
func TestMain(m *testing.M) {
	if os.Getenv(planCommandEnvironment) == "" {
		os.Exit(m.Run())
	}
	// The command's flags alone: the test binary's own are not the command's.
	flag.CommandLine = flag.NewFlagSet(os.Args[0], flag.ContinueOnError)
	main()
	// main returns only when the command succeeded.
	os.Exit(0)
}

// planCommand runs the plan command in root with the arguments a person
// would type, and returns what it printed and whether it refused.
func planCommand(t *testing.T, root string, arguments ...string) (string, error) {
	t.Helper()
	return planCommandReading(t, root, nil, arguments...)
}

// planCommandReading runs the plan command as planCommand does, input on its standard input.
func planCommandReading(t *testing.T, root string, input io.Reader, arguments ...string) (string, error) {
	t.Helper()
	// The child is this binary, started through processcontrol, so a covered run names it and reads what it executed.
	// Its refusals are this test's to read: they go to no error file a caller of the tests named.
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
		Path: testcheck.Must(os.Executable())(t), Args: arguments, Dir: root, Stdin: input,
		Env: append(os.Environ(), planCommandEnvironment+"=1", plan.AutomationRoleEnvironment+"="+worklease.UnassignedRole, clioptions.ErrorFileEnvironment+"="),
	})
	return string(output), err
}

// editFixture is a root holding document as its plan, with the plan's bytes.
func editFixture(t *testing.T, document plan.Plan) (root string, written []byte) {
	t.Helper()
	root = t.TempDir()
	return root, planBytes(t, saveMutationPlan(t, root, document))
}

// planBytes reads a plan file whole.
func planBytes(t *testing.T, path string) []byte {
	t.Helper()
	return testcheck.Must(os.ReadFile(path))(t)
}

// editedPlan loads the plan of root as the command left it.
func editedPlan(t *testing.T, root string) plan.Plan {
	t.Helper()
	document := testcheck.Must(plan.Load(filepath.Join(root, filepath.FromSlash(plan.Path))))(t)
	return document
}

// rendered is a value as the plan file would hold it, for comparing rows and
// steps whole.
func rendered(t *testing.T, value any) string {
	t.Helper()
	return testutil.JSON(t, value)
}

// rowIDs are the ids of a plan's rows in order.
func rowIDs(document plan.Plan) string {
	var ids []string
	for _, item := range document.Items {
		ids = append(ids, item.ID)
	}
	return strings.Join(ids, " ")
}

// stepIDs are the ids of a row's steps in order.
func stepIDs(item plan.Item) string {
	var ids []string
	for _, step := range item.Steps {
		ids = append(ids, step.ID)
	}
	return strings.Join(ids, " ")
}

// requireRefused fails unless the command refused, said why in the words
// given, left the plan's bytes as they were and ran no check.
func requireRefused(t *testing.T, root string, written []byte, why string, arguments ...string) {
	t.Helper()
	output, err := planCommand(t, root, arguments...)
	if err == nil || !strings.Contains(output, why) {
		t.Fatalf("plan %v = %v, want a refusal naming %q:\n%s", arguments, err, why, output)
	}
	if after := planBytes(t, filepath.Join(root, filepath.FromSlash(plan.Path))); !bytes.Equal(after, written) {
		t.Fatalf("the refused plan %v changed the plan:\n%s", arguments, after)
	}
	requireNoCheckRan(t, root)
}

// requireNoCheckRan fails if a step's check ran in root.
func requireNoCheckRan(t *testing.T, root string) {
	t.Helper()
	if _, err := os.Stat(filepath.Join(root, "check-ran")); err == nil {
		t.Fatal("the edit ran a step's check")
	}
}

// requireOffered fails unless the command's help carries each text, and the
// refusal of a call that names no operation lists the flag.
func requireOffered(t *testing.T, root, name string, texts ...string) {
	t.Helper()
	help, err := planCommand(t, root, "-h")
	if err != nil {
		t.Fatalf("plan -h: %v\n%s", err, help)
	}
	for _, text := range texts {
		if !strings.Contains(help, text) {
			t.Fatalf("the help does not carry %q:\n%s", text, help)
		}
	}
	if refusal, err := planCommand(t, root); err == nil || !strings.Contains(refusal, " "+name+",") {
		t.Fatalf("a call with no operation = %v, want a refusal that lists %s:\n%s", err, name, refusal)
	}
}

// openStep is an open fixture step.
func openStep(id string) plan.Step {
	return plan.Step{ID: id, Title: "Step " + id, Verify: editCheck}
}

// TestAStepsPrerequisitesAreSet exercises both edits and rejects a misspelling
// before it can look like completed work to the dispatcher.
func TestAStepsPrerequisitesAreSet(t *testing.T) {
	t.Parallel()
	root, _ := editFixture(t, plan.Plan{Items: []plan.Item{
		{ID: "build", Title: "Build", Steps: []plan.Step{openStep("first"), openStep("second")}},
		{ID: "ship", Title: "Ship", Steps: []plan.Step{openStep("last")}},
	}})
	if said, err := planCommand(t, root, "-setdepends", "-depends", "build/first, build/second", "ship/last"); err != nil {
		t.Fatalf("setting prerequisites: %v\n%s", err, said)
	}
	add := []string{"-addstep", "-title", "New", "-reason", "Check the build.", "-vcmd", "go test ./x", "-depends"}
	testcheck.Must(planCommand(t, root, append(add, "ship/last", "ship", "new")...))(t)
	steps := editedPlan(t, root).Items[1].Steps
	if !slices.Equal(steps[0].DependsOn, []string{"build/first", "build/second"}) || !slices.Equal(steps[1].DependsOn, []string{"ship/last"}) {
		t.Fatalf("step prerequisites after set and add: %+v", steps)
	}
	before := planBytes(t, filepath.Join(root, plan.Path))
	for _, check := range []struct{ target, prerequisites, why string }{
		{"ship/last", "build/absent", "open step"}, {"ship/last", "absent/first", "open step"},
		{"ship/last", "build", "open step"}, {"ship/last", "build/first,build/first", "duplicate"},
		{"ship/last", "ship/last", "itself"}, {"build/second", "ship/new", "cycle"},
		{"ship/missing", "build/first", "not found"},
	} {
		requireRefused(t, root, before, check.why, "-setdepends", "-depends", check.prerequisites, check.target)
	}
	requireRefused(t, root, before, "open step", append(add, "build/typo", "ship/extra")...)
	requireRefused(t, root, before, "-depends", "-setdepends", "ship/last")
	testcheck.Must(planCommand(t, root, "-setdepends", "-depends", "none", "ship", "last"))(t)
	if len(editedPlan(t, root).Items[1].Steps[0].DependsOn) != 0 {
		t.Fatal("explicitly cleared prerequisites still hold the step")
	}
	requireNoCheckRan(t, root)
	requireOffered(t, root, "-setdepends", "-setdepends", "-depends")
}

// TestAPublicationIsAdoptedAsTheClosingBaseline checks the named publication's
// actual bytes and commit, including when a different record is newer.
func TestAPublicationIsAdoptedAsTheClosingBaseline(t *testing.T) {
	// Serial because the plan command reads the selected data root.
	base := t.TempDir()
	t.Setenv(dataroot.Env, base)
	store := dataroot.ForBase(base).Store
	testcheck.NoError(t, testcheck.Must(overgodb.Create(store))(t).Close())
	root, _ := editFixture(t, plan.Plan{Items: []plan.Item{{ID: "work", Title: "Work", Steps: []plan.Step{openStep("do")}}}})
	at := time.Now().Add(-time.Minute)
	commit := strings.Repeat("ab", 20)
	path := testcheck.Must(scorecard.Publish(scorecard.Directory(store), at, scorecard.Record{Commit: commit, Cycle: commit}))(t)
	partial := testcheck.Must(scorecard.Publish(scorecard.Directory(store), at.Add(time.Second), scorecard.Record{Commit: strings.Repeat("cd", 20)}))(t)
	if said, err := planCommand(t, root, "-adopt-baseline", filepath.Base(path)); err != nil {
		t.Fatalf("adopting the baseline: %v\n%s", err, said)
	}
	got := testcheck.Must(editedPlan(t, root).Closing())(t)
	if got.Name != filepath.Base(path) || got.Commit != commit || got.Digest != fmt.Sprintf("%x", sha256.Sum256(planBytes(t, path))) {
		t.Fatalf("closing baseline differs from the publication: %+v", got)
	}
	before := planBytes(t, filepath.Join(root, plan.Path))
	requireRefused(t, root, before, "published", "-adopt-baseline", "unknown.json")
	requireRefused(t, root, before, "published", "-adopt-baseline", path)
	requireRefused(t, root, before, "cycle", "-adopt-baseline", filepath.Base(partial))
	requireRefused(t, root, before, "usage", "-adopt-baseline", filepath.Base(path), commit)
	requireOffered(t, root, "-adopt-baseline", "-adopt-baseline")
	requireNoCheckRan(t, root)
}

// TestAddFilesEveryRowOfADocument holds plan -add -from to filing a
// plan-shaped document whole: every row arrives with its steps, count and
// reasoning, in the document's order, before the row named or at the top, and
// every decision joins the plan's. No row the plan held changes, the
// close-out row's list among them, and the document's own campaign and
// doctrine are not taken. A document naming a row or a decision the plan
// holds is refused and files nothing. Plain -add, which enters its one task
// through the same insertion, still makes the close-out row await it.
func TestAddFilesEveryRowOfADocument(t *testing.T) {
	t.Parallel()
	held := plan.Plan{
		Campaign: "held campaign",
		Items: []plan.Item{
			{ID: "earlier", Title: "Earlier", Steps: []plan.Step{openStep("do")}},
			{ID: "campaign-closeout", Title: "Close out", Steps: []plan.Step{
				{ID: "do", Title: "Close out", Verify: editCheck, DependsOn: []string{"earlier/do"}},
			}},
		},
		Decisions: []plan.Decision{{ID: "held-question", Question: "Which?", Options: []string{"a", "b"}, Recommendation: "a", Asked: "2026-10-01"}},
	}
	filed := plan.Plan{
		Campaign: "an amendment",
		Items: []plan.Item{
			{ID: "filed-first", Title: "First filed",
				Steps: []plan.Step{
					{ID: "inventory", Title: "List", Verify: editCheck, Rationale: "Why the listing comes first."},
					{ID: "cleanup", Title: "Clean", Verify: editCheck, DependsOn: []string{"filed-first/inventory"}},
				}},
			{ID: "filed-second", Title: "Second filed", Class: plan.ClassMerge, Steps: []plan.Step{openStep("do")}},
		},
		Decisions: []plan.Decision{{ID: "filed-question", Question: "Whether?", Options: []string{"yes", "no"}, Recommendation: "no", Blocks: []string{"filed-second"}, Asked: "2026-10-12"}},
	}
	save := func(name string, document plan.Plan) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), name)
		testcheck.NoError(t, plan.Save(path, document))
		return path
	}
	amendment := save("amendment.json", filed)

	root, _ := editFixture(t, held)
	if output, err := planCommand(t, root, "-add", "-from", amendment, "-before", "campaign-closeout"); err != nil || !strings.HasPrefix(output, "filed the rows and decisions of "+amendment+"; next: ") {
		t.Fatalf("plan -add -from: %v\n%s", err, output)
	}
	after := editedPlan(t, root)
	if got, want := rowIDs(after), "earlier filed-first filed-second campaign-closeout"; got != want {
		t.Fatalf("rows after filing before the close-out row = %q, want %q", got, want)
	}
	if rendered(t, after.Items[1:3]) != rendered(t, filed.Items) {
		t.Fatalf("the filed rows differ from the document's:\n%s\nwant\n%s", rendered(t, after.Items[1:3]), rendered(t, filed.Items))
	}
	if rendered(t, after.Items[0]) != rendered(t, held.Items[0]) || rendered(t, after.Items[3]) != rendered(t, held.Items[1]) {
		t.Fatalf("filing a document changed a row the plan held, the close-out row's list among them:\n%s", rendered(t, after.Items))
	}
	if rendered(t, after.Decisions) != rendered(t, append(held.Decisions, filed.Decisions...)) {
		t.Fatalf("decisions after filing = %s", rendered(t, after.Decisions))
	}
	if after.Campaign != held.Campaign {
		t.Fatalf("filing took the document's campaign: %q", after.Campaign)
	}
	requireNoCheckRan(t, root)

	top, _ := editFixture(t, held)
	if output, err := planCommand(t, top, "-add", "-from", amendment); err != nil {
		t.Fatalf("plan -add -from with no -before: %v\n%s", err, output)
	}
	if got, want := rowIDs(editedPlan(t, top)), "filed-first filed-second earlier campaign-closeout"; got != want {
		t.Fatalf("rows after filing with no -before = %q, want %q", got, want)
	}

	output, err := planCommand(t, top, "-add", "-title", "One task", "-vcmd", editCheck, "-role", "lane-a", "-before", "earlier", "one-task")
	if err != nil || !strings.HasPrefix(output, "added item one-task (step do); next: ") {
		t.Fatalf("plain plan -add: %v\n%s", err, output)
	}
	one := plan.Item{ID: "one-task", Title: "One task", Steps: []plan.Step{{ID: "do", Title: "One task", Verify: editCheck}}}
	awaiting := held.Items[1]
	awaiting.Steps = []plan.Step{awaiting.Steps[0]}
	awaiting.Steps[0].DependsOn = []string{"earlier/do", "one-task/do"}
	if added := editedPlan(t, top); rowIDs(added) != "filed-first filed-second one-task earlier campaign-closeout" ||
		rendered(t, added.Items[2]) != rendered(t, one) || rendered(t, added.Items[4]) != rendered(t, awaiting) {
		t.Fatalf("plan after a plain -add:\n%s", rendered(t, added.Items))
	}

	refusing, written := editFixture(t, held)
	heldRow := filed
	heldRow.Items = []plan.Item{filed.Items[1], held.Items[0]}
	requireRefused(t, refusing, written, `item "earlier" already exists`, "-add", "-from", save("held-row.json", heldRow))
	heldDecision := filed
	heldDecision.Decisions = held.Decisions
	requireRefused(t, refusing, written, `"held-question"`, "-add", "-from", save("held-decision.json", heldDecision))
	requireRefused(t, refusing, written, "absent.json", "-add", "-from", filepath.Join(refusing, "absent.json"))
	requireRefused(t, refusing, written, `"absent"`, "-add", "-from", amendment, "-before", "absent")
	requireRefused(t, refusing, written, "usage: plan -add -from <document> [-before <id>]", "-add", "-from", amendment, "stray-name")
	requireOffered(t, refusing, "-add", "-add -from <document> [-before <id>]", "an id the plan holds is refused, and no row the plan holds changes")
}

// TestAddStepInsertsBeforeAnother holds plan -addstep to putting an open step,
// with its title, check and reasoning, before the step named, or last when
// none is named, and leaving the row's other steps and every other row as
// they were. The reasoning comes from a file or from -reason, and the row and
// step are two words or one joined by a slash. It refuses a step the row
// holds, a -before that names no step, a row the plan lacks, and a step with
// no name, no title or a blank one, no check or no reasoning.
func TestAddStepInsertsBeforeAnother(t *testing.T) {
	t.Parallel()
	held := plan.Plan{Items: []plan.Item{
		{ID: "work", Title: "Work", Steps: []plan.Step{openStep("first"), openStep("last")}},
		{ID: "other", Title: "Other", Steps: []plan.Step{openStep("do")}},
	}}
	root, _ := editFixture(t, held)
	reasoning := filepath.Join(t.TempDir(), "why.txt")
	testcheck.NoError(t, os.WriteFile(reasoning, []byte("\nWhy the step exists.\n\nIts second paragraph.\n"), 0o600))
	const check = "go test ./x -run '^TestMiddle$'"
	output, err := planCommand(t, root, "-addstep", "-before", "last", "-title", "Middle step", "-vcmd", check, "-rationale-file", reasoning, "work", "middle")
	if err != nil || !strings.HasPrefix(output, "work/middle: step added; next: ") {
		t.Fatalf("plan -addstep -before: %v\n%s", err, output)
	}
	if output, err := planCommand(t, root, "-addstep", "-title", "Closing step", "-vcmd", check, "-reason", "Why it closes.", "work/closing"); err != nil {
		t.Fatalf("plan -addstep: %v\n%s", err, output)
	}
	after := editedPlan(t, root)
	if got, want := stepIDs(after.Items[0]), "first middle last closing"; got != want {
		t.Fatalf("steps after adding one before the last and one with no -before = %q, want %q", got, want)
	}
	middle := plan.Step{ID: "middle", Title: "Middle step", Verify: check, Rationale: "Why the step exists.\n\nIts second paragraph."}
	closing := plan.Step{ID: "closing", Title: "Closing step", Verify: check, Rationale: "Why it closes."}
	if rendered(t, after.Items[0].Steps) != rendered(t, []plan.Step{held.Items[0].Steps[0], middle, held.Items[0].Steps[1], closing}) {
		t.Fatalf("steps after adding two:\n%s", rendered(t, after.Items[0].Steps))
	}
	if rendered(t, after.Items[1]) != rendered(t, held.Items[1]) {
		t.Fatalf("adding a step changed another row:\n%s", rendered(t, after.Items[1]))
	}
	requireNoCheckRan(t, root)

	refusing, written := editFixture(t, held)
	empty := filepath.Join(t.TempDir(), "empty.txt")
	testcheck.NoError(t, os.WriteFile(empty, []byte(" \n"), 0o600))
	const usage = "plan -addstep -title <title> -vcmd <cmd> -rationale-file <file> [-before <step-id>] [-depends <item/step,...>] <item-id> <step-id>"
	requireRefused(t, refusing, written, "work/first", "-addstep", "-title", "Again", "-vcmd", check, "-rationale-file", reasoning, "work", "first")
	requireRefused(t, refusing, written, `"absent"`, "-addstep", "-before", "absent", "-title", "New", "-vcmd", check, "-rationale-file", reasoning, "work", "new")
	requireRefused(t, refusing, written, `"absent"`, "-addstep", "-title", "New", "-vcmd", check, "-rationale-file", reasoning, "absent", "new")
	requireRefused(t, refusing, written, "without a verifier", "-addstep", "-title", "New", "-rationale-file", reasoning, "work", "new")
	requireRefused(t, refusing, written, usage, "-addstep", "-vcmd", check, "-rationale-file", reasoning, "work", "new")
	requireRefused(t, refusing, written, usage, "-addstep", "-title", " ", "-vcmd", check, "-rationale-file", reasoning, "work", "new")
	requireRefused(t, refusing, written, usage, "-addstep", "-title", "New", "-vcmd", check, "-rationale-file", empty, "work", "new")
	requireRefused(t, refusing, written, usage, "-addstep", "-title", "New", "-vcmd", check, "work", "new")
	requireRefused(t, refusing, written, "work/ is invalid", "-addstep", "-title", "New", "-vcmd", check, "-rationale-file", reasoning, "work")
	requireOffered(t, refusing, "-addstep", "-addstep -title <t> -vcmd <cmd> -rationale-file <file> [-before <step-id>] [-depends <item/step,...>] <item-id> <step-id>", "with -addstep: before this step id (default: last)",
		"with -add or -addstep: the task title", "with -add or -addstep: the step's verify command")
}

// TestNoteAppendsToARationale holds plan -note to adding the file's paragraph
// to a step's reasoning after a blank line: at the end, or before the closing
// paragraph that opens with Serves: when the reasoning has one, since the
// plan's rationales close with those lines; when two paragraphs open so, the
// later one is the closing. A step with no reasoning takes the paragraph
// alone. Nothing else of the step, its row or another row
// changes, and a step or row the plan lacks, a note that names no step, a
// missing file and an empty one are refused.
func TestNoteAppendsToARationale(t *testing.T) {
	t.Parallel()
	step := func(id, rationale string) plan.Step {
		noted := openStep(id)
		noted.Rationale = rationale
		return noted
	}
	held := plan.Plan{Items: []plan.Item{
		{ID: "work", Title: "Work", Steps: []plan.Step{
			step("plain", "First paragraph."), step("bare", ""),
			step("closed", "First paragraph.\n\nServes: the loop. Evidence: the test. Batch: host."),
			step("twice", "First paragraph.\n\nServes: an earlier reading.\n\nA later paragraph.\n\nServes: the loop. Evidence: the test."),
		}},
		{ID: "other", Title: "Other", Steps: []plan.Step{step("plain", "Another row's reasoning.")}},
	}}
	root, _ := editFixture(t, held)
	note := filepath.Join(t.TempDir(), "note.txt")
	testcheck.NoError(t, os.WriteFile(note, []byte("\nSecond paragraph.\n\n"), 0o600))
	for _, names := range [][]string{{"work", "plain"}, {"work/bare"}, {"work", "closed"}, {"work/twice"}} {
		output, err := planCommand(t, root, append([]string{"-note", "-rationale-file", note}, names...)...)
		if err != nil || !strings.HasPrefix(output, strings.Join(names, "/")+": reasoning added to; next: ") {
			t.Fatalf("plan -note %v: %v\n%s", names, err, output)
		}
	}
	want := held
	want.Items = []plan.Item{held.Items[0], held.Items[1]}
	want.Items[0].Steps = []plan.Step{
		step("plain", "First paragraph.\n\nNote: Second paragraph."), step("bare", "Note: Second paragraph."),
		step("closed", "First paragraph.\n\nNote: Second paragraph.\n\nServes: the loop. Evidence: the test. Batch: host."),
		step("twice", "First paragraph.\n\nServes: an earlier reading.\n\nA later paragraph.\n\nNote: Second paragraph.\n\nServes: the loop. Evidence: the test."),
	}
	if after := editedPlan(t, root); rendered(t, after) != rendered(t, want) {
		t.Fatalf("plan after four notes:\n%s\nwant\n%s", rendered(t, after), rendered(t, want))
	}
	requireNoCheckRan(t, root)
	// The task's prompt shows a step's notes, in order and each on one line, a note written with its prefix opened
	// once, and none of the reasoning beside them.
	prefixed := filepath.Join(t.TempDir(), "prefixed.txt")
	testcheck.NoError(t, os.WriteFile(prefixed, []byte(notePrefix+"Read warm,\n1.41 s."), 0o600))
	if output, err := planCommand(t, root, "-note", "-rationale-file", prefixed, "work", "plain"); err != nil {
		t.Fatalf("plan -note with its prefix written: %v\n%s", err, output)
	}
	noted := editedPlan(t, root).Items[0]
	var prompt bytes.Buffer
	printPromptStep(noted, noted.Steps[0], nil, &prompt)
	if strings.Count(noted.Steps[0].Rationale, notePrefix) != 2 || !strings.Contains(prompt.String(), "NOTE Second paragraph.\nNOTE Read warm, 1.41 s.\n") ||
		strings.Contains(prompt.String(), "First paragraph") {
		t.Fatalf("the step's reasoning\n%s\nshows in the prompt as\n%s\nwant both notes, each opened once, in order on a line each, and no reasoning", noted.Steps[0].Rationale, prompt.String())
	}

	refusing, written := editFixture(t, held)
	empty := filepath.Join(t.TempDir(), "empty.txt")
	testcheck.NoError(t, os.WriteFile(empty, []byte("\n \n"), 0o600))
	const usage = "plan -note -rationale-file <file> <item-id> <step-id>"
	requireRefused(t, refusing, written, `"absent"`, "-note", "-rationale-file", note, "work", "absent")
	requireRefused(t, refusing, written, `"absent"`, "-note", "-rationale-file", note, "absent", "plain")
	requireRefused(t, refusing, written, usage, "-note", "-rationale-file", empty, "work", "plain")
	requireRefused(t, refusing, written, "-reason gives an edit's words, its reason or reasoning, and -rationale-file a file that holds them", "-note", "work", "plain")
	requireRefused(t, refusing, written, usage, "-note", "-rationale-file", note, "work")
	requireRefused(t, refusing, written, "not found", "-note", "-rationale-file", note, "work/")
	requireRefused(t, refusing, written, "absent.txt", "-note", "-rationale-file", filepath.Join(refusing, "absent.txt"), "work", "plain")
	requireOffered(t, refusing, "-note", "which -prompt shows with the step: -note -rationale-file <file> <item-id> <step-id>")
}

// TestShowPrintsARowWithItsRationale holds plan -show to printing one row
// whole and nothing of another: its count with the reason, and each step's
// title, state, what it awaits, check and reasoning. It changes nothing and
// refuses a row the plan lacks. The task -prompt prints for the same step
// leaves the reasoning out, and names the row's scratch folder.
func TestShowPrintsARowWithItsRationale(t *testing.T) {
	t.Parallel()
	held := plan.Plan{Items: []plan.Item{
		{ID: "shown", Title: "Shown row", Steps: []plan.Step{
			{ID: "first", Title: "First step", Verify: "go test ./x", Rationale: "Why the first step.\n\nIts second paragraph."},
			{ID: "second", Title: "Second step", Verify: "go test ./y", DependsOn: []string{"shown/first", "other/do"}, Rationale: "Why the second waits."},
		}},
		{ID: "other", Title: "Other row", Steps: []plan.Step{
			{ID: "do", Title: "Other step", Verify: "go test ./z", Rationale: "Another row's reasoning."},
		}},
	}}
	root, written := editFixture(t, held)
	output, err := planCommand(t, root, "-show", "shown")
	const want = `shown | Shown row
-- first | First step | awaits []
verify: go test ./x
Why the first step.

Its second paragraph.
-- second | Second step | awaits [shown/first other/do]
verify: go test ./y
Why the second waits.
`
	if err != nil || output != want {
		t.Fatalf("plan -show shown: %v\n%s\nwant\n%s", err, output, want)
	}
	if after := planBytes(t, filepath.Join(root, filepath.FromSlash(plan.Path))); !bytes.Equal(after, written) {
		t.Fatalf("plan -show changed the plan:\n%s", after)
	}
	requireRefused(t, root, written, `"absent"`, "-show", "absent")
	requireRefused(t, root, written, "not found", "-show")
	requireOffered(t, root, "-show", "the reasoning -prompt leaves out: -show <item-id>")

	var prompt bytes.Buffer
	printPromptStep(held.Items[0], held.Items[0].Steps[0], nil, &prompt)
	if text := prompt.String(); !strings.Contains(text, "\nSCRATCH tmp/shown/ ") || strings.Contains(text, "Why the first step.") {
		t.Fatalf("the task prompt names no scratch folder for its row, or carries the reasoning -show prints:\n%s", text)
	}
}

// TestARetiredStepsDependentsMoveToItsSuccessor holds plan -retire to removing work that will
// not be done, with a stated reason and no check: one step whatever its
// state, where a commit completes only an open one; a whole row with every
// step it has; and a row with its last step. A step that awaited retired work
// awaits instead the open step -into names, which carries it (SQA-653), and a
// decision that blocked it blocks that step instead (SQA-816). The command
// repeats the reason, and the plan records each retirement with it for the
// next landing's message; it refuses a retirement with no reason, and a row
// or a step the plan lacks.
func TestARetiredStepsDependentsMoveToItsSuccessor(t *testing.T) {
	t.Parallel()
	blocked := openStep("blocked")
	waiting := openStep("do")
	waiting.DependsOn = []string{"dropped/do", "work/blocked"}
	held := plan.Plan{Items: []plan.Item{
		{ID: "waits", Title: "Waits", Steps: []plan.Step{waiting}},
		{ID: "work", Title: "Work", Steps: []plan.Step{blocked, openStep("open")}},
		{ID: "dropped", Title: "Dropped", Steps: []plan.Step{openStep("do"), openStep("later")}},
		{ID: "single", Title: "Single", Steps: []plan.Step{openStep("only")}},
	}, Decisions: []plan.Decision{{ID: "scope", Question: "Which scope?", Options: []string{"a", "b"}, Recommendation: "a",
		Blocks: []string{"work/blocked", "dropped/later"}, Asked: "2026-12-13"}}}
	if item, _, ok := plan.Current(held); !ok || item.ID != "work" {
		t.Fatalf("before any retirement the dispatch is row %q, want the row after the one that waits", item.ID)
	}
	root, _ := editFixture(t, held)
	const reason = "Superseded by the listing."
	for _, retirement := range [][2]string{{"work/blocked", "work/open"}, {"dropped", "none"}, {"single/only", ""}} {
		reference, arguments := retirement[0], []string{"-retire", "-reason", reason, retirement[0]}
		if retirement[1] != "" {
			arguments = append([]string{"-into", retirement[1]}, arguments...)
		}
		output, err := planCommand(t, root, arguments...)
		if err != nil || !strings.HasPrefix(output, reference+": retired; the next landing's message says why: "+reason+"; next: ") {
			t.Fatalf("plan -retire %s: %v\n%s", reference, err, output)
		}
	}
	after := editedPlan(t, root)
	if got, want := rowIDs(after), "waits work"; got != want {
		t.Fatalf("rows after retiring a step, a row and a row's last step = %q, want %q", got, want)
	}
	if want := []plan.Retirement{{Row: "work/blocked", Reason: reason}, {Row: "dropped", Reason: reason}, {Row: "single/only", Reason: reason}}; !slices.Equal(after.Retired, want) {
		t.Fatalf("the plan records the retirements %v, want %v", after.Retired, want)
	}
	moved := held.Items[0]
	moved.Steps = []plan.Step{waiting}
	moved.Steps[0].DependsOn = []string{"work/open"}
	if rendered(t, after.Items[0]) != rendered(t, moved) || rendered(t, after.Items[1].Steps) != rendered(t, held.Items[1].Steps[1:]) {
		t.Fatalf("rows left after the retirements:\n%s", rendered(t, after.Items))
	}
	if item, step, ok := plan.Current(after); !ok || item.ID != "work" || step.ID != "open" {
		t.Fatalf("after the retirements the dispatch is %s/%s, want the step that carries the retired work", item.ID, step.ID)
	}
	if blocks := after.Decisions[0].Blocks; !slices.Equal(blocks, []string{"work/open"}) {
		t.Fatalf("after the retirements the decision blocks %v, want the step that carries the work it blocked, and none for work none carries", blocks)
	}
	requireNoCheckRan(t, root)

	refusing, written := editFixture(t, held)
	const usage = "plan -retire -reason <why> [-into <item-id>/<step-id>] <item-id>[/<step-id>]"
	requireRefused(t, refusing, written, usage, "-retire", "work/blocked")
	requireRefused(t, refusing, written, "not found", "-retire", "-reason", reason)
	requireRefused(t, refusing, written, `"absent"`, "-retire", "-reason", reason, "absent")
	requireRefused(t, refusing, written, `"absent"`, "-retire", "-reason", reason, "work/absent")
	requireRefused(t, refusing, written, `"absent"`, "-retire", "-reason", reason, "single/absent")
	requireRefused(t, refusing, written, "not found", "-retire", "-reason", reason, "work/")
	requireRefused(t, refusing, written, "awaited by waits/do", "-retire", "-reason", reason, "work/blocked")
	requireRefused(t, refusing, written, "awaited by waits/do", "-retire", "-reason", reason, "-into", "dropped/do", "dropped")
	requireRefused(t, refusing, written, "awaited by waits/do", "-retire", "-reason", reason, "-into", "absent/do", "work/blocked")
	requireRefused(t, refusing, written, "awaited by decision scope", "-retire", "-reason", reason, "dropped/later")
	requireOffered(t, refusing, "-retire", "-retire -reason <why> <item-id>[/<step-id>]",
		"A landing completes an open step by its check and records it in a Landed-Row trailer; a retirement runs no check, and the plan records it with its reason until the next landing's message says it")
}

// TestAStepsFilesAreSet holds plan -setfiles to correcting an open step's file list before its work begins: on
// 2026-11-08 four steps of the image-video campaign were refused at their landing for a file their list left out and
// re-filed, each by a step added and the old one retired, because no tool changed a step's files. It replaces the
// step's files, saying the old list ("none" where the step was open) and the new, and leaves its reasoning and every
// other step and row as they were: the next landing's message says the change (plan-tool-friction: a note of it in the
// reasoning grew past the reasoning's bound, and the lead re-filed steps to widen them). It refuses a step the row
// lacks, a row with no step named and an empty list.
func TestAStepsFilesAreSet(t *testing.T) {
	t.Parallel()
	narrow := openStep("narrow")
	narrow.Files, narrow.Rationale = []string{"cmd/a"}, "Why it exists.\n\nServes: setup-steps."
	open := openStep("open")
	open.Rationale = "Starts open."
	held := plan.Plan{Items: []plan.Item{{ID: "row", Title: "Row", Steps: []plan.Step{narrow, open}}}}
	root, _ := editFixture(t, held)
	output, err := planCommand(t, root, "-setfiles", "-files", "cmd/a, internal/b,internal/c", "row", "narrow")
	if err != nil || !strings.HasPrefix(output, "row/narrow: files set from cmd/a to cmd/a, internal/b, internal/c; next: ") {
		t.Fatalf("plan -setfiles: %v\n%s", err, output)
	}
	if output := testcheck.Must(planCommand(t, root, "-setfiles", "-files", "internal/c", "row", "open"))(t); !strings.Contains(output, "row/open: files set from none to internal/c;") {
		t.Fatalf("plan -setfiles of an open step: %q; want none to internal/c", output)
	}
	steps := editedPlan(t, root).Items[0].Steps
	if !slices.Equal(steps[0].Files, []string{"cmd/a", "internal/b", "internal/c"}) || steps[0].Rationale != narrow.Rationale ||
		!slices.Equal(steps[1].Files, []string{"internal/c"}) || steps[1].Rationale != open.Rationale {
		t.Fatalf("the steps read %+v; want their files set and their reasoning as it was", steps)
	}
	requireNoCheckRan(t, root)
	refusing, written := editFixture(t, held)
	const usage = "plan -setfiles -files <a,b> <item-id> <step-id>"
	requireRefused(t, refusing, written, usage, "-setfiles", "-files", "cmd/plan", "row")
	requireRefused(t, refusing, written, usage, "-setfiles", "-files", " , ", "row", "narrow")
	requireRefused(t, refusing, written, "not found", "-setfiles", "-files", "cmd/plan", "row", "absent")
}
