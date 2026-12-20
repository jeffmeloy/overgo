package main

import (
	"bytes"
	"context"
	"io"
	"maps"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// runArgsIn invokes validate with private roots bound directly so tests stay
// parallel without mutating process-global OVERGO_DATA_ROOT.
func runArgsIn(ctx context.Context, roots dataroot.Roots, args []string, output io.Writer) error {
	return runArgs(ctx, args, func() (dataroot.Roots, error) { return roots, nil }, output)
}

// TestScorecardRowsEveryServableModel holds the scorecard to its contract on
// a fixture store: every activation is a row, a cell the store's records
// measure shows its value, and every cell no record measures renders as a
// dash and is listed with its reason.
func TestScorecardRowsEveryServableModel(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots := scorecardFixture(t)
	var output bytes.Buffer
	if err := runArgsIn(ctx, roots, []string{"-scorecard"}, &output); err == nil || !strings.Contains(err.Error(), "no published scorecard") {
		t.Fatalf("scorecard without a published record = %v, want failure naming no published scorecard", err)
	}
	text := output.String()
	rows := map[string][]string{}
	for line := range strings.Lines(text) {
		cells := strings.Split(strings.Trim(strings.TrimSpace(line), "|"), "|")
		for index := range cells {
			cells[index] = strings.TrimSpace(cells[index])
		}
		if len(cells) == 2+len(scorecardHeadings) && (cells[1] == string(recipe.TaskForecast) || cells[1] == string(recipe.TaskImageGen)) {
			rows[cells[1]] = cells
		}
	}
	forecastRow, imageRow := rows[string(recipe.TaskForecast)], rows[string(recipe.TaskImageGen)]
	if forecastRow == nil || imageRow == nil {
		t.Fatalf("scorecard lacks an activation row:\n%s", text)
	}
	// Columns: model, task, first output, throughput, quality, failures,
	// load, peak memory, setup steps.
	if got := forecastRow[2]; got != "25 ms" {
		t.Errorf("first output = %q, want 25 ms, midway between its two successes' samples of 30 and 20 ms", got)
	}
	if got := forecastRow[5]; got != "20% (1 failed and 1 cancelled of the newest 5 attempts)" {
		t.Errorf("failures = %q, want the newest attempts of the active recipe alone", got)
	}
	for _, row := range [][]string{forecastRow, imageRow} {
		if got := row[8]; got != "3" {
			t.Errorf("%s setup steps = %q, want candidate, validated, active", row[1], got)
		}
	}
	if dashes := strings.Count(strings.Join(imageRow[2:], "|"), "—"); dashes != len(scorecardHeadings)-3 || imageRow[3] != "n/a" || imageRow[4] != "n/a" {
		t.Errorf("an image model never served shows %d dashes, want every cell but setup steps, its throughput, which does not apply, and its held-out quality, whose evaluation is only proposed: %v", dashes, imageRow)
	}
	for _, row := range [][]string{forecastRow, imageRow} {
		for index, metric := range []string{"First output", "Throughput", "Held-out quality", "Failures", "Load", "Peak memory", "Setup steps"} {
			if row[2+index] != "—" {
				continue
			}
			if !strings.Contains(text, "- "+row[0]+" "+row[1]+", "+metric+": ") {
				t.Errorf("the dash under %s for %s %s has no listed reason:\n%s", metric, row[0], row[1], text)
			}
		}
	}
}

// TestScorecardHasNoUnexplainedCell holds every published scorecard cell to
// a measurement or a stated reason: the fixture store's scorecard publishes
// with each cell naming the record that measured it or why none does, and a
// record with a cell that does neither is refused on publish and on read,
// so the loop never judges or proposes work from it.
func TestScorecardHasNoUnexplainedCell(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish"}, &output))
	records := scorecard.Directory(roots.Store)
	history, err := scorecard.OpenHistory(t.Context(), roots.Store)
	published := history.Records()
	if err != nil || len(published) != 1 || len(published[0].Rows) == 0 {
		t.Fatalf("published records = %+v, %v; want the fixture's one scorecard", published, err)
	}
	for _, row := range published[0].Rows {
		for _, column := range metric.Columns {
			if cell := row.Cells[column]; !cell.Source.Valid() && cell.Reason == "" {
				t.Fatalf("%s %s, %s is published with neither a measuring record nor a reason: %+v", row.Name, row.Task, column, cell)
			}
		}
	}
	later := time.Now().Add(time.Hour)
	for name, unexplain := range map[string]func(scorecard.Row){
		"a missing cell":             func(row scorecard.Row) { delete(row.Cells, metric.Load) },
		"a value without its record": func(row scorecard.Row) { row.Cells[metric.Load] = scorecard.Cell{Value: 1, Unit: "ms"} },
	} {
		record := published[0]
		record.Rows = slices.Clone(record.Rows)
		record.Rows[0].Cells = maps.Clone(record.Rows[0].Cells)
		unexplain(record.Rows[0])
		if _, err := scorecard.Publish(records, later, record); err == nil {
			t.Fatalf("a record with %s published", name)
		}
		testcheck.NoError(t, jsonfile.Write(filepath.Join(records, "scorecard-unexplained.json"), record, 0o644))
		if _, err := scorecard.OpenHistory(t.Context(), roots.Store); err == nil {
			t.Fatalf("a record with %s was read as one to judge", name)
		}
	}
}

// TestProposedGapVerifierReadsTheStore holds a proposed row's verifier to
// the scorecard the store holds now: a gap the store still shows fails it
// with the rows that fall short, and a gap its records close passes.
func TestProposedGapVerifierReadsTheStore(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	var output bytes.Buffer
	err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", "scorecard-unmeasured-image-gen"}, &output)
	if err == nil || !strings.Contains(err.Error(), "no benchmark time to first token") {
		t.Fatalf("an image model never served passes its first-output verifier: %v", err)
	}
	// A task's gap lists each unmeasured cell: the first output the serving
	// attempts measure leaves it, while the task's other cells keep it open.
	err = runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", "scorecard-unmeasured-forecast"}, &output)
	if err == nil || strings.Contains(err.Error(), "first-output") {
		t.Fatalf("the forecast gap still lists the first output the serving attempts measure: %v", err)
	}
	if err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", "scorecard-failing-forecast"}, &output); err == nil {
		t.Fatal("a failed forecast attempt passes the failing-attempts verifier")
	}
}

// TestOpenGapRefusesAKeyThatNamesNoGap holds a verifier's closed to a key
// that could open: a task without its kind, a kind without a task and a task
// the catalog lacks read as errors, not as gaps closed, while a well-formed
// key whose gap is absent still passes.
func TestOpenGapRefusesAKeyThatNamesNoGap(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	for _, key := range []string{"projection", "scorecard-unmeasured", "scorecard-unmeasured-", "scorecard-unmeasured-nonsense", "scorecard-unmeasure-forecast", "unmeasured-forecast"} {
		var output bytes.Buffer
		err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", key}, &output)
		if err == nil || !strings.Contains(err.Error(), "names no gap") || strings.Contains(output.String(), "closed") {
			t.Fatalf("the key %q was not refused: %v %q", key, err, output.String())
		}
	}
	var output bytes.Buffer
	if err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", "scorecard-failing-image-gen"}, &output); err != nil || !strings.Contains(output.String(), "is closed") {
		t.Fatalf("a well-formed key whose gap is absent did not read closed: %v %q", err, output.String())
	}
}

// TestAReferenceGapOfAnotherMachineIsNotJudgedHere keeps the original Wan gap open wherever it cannot be judged.
// The fixture has no Wan reading, even on a machine with its own ComfyUI reference.
func TestAReferenceGapOfAnotherMachineIsNotJudgedHere(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	here := testcheck.Must(runrecord.ThisMachine())(t)
	const filedOnLinux = "scorecard-reference-c4f1fd8d622d53db"
	var output bytes.Buffer
	err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", filedOnLinux}, &output)
	if err == nil || !strings.Contains(err.Error(), "is not judged here") || strings.Contains(output.String(), "closed") {
		t.Fatalf("the verifier of %s on %s = (%v, %q), want it refused as not judged here", filedOnLinux, here, err, output.String())
	}
	output.Reset()
	if err := runArgsIn(t.Context(), roots, []string{"-scorecard"}, &output); err == nil || !strings.Contains(err.Error(), "no published scorecard") {
		t.Fatalf("scorecard without a published record = %v, want failure naming no published scorecard", err)
	}
	notice := "- Wan2.1-T2V-1.3B video-gen: no reference stands on " + here.String()
	missing := strings.Contains((scorecard.Record{Machine: here, MachineIdentity: plan.MachineIdentity()}).WorkflowReferenceNotes(), notice)
	if strings.Contains(output.String(), notice) != missing || strings.Contains(err.Error(), notice) != missing {
		t.Fatalf("scorecard and gap verifier must report a missing reference only where none stands on %s: %v\n%s", here, err, output.String())
	}
	if !missing && !strings.Contains(err.Error(), "no measured") {
		t.Fatalf("the verifier did not explain the missing Wan measurement on %s: %v", here, err)
	}
}

// scorecardFixture publishes a store, in a directory of its own, whose
// scorecard has a served forecast model and an image model nobody served.
// Served attempts give the forecast model its time to first output (the
// median of skewed prefill samples, not their mean or newest) and its
// failure rate; a cancelled attempt and an attempt under a retired recipe
// move neither.
func scorecardFixture(t *testing.T) dataroot.Roots {
	t.Helper()
	ctx := t.Context()
	roots := dataroot.ForBase(t.TempDir())
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	forecastModel := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
	imageModel := testutil.ArtifactID(t, artifact.KindModel, "scorecard-image")
	retired := testutil.ArtifactID(t, artifact.KindRecipe, "scorecard-retired-recipe")
	// The attempts are this machine's, which alone a scorecard reads (linux-baseline/one-environment).
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	if _, err := artifact.Publish(ctx, store, testcheck.Must(environment.Batch("scorecard/environment"))(t)); err != nil {
		t.Fatal(err)
	}
	for _, id := range []artifact.ID{forecastModel, imageModel, retired} {
		testutil.PublishArtifact(t, store, id)
	}
	forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, forecastModel))(t)
	image := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorImagePrepare, imageModel, artifact.ID{}))(t)
	for key, definition := range map[string]recipe.Definition{"fixture/forecast": forecast, "fixture/image": image} {
		testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, key, definition))
	}
	for index, attempt := range []struct {
		recipe  artifact.ID
		outcome runrecord.Outcome
		failure string
		prefill time.Duration
	}{
		{forecast.ID, runrecord.OutcomeSucceeded, "", 10 * time.Millisecond},
		{forecast.ID, runrecord.OutcomeSucceeded, "", 900 * time.Millisecond},
		{forecast.ID, runrecord.OutcomeSucceeded, "", 30 * time.Millisecond},
		{forecast.ID, runrecord.OutcomeSucceeded, "", 20 * time.Millisecond},
		{forecast.ID, runrecord.OutcomeFailed, "device-lost", 0},
		{forecast.ID, runrecord.OutcomeCancelled, "", 5 * time.Second},
		{retired, runrecord.OutcomeFailed, "device-lost", 0},
		{retired, runrecord.OutcomeFailed, "device-lost", 0},
	} {
		observation := runrecord.ServingObservation{
			Version: artifact.InitialDocumentVersion, Model: forecastModel, Recipe: attempt.recipe, Environment: environment.ID,
			Task: recipe.TaskForecast, Outcome: attempt.outcome, Failure: attempt.failure,
			StartedUnixNS: time.Unix(int64(index+1), 0).UnixNano(), MeasuredNS: uint64(10 * time.Second),
		}
		if attempt.prefill != 0 {
			observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(attempt.prefill)}}
		}
		if _, err := runrecord.PublishServingObservation(ctx, store, observation); err != nil {
			t.Fatal(err)
		}
	}
	testcheck.NoError(t, store.Close())
	return roots
}

// TestTheGapVerifierRefusesWhatNoCellCarries holds the verifier of a proposed row to what it
// reads: a key that names no gap the scorecard can propose fails (it would read as closed for
// ever), and so does the key of a decline that no cell of the scorecard the store holds carries,
// whatever target the row names, rather than reading as restored.
func TestTheGapVerifierRefusesWhatNoCellCarries(t *testing.T) {
	t.Parallel()
	roots := scorecardFixture(t)
	const absent = "scorecard-regressed-0123456789abcdef"
	for name, test := range map[string]struct {
		arguments []string
		want      string
	}{
		"an unknown key":               {[]string{"-gap", "scorecard-nonsense"}, "names no gap"},
		"a decline no cell carries":    {[]string{"-gap", absent, "-target", "5"}, "no measured cell carries its key"},
		"the old unknown row's key":    {[]string{"-gap", "scorecard-unknown-inference"}, "names no gap"},
		"a malformed decline's key":    {[]string{"-gap", "scorecard-regressed-inference", "-target", "5"}, "names no gap"},
		"a decline with no target":     {[]string{"-gap", absent}, "is closed"},
		"a decline with a zero target": {[]string{"-gap", absent, "-target", "0"}, "no measured cell carries its key"},
	} {
		var output bytes.Buffer
		err := runArgsIn(t.Context(), roots, append([]string{"-scorecard"}, test.arguments...), &output)
		if test.want == "is closed" {
			// With no target the key is read as a gap of the live scorecard, which no cell opens.
			if err != nil || !strings.Contains(output.String(), test.want) {
				t.Errorf("%s: = (%v, %q), want it closed", name, err, output.String())
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: err = %v, want it to say %q", name, err, test.want)
		}
	}
}

// TestScorecardFailsWhileMeasuredSurfaceMoved holds validate -scorecard to prove publication
// for what a cycle measures at -root: it fails while no scorecard is published or after a
// commit touches the measured surface, passes after -scorecard -publish and across commits
// outside the surface, and prints the scorecard table in every case (SQA-632).
// runTestGit runs git in dir and returns its trimmed combined output.
func runTestGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	command := exec.Command("git", append([]string{"-C", dir}, args...)...)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, output)
	}
	return strings.TrimSpace(string(output))
}

func TestScorecardFailsWhileMeasuredSurfaceMoved(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	repo := t.TempDir()
	git := func(args ...string) string { return runTestGit(t, repo, args...) }
	git("init", "-q", "-b", "master")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range []string{"cmd/evaluate", "cmd/train", "cmd/longform", "cmd/recipe", "cmd/server", "cmd/validate"} {
		testcheck.WriteTextFile(t, repo, command+"/main.go", "package main\n\nfunc main() {}\n")
	}
	git("add", "-A")
	git("commit", "-q", "-m", "initial surface")
	initial := git("rev-parse", "HEAD")

	roots := scorecardFixture(t)
	recordServingAt := func(commit string, when time.Time) {
		t.Helper()
		store := testcheck.Must(overgodb.Open(roots.Store))(t)
		forecastModel := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
		environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
		forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, forecastModel))(t)
		if _, err := runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
			Version: artifact.InitialDocumentVersion, Model: forecastModel, Recipe: forecast.ID, Environment: environment.ID,
			Task: recipe.TaskForecast, Outcome: runrecord.OutcomeSucceeded, CodeCommit: commit,
			StartedUnixNS: when.UnixNano(), MeasuredNS: uint64(10 * time.Second),
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(20 * time.Millisecond)}},
		}); err != nil {
			t.Fatal(err)
		}
		testcheck.NoError(t, store.Close())
	}
	recordServingAt(initial, time.Unix(100, 0))
	var out bytes.Buffer
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out); err == nil || !strings.Contains(err.Error(), "no published scorecard") {
		t.Fatalf("unpublished scorecard = %v, want no published scorecard error", err)
	}
	if !strings.Contains(out.String(), "| Model |") {
		t.Fatalf("unpublished scorecard did not print table:\n%s", out.String())
	}

	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &out))
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out))

	// A commit outside the measured surface keeps the published scorecard current.
	testcheck.WriteTextFile(t, repo, "docs/plan.json", "{}\n")
	git("add", "-A")
	git("commit", "-q", "-m", "plan update")
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out))

	// A commit touching a command the cycle measures fails -scorecard until republished.
	testcheck.WriteTextFile(t, repo, "cmd/validate/main.go", "package main\n\n// moved\nfunc main() {}\n")
	git("add", "-A")
	git("commit", "-q", "-m", "move validate surface")
	out.Reset()
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out); err == nil || !strings.Contains(err.Error(), "what a cycle measures moved in 1 commit") {
		t.Fatalf("stale scorecard after surface move = %v, want moved-surface error", err)
	}
	if !strings.Contains(out.String(), "| Model |") {
		t.Fatalf("stale scorecard did not print table:\n%s", out.String())
	}

	// Republishing without a fresh serving measurement still fails because the carried reading predates the surface move (SQA-645).
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &out))
	out.Reset()
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out); err == nil || !strings.Contains(err.Error(), "what a cycle measures moved in 1 commit") {
		t.Fatalf("republished scorecard carrying pre-move reading = %v, want moved-surface error", err)
	}

	// Recording a fresh serving measurement at HEAD and republishing clears the surface check.
	recordServingAt(git("rev-parse", "HEAD"), time.Unix(200, 0))

	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &out))
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out))
}

// TestOpenGapRefusesIncompatibleRestoration holds a decline's verifier (-scorecard -gap <key> -target <value>) to the
// reading that set its target and the conditions it was read under (SQA-813). The fixture's forecast first output is
// published as five readings near twice the store's own and then four times it, a decline whose target is above the
// store's reading. Where the published readings were taken under the store's environment, the store's reading closes the
// decline; where they were taken under another environment, the same faster reading leaves it open and says the
// environments differ: nothing that set the target was read where the store's reading was.
func TestOpenGapRefusesIncompatibleRestoration(t *testing.T) {
	t.Parallel()
	elsewhere := testutil.ArtifactID(t, artifact.KindEvidence, "restoration-elsewhere")
	for name, test := range map[string]struct {
		elsewhere bool
		open      string
	}{
		"the readings that set the target were the store's environment's": {},
		"they were another environment's":                                 {true, "measured under environment"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			roots := scorecardFixture(t)
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish"}, &output))
			directory := scorecard.Directory(roots.Store)
			own := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t).Records()[0]
			at := slices.IndexFunc(own.Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
			if at < 0 || !own.Rows[at].Cells[metric.FirstOutput].Measured() {
				t.Fatalf("the store's scorecard has no measured forecast first output: %+v", own.Rows)
			}
			now := own.Rows[at].Cells[metric.FirstOutput].Value
			published, _ := own.Published()
			// Five readings an hour apart before the store's own record, each of the one attempt the store's names and so each
			// of its own value, and the decline an hour after it.
			for index, scale := range []float64{2, 2.04, 2.02, 2.06, 2.08, 4} {
				read := own
				read.Rows = slices.Clone(read.Rows)
				read.Rows[at].Cells = maps.Clone(read.Rows[at].Cells)
				cell := read.Rows[at].Cells[metric.FirstOutput]
				cell.Value = scale * now
				if test.elsewhere {
					cell.Environment = elsewhere
				}
				read.Rows[at].Cells[metric.FirstOutput] = cell
				when := published.Add(time.Duration(index-5) * time.Hour)
				if scale == 4 {
					when = published.Add(time.Hour)
				}
				testcheck.Must(scorecard.Publish(directory, when, read))(t)
			}
			history := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t)
			newest, _ := history.Newest()
			gaps := slices.DeleteFunc(newest.Gaps(scorecard.Reference(history)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
			if len(gaps) != 1 || gaps[0].Target <= now {
				t.Fatalf("four times the store's reading after five near twice it filed %+v, want one decline with a target above the store's %g", gaps, now)
			}
			output.Reset()
			err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", gaps[0].Key, "-target", strconv.FormatFloat(gaps[0].Target, 'g', -1, 64)}, &output)
			switch {
			case test.open == "" && (err != nil || !strings.Contains(output.String(), gaps[0].Key+" is closed")):
				t.Errorf("the store's %g against the target %g set under its environment = (%v, %q), want it closed", now, gaps[0].Target, err, output.String())
			case test.open != "" && (err == nil || !strings.Contains(err.Error(), gaps[0].Key+" is open") || !strings.Contains(err.Error(), test.open)):
				t.Errorf("the store's %g against the target %g set under another environment = (%v, %q), want it open saying %q", now, gaps[0].Target, err, output.String(), test.open)
			}
			if test.open != "" {
				return
			}
			// The row the loop files binds the target to the record it was filed from (-filed): bound to it as published, the
			// gap closes; bound to other bytes of that record, it stays open, whatever the store's reading.
			for filing, open := range map[string]string{newest.Name + "@" + newest.Digest: "", newest.Name + "@" + strings.Repeat("0", len(newest.Digest)): "is published as sha256 " + newest.Digest} {
				output.Reset()
				err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", gaps[0].Key, "-target", strconv.FormatFloat(gaps[0].Target, 'g', -1, 64), "-filed", filing}, &output)
				if open == "" && err != nil || open != "" && (err == nil || !strings.Contains(err.Error(), open)) {
					t.Errorf("the store's %g against the target %g filed by %s = (%v, %q), want it open saying %q, or closed where that is empty", now, gaps[0].Target, filing, err, output.String(), open)
				}
			}
		})
	}
}
