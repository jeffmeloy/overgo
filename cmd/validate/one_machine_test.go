package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPublishedScorecardHoldsOneEnvironment holds linux-baseline/one-environment end to end: a published scorecard
// holds the readings of the machine that published it and none of another's, and names that machine.
// scorecard-20261204T142017Z carried 57 cells measured on Windows beside 176 taken on Linux, so a Linux regression could
// hide behind a Windows number. Here the fixture's forecast attempts were taken on this machine, and newer, faster ones,
// one failing, on another: the record published reads this machine's 20 ms and its failure share, every serving cell
// names an environment of this machine, and the record names it.
func TestAPublishedScorecardHoldsOneEnvironment(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	repo := t.TempDir()
	git := func(args ...string) string { return runTestGit(t, repo, args...) }
	git("init", "-q", "-b", "master")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	git("add", "-A")
	git("commit", "-q", "-m", "fixture")

	roots := scorecardFixture(t)
	here := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	elsewhere := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Version: artifact.InitialDocumentVersion, Host: here.Host + "-elsewhere", OS: "windows", Arch: here.Arch, Device: "host", Backend: "go", Driver: "process",
	}))(t)
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	if _, err := artifact.Publish(ctx, store, testcheck.Must(elsewhere.Batch("one-machine/elsewhere"))(t)); err != nil {
		t.Fatal(err)
	}
	forecastModel := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
	forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, forecastModel))(t)
	for index, outcome := range []runrecord.Outcome{runrecord.OutcomeSucceeded, runrecord.OutcomeFailed, runrecord.OutcomeSucceeded} {
		observation := runrecord.ServingObservation{
			Version: artifact.InitialDocumentVersion, Model: forecastModel, Recipe: forecast.ID, Environment: elsewhere.ID,
			Task: recipe.TaskForecast, Outcome: outcome, StartedUnixNS: time.Unix(int64(100+index), 0).UnixNano(), MeasuredNS: uint64(time.Second),
		}
		if outcome == runrecord.OutcomeFailed {
			observation.Failure = "device-lost"
		} else {
			observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(time.Millisecond)}}
		}
		if _, err := runrecord.PublishServingObservation(ctx, store, observation); err != nil {
			t.Fatal(err)
		}
	}
	testcheck.NoError(t, store.Close())

	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
	directory := scorecard.Directory(roots.Store)
	published := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()
	if len(published) != 1 {
		t.Fatalf("published %d records, want one", len(published))
	}
	var forecastRow *scorecard.Row
	for index, row := range published[0].Rows {
		if row.Task == recipe.TaskForecast {
			forecastRow = &published[0].Rows[index]
		}
		for column, cell := range row.Cells {
			if cell.Contract.Origin == "serving" && cell.Environment == elsewhere.ID {
				t.Errorf("%s %s: %s reads %v measured on another machine, under %s", row.Name, row.Task, column, cell.Value, cell.Environment)
			}
		}
	}
	if forecastRow == nil {
		t.Fatalf("the published record has no forecast row:\n%s", output.String())
	}
	if first := forecastRow.Cells[metric.FirstOutput]; first.Value != 25 || first.Environment != here.ID {
		t.Errorf("first output = %v under %s, want the 25 ms midway between this machine's attempts of 30 and 20 ms under %s, not the 1 ms taken on another machine", first.Value, first.Environment, here.ID)
	}
	if failures := forecastRow.Cells[metric.Failures]; failures.Attempts != 5 {
		t.Errorf("failure share counts %d attempts, want this machine's 5 and none of the other's", failures.Attempts)
	}
	// The record names the machine its readings were taken on, read from its file as a reader of the record would.
	var named struct {
		Machine map[string]string `json:"machine"`
	}
	entries := testcheck.Must(os.ReadDir(directory))(t)
	if len(entries) != 1 {
		t.Fatalf("records directory holds %d files, want one", len(entries))
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(directory, entries[0].Name())))(t), &named))
	if want := map[string]string{"host": here.Host, "os": here.OS, "arch": here.Arch}; named.Machine["host"] != want["host"] || named.Machine["os"] != want["os"] || named.Machine["arch"] != want["arch"] {
		t.Errorf("the record names machine %v, want %v", named.Machine, want)
	}

	// An attempt of this machine's driver before, the newest the store holds: the cell read from it names that driver, and
	// no other, whatever this machine runs now (SQA-933).
	const before = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.78.08  Release Build"
	earlier := here
	earlier.Libraries = devicelibraries.Libraries{Driver: before, CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{devicelibraries.Numeric(130800, 8, 9, 114)}}
	earlier = testcheck.Must(runrecord.NewEnvironment(earlier))(t)
	store = testcheck.Must(overgodb.Open(roots.Store))(t)
	testcheck.Must(artifact.Publish(ctx, store, testcheck.Must(earlier.Batch("one-machine/earlier"))(t)))(t)
	testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Model: forecastModel, Recipe: forecast.ID, Environment: earlier.ID, Task: recipe.TaskForecast,
		Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Unix(200, 0).UnixNano(), MeasuredNS: uint64(time.Second),
		Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(time.Millisecond)}}}))(t)
	live := testcheck.Must(scorecard.Build(ctx, store))(t)
	testcheck.NoError(t, store.Close())
	for _, row := range live.Rows {
		if first := row.Cells[metric.FirstOutput]; row.Task == recipe.TaskForecast && (first.Environment != earlier.ID || first.Driver != before) {
			t.Errorf("the newest attempt ran under %q, and its cell names the driver %q of %s; want the attempt's own", before, first.Driver, first.Environment)
		}
	}
}
