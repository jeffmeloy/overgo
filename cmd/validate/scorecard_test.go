package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/scorecard/publication"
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
		if len(cells) == 3+len(scorecardHeadings) && (cells[1] == string(recipe.TaskForecast) || cells[1] == string(recipe.TaskImageGen)) {
			rows[cells[1]] = cells
		}
	}
	forecastRow, imageRow := rows[string(recipe.TaskForecast)], rows[string(recipe.TaskImageGen)]
	if forecastRow == nil || imageRow == nil {
		t.Fatalf("scorecard lacks an activation row:\n%s", text)
	}
	// Columns: model, task, first output, throughput, quality, failures,
	// load, peak device memory, setup steps, peak host memory.
	if !strings.Contains(text, "| Peak device memory | Setup steps | Peak host memory |") ||
		!strings.Contains(forecastRow[9], "GiB (prior ") || imageRow[9] != "unknown" {
		t.Errorf("expected separate host readings with only the forecast measured:\n%s", text)
	}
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
	t.Run("a named timing on a proof measures only its own request", func(t *testing.T) {
		t.Parallel()
		decline := missedForecast(t, devicelibraries.Libraries{})
		_, cell, _ := decline.measured(t)
		records := testcheck.Must(scorecard.OpenHistory(t.Context(), decline.roots.Store))(t).Records()
		selected := Plan{Run: []Selected{servingCells(t, "unrelated")("unrelated"), {ModelValidation: cell}}}
		scoped := testcheck.Must(selectBaseline(selected, records, []string{decline.key, decline.key}, decline.roots.Store))(t)
		if len(scoped.Run) != 1 || len(scoped.commands) != 1 || scoped.Run[0].Validation != "specialized-proof" || pendingMeasurement(scoped.Run[0]).required != 1 {
			t.Fatalf("wanted one targeted forecast, got %+v", scoped)
		}
		if _, err := selectBaseline(selected, records, []string{"unknown"}, decline.roots.Store); err == nil {
			t.Fatal("an unresolved comparison selected historical work")
		}
		now := records[len(records)-1]
		verify := "go run ./cmd/validate -scorecard -gap " + decline.key + " -target " + decline.target
		testcheck.WriteTextFile(t, decline.repo, plan.Path, `{"items":[{"steps":[{"verify":"`+verify+`"}]}]}`)
		testcheck.NoError(t, markTimingTargets(decline.repo, &now, selected.Run))
		if selected.Run[0].targeted || !selected.Run[1].targeted {
			t.Fatal("the current acquisition must protect the same forecast timing alone")
		}
		published, _ := now.Published()
		selected.Run[1].targeted = false
		testcheck.WriteTextFile(t, decline.repo, plan.Path, `{"items":[{"steps":[{"verify":"`+verify+` -filed `+publication.Name(published.Add(time.Hour))+`@later"}]}]}`)
		testcheck.NoError(t, markTimingTargets(decline.repo, &now, selected.Run))
		if selected.Run[1].targeted {
			t.Fatal("a target a later publication filed marks a cell of the cycle that compared with this record, which chose its cells before it")
		}
		rows := baselineRows(now, []string{choiceOf(cell.Model, cell.Kind, false)})
		if len(rows) != 1 || rows[0].Model != cell.Model || rows[0].Cells[metric.FirstOutput].Value != 200 || rows[0].Cells[metric.Quality].Measured() {
			t.Fatalf("historical publication attributed an unrelated result: %+v", rows)
		}
	})
	t.Run("each quality gap checks its evaluation without requiring a serving attempt", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		roots, repo := measuredFixture(t)
		store := testcheck.Must(overgodb.Open(roots.Store))(t)
		defer store.Close()
		head := runTestGit(t, repo, "rev-parse", "HEAD")
		host := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
		reading := scorecard.Cell{CodeCommit: head, Environment: host.ID, Value: 0.5, Direction: runrecord.DirectionMaximize,
			Contract: scorecard.Contract{Origin: "evaluation", Metric: "accuracy", Suite: "frame-description-matching",
				Comparison: testutil.ArtifactID(t, artifact.KindProfile, "matched questions")}}
		row := scorecard.Row{Name: "fixture", Task: recipe.TaskVQA, Model: testutil.ArtifactID(t, artifact.KindModel, "picture reader"), Cells: map[metric.Name]scorecard.Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = scorecard.Cell{Reason: "outside this reading", NotApplicable: true}
		}
		record := scorecard.Record{Rows: []scorecard.Row{row}}
		const unscored = "scorecard-unscored-vqa"
		check := func(key, why string) {
			t.Helper()
			row.Cells[metric.Quality] = reading
			answers := record.Answers(key)
			if len(answers) != 1 || answers[0].Column != metric.Quality {
				t.Fatalf("%s answered by %d cells, want its one evaluation", key, len(answers))
			}
			err := readHere(ctx, store, repo, roots.Store, key, answers)
			if why == "" && err != nil || why != "" && (err == nil || !strings.Contains(err.Error(), why)) {
				t.Fatalf("%s got %v, want %q", key, err, why)
			}
		}
		check(unscored, "")
		reading.Environment = artifact.ID{}
		check(unscored, "environment")
		reading.Environment = host.ID
		reading.CodeCommit = commitTestFile(t, repo, "cmd/train/main.go", "package main\nfunc main() { println(2) }\n")
		check(unscored, "")
		head = commitTestFile(t, repo, "cmd/evaluate/main.go", "package main\nfunc main() { println(3) }\n")
		check(unscored, "cmd/evaluate/main.go")
		reading.CodeCommit = head
		for _, driver := range []string{"earlier driver", devicelibraries.DriverReport()} {
			if driver == "" {
				continue
			}
			card := devicelibraries.Card{Driver: driver, CUDA: 13040, Major: 8, Minor: 9, Processors: 128}
			device := testcheck.Must(host.On(card.Libraries(130400)))(t)
			testcheck.Must(artifact.Publish(ctx, store, testcheck.Must(device.Batch("fixture/"+device.ID.DigestHex()))(t)))(t)
			reading.Environment, reading.Driver = device.ID, driver
			want := ""
			if driver == "earlier driver" {
				want = "driver"
			}
			check(unscored, want)
			check("scorecard-unmeasured-vqa", want)
			then := row
			then.Cells = maps.Clone(row.Cells)
			higher := reading
			higher.Value = 1
			then.Cells[metric.Quality] = higher
			gaps := slices.DeleteFunc(record.Gaps(&scorecard.Record{Rows: []scorecard.Row{then}}), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
			if len(gaps) != 1 {
				t.Fatalf("want one quality regression, got %v", gaps)
			}
			check(gaps[0].Key, want)
		}
		// A cycle benchmark also has a protocol and external reads. A
		// different protocol over the same suite cannot speak for it.
		row.Task = recipe.TaskInference
		reading.Contract.Suite, reading.Contract.Protocol = "fixture/pictures", "chat"
		reading.Environment, reading.Driver = host.ID, ""
		cell := ModelValidation{Model: row.Model, Kind: row.Task, Validation: "pictures", Protocol: "chat"}
		other := cell
		other.Protocol = "raw"
		cells := takenBy([]ModelValidation{other, cell}, scorecard.Answer{Row: row, Cell: reading, Column: metric.Quality})
		if len(cells) != 1 || cells[0].Protocol != cell.Protocol {
			t.Fatalf("the chat reading matched %v", cells)
		}
		credit := testcheck.Must(openCellCredit(filepath.Join(t.TempDir(), "credit"), roots.Store, codeOf("toolkit")))(t)
		tool := filepath.Join(t.TempDir(), "ffmpeg")
		testcheck.NoError(t, os.WriteFile(tool, []byte("original"), 0o700))
		// A stale benchmark for the same family cannot veto an independent manifest.
		set := testutil.ArtifactID(t, artifact.KindDataset, "pictures")
		recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "fixture model")
		report := testutil.ArtifactID(t, artifact.KindOutput, "fixture report")
		for _, id := range []artifact.ID{set, recipeID, report} {
			testutil.PublishArtifact(t, store, id)
		}
		run := testcheck.Must(runrecord.NewBoundRun(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{set}, []artifact.ID{report}, "", head, host.ID, 1, []runrecord.PhaseMetric{{Phase: runrecord.PhasePrefill, DurationNS: 1}}))(t)
		evaluation := testcheck.Must(runrecord.NewEvaluation(recipeID, run.ID, set, []runrecord.Metric{{Name: "accuracy", Value: 0.5, Direction: runrecord.DirectionMaximize}}))(t)
		batch := testcheck.Must(artifact.NewDocumentBatch("fixture/report", []artifact.Content{testcheck.Must(run.Content())(t), testcheck.Must(evaluation.Content())(t)}, slices.Concat(run.Lineage(), evaluation.Lineage()), nil))(t)
		testcheck.Must(store.Commit(ctx, batch))(t)
		reading.Source = evaluation.ID
		issued := testutil.ArtifactID(t, artifact.KindEvaluation, "another evaluation")
		credit.noted = &notes{files: []string{"runtime:" + tool}}
		testcheck.NoError(t, credit.record(cell, false, issued))
		checkInput := func(want string) {
			t.Helper()
			why := testcheck.Must(credit.servedHere(ctx, store, cells, reading))(t)
			if want == "" && why != "" || !strings.Contains(why, want) {
				t.Fatalf("evaluation inputs: got %q, want %q", why, want)
			}
		}
		checkInput("")
		testcheck.NoError(t, os.WriteFile(tool, []byte("replaced"), 0o700))
		checkInput("")
		// Only a result named by this run is held to these reads.
		end := credit.Cells[cellIdentity(cell)]
		end.Attempts = nil
		credit.Cells[cellIdentity(cell)] = end
		checkInput("")
		end.Attempts = []artifact.ID{issued, reading.Source}
		credit.Cells[cellIdentity(cell)] = end
		checkInput("ffmpeg")
	})
	t.Run("both the target and its answer used an earlier driver", func(t *testing.T) {
		t.Parallel()
		old := devicelibraries.Card{Driver: "earlier driver", CUDA: 13040, Major: 8, Minor: 9, Processors: 128}
		decline := missedForecast(t, old.Libraries(130400))
		decline.readAgain(t, decline.head)
		decline.judged(t, "driver")
	})
	if driver := devicelibraries.DriverReport(); driver != "" {
		t.Run("the same driver requires the measured attempts and machine", func(t *testing.T) {
			t.Parallel()
			card := devicelibraries.Card{Driver: driver, CUDA: 13040, Major: 8, Minor: 9, Processors: 128}
			decline := missedForecast(t, card.Libraries(130400))
			decline.readAgain(t, decline.head)
			credit, cell, reading := decline.measured(t)
			testcheck.NoError(t, credit.record(cell, false))
			decline.judged(t, "machine")
			id := cellIdentity(cell)
			end := credit.Cells[id]
			keep := func(attempts []artifact.ID) {
				t.Helper()
				kept := struct {
					cellEnd
					Attempts []artifact.ID `json:"attempts"`
				}{end, attempts}
				testcheck.NoError(t, jsonfile.Write(credit.path, map[string]any{"store": credit.Store, "cells": map[string]any{id: kept}}, cellCreditMode))
			}
			keep([]artifact.ID{reading.Source})
			decline.judged(t, "contributing attempt")
			attempts := reading.RepeatSources[:reading.RunRepeats]
			keep(attempts)
			commitTestFile(t, decline.repo, "cmd/train/main.go", "package main\n\nfunc main() { println(1) }\n")
			decline.judged(t, "")
			end.Inputs += " previous toolkit"
			keep(attempts)
			decline.judged(t, "machine")
		})
	}
	t.Run("an external runtime changes after an unrelated edit", func(t *testing.T) {
		t.Parallel()
		decline := missedForecast(t, devicelibraries.Libraries{})
		decline.readAgain(t, decline.head)
		tool := filepath.Join(t.TempDir(), "ffmpeg")
		testcheck.NoError(t, os.WriteFile(tool, []byte("#!/bin/sh\n"), 0o700))
		repo := decline.repo
		credit, cell, _ := decline.measured(t)
		credit.noted = &notes{files: []string{"runtime:" + tool}}
		testcheck.NoError(t, credit.record(cell, false))
		commitTestFile(t, repo, "cmd/train/main.go", "package main\n\nfunc main() { println(1) }\n")
		testcheck.NoError(t, os.WriteFile(tool+"-other", []byte("other"), 0o700))
		decline.judged(t, "")
		testcheck.NoError(t, os.WriteFile(tool, []byte("#!/bin/sh\nexit 1\n"), 0o700))
		decline.judged(t, "ffmpeg")
	})
	for name, test := range staleReadings {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			decline := missedForecast(t, devicelibraries.Libraries{})
			test.read(t, decline)
			decline.judged(t, test.open)
		})
	}
}

// declinedForecast is a forecast first output that HEAD misses: the store of a checkout, its earlier readings published
// near the 58.5 ms the key's target is set by, and read at 200 ms at the checkout's HEAD.
type declinedForecast struct {
	roots       dataroot.Roots
	repo        string
	base, head  string
	key, target string
	libraries   devicelibraries.Libraries
}

// staleReadings are the 20 ms readings a declined forecast gets after HEAD missed at 200 ms, each with a newer start, and
// what keeps the gap open after it, nothing where it closes (SQA-939). Asked without a target or with one, the gap is
// closed by a reading of the code the checkout holds alone: HEAD's own, or an ancestor's nothing since has moved.
var staleReadings = map[string]struct {
	read func(*testing.T, *declinedForecast)
	open string
}{
	"an old commit whose command changed since": {func(t *testing.T, decline *declinedForecast) {
		decline.readAgain(t, decline.base)
	}, "and since then cmd/recipe/main.go, which its command builds, changed"},
	"HEAD itself": {func(t *testing.T, decline *declinedForecast) {
		decline.readAgain(t, decline.head)
	}, ""},
	"an ancestor with nothing its command runs changed since": {func(t *testing.T, decline *declinedForecast) {
		commitTestFile(t, decline.repo, "cmd/train/main.go", "package main\n\n// other\nfunc main() {}\n")
		testcheck.WriteTextFile(t, decline.repo, "docs/notes.md", "other notes, not committed\n")
		decline.readAgain(t, decline.head)
	}, ""},
	"a commit HEAD does not descend from": {func(t *testing.T, decline *declinedForecast) {
		runTestGit(t, decline.repo, "checkout", "-q", "-b", "beside")
		beside := commitTestFile(t, decline.repo, "docs/notes.md", "notes beside\n")
		runTestGit(t, decline.repo, "checkout", "-q", "master")
		decline.readAgain(t, beside)
	}, "which is no commit the checkout's HEAD descends from"},
	"a commit nobody named": {func(t *testing.T, decline *declinedForecast) {
		decline.readAgain(t, "")
	}, "names no commit of the code it ran"},
	"HEAD with its command edited since, not committed": {func(t *testing.T, decline *declinedForecast) {
		decline.readAgain(t, decline.head)
		testcheck.WriteTextFile(t, decline.repo, "cmd/recipe/extra.go", "package main\n\nfunc extra() {}\n")
	}, "the checkout holds changes not committed: cmd/recipe/extra.go"},
	"HEAD with the model's directory gone": {func(t *testing.T, decline *declinedForecast) {
		decline.readAgain(t, decline.head)
		testcheck.NoError(t, os.RemoveAll(filepath.Join(decline.roots.Models, "forecast")))
	}, "no registered cell takes it now"},
}

// readAgain publishes a run's three attempts at commit, each of 20 ms and newer than HEAD's miss.
func (decline *declinedForecast) readAgain(t *testing.T, commit string) {
	t.Helper()
	for index := range 3 {
		recordForecastAt(t, decline.roots, commit, time.Unix(int64(300+index), 0), 20*time.Millisecond, decline.libraries)
	}
}

// missedForecast publishes five readings near 58.5 ms and HEAD's 200 ms, the decline they file, and holds its gap open.
func missedForecast(t *testing.T, libraries devicelibraries.Libraries) *declinedForecast {
	t.Helper()
	roots, repo := measuredFixture(t)
	decline := &declinedForecast{roots: roots, repo: repo, libraries: libraries, base: runTestGit(t, repo, "rev-parse", "HEAD")}
	decline.head = commitTestFile(t, repo, "cmd/recipe/main.go", "package main\n\n// slower\nfunc main() {}\n")
	recordForecastAt(t, roots, decline.head, time.Unix(200, 0), 200*time.Millisecond, libraries)
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
	missed := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t).Records()[0]
	at := slices.IndexFunc(missed.Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
	if at < 0 || missed.Rows[at].Cells[metric.FirstOutput].Value != 200 {
		t.Fatalf("HEAD's forecast first output does not read its 200 ms: %+v", missed.Rows)
	}
	published, _ := missed.Published()
	// Each of its own value: the readings name the one attempt of the store, and a repeat of one is no other reading.
	for index, value := range []float64{58.5, 58.6, 58.4, 58.7, 58.3} {
		earlier := missed
		earlier.Rows = slices.Clone(missed.Rows)
		earlier.Rows[at].Cells = maps.Clone(missed.Rows[at].Cells)
		cell := earlier.Rows[at].Cells[metric.FirstOutput]
		cell.Value = value
		earlier.Rows[at].Cells[metric.FirstOutput] = cell
		testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), published.Add(time.Duration(index-5)*time.Hour), earlier))(t)
	}
	history := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t)
	newest, _ := history.Newest()
	gaps := slices.DeleteFunc(newest.Gaps(scorecard.Reference(history)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
	if len(gaps) != 1 {
		t.Fatalf("200 ms after five readings near 58.5 ms filed %+v, want one decline", gaps)
	}
	decline.key, decline.target = gaps[0].Key, strconv.FormatFloat(gaps[0].Target, 'g', -1, 64)
	decline.judged(t, "200")
	return decline
}

// measured returns the run's credit writer, its bound command and the answer that command took.
func (decline *declinedForecast) measured(t *testing.T) (*cellCredit, ModelValidation, scorecard.Cell) {
	t.Helper()
	repo, roots := decline.repo, decline.roots
	ctx := t.Context()
	store := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
	current := testcheck.Must(scorecard.Build(ctx, store))(t)
	answer := current.Answers(decline.key)[0]
	cells := takenBy(testcheck.Must(registeredCells(ctx, store))(t), answer)
	testcheck.NoError(t, bindCells(ctx, repo, store, cells))
	testcheck.NoError(t, store.Close())
	trunk := testcheck.Must(processlock.RepositoryTrunkOf(ctx, repo))(t)
	path := testcheck.Must(processlock.CycleCredit.Place(trunk))(t)
	credit := testcheck.Must(cycleCellCredit(withRecords(ctx, runRecords{credit: path}), repo, roots.Store))(t)
	return credit, cells[0], answer.Cell
}

// judged holds both forms of the gap's verifier to one answer: open saying open, or closed where open is empty.
func (decline *declinedForecast) judged(t *testing.T, open string) {
	t.Helper()
	for _, target := range [][]string{nil, {"-target", decline.target}} {
		var output bytes.Buffer
		err := runArgsIn(t.Context(), decline.roots, append([]string{"-scorecard", "-root", decline.repo, "-gap", decline.key}, target...), &output)
		if open == "" && (err != nil || !strings.Contains(output.String(), decline.key+" is closed")) {
			t.Errorf("the gap asked with %v = (%v, %q), want it closed", target, err, output.String())
		}
		if open != "" && (err == nil || !strings.Contains(err.Error(), decline.key+" is open") || !strings.Contains(err.Error(), open) || strings.Contains(output.String(), "closed")) {
			t.Errorf("the gap asked with %v = (%v, %q), want it open saying %q", target, err, output.String(), open)
		}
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
	return scorecardFixtureAt(t, "")
}

// measuredFixture is scorecardFixture with its attempts read at the commit of a checkout that holds the commands a cycle
// measures, and with its forecast model in a file of its own, so the cell that takes its readings has a command.
func measuredFixture(t *testing.T) (roots dataroot.Roots, repo string) {
	t.Helper()
	repo = t.TempDir()
	runTestGit(t, repo, "init", "-q", "-b", "master")
	runTestGit(t, repo, "config", "user.name", "Overgo Test")
	runTestGit(t, repo, "config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range []string{"cmd/evaluate", "cmd/train", "cmd/longform", "cmd/recipe", "cmd/server", "cmd/validate"} {
		testcheck.WriteTextFile(t, repo, command+"/main.go", "package main\n\nfunc main() {}\n")
	}
	roots = scorecardFixtureAt(t, commitTestFile(t, repo, "docs/notes.md", "notes\n"))
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
	testcheck.WriteTextFile(t, roots.Models, "forecast/model", "scorecard-forecast")
	location := testcheck.Must(artifact.CanonicalLocalLocation(model, artifact.LocationFile, filepath.Join(roots.Models, "forecast/model")))(t)
	testcheck.NoError(t, modelrecipe.PublishFacts(t.Context(), store, artifact.Batch{Key: "scorecard/forecast-file", Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}}))
	testcheck.NoError(t, store.Close())
	return roots, repo
}

// commitTestFile commits text at file in the checkout at repo and returns the commit.
func commitTestFile(t *testing.T, repo, file, text string) string {
	t.Helper()
	testcheck.WriteTextFile(t, repo, file, text)
	runTestGit(t, repo, "add", "-A")
	runTestGit(t, repo, "commit", "-q", "-m", "write "+file)
	return runTestGit(t, repo, "rev-parse", "HEAD")
}

// recordForecastAt publishes, in the store at roots, a forecast attempt at commit, started at when, whose first output
// took first.
func recordForecastAt(t *testing.T, roots dataroot.Roots, commit string, when time.Time, first time.Duration, libraries ...devicelibraries.Libraries) {
	t.Helper()
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	if len(libraries) > 0 && !libraries[0].IsZero() {
		environment = testcheck.Must(environment.On(libraries[0]))(t)
		testcheck.Must(artifact.Publish(t.Context(), store, testcheck.Must(environment.Batch("scorecard/device"))(t)))(t)
	}
	forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, model))(t)
	testcheck.Must(runrecord.PublishServingObservation(t.Context(), store, runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Model: model, Recipe: forecast.ID, Environment: environment.ID,
		Task: recipe.TaskForecast, Outcome: runrecord.OutcomeSucceeded, CodeCommit: commit,
		StartedUnixNS: when.UnixNano(), MeasuredNS: uint64(10 * time.Second),
		Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(first)}},
	}))(t)
	testcheck.NoError(t, store.Close())
}

// scorecardFixtureAt is scorecardFixture with commit named by every attempt, none where it is empty.
func scorecardFixtureAt(t *testing.T, commit string) dataroot.Roots {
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
			Task: recipe.TaskForecast, Outcome: attempt.outcome, Failure: attempt.failure, CodeCommit: commit,
			StartedUnixNS: time.Unix(int64(index+1), 0).UnixNano(), MeasuredNS: uint64(10 * time.Second),
		}
		if attempt.prefill != 0 {
			observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(attempt.prefill)}}
			testcheck.NoError(t, observation.Resources.SampleHostPeak("forecast", 0))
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

func TestAReadOfTheScorecardStartsNoMeasurement(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, repo := measuredFixture(t)
	recordForecastAt(t, roots, runTestGit(t, repo, "rev-parse", "HEAD"), time.Unix(100, 0), 20*time.Millisecond)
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
	commitTestFile(t, repo, "docs/plan.json", "{}\n")
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out))

	// Observing the scorecard neither remeasures nor certifies old
	// results, even when a command in the measured build changed.
	commitTestFile(t, repo, "cmd/validate/main.go", "package main\n\nfunc main() { println() }\n")
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo}, &out))
	if !strings.Contains(out.String(), "| Model |") {
		t.Fatal("the scorecard did not display the available readings")
	}
	if n := testcheck.Must(scorecard.PublishedCount(scorecard.Directory(roots.Store)))(t); n != 1 {
		t.Fatalf("reading the scorecard changed the publication count to %d", n)
	}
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
			roots, repo := measuredFixture(t)
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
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
			err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-root", repo, "-gap", gaps[0].Key, "-target", strconv.FormatFloat(gaps[0].Target, 'g', -1, 64)}, &output)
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
				err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-root", repo, "-gap", gaps[0].Key, "-target", strconv.FormatFloat(gaps[0].Target, 'g', -1, 64), "-filed", filing}, &output)
				if open == "" && err != nil || open != "" && (err == nil || !strings.Contains(err.Error(), open)) {
					t.Errorf("the store's %g against the target %g filed by %s = (%v, %q), want it open saying %q, or closed where that is empty", now, gaps[0].Target, filing, err, output.String(), open)
				}
			}
		})
	}
}

// Use the lane's real go test output and failure retention. A controlled
// clock bearing the same attribute must never supply native measurements.
func TestScorecardPublishesAvatarPlayback(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, repo := measuredFixture(t)
	trunk := testcheck.Must(processlock.TrunkOf(ctx, repo))(t)
	testcheck.Must(processlock.StateIgnore.Place(repo))(t)
	trial := publication.AvatarPlayback{
		Test: "TestLocalAvatarLiveSpeech", Commit: runTestGit(t, repo, "rev-parse", "HEAD"),
		Machine: testcheck.Must(runrecord.ThisMachine())(t), Browser: "Chromium", Device: "fixture", Hold: "exclusive",
		Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "portrait"), Ended: time.Now().UTC(), Failed: true,
		Turns: []publication.AvatarTurn{{
			Name: "warm", Audio: testutil.ArtifactID(t, artifact.KindOutput, "speech"), Width: 192, Height: 256,
			Samples: 24000, Rate: 24000, Frames: 24, Unique: 23, Span: time.Second, FPS: 22,
			EffectiveFPS: 23, Target: 24, Late: 50 * time.Millisecond, Missed: 1, WorstSync: 50 * time.Millisecond,
		}},
	}
	expected := testcheck.Must(json.Marshal(trial))(t)
	raw := strconv.Quote(string(expected))
	commitTestFile(t, repo, "internal/server/avatar_test.go", `package server
import "testing"
func TestWebUIBrowserAvatarPlaybackClock(t *testing.T) { t.Attr("avatar-playback", `+raw+`) }
func TestLocalAvatarLiveSpeech(t *testing.T) {
  t.Cleanup(func() { t.Attr("avatar-playback", `+raw+`) })
  t.Error("missed frame")
}
`)
	var out bytes.Buffer
	lane := Plan{LanesKept: trunk, Suites: []landing.CycleLane{{
		Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./internal/server"},
	}}}
	if err := executeRun(ctx, &out, repo, "", nil, lane, scopeLanes); err == nil || !strings.Contains(out.String(), "missed frame") {
		t.Fatalf("expected missed frame in lane: %v, %s", err, out.String())
	}
	out.Reset()
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &out))
	history := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t)
	got := history.Records()[0].AvatarPlayback
	if len(got) != 1 || !bytes.Equal(testcheck.Must(json.Marshal(got[0]))(t), expected) {
		t.Fatalf("published playback %+v, want only %+v", got, trial)
	}
	for _, want := range []string{trial.Test, "Chromium", "exclusive", "trial failed", "warm 192x256", "22.00 fps observed", "1 late beyond one frame", "max late 50ms"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("missing %q in scorecard:\n%s", want, out.String())
		}
	}
}
