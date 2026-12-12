package main

import (
	"errors"
	"io/fs"
	"os"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPublishedScorecardFilesItsGaps verifies that the loop's publication runs as a run the loop started, which
// cmd/validate publishes for, and files the gaps of what it published at the commit it measured, and that a
// publication that fails files nothing.
func TestAPublishedScorecardFilesItsGaps(t *testing.T) {
	t.Parallel()
	var given []string
	filed := ""
	file := func(commit string) error {
		filed = commit
		return nil
	}
	testcheck.NoError(t, publishThenFile("abc123", func(environment []string) error {
		given = environment
		return nil
	}, file))
	if !slices.Contains(given, plan.PublishedByTheLoopEnvironment+"=1") || filed != "abc123" {
		t.Fatalf("the publication was given %q and filed the gaps of %q, want the loop's mark and abc123", given, filed)
	}
	filed = ""
	if err := publishThenFile("abc123", func([]string) error { return errors.New("not published") }, file); err == nil || filed != "" {
		t.Fatalf("a publication that failed returned %v and filed the gaps of %q, want an error and nothing filed", err, filed)
	}
}

// TestPublishingByHandKeepsTheRunRecord holds loop -publish-scorecard, whose recorder begins no run, to the measurement
// run's record it finds (publish-keeps-run-record): the row its publication files is counted in the kept run's record,
// a finished cycle's commit, start, phases and end standing, and a running cycle keeping the count when it writes its
// end; where no record is kept, filing writes none. Its recorder had written a record of its own with no start, which
// matched no kept record and wrote over the kept one with a blank one holding only the count.
func TestPublishingByHandKeepsTheRunRecord(t *testing.T) {
	t.Parallel()
	for _, kept := range []string{"a finished cycle's", "a running cycle's", "none"} {
		repository := t.TempDir()
		gitFixture(t, repository, "init", "-q", "-b", "master")
		gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
		head := gitFixture(t, repository, "rev-parse", "HEAD")
		source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-publish-keeps-run-record")
		store := judgingStore(t)
		records := scorecard.Directory(store)
		published := time.Date(2026, time.December, 10, 12, 0, 0, 0, time.UTC)
		publish := func(accuracy float64) error {
			published = published.Add(time.Hour)
			_, err := scorecard.Publish(records, published, scorecard.Record{Commit: head, Rows: []scorecard.Row{
				scoredRow(t, source, "alpha", recipe.TaskInference, accuracy, 0, scorecard.Cell{Value: 1, Source: source}),
			}})
			return err
		}
		testcheck.NoError(t, publish(0.5))
		began := time.Date(2026, time.December, 9, 22, 0, 0, 0, time.UTC)
		cycle := plan.MeasurementRun{Commit: head, Process: os.Getpid(), Started: began, Filed: 2, Ended: began.Add(time.Hour),
			Phases: []plan.MeasurementPhase{{Name: "publication", Started: began, Ended: began.Add(time.Minute), Passed: true}}}
		running := &runRecorder{trunk: trunkAt(t, repository)}
		switch kept {
		case "a finished cycle's":
			testcheck.NoError(t, jsonfile.Write(testcheck.Must(processlock.MeasurementRun.Place(trunkAt(t, repository)))(t), cycle, cycleStateMode))
		case "a running cycle's":
			running.begin(head)
			cycle = running.run
		}
		// The world improvementFor builds for -publish-scorecard: its recorder begins no run.
		world := improvement{ctx: t.Context(), root: repository, plan: emptyPlan(t), store: store, run: &runRecorder{trunk: trunkAt(t, repository)}}
		testcheck.NoError(t, publishThenFile(head, func([]string) error { return publish(0.4) }, world.file))
		if rows := testcheck.Must(plan.Load(world.plan))(t).Items; len(rows) != 1 {
			t.Fatalf("with %s record kept, the publication by hand filed %d rows, want the decline it found", kept, len(rows))
		}
		if kept == "none" {
			if _, err := os.Stat(processlock.MeasurementRun.Path(trunkAt(t, repository))); !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("with no run's record kept, filing by hand left one (%v), want none", err)
			}
			continue
		}
		if kept == "a running cycle's" {
			running.end()
			cycle.Ended = running.run.Ended
		}
		record, read, err := plan.ReadMeasurementRun(trunkAt(t, repository))
		testcheck.NoError(t, err)
		if !read || record.Commit != cycle.Commit || !record.Started.Equal(cycle.Started) || !record.Ended.Equal(cycle.Ended) ||
			len(record.Phases) != len(cycle.Phases) || record.Filed != cycle.Filed+1 {
			t.Fatalf("%s record reads %+v (kept %t) after a publication by hand; want the cycle %+v with the row it filed counted", kept, record, read, cycle)
		}
	}
}

// TestAPublicationFilesNoReferenceRowOfAnotherMachine holds the loop's filing of a published scorecard's gaps to the
// machine each workflow reference was measured on (references-by-machine): the publication of the Linux baseline on
// 2026-12-10 filed five rows comparing its Wan2.1 times with ComfyUI 0.46.0's, measured on Windows, and each
// publication filed them again. A record of another machine, or of none it names, whose Wan readings far exceed every
// reference's time and memory, files no row; the same record of the machine the references were measured on files
// a row of each reading.
func TestAPublicationFilesNoReferenceRowOfAnotherMachine(t *testing.T) {
	t.Parallel()
	const beyondAnyReference = 1e15
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-reference-elsewhere")
	var rows []scorecard.Row
	for _, name := range []string{"Wan2.1-T2V-1.3B", "Wan2.1-Fun-1.3B-InP", "Wan2.1-Fun-1.3B-Control", "Wan2.1-Fun-1.3B-Camera"} {
		row := scoredRow(t, source, name, recipe.TaskVideoGen, 1, 0, scorecard.Cell{Value: 1, Source: source})
		row.Warm = []scorecard.Cell{
			{Value: beyondAnyReference, Unit: "ms", Direction: runrecord.DirectionMinimize, Source: source, Contract: scorecard.Contract{Metric: "time to the whole output, at the size a person asks for"}},
			{Value: beyondAnyReference, Unit: "bytes", Direction: runrecord.DirectionMinimize, Source: source, Contract: scorecard.Contract{Metric: "peak device memory, at the size a person asks for"}},
		}
		rows = append(rows, row)
	}
	windows := runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}
	for _, machine := range []runrecord.Machine{{Host: "fixture-host-elsewhere", OS: "linux", Arch: "amd64"}, {}, windows} {
		repository := t.TempDir()
		gitFixture(t, repository, "init", "-q", "-b", "master")
		gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
		head := gitFixture(t, repository, "rev-parse", "HEAD")
		store := judgingStore(t)
		records := scorecard.Directory(store)
		testcheck.Must(scorecard.Publish(records, time.Date(2026, time.December, 10, 12, 0, 0, 0, time.UTC), scorecard.Record{Commit: head, Machine: machine, Rows: rows}))(t)
		world := improvement{ctx: t.Context(), root: repository, plan: emptyPlan(t), store: store, run: &runRecorder{trunk: trunkAt(t, repository)}}
		testcheck.NoError(t, world.file(head))
		filed := testcheck.Must(plan.Load(world.plan))(t).Items
		want := 0
		if machine == windows {
			for _, row := range rows {
				want += len(row.Warm)
			}
		}
		if len(filed) != want {
			t.Errorf("a record of %+v whose Wan readings exceed every reference filed %d rows (%+v), want %d", machine, len(filed), filed, want)
		}
	}
}
