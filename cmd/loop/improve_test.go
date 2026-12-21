package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/envsetting"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/loop"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// scoredRow is one fully explained scorecard row of the model named name:
// every cell measured by source, with the held-out accuracy, the failure
// rate and the load cell the caller gives.
func scoredRow(t *testing.T, source artifact.ID, name string, task recipe.Task, accuracy, failures float64, load scorecard.Cell) scorecard.Row {
	cells := map[metric.Name]scorecard.Cell{}
	for _, column := range metric.Columns {
		cells[column] = scorecard.Cell{Value: 1, Source: source}
	}
	// The reading is one a test compares with a reference, so a row files the
	// gaps these tests are of and not the comparison every unchecked reading asks for.
	cells[metric.Quality] = scorecard.Cell{Value: accuracy, Label: "accuracy, store/mmlu (raw-completion)", Source: source, Direction: runrecord.DirectionMaximize,
		Compared: "internal/fixture TestServedPathMatchesItsReference",
		Contract: scorecard.Contract{Metric: "accuracy", Origin: "evaluation", Suite: "store/mmlu", Protocol: "raw-completion", Comparison: testutil.ArtifactID(t, artifact.KindProfile, "mmlu-raw-environment")}}
	cells[metric.Failures] = scorecard.Cell{Value: failures, Label: "attempts", Source: source}
	cells[metric.Load] = load
	return scorecard.Row{Model: testutil.ArtifactID(t, artifact.KindModel, name), Name: name, Task: task, Cells: cells}
}

// emptyCheckout is a repository with one commit that landed no row: a gap's filing asks git whether the gap's row landed
// before, and a question git cannot answer files nothing.
func emptyCheckout(t *testing.T) string {
	t.Helper()
	directory := t.TempDir()
	gitFixture(t, directory, "init", "-q", "-b", "master")
	gitFixture(t, directory, "commit", "-q", "--allow-empty", "-m", "nothing landed")
	return directory
}

// emptyPlan writes a lane's plan with no rows at a path of its own.
func emptyPlan(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "plan.json")
	testcheck.NoError(t, plan.Save(path, plan.Plan{Campaign: "improvement", CampaignGaps: metric.GapKinds, Lane: "master-lead"}))
	return path
}

// TestScorecardGapsBecomeProposals writes a published scorecard's gaps into
// the plan as plain rows of its lane: failed attempts first, then a held-out
// quality below the baseline, then each task's unmeasured metric, one row
// per task and metric listing every model it names with its reason. A
// metric that does not apply proposes nothing. Each row dispatches and is
// verified by the gap closing on the scorecard the store holds; a second
// pass over the same gaps adds nothing.
func TestScorecardGapsBecomeProposals(t *testing.T) {
	t.Parallel()
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-proposals")
	measured := scorecard.Cell{Value: 1, Source: source}
	unmeasured := scorecard.Cell{Reason: "no benchmark load time and no recorded load phase"}
	baseline := scorecard.Record{Commit: "a", Rows: []scorecard.Row{scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, measured)}}
	image := scoredRow(t, source, "gamma", recipe.TaskImageGen, 0.5, 0, unmeasured)
	image.Cells[metric.Throughput] = scorecard.Cell{Reason: "image-gen returns its output whole", NotApplicable: true}
	published := scorecard.Record{Commit: "b", Name: "scorecard-20260929T120000Z.json", Digest: "b0", Rows: []scorecard.Row{
		scoredRow(t, source, "alpha", recipe.TaskInference, 0.4, 0.25, unmeasured),
		scoredRow(t, source, "beta", recipe.TaskInference, 0.7, 0, unmeasured),
		image,
	}}
	improver := improvement{ctx: t.Context(), root: emptyCheckout(t), plan: emptyPlan(t)}
	added, err := improver.Propose(published, published.Gaps(&baseline))
	if err != nil || added != 4 {
		t.Fatalf("proposed %d rows, %v; want four", added, err)
	}
	document := testcheck.Must(plan.Load(improver.plan))(t)
	var decline string
	for _, gap := range published.Gaps(&baseline) {
		if gap.Restore {
			decline = gap.Key
		}
	}
	var keys []string
	for _, item := range document.Items {
		keys = append(keys, item.ID)
		// A decline's row carries the value its cell is to be restored to and the record it was filed from, which no later
		// pass rewrites.
		verify := "go run ./cmd/validate -scorecard -gap " + item.ID
		if item.ID == decline {
			verify += " -target 0.5 -filed scorecard-20260929T120000Z.json@b0"
		}
		if len(item.Steps) != 1 || item.Steps[0].Verify != verify || !slices.Equal(item.Steps[0].Files, []string{plan.Path}) || !strings.Contains(item.Steps[0].Rationale, published.Name) {
			t.Fatalf("row %+v is not verified by its gap closing on the store's scorecard with triage file scope [%s]", item, plan.Path)
		}
	}
	want := []string{
		"scorecard-failing-inference",
		decline,
		"scorecard-unmeasured-image-gen",
		"scorecard-unmeasured-inference",
	}
	if !slices.Equal(keys, want) {
		t.Fatalf("proposed rows %q, want %q", keys, want)
	}
	if rationale := document.Items[3].Steps[0].Rationale; !strings.Contains(rationale, "- alpha load-time: "+unmeasured.Reason) || !strings.Contains(rationale, "- beta load-time: "+unmeasured.Reason) {
		t.Fatalf("the inference load row does not list both models with their reason:\n%s", rationale)
	}
	if !strings.Contains(document.Items[1].Steps[0].Rationale, "alpha held-out-quality") || !strings.Contains(document.Items[1].Steps[0].Rationale, "0.5 to 0.4 (-0.1, -20.0%") {
		t.Fatalf("the regression row does not state the fall:\n%s", document.Items[1].Steps[0].Rationale)
	}
	if item, step, open := plan.Current(document); !open || item.ID != want[0] || step.ID != proposalStep {
		t.Fatalf("the plan dispatches %s/%s (open %v), want the failed attempts first", item.ID, step.ID, open)
	}
	if added, err := improver.Propose(published, published.Gaps(&baseline)); err != nil || added != 0 {
		t.Fatalf("a second pass proposed %d rows, %v; want none", added, err)
	}
}

// gitFixture runs git in directory as a fixture author and returns its
// trimmed output.
func gitFixture(t *testing.T, directory string, arguments ...string) string {
	t.Helper()
	command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-c", "commit.gpgsign=false"}, arguments...)...)
	command.Dir = directory
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v: %s", arguments, err, output)
	}
	return strings.TrimSpace(string(output))
}

// TestAGapThatOpensAgainIsFiledUnderANewID holds a proposal to an id no landing holds (propose-landed-key): a gap whose
// key a landed row names is filed under its key and the scorecard it was found on, verified by the gap's own key, and a
// second pass adds nothing while that row is open; a gap whose key never landed is filed under the key. Under the key
// alone, nine rows the measurement at 3a7b3877d filed were refused by every landing after it as landed steps reopened.
func TestAGapThatOpensAgainIsFiledUnderANewID(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "scorecard-unmeasured-inference/do: measured\n\nLanded-Row: scorecard-unmeasured-inference/do")
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t)}
	published := scorecard.Record{Name: "scorecard-20261128T121402Z.json"}
	gaps := []scorecard.Gap{{Key: "scorecard-unmeasured-inference", Kind: metric.Unmeasured, Title: "Measure inference's unmeasured cells"}, {Key: "scorecard-unmeasured-training", Kind: metric.Unmeasured, Title: "Measure training's unmeasured cells"}}
	if added := testcheck.Must(improver.Propose(published, gaps))(t); added != 2 {
		t.Fatalf("proposed %d rows; want both gaps", added)
	}
	var filed []string
	for _, item := range testcheck.Must(plan.Load(improver.plan))(t).Items {
		filed = append(filed, item.ID+" "+item.Steps[0].Verify)
	}
	want := []string{
		"scorecard-unmeasured-inference-20261128t121402z go run ./cmd/validate -scorecard -gap scorecard-unmeasured-inference",
		"scorecard-unmeasured-training go run ./cmd/validate -scorecard -gap scorecard-unmeasured-training",
	}
	if !slices.Equal(filed, want) {
		t.Errorf("filed %q; want %q", filed, want)
	}
	if added := testcheck.Must(improver.Propose(published, gaps))(t); added != 0 {
		t.Errorf("a second pass proposed %d rows; want none while their rows are open", added)
	}
	// A shared setup can land both checks together. Each gap stays
	// covered even though neither the item nor the step names a key.
	document := testcheck.Must(plan.Load(improver.plan))(t)
	first := document.Items[0].Steps[0].Verify
	second := document.Items[1].Steps[0].Verify
	document.Items = document.Items[:1]
	document.Items[0].ID = "shared-fixture"
	step := &document.Items[0].Steps[0]
	step.Verify = first + " && " + second
	for _, check := range []string{first + " || " + second, first + " && " + second + "'", "echo " + second, strings.Replace(second, "-scorecard ", "", 1)} {
		if verifiesGap(check, gaps[1].Key) {
			t.Errorf("credited a gap without a required scorecard check: %q", check)
		}
	}
	testcheck.NoError(t, plan.Save(improver.plan, document))
	if added := testcheck.Must(improver.Propose(published, gaps))(t); added != 0 {
		t.Errorf("a grouped check refiled %d gaps", added)
	}
	step.Verify = "go test ./fixture -args -gap " + gaps[0].Key + " && " + second
	testcheck.NoError(t, plan.Save(improver.plan, document))
	if added := testcheck.Must(improver.Propose(published, gaps))(t); added != 1 {
		t.Fatalf("a test argument hid a missing gap check: added %d", added)
	}
	if got := testcheck.Must(plan.Load(improver.plan))(t).Items[1].Steps[0].Verify; got != first {
		t.Errorf("refiled %q, want %q", got, first)
	}
}

// TestCycleComparesWithTheNewestEarlierScorecardWithoutAMain publishes two scorecards of a
// commit in a repository that holds no main, the second worse than the first. The cell is
// compared with its newest earlier measurement, the first record, whatever any branch points
// at: the decline is proposed as the row that restores it, to the value it declined from.
func TestCycleComparesWithTheNewestEarlierScorecardWithoutAMain(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
	measured := gitFixture(t, repository, "rev-parse", "HEAD")

	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-no-main-reference")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	published := time.Date(2026, time.September, 30, 12, 0, 0, 0, time.UTC)
	publish := func(accuracy float64) error {
		published = published.Add(time.Hour)
		_, err := scorecard.Publish(records, published, scorecard.Record{Commit: measured, Rows: []scorecard.Row{scoredRow(t, source, "alpha", recipe.TaskInference, accuracy, 0, scorecard.Cell{Value: 1, Source: source})}})
		return err
	}
	testcheck.NoError(t, publish(0.5))
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t), store: store, measure: func(string, func() error) error { return publish(0.4) }, fill: func(string) error { return nil }}
	added, err := loop.Improve(improver)
	if err != nil || added != 1 {
		t.Fatalf("a cycle against the record before it proposed %d row(s), %v; want the one decline", added, err)
	}
	document, err := plan.Load(improver.plan)
	newest, _ := testcheck.Must(scorecard.OpenHistory(t.Context(), store))(t).Newest()
	if err != nil || len(document.Items) != 1 || !strings.HasPrefix(document.Items[0].ID, "scorecard-regressed-") || !strings.HasSuffix(document.Items[0].Steps[0].Verify, " -target 0.5 -filed "+newest.Name+"@"+newest.Digest) {
		t.Fatalf("plan = %+v (%v), want the decline's row, to be restored to 0.5, filed from %s", document.Items, err, newest.Name)
	}
}

// TestCycleRunsInItsOwnCheckout runs improvement cycles while rows land in
// the main checkout, one during the measurement and one during the fill.
// The scorecard is measured and the background filled in one cycle
// checkout kept in the main checkout's process state, at the commit the
// main checkout's HEAD held when the cycle began, clean throughout, whether
// the fill passed or failed. The next cycle reuses that directory, moved to
// the main checkout's new HEAD, and the main checkout stays clean beside
// it. A cycle checkout another cycle holds refuses the next measurement,
// and so does one a run left a change in, which stays.
func TestCycleRunsInItsOwnCheckout(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	git := func(directory string, arguments ...string) string { return gitFixture(t, directory, arguments...) }
	git(repository, "init", "-q", "-b", "master")
	planPath := filepath.Join(repository, "plan.json")
	testcheck.NoError(t, plan.Save(planPath, plan.Plan{Campaign: "improvement", CampaignGaps: metric.GapKinds, Lane: "master-lead"}))
	git(repository, "add", "plan.json")
	git(repository, "commit", "-q", "-m", "measured")
	mainCheckout := git(repository, "rev-parse", "--show-toplevel")

	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-cycle-worktree")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	published := time.Date(2026, time.October, 2, 12, 0, 0, 0, time.UTC)
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: planPath, store: store}
	var cycle string
	for round, failure := range []error{nil, errors.New("a background suite failed")} {
		measured := git(repository, "rev-parse", "HEAD")
		var ran []string
		// inCycle checks the stage runs where and at what it should, then
		// lands a row in the main checkout while it runs.
		inCycle := func(stage, checkout string) {
			ran = append(ran, stage)
			cycle = cmp.Or(cycle, checkout)
			if relative, err := filepath.Rel(repository, checkout); checkout != cycle || err != nil || strings.HasPrefix(relative, "..") {
				t.Errorf("round %d: the %s ran in %s; want the cycle checkout %s inside the main checkout every time", round, stage, checkout, cycle)
			}
			if top := git(checkout, "rev-parse", "--show-toplevel"); top == mainCheckout {
				t.Errorf("round %d: the %s ran in the main checkout %s", round, stage, top)
			}
			if head, status := git(checkout, "rev-parse", "HEAD"), git(checkout, "status", "--porcelain"); head != measured || status != "" {
				t.Errorf("round %d: the %s ran at %s with status %q while the main checkout landed; want the measured commit %s, clean", round, stage, head, status, measured)
			}
			landed := fmt.Sprintf("landed-during-%s-%d", stage, round)
			if added, err := improver.Propose(scorecard.Record{Name: "another session"}, []scorecard.Gap{{Key: landed, Kind: metric.Failing, Title: "a row another session lands", Detail: "written while the cycle runs"}}); err != nil || added != 1 {
				t.Errorf("round %d: the main checkout's plan took %d row(s) during the %s, %v; want one", round, added, stage, err)
			}
			git(repository, "commit", "-q", "-am", "landed during the "+stage)
		}
		improver.measure = func(checkout string, _ func() error) error {
			inCycle("measure", checkout)
			published = published.Add(time.Hour)
			_, err := scorecard.Publish(records, published, scorecard.Record{Commit: git(checkout, "rev-parse", "HEAD"), Rows: []scorecard.Row{
				scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, scorecard.Cell{Value: 1, Source: source})}})
			return err
		}
		improver.fill = func(checkout string) error {
			inCycle("fill", checkout)
			return failure
		}
		if _, err := loop.Improve(improver); err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		if !slices.Equal(ran, []string{"measure", "fill"}) {
			t.Fatalf("round %d: ran %q; want the measure, then the fill", round, ran)
		}
		if status := git(repository, "status", "--porcelain"); status != "" {
			t.Fatalf("round %d: the main checkout shows %q beside its cycle checkout; want it clean", round, status)
		}
		if registered := strings.Count(git(repository, "worktree", "list", "--porcelain"), "worktree "); registered != 2 {
			t.Fatalf("round %d: %d worktrees registered after the cycle; want the main checkout and the cycle checkout", round, registered)
		}
	}
	improver.measure = func(string, func() error) error {
		t.Error("measured in a cycle checkout another cycle holds or a run left a change in")
		return nil
	}
	held := testcheck.Must(processlock.Acquire(filepath.Join(repository, processlock.StateDirectory, processlock.CycleLock.Name()), cycleLockMode))(t)
	if _, err := loop.Improve(improver); !errors.Is(err, processlock.ErrBusy) {
		t.Fatalf("a cycle checkout another cycle holds gave %v; want a refusal", err)
	}
	testcheck.NoError(t, held.Close())
	stray := filepath.Join(cycle, "stray.txt")
	testcheck.NoError(t, os.WriteFile(stray, []byte("a run left this"), 0o600))
	if _, err := loop.Improve(improver); err == nil || !strings.Contains(err.Error(), "stray.txt") {
		t.Fatalf("a cycle checkout holding a change gave %v; want a refusal naming the change", err)
	}
	if _, err := os.Stat(stray); err != nil {
		t.Fatalf("the change the cycle checkout held is gone: %v", err)
	}
}

// TestTheCycleCheckoutHoldsTheDataRoots verifies that moving the cycle checkout does not copy local-models.json into
// the nested worktree (SQA-570, SQA-582), while dataroot.ResolveEnvironment binds the main checkout's relative roots to
// absolute paths that child processes in the nested checkout resolve identically.
func TestTheCycleCheckoutHoldsTheDataRoots(t *testing.T) {
	dataDir := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(dataDir, "overgodb-store"), 0o700))
	t.Setenv(dataroot.Env, dataDir)
	repository := t.TempDir()
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	git("init", "-q", "-b", "master")
	testcheck.NoError(t, os.WriteFile(filepath.Join(repository, "README.md"), []byte("measured\n"), 0o600))
	git("add", "README.md")
	git("commit", "-q", "-m", "measured")
	_, bound, err := dataroot.ResolveEnvironment()
	testcheck.NoError(t, err)
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository)}
	for _, move := range []string{"the first", "the next"} {
		testcheck.NoError(t, improver.inCycle(git("rev-parse", "HEAD"), func(checkout string) error {
			for _, entry := range bound {
				name, value, _ := strings.Cut(entry, "=")
				t.Setenv(name, value)
			}
			got := testcheck.Must(dataroot.Resolve())(t)
			if want := filepath.Join(dataDir, "models"); got.Models != want {
				t.Errorf("%s move resolved models %q in nested checkout; want %q", move, got.Models, want)
			}
			return nil
		}))
	}
}

// TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds holds a cycle a run began and did not finish to continuing at
// HEAD (cells-resume-by-inputs): a run measures at one commit, keeps the cells it measured as validate -run does, by
// their inputs, and is cut short before it publishes; a fix lands meanwhile. The run after it measures the commit the
// checkout has moved to, the kept cells credited where their inputs are as they were (cellCredit), publishes that
// commit's record and ends the cycle, which removes what was kept. It had continued at the commit it began at, so the
// fix was not measured.
func TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	git := func(directory string, arguments ...string) string { return gitFixture(t, directory, arguments...) }
	git(repository, "init", "-q", "-b", "master")
	planPath := filepath.Join(repository, "plan.json")
	testcheck.NoError(t, plan.Save(planPath, plan.Plan{Campaign: "improvement", CampaignGaps: metric.GapKinds, Lane: "master-lead"}))
	git(repository, "add", "plan.json")
	git(repository, "commit", "-q", "-m", "begun")
	begun := git(repository, "rev-parse", "HEAD")

	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-cycle-continued")
	store := judgingStore(t)
	records := scorecard.Directory(store)
	published := time.Date(2026, time.October, 9, 12, 0, 0, 0, time.UTC)
	kept := filepath.Join(repository, processlock.StateDirectory, processlock.CycleCredit.Name())
	cut := errors.New("the run was cut short")
	var measured []string
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: planPath, store: store, fill: func(string) error { return nil }}
	improver.measure = func(checkout string, _ func() error) error {
		at := git(checkout, "rev-parse", "HEAD")
		measured = append(measured, at)
		// The first run passes its lanes, keeps a cell and ends before it publishes, as measureCyclePhases does.
		if len(measured) == 1 {
			credit := `{"store": "store", "cells": {"a measured cell's inputs": {"ended": "2026-12-08T00:00:00Z"}}}`
			state := filepath.Join(repository, processlock.StateDirectory, processlock.CycleState.Name())
			return errors.Join(cut, os.WriteFile(state, []byte(`{"key": "begun", "lanes": true}`), cycleStateMode), os.WriteFile(kept, []byte(credit), cycleStateMode))
		}
		published = published.Add(time.Hour)
		_, err := scorecard.Publish(records, published, scorecard.Record{Commit: at, Rows: []scorecard.Row{
			scoredRow(t, source, "alpha", recipe.TaskInference, 0.5, 0, scorecard.Cell{Value: 1, Source: source})}})
		return err
	}
	if _, err := loop.Improve(improver); !errors.Is(err, cut) {
		t.Fatalf("the run that was cut short ended with %v", err)
	}
	git(repository, "commit", "-q", "--allow-empty", "-m", "a fix landed while the cycle was unfinished")
	moved := git(repository, "rev-parse", "HEAD")
	if due, why, err := improver.HandStartDue(plan.Dispatch{}); err != nil || !due || !strings.Contains(why, "left unfinished continues") {
		t.Fatalf("the unfinished cycle is due %t (%q, %v); want it due, continuing", due, why, err)
	}
	if _, err := loop.Improve(improver); err != nil {
		t.Fatalf("the run that continues the cycle: %v", err)
	}
	if _, err := os.Stat(kept); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a cycle that reached its end left its measured cells kept (%v), so the next would continue it again", err)
	}
	if _, err := loop.Improve(improver); err != nil {
		t.Fatalf("the cycle after the continued one: %v", err)
	}
	if want := []string{begun, moved, moved}; !slices.Equal(measured, want) {
		t.Fatalf("the runs measured at %v; want the unfinished cycle continued at the commit the checkout moved to, as the cycle after it: %v", measured, want)
	}
	history, err := scorecard.OpenHistory(t.Context(), improver.store)
	held := history.Records()
	if err != nil || len(held) != 2 || held[0].Commit != moved || held[1].Commit != moved {
		t.Fatalf("the published records are of %+v (%v); want both of the commit the fix landed as", held, err)
	}
}

// judgingStore is a store beside a test's published records that judges their readings (scorecard.ReadHistory), held
// open for the rest of the test; the loop opens it read-only to read them.
func judgingStore(t *testing.T) string {
	t.Helper()
	root := filepath.Join(t.TempDir(), "overgodb-store")
	overgodbtest.Create(t, root)
	return root
}

// TestACycleCutShortAnswersWithNoScorecardItDidNotPublish holds own-record/do (SQA-474): a cycle answers with the
// scorecard it published, none other. An earlier cycle published the commit's record; this cycle keeps a cell, as
// validate -run does, and its lane fails before it publishes. It answers with no record and its lane's failure, and the
// cell it kept stays for its resume. The newest record at the cycle's commit had answered whoever published it, so
// Improve filed the earlier record's gaps and ran the fill, which removed this cycle's state and credit.
func TestACycleCutShortAnswersWithNoScorecardItDidNotPublish(t *testing.T) {
	t.Parallel()
	repository, store := t.TempDir(), judgingStore(t)
	records := scorecard.Directory(store)
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
	commit := gitFixture(t, repository, "rev-parse", "HEAD")
	testcheck.Must(scorecard.Publish(records, time.Date(2026, time.November, 24, 12, 0, 0, 0, time.UTC), scorecard.Record{Commit: commit}))(t)
	kept := filepath.Join(repository, processlock.StateDirectory, processlock.CycleCredit.Name())
	failed := errors.New("cycle lane models: test process exited with status 1")
	world := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t), store: store, fill: func(string) error { return nil },
		measure: func(checkout string, _ func() error) error {
			credit := fmt.Sprintf(`{"commit": %q, "store": "store", "cells": ["a measured cell"]}`, commit)
			return errors.Join(failed, os.WriteFile(kept, []byte(credit), cycleStateMode))
		}}
	record, _, err := world.Measure()
	if record != nil || !errors.Is(err, failed) {
		t.Errorf("a cycle whose lane failed before it published answered with %+v, %v; want no record and its lane's failure", record, err)
	}
	if _, err := os.Stat(kept); err != nil {
		t.Errorf("the cell the cycle kept is gone (%v); want it kept for the resume", err)
	}
}

// TestABaselineIsMeasuredAtItsOwnCommit holds a baseline's run to what plan -adopt-baseline can name and to what is left
// for the cycle after it. It runs in the cycle checkout at the older commit, recorded as that commit's run, and does the
// preflight, the cells and the publication alone: the commit's lanes hold pins of older libraries. A phase that fails
// ends it before the next, so nothing is published of cells that did not pass, and leaves the cells' credit to the run
// that continues it, where a whole run leaves none. A commit the trunk does not hold is refused. The trunk's checkout and plan stand as they were throughout.
func TestABaselineIsMeasuredAtItsOwnCommit(t *testing.T) {
	t.Parallel()
	repository := emptyCheckout(t)
	older := gitFixture(t, repository, "rev-parse", "HEAD")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "the trunk since")
	newer, trunk := gitFixture(t, repository, "rev-parse", "HEAD"), trunkAt(t, repository)
	elsewhere := gitFixture(t, repository, "commit-tree", "-m", "never landed", "-p", older, older+"^{tree}")
	for _, revision := range []string{elsewhere, "no-such-commit"} {
		world := improvement{ctx: t.Context(), root: repository, trunk: trunk}
		if err := world.MeasureBaseline(revision, func(context.Context, string, []string, ...string) error {
			t.Errorf("a cell was measured at %s, which the trunk does not hold", revision)
			return nil
		}); err == nil || !strings.Contains(err.Error(), revision) {
			t.Errorf("a baseline at %s, which the trunk does not hold, ended with %v; want a refusal naming it", revision, err)
		}
	}
	credit := processlock.CycleCredit.Path(trunk)
	world := improvement{ctx: t.Context(), root: repository, trunk: trunk, plan: emptyPlan(t), store: judgingStore(t), run: &runRecorder{trunk: trunk}}
	testcheck.NoError(t, world.MeasureBaseline(older, func(context.Context, string, []string, ...string) error {
		t.Fatal("a plan without a comparison started a historical run")
		return nil
	}))
	const key = "scorecard-regressed-0000000000000001"
	const other = "scorecard-reference-0000000000000002"
	document := testcheck.Must(plan.Load(world.plan))(t)
	document.Items = []plan.Item{{ID: "open", Steps: []plan.Step{{ID: "check", Verify: "go run ./cmd/validate -scorecard -gap " + key + " && go run ./cmd/validate -scorecard -gap " + other}}}}
	testcheck.NoError(t, plan.Save(world.plan, document))
	failed := errors.New("a cell failed")
	const live = " -baseline-keys " + key + "," + other
	const explicit = " -baseline-keys " + other
	for _, round := range []struct {
		failing string
		keys    []string
		want    []string
	}{
		{"-run -cells" + live, nil, []string{"-run -preflight" + live, "-run -cells" + live}},
		{"", nil, []string{"-run -preflight" + live, "-run -cells" + live, "-scorecard -publish" + live}},
		{"", []string{other}, []string{"-run -preflight" + explicit, "-run -cells" + explicit, "-scorecard -publish" + explicit}},
	} {
		before := testcheck.Must(os.ReadFile(world.plan))(t)
		var ran []string
		err := world.MeasureBaseline(older, func(_ context.Context, checkout string, environment []string, arguments ...string) error {
			ran = append(ran, strings.Join(arguments, " "))
			if head := gitFixture(t, checkout, "rev-parse", "HEAD"); head != older || !slices.Contains(environment, clioptions.CycleCreditEnvironment+"="+credit) {
				t.Errorf("%s ran at %s under %q; want the older commit %s and the credit %s", ran[len(ran)-1], head, environment, older, credit)
			}
			testcheck.NoError(t, os.WriteFile(credit, []byte(`{"store": "store", "cells": {}}`), cycleStateMode))
			if ran[len(ran)-1] == round.failing {
				return failed
			}
			return nil
		}, round.keys...)
		if !slices.Equal(ran, round.want) || errors.Is(err, failed) != (round.failing != "") || err != nil && round.failing == "" {
			t.Errorf("the baseline's run failing at %q ran %q and ended with %v; want %q", round.failing, ran, err, round.want)
		}
		if _, err := os.Stat(credit); errors.Is(err, os.ErrNotExist) != (round.failing == "") {
			t.Errorf("after the run failing at %q the cells' credit reads %v; want it kept only for a run to continue", round.failing, err)
		}
		run, _, err := plan.ReadMeasurementRun(trunk)
		if err != nil || run.Commit != older || run.Ended.IsZero() || len(run.Phases) != len(round.want) || run.Phases[len(run.Phases)-1].Passed != (round.failing == "") {
			t.Errorf("the run failing at %q is on record as %+v, %v; want it ended, of %s, with a phase for each of %q", round.failing, run, err, older, round.want)
		}
		if head, after := gitFixture(t, repository, "rev-parse", "HEAD"), testcheck.Must(os.ReadFile(world.plan))(t); head != newer || string(after) != string(before) {
			t.Errorf("the baseline's run left the trunk at %s with the plan %s; want %s and the plan as it was", head, after, newer)
		}
	}
}

// TestProposeGapRowsFitRationaleCap verifies SQA-574: Propose files gap rows
// whose rationale stays within plan.MaxStepRationaleBytes even when a scorecard
// gap carries a multi-kilobyte Detail string.
func TestProposeGapRowsFitRationaleCap(t *testing.T) {
	t.Parallel()
	root := emptyCheckout(t)
	planPath := filepath.Join(root, filepath.FromSlash(plan.Path))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(planPath), 0o755))
	testcheck.NoError(t, plan.Save(planPath, plan.Plan{Campaign: "fixture", CampaignGaps: metric.GapKinds}))
	w := improvement{ctx: t.Context(), root: root, trunk: trunkAt(t, root), plan: planPath}
	added := testcheck.Must(w.Propose(scorecard.Record{Name: "scorecard-abc123.json"}, []scorecard.Gap{{
		Kind:   metric.Failing,
		Key:    "scorecard-regressed-long-detail",
		Title:  "Restore throughput on fixture model",
		Detail: strings.Repeat("verbose scorecard breakdown detail ", 80),
	}}))(t)
	if added != 1 {
		t.Fatalf("Propose added %d rows; want 1", added)
	}
	loaded := testcheck.Must(plan.Load(planPath))(t)
	if len(loaded.Items) != 1 || len(loaded.Items[0].Steps) != 1 {
		t.Fatalf("loaded plan = %+v; want 1 proposed step", loaded.Items)
	}
	rationale := loaded.Items[0].Steps[0].Rationale
	if len(rationale) > plan.MaxStepRationaleBytes || !strings.Contains(rationale, "scorecard-abc123.json") {
		t.Fatalf("proposed rationale length = %d (limit %d): %q", len(rationale), plan.MaxStepRationaleBytes, rationale)
	}
}

// TestGapRowsDoNotAskForSetfiles holds the rows a measurement files to asking no plan edit before their work (SQA-804):
// every gap row had said "Triage and scope with plan -setfiles before edits.", and 18 of 123 commits in a day were the
// plan-only commits that set a step's files before its change landed. A landing widens its step's files by what its
// change writes in the same commit, so a gap row's rationale, short or cut to the cap, names its scorecard and no
// plan -setfiles.
func TestGapRowsDoNotAskForSetfiles(t *testing.T) {
	t.Parallel()
	for _, detail := range []string{"", "held-out quality fell", strings.Repeat("verbose scorecard breakdown detail ", 80)} {
		improver := improvement{ctx: t.Context(), root: emptyCheckout(t), plan: emptyPlan(t)}
		gap := scorecard.Gap{Key: "scorecard-regressed-fixture", Kind: metric.Regressed, Title: "Restore the fixture", Detail: detail}
		if added := testcheck.Must(improver.Propose(scorecard.Record{Name: "scorecard-fixture.json"}, []scorecard.Gap{gap}))(t); added != 1 {
			t.Fatalf("the gap filed %d rows, want one", added)
		}
		document := testcheck.Must(plan.Load(improver.plan))(t)
		rationale := document.Items[0].Steps[0].Rationale
		if strings.Contains(rationale, "setfiles") || !strings.Contains(rationale, "scorecard-fixture.json") {
			t.Fatalf("a gap row with %d bytes of detail says\n%s\nwant its scorecard named and no plan -setfiles asked before its work", len(detail), rationale)
		}
	}
}

// TestAMeasurementIsRefusedOnlyWhileATestFails holds SQA-633 and SQA-694: a run holding the lanes stops before its dry
// run while a test fails on the trunk, and the plan's dispatch names that test, both by the one rule a kept result is
// judged by (landing.FailingTests); once a fix changes what the failure ran, the run goes on and the dispatch names
// nothing. The refusal and the dispatch had read the raw records, refusing the run and naming the test after the fix.
// From a linked worktree both read the trunk's records (SQA-796): they had read the worktree's own, which kept none, so
// a cycle started there measured a red trunk and dispatch named no failure.
func TestAMeasurementIsRefusedOnlyWhileATestFails(t *testing.T) {
	// The fixture's dispatch is no session's: the calling session's lane role, worker and mode are not its own (SQA-923).
	for _, name := range sessionEnvironment {
		t.Setenv(name, "")
	}
	// Serial: the one rule reads the data root, none here.
	t.Setenv("OVERGO_DATA_ROOT", "")
	repository, key := redTrunk(t)
	dryRun := errors.New("the dry run started")
	measureFrom := func(checkout string) error {
		return measureScorecard(t.Context(), checkout, filepath.Join(t.TempDir(), "store"), nil, nil, trunkAt(t, checkout), func(context.Context, io.Writer, string, string, []string, ...string) error {
			return dryRun
		})
	}
	dispatchedFrom := func(checkout string) []string {
		return testcheck.Must(plan.ResolveDispatch(t.Context(), checkout, plan.DispatchRequest{}, landing.FailingTests))(t).FailedTests
	}
	measure, dispatched := func() error { return measureFrom(repository) }, func() []string { return dispatchedFrom(repository) }
	if err := measure(); err == nil || errors.Is(err, dryRun) || !strings.Contains(err.Error(), "failed lane tests remain on record: "+key) {
		t.Errorf("a run while %s fails ended with %v; want it refused before the dry run, naming the test", key, err)
	}
	if failed := dispatched(); !slices.Equal(failed, []string{key}) {
		t.Errorf("the dispatch names %v failing; want %s", failed, key)
	}
	t.Run("from a linked worktree the red trunk refuses the cycle", func(t *testing.T) {
		linked := filepath.Join(t.TempDir(), "linked")
		gitFixture(t, repository, "worktree", "add", "-q", "--detach", linked, "HEAD")
		if err := measureFrom(linked); err == nil || errors.Is(err, dryRun) || !strings.Contains(err.Error(), "failed lane tests remain on record: "+key) {
			t.Errorf("a run from a linked worktree while %s fails on the trunk ended with %v; want it refused before the dry run, naming the test", key, err)
		}
		if failed := dispatchedFrom(linked); !slices.Equal(failed, []string{key}) {
			t.Errorf("the dispatch from a linked worktree names %v failing; want the trunk's %s", failed, key)
		}
	})
	testcheck.WriteTextFile(t, repository, "internal/pkg/p.go", "package pkg\n\n// F returns a value.\nfunc F() int { return 2 }\n")
	gitFixture(t, repository, "commit", "-q", "-am", "fixed")
	if err := measure(); !errors.Is(err, dryRun) {
		t.Errorf("a run after the fix ended with %v; want it to go on to its dry run", err)
	}
	if failed := dispatched(); len(failed) != 0 {
		t.Errorf("after the fix the dispatch names %v failing; want none", failed)
	}
}

// redTrunk is a repository whose trunk keeps a failure of its one test at its HEAD, which the one rule reads as failing
// (landing.FailingTests), and the key the failure is kept under; its process state is ignored, so a linked worktree of
// it starts with none of its own.
func redTrunk(t *testing.T) (repository, key string) {
	t.Helper()
	repository = t.TempDir()
	files := map[string]string{
		"go.mod":                 "module overgo\n\ngo 1.26\n",
		"internal/pkg/p.go":      "package pkg\n\n// F returns a value.\nfunc F() int { return 1 }\n",
		"internal/pkg/p_test.go": "package pkg\n\nimport \"testing\"\n\nfunc TestStaleFail(t *testing.T) { _ = F() }\n",
		".gitignore":             "/" + processlock.StateDirectory + "/\n",
		plan.Path:                `{"campaign": "improvement", "lane": "master-lead", "items": []}`,
	}
	for name, content := range files {
		testcheck.WriteTextFile(t, repository, name, content)
	}
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "add", "-A")
	gitFixture(t, repository, "commit", "-q", "-m", "failed")
	key = plan.PassedTest("overgo/internal/pkg", "TestStaleFail")
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, repository), map[string]plan.TestResult{key: plan.TestResult{Commit: gitFixture(t, repository, "rev-parse", "HEAD"), Failed: true, Ended: time.Now()}}))
	return repository, key
}

// TestAMeasurementWaitingOnTheLanesMeasuresTheHeadItGets holds SQA-693's first half: a run takes the lanes before it
// reads HEAD (holdingTheLanes), so a commit that lands while it waits on a runner's lanes is the one it measures. It had
// read HEAD first and waited 3 h 19 min, then measured c4456fd8b, 66701b87e having landed meanwhile.
func TestAMeasurementWaitingOnTheLanesMeasuresTheHeadItGets(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "the trunk as the run starts")
	runner := testcheck.Must(processlock.Acquire(testcheck.Must(processlock.LanesLock.Place(trunkAt(t, repository)))(t), clioptions.PrivateFileMode))(t)
	measured := make(chan string, 1)
	world := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t), store: judgingStore(t), fill: func(string) error { return nil },
		measure: func(checkout string, _ func() error) error {
			head, err := gitauthority.Query(context.Background(), checkout, "rev-parse", "HEAD")
			measured <- strings.TrimSpace(string(head))
			return err
		}}
	ended := make(chan error, 1)
	go func() {
		_, _, err := world.Measure()
		ended <- err
	}()
	// The run waits once its goroutine is parked on the busy lock, under Measure; an uncontended take never parks there.
	for waiting := false; !waiting; runtime.Gosched() {
		select {
		case err := <-ended:
			t.Fatalf("the run ended (%v) before it waited on the lanes a runner held", err)
		default:
		}
		stacks := make([]byte, 1<<20)
		for stack := range strings.SplitSeq(string(stacks[:runtime.Stack(stacks, true)]), "\n\n") {
			waiting = waiting || strings.Contains(stack, " [select") && strings.Contains(stack, "processlock.AcquireContext(") && strings.Contains(stack, "improvement.Measure(")
		}
	}
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "landed while the run waited")
	landed := gitFixture(t, repository, "rev-parse", "HEAD")
	testcheck.NoError(t, runner.Close())
	testcheck.NoError(t, <-ended)
	if at := <-measured; at != landed {
		t.Errorf("the run measured %s; want %s, which landed while it waited on the lanes", at, landed)
	}
}

// TestOnlyTheTimedCellsHoldTheCard checks that no supervisor phase
// inherits device ownership. Validate admits each timed cell separately.
func TestOnlyTheTimedCellsHoldTheCard(t *testing.T) {
	// The process's own turns change when a parallel test takes a turn.
	held := func() string {
		return envsetting.UncachedNeutral(envsetting.TurnEnvironment, "check the cycle does not reserve the card across phases")
	}
	before := held()
	var phases []string
	state := filepath.Join(t.TempDir(), "cycle.json")
	validate := func(_ context.Context, environment []string, arguments ...string) error {
		if held() != before {
			t.Errorf("phase %q took a turn before validate admitted the cell", arguments)
		}
		if slices.ContainsFunc(environment, func(setting string) bool { return strings.HasPrefix(setting, quietmachine.HeldEnvironment+"=") }) {
			t.Errorf("phase %q would bypass machine admission", arguments)
		}
		phases = append(phases, strings.Join(arguments, " "))
		return nil
	}
	testcheck.NoError(t, measureCyclePhases(t.Context(), state, "test", io.Discard, nil, nil, validate))
	if !slices.Equal(phases, []string{preflightStep, lanesStep, cellsStep, publicationStep}) {
		t.Fatalf("unexpected phase commands %v", phases)
	}
}

// TestTheCycleTakesTheMachineBeforeTheCard cancels a timed cell at the
// machine gate. It must reach neither the device nor the cell's command.
func TestTheCycleTakesTheMachineBeforeTheCard(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("cycle-order"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	release := testcheck.Must(processcontrol.HoldResource(quietmachine.ExclusiveGate(quietmachine.Current())))(t)
	defer func() { testcheck.NoError(t, release()) }()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	wait := &pushSaid{needle: "measuring: waiting", act: cancel}
	_, err := landing.MeasureOnCard(ctx, wait, func() error {
		t.Fatal("cell ran before machine admission")
		return nil
	})
	if !errors.Is(err, context.Canceled) || !wait.actedAlready {
		t.Fatalf("the cell did not wait at the machine gate: %v, %s", err, wait.said.String())
	}
}
