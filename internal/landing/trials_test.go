package landing

import (
	"encoding/json"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

func TestTrialOutcomesSurviveRetryAndReordering(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	f := newRowFixture(t, map[string]string{".gitignore": "overgodb-store*\n.overgo-runtime/\n"})
	d := rowPlan([2]string{"qualify", "true"}, [2]string{"sealed", "true"})
	d.Items[0].Steps[0].RequiresWin = true
	d.Items[0].Steps[1].DependsOn = []string{"row/qualify"}
	experiment := rowPlan([2]string{"measure", "true"}).Items[0]
	experiment.ID = "ordinary"
	d.Items = append(d.Items, experiment)
	f.commitPlan(d)
	store := filepath.Join(f.repo, "overgodb-store")
	testcheck.NoError(t, overgodbtest.Create(t, store).Close())
	land := func(row, result string) string {
		t.Helper()
		return testcheck.Must(Run(ctx, Options{Repo: f.repo, Ref: row, Log: io.Discard,
			Message: []byte("Trial-Result: " + row + " " + result + "\n")}))(t)
	}
	const qualify = "row/qualify"
	first := land(qualify, "stop")
	retry := land(qualify, "stop")
	ordinary := land("ordinary/measure", "negative")
	held := testcheck.Must(plan.Load(f.planPath()))(t)
	if _, open := plan.ExactStep(held, "ordinary", "measure"); open || plan.DispatchOf(held).Step != "qualify" {
		t.Fatalf("ordinary loss must finish the experiment while the stopped prerequisite stays open: %+v", held.Items)
	}
	lost := land(qualify, "negative")
	body := f.git("log", "-1", "--format=%B", lost)
	if !strings.Contains(body, "Trial-Row: row/qualify") || !strings.Contains(body, "Retired-Row: row/qualify") ||
		!strings.Contains(body, "Retired-Row: row/sealed") || !strings.Contains(body, "not entered because row/qualify did not qualify") ||
		strings.Contains(body, "Landed-Row:") || len(testcheck.Must(plan.Load(f.planPath()))(t).Items) != 0 {
		t.Fatalf("loss should close without credit: %s", body)
	}
	if proven := testcheck.Must(landedRows(ctx, f.repo, []string{qualify, "row/sealed"}, lost))(t); len(proven) != 0 {
		t.Fatalf("retired trials counted as prerequisites: %v", proven)
	}
	// File a different candidate explicitly. Its success alone releases the follow-up.
	held.Items[0].Steps[0].Title = "qualify the revised candidate"
	f.commitPlan(held)
	win := land(qualify, "positive")
	if plan.DispatchOf(testcheck.Must(plan.Load(f.planPath()))(t)).Step != "sealed" {
		t.Fatal("win did not release the dependent")
	}
	evidence := func(commit string) string {
		return f.git("log", "-1", "--format=%(trailers:key=Trial-Evidence,valueonly)", commit)
	}
	if name := evidence(first); name == "" || name != evidence(retry) {
		t.Fatal("repeated judgment of the same tree lost its evidence identity")
	}
	db := overgodbtest.OpenReadOnly(t, store)
	type record struct {
		Tree    string            `json:"tree"`
		Results map[string]string `json:"results"`
	}
	id := testcheck.Must(artifact.ParseID(evidence(ordinary)))(t)
	proof := testcheck.Must(artifact.RequireJSON[record](ctx, db, artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.trial-outcome.v1"}, id))(t)
	if proof.Results["ordinary/measure"] != "negative" || proof.Tree != f.git("rev-parse", ordinary+"~1^{tree}") {
		t.Fatalf("stored experiment = %+v", proof)
	}
	testcheck.NoError(t, db.Close())

	// Replay recorded gate times without a device. A duplicate record is
	// not a second landing. One old commit lacks both timing and tree.
	trunk := trunkAt(t, f.repo)
	testcheck.NoError(t, keptRecords(ctx, trunk, processlock.LandingWaits, func(runs []spent) []spent {
		for i := range runs {
			runs[i].ModelVerify = true
			runs[i].Stages = map[string]time.Duration{"verify": time.Minute}
		}
		runs = slices.DeleteFunc(runs, func(run spent) bool { return run.Commit == ordinary })
		return append(runs, runs[0])
	}))
	// Keep the actual commits and replay their publication on two dates,
	// reversing both inputs. A trial from before results were kept cannot
	// be inferred to have won, lost or stopped.
	delivered := testcheck.Must(DayDelivery(ctx, f.repo, time.Now(), ""))(t)
	day := time.Date(2026, time.December, 20, 12, 0, 0, 0, time.UTC)
	next := day.AddDate(0, 0, 1)
	commits := delivered.commits
	for i := range commits {
		commits[i].at = day
		if commits[i].hash == win {
			commits[i].at = next
		}
	}
	commits = append(commits, historyCommit{hash: "invalid", at: next, body: "Trial-Result: wrong/row positive\n\nTrial-Row: malformed/measure"})
	commits = append(commits, historyCommit{hash: "old", at: next, body: "An old attempt\n\nTrial-Row: row/qualify\n"})
	type counts struct {
		Attempts, Positive, Negative, Stopped int
		Judged                                int     `json:"judged_candidates"`
		Unknown                               int     `json:"unknown_candidates"`
		Missing                               int     `json:"unknown_outcomes"`
		GPU                                   float64 `json:"gpu_hours"`
		UnknownGPU                            int     `json:"unknown_gpu_costs"`
	}
	for range 2 {
		replay := Delivery{Since: day, until: next, commits: commits}
		testcheck.NoError(t, replay.readRuns(trunk))
		var status struct {
			Trials map[string]map[string]counts
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(replay))(t), &status))
		got := status.Trials[day.Format(time.DateOnly)]
		if len(got) != 2 || got["row"] != (counts{Attempts: 3, Judged: 1, Negative: 1, Stopped: 2, GPU: (3 * time.Minute).Hours()}) ||
			got["ordinary"] != (counts{Attempts: 1, Negative: 1, Unknown: 1, UnknownGPU: 1}) ||
			status.Trials[next.Format(time.DateOnly)]["row"] != (counts{Attempts: 2, Positive: 1, Judged: 1, Missing: 1, GPU: time.Minute.Hours(), UnknownGPU: 1}) ||
			status.Trials[next.Format(time.DateOnly)]["malformed"] != (counts{Attempts: 1, Missing: 1, UnknownGPU: 1}) ||
			!strings.Contains(replay.String(), "invalid trial evidence invalid") || !strings.Contains(replay.String(), "judged") {
			t.Fatalf("trial delivery = %+v, %s", status.Trials, replay)
		}
		slices.Reverse(commits)
		testcheck.NoError(t, keptRecords(ctx, trunk, processlock.LandingWaits, func(runs []spent) []spent {
			slices.Reverse(runs)
			return runs
		}))
	}
}
