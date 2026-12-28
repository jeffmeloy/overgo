package evaluation

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Every call starts from the durable store. The bridge from the proposer to
// the judge is just the evidence ID printed before any verdict exists.
func TestForecastScoredAgainstPriorRate(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	dir := filepath.Dir(roots.Store)
	binary := filepath.Join(dir, "evaluate")
	build := processcontrol.Command{Path: "go", Args: []string{"build", "-o", binary, "../../cmd/evaluate"}}
	if out, err := processcontrol.CombinedOutput(t.Context(), build); err != nil {
		t.Fatalf("building evaluate: %v\n%s", err, out)
	}
	run := func(accept bool, flag, input string) []byte {
		t.Helper()
		arg := input
		if flag != "-edit-forecasts" {
			arg = filepath.Join(dir, "request.json")
			testcheck.NoError(t, os.WriteFile(arg, []byte(input), 0600))
		}
		out, err := processcontrol.Output(t.Context(), processcontrol.Command{
			Path: binary, Args: []string{flag, arg}, Env: dataroot.EnvWith(os.Environ(), dir),
		})
		if (err == nil) != accept {
			t.Fatalf("evaluate %s %s: got %s, %v, want accepted=%v", flag, input, out, err, accept)
		}
		return out
	}
	proposal := func(trial, group, p string) string {
		return fmt.Sprintf(`{"trial":%q,"proposer":"solver","group":%q,"probability":%s}`, trial, group, p)
	}
	freeze := func(input string) artifact.ID {
		t.Helper()
		var id artifact.ID
		testcheck.NoError(t, json.Unmarshal(run(true, "-edit-forecast", input), &id))
		return id
	}
	verdict := func(trial string, id artifact.ID, success bool) string {
		return fmt.Sprintf(`{"trial":%q,"forecast":%q,"success":%t}`, trial, id, success)
	}
	type score struct{ PriorRate, ForecastErrorSquared, PriorErrorSquared float64 }
	type reading struct {
		Trials []struct {
			Forecast                          artifact.ID
			ForecastSequence, VerdictSequence uint64
			Success                           *bool
			Score                             *score
		}
		Completed, Successes, Scored, Wins, Losses, Ties int
		Power                                            AuditPower
		GainTail                                         float64
		Verdict                                          string
	}
	read := func(proposer string) (r reading) {
		t.Helper()
		testcheck.NoError(t, json.Unmarshal(run(true, "-edit-forecasts", proposer), &r))
		return r
	}

	first := proposal("z", "lead", "0")
	id := freeze(first)
	if r := read("solver"); len(r.Trials) != 1 || r.Trials[0].Forecast != id || r.Trials[0].ForecastSequence == 0 || r.Trials[0].VerdictSequence != 0 || r.Trials[0].Success != nil || r.Completed != 0 || r.Scored != 0 {
		t.Fatalf("open forecast scored or missing: %+v", r)
	}
	run(false, "-edit-forecast", proposal("next", "a", "1"))
	run(false, "-edit-verdict", verdict("other", id, true))
	run(false, "-edit-verdict", fmt.Sprintf(`{"trial":"z","forecast":%q}`, id))
	run(true, "-edit-verdict", verdict("z", id, true))
	run(false, "-edit-forecast", proposal("z", "lead", "1"))
	run(false, "-edit-forecast", proposal("z", "new group", "0"))
	run(false, "-edit-verdict", verdict("z", id, false))
	if freeze(first) != id {
		t.Fatal("retry changed the forecast")
	}
	run(true, "-edit-verdict", verdict("z", id, true))
	if r := read("solver"); r.Completed != 1 || r.Successes != 1 || r.Scored != 0 || r.Trials[0].Score != nil || r.Power != SignPower(0) || r.Verdict != "inapplicable" {
		t.Fatalf("first trial must only seed the rate: %+v", r)
	}

	for _, bad := range []string{
		proposal("", "a", "0"), proposal("bad", " ", "1"), proposal("bad", "a", "-0.01"),
		proposal("bad", "a", "1.01"), proposal("bad", "a", "null"), proposal("bad", "a", "NaN"),
		`{"trial":"bad","proposer":"solver","group":"a"}`,
		`{"trial":"bad","proposer":"solver","group":"a","probability":1,"success":true}`,
	} {
		run(false, "-edit-forecast", bad)
	}

	// A different proposer's failure must not enter the rate. The solver's
	// first two scored trials share a group and therefore just one flip.
	other := freeze(`{"trial":"other","proposer":"second","group":"a","probability":0.5}`)
	run(true, "-edit-verdict", verdict("other", other, false))
	for i, group := range []string{"a", "a", "b", "c", "d", "e"} {
		trial := fmt.Sprint(i)
		next := freeze(proposal(trial, group, "0"))
		if i == 0 {
			run(false, "-edit-verdict", verdict(trial, id, true))
		}
		run(true, "-edit-verdict", verdict(trial, next, false))
		if i == 4 {
			if r := read("solver"); r.Wins != 5 || r.Power != SignPower(4) || r.GainTail != 1.0/16 || r.Verdict != "inapplicable" {
				t.Fatalf("five wins on four groups: %+v", r)
			}
		}
	}
	r := read("solver")
	for i, trial := range r.Trials {
		if trial.ForecastSequence >= trial.VerdictSequence || i > 0 && r.Trials[i-1].VerdictSequence >= trial.ForecastSequence {
			t.Fatalf("trial %d was not predicted between verdicts: %+v", i, trial)
		}
	}
	if r.Completed != 7 || r.Successes != 1 || r.Scored != 6 || r.Wins != 6 || r.Power != SignPower(5) || r.GainTail != 1.0/32 || r.Verdict != "gain" {
		t.Fatalf("six wins on five groups: %+v", r)
	}
	if *r.Trials[1].Score != (score{1, 0, 1}) || *r.Trials[2].Score != (score{0.5, 0, 0.25}) {
		t.Fatalf("baseline includes the outcome or another proposer: %v %v", r.Trials[1].Score, r.Trials[2].Score)
	}
	// A loss cancels e's sole win. An equal prediction contributes a tie.
	for i, p := range []string{"0", "0.25"} {
		trial := fmt.Sprintf("late%d", i)
		run(true, "-edit-verdict", verdict(trial, freeze(proposal(trial, "e", p)), true))
	}
	if r := read("solver"); r.Scored != 8 || r.Wins != 6 || r.Losses != 1 || r.Ties != 1 || r.GainTail != 1.0/16 || r.Verdict == "gain" || *r.Trials[8].Score != (score{0.25, 0.5625, 0.5625}) {
		t.Fatalf("lost the cancellation, tie or success error: %+v", r)
	}

	// Even a positive probability whose square underflows is strictly
	// worse on failure than the second proposer's prior rate of zero.
	for i, p := range []string{"1e-200", "1", "1", "1", "1"} {
		trial := fmt.Sprintf("miss%d", i)
		input := fmt.Sprintf(`{"trial":%q,"proposer":"second","group":%q,"probability":%s}`, trial, trial, p)
		run(true, "-edit-verdict", verdict(trial, freeze(input), false))
	}
	if r := read("second"); r.Losses != 5 || r.Verdict != "loss" {
		t.Fatalf("expected five losses against a perfect baseline: %+v", r)
	}

	// Even a correctly addressed verdict cannot vouch for a forecast
	// inserted alongside it by a writer bypassing the command.
	f := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.edit-forecast.v1"}.ContentBytes([]byte(proposal("backfill", "f", "1"))))(t)
	v := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.edit-verdict.v1"}.ContentBytes([]byte(verdict("backfill", f.Descriptor.ID, true))))(t)
	testcheck.Must(artifact.Publish(t.Context(), store, artifact.Batch{Key: "backfill", Contents: []artifact.Content{f, v}}))(t)
	run(false, "-edit-forecasts", "solver")
}
