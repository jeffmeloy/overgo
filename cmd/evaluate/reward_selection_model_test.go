//go:build modeltest

package main

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
	"overgo/internal/trainingworkflow"
)

// The census shuffles distinct, training-only problems before drawing. In
// each adjacent pair, the first is therefore uniform. Prefer the second
// only when its development solve share gives a higher probability of a
// mixed group. For equal draw counts 1-p^n-(1-p)^n increases up to 1/2
// and is symmetric, so comparing minority counts is exact. On a tie both
// arms take the same item and share the same fresh reporting draws.
func chooseRewardPair(a, b evaluation.MathDraws) int {
	minority := func(g evaluation.MathDraws) int { return min(g.Passed, len(g.Seeds)-g.Passed) }
	if minority(b) > minority(a) {
		return 1
	}
	return 0
}

func TestRewardPairUsesOnlyDevelopmentSolves(t *testing.T) {
	t.Parallel()
	for _, tc := range [][3]int{{0, 0, 0}, {4, 0, 0}, {1, 3, 0}, {3, 2, 1}, {2, 4, 0}, {0, 3, 1}} {
		group := func(p int) evaluation.MathDraws { return evaluation.MathDraws{Passed: p, Seeds: []int64{1, 2, 3, 4}} }
		if chooseRewardPair(group(tc[0]), group(tc[1])) != tc[2] {
			t.Fatal(tc)
		}
	}
}

func TestRewardSelectionAgainstMatchedRandom(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	read := func(name, sha string) trainingworkflow.MathReport {
		body := testcheck.Must(os.ReadFile(roots.References("reward-math", name+".json")))(t)
		if artifact.SHA256Hex(body) != sha {
			t.Fatalf("%s reading differs", name)
		}
		var report trainingworkflow.MathReport
		testcheck.NoError(t, json.Unmarshal(body, &report))
		return report
	}
	sweep := read("sweep", "c935ef1f91092f43f29b040f645511afd05899574dff271547823f0852dea13a")
	report := read("report", "0d08935b1d26e65e035e8e4869fc69db23938f760db198a8c289ae1f9b05aa6a")
	// These immutable reports were checked against the training-use census
	// and rescored from the saved OvergoDB draws at capture. Replay the
	// comparison without granting a test access to the live store.
	dev, held := sweep.Base, report.Base
	sweep.Base, report.Base = nil, nil
	if !reflect.DeepEqual(sweep, report) || !sweep.Policy.Valid() || sweep.HeldMathCases == 0 ||
		dev == nil || held == nil || dev.Code == held.Code || dev.Model != held.Model || len(sweep.Sample) != 32 {
		t.Fatal("need the same model, separate draws and the complete development panel")
	}
	seeds := map[int64]bool{}
	for _, reading := range []*trainingworkflow.MathReading{dev, held} {
		if len(reading.Groups) != len(sweep.Sample) || len(reading.Trace.Groups) != len(sweep.Sample) {
			t.Fatal("partial panel")
		}
		var tokens uint64
		for i, g := range reading.Groups {
			tokens += g.Tokens
			if g.Tokens != reading.Trace.Groups[i].Tokens || g.Mixed() != reading.Trace.Groups[i].Mixed {
				t.Fatal("draw and trace disagree")
			}
			if len(g.Seeds) != 4 || reading == dev && g.Replayed != 0 || g.Tokens == 0 || g.Tokens > 4*512 || reading.Trace.Groups[i].Draw <= 0 {
				t.Fatal("incomplete draw or missing cost")
			}
			for _, s := range g.Seeds {
				if seeds[s] {
					t.Fatal("reused reporting or development draw")
				}
				seeds[s] = true
			}
		}
		if tokens != reading.Trace.SampledTokens || reading.Draws != 4*len(sweep.Sample) {
			t.Fatal("incomplete token or draw accounting")
		}
	}
	// Both policies are evaluated on the same bank. Debit every sweep
	// and reporting token and second, including the unselected members.
	// Also show the price of running uniform alone without the sweep.
	var tasks []evaluation.PairedTask
	changed := 0
	for i := 0; i < len(dev.Groups); i += 2 {
		selected := i + chooseRewardPair(dev.Groups[i].MathDraws, dev.Groups[i+1].MathDraws)
		if selected != i {
			changed++
		}
		arm := func(j int) []evaluation.ArmAttempt {
			cost := held.Trace.Groups[j]
			return []evaluation.ArmAttempt{{Solved: held.Groups[j].Mixed(), OutputTokens: int(cost.Tokens), Card: cost.Draw + cost.Score}}
		}
		tasks = append(tasks, evaluation.PairedTask{ID: sweep.Sample[i], Group: sweep.Sample[i], Reference: arm(i), Candidate: arm(selected)})
	}
	paired := testcheck.Must(evaluation.CompareArms("DAPO-Math-17k", "training development problems, independent reporting draws", tasks))(t)
	elapsed := func(r *trainingworkflow.MathReading) time.Duration { return r.Trace.Generation + r.Trace.Scoring }
	// The first reporting invocation was interrupted. The scheduler
	// brackets its entire turn between 05:38:56 and 05:41:18 EST.
	// Charge both arms that full interval with one second for timestamp
	// resolution, plus one possible uncommitted four-draw group. Only
	// complete saved outputs count as observations.
	const priorWall = 143 * time.Second
	const partialTokens = 4 * 512
	seconds := elapsed(dev) + elapsed(held) + priorWall
	tokens := dev.Trace.SampledTokens + held.Trace.SampledTokens
	t.Logf("development %d/%d correct, %d mixed, %d tokens %s. Independent draws %d/%d correct, %d mixed, %d tokens, resumed wall %s", dev.Passed, dev.Draws, dev.Trace.Mixed, dev.Trace.SampledTokens, elapsed(dev), held.Passed, held.Draws, held.Trace.Mixed, held.Trace.SampledTokens, elapsed(held))
	t.Logf("recovered %d draws (%d tokens), shared assessment %d recorded tokens, upper charge %d tokens %s. Changed %d/%d, uniform %d mixed, selected %d mixed, wins/losses/ties %d/%d/%d tail %g", held.Replayed, held.ReplayedTokens, tokens, tokens+partialTokens, seconds, changed, len(tasks), paired.Reference.Solved, paired.Candidate.Solved, paired.Wins, paired.Losses, paired.Ties, paired.GainTail)
	t.Logf("selected reporting items cost %d tokens in both arms, solve-rate selection alone needs an additional %d tokens and %s for the sweep", paired.Reference.OutputTokens, dev.Trace.SampledTokens, elapsed(dev))
	t.Logf("informative groups per million charged tokens, uniform %.2f, selected %.2f. Paired verdict %s", 1e6*float64(paired.Reference.Solved)/float64(tokens+partialTokens), 1e6*float64(paired.Candidate.Solved)/float64(tokens+partialTokens), paired.Verdict)
	if changed != 0 || paired.Reference.OutputTokens != paired.Candidate.OutputTokens || paired.Ties != uint64(len(tasks)) || paired.GainTail != 1 {
		t.Fatalf("expected no selection signal on pinned draws: %+v", paired)
	}
}
