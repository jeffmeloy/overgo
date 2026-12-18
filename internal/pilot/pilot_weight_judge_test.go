package pilot

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWeightJudgmentBindsAllPairsAndCosts checks that a failed source is
// never counted as a completed pair and that replay charges every render.
func TestWeightJudgmentBindsAllPairsAndCosts(t *testing.T) {
	t.Parallel()
	type matched interface {
		weightPairs(PilotDraws) ([][2]PilotDraw, pilotCost, error)
	}
	n := evaluation.GroupedGainRule().FewestFamilies
	var p weightPanel
	var items []evaluation.TIFAItem
	for i := range 2 * n {
		name := fmt.Sprintf("family-%d", i)
		items = append(items, evaluation.TIFAItem{ID: name, Caption: name, Questions: []evaluation.TIFAQuestion{{Question: "visible?", Choices: []string{"yes", "no"}, Answer: "yes"}}})
	}
	var err error
	p.Depth, p.Retention, p.SourceSeeds, err = weightFamilies(nil, items)
	testcheck.NoError(t, err)
	judge, ok := any(p).(matched)
	if !ok {
		t.Fatal("no weight judge for the frozen pairs")
	}
	var recorded PilotDraws
	add := func(arm string, d DevelopmentDraw, seed uint64) {
		name := d.Family + "/" + arm
		recorded.Draws = append(recorded.Draws, PilotDraw{Arm: arm, Case: testcheck.Must(artifact.JSONID(artifact.KindEvidence, d))(t), Seed: seed,
			Run: testutil.ArtifactID(t, artifact.KindRun, name), Image: testutil.ArtifactID(t, artifact.KindOutput, name), Request: testutil.ArtifactID(t, artifact.KindFile, name),
			pilotExpense: pilotExpense{Wall: 2, Device: 1, CPU: 3, Peak: 4}})
	}
	for i, d := range p.Depth {
		add("native", d, p.SourceSeeds[i])
	}
	for i, d := range slices.Concat(p.Depth, p.Retention) {
		for j := range 2 {
			add([]string{"moss-control", "compiled"}[(i+j)%2], d, d.Seed)
		}
	}
	pairs, cost, err := judge.weightPairs(recorded)
	if err != nil || len(pairs) != 2*n || cost.Wall != time.Duration(10*n) || cost.CPU != time.Duration(15*n) || cost.Device != time.Duration(5*n) || cost.Peak != 4 || cost.Failures != 0 {
		t.Fatal("unaccounted render", len(pairs), cost, err)
	}
	for i, pair := range pairs {
		if pair[0].Arm != "moss-control" || pair[1].Arm != "compiled" || pair[0].Case != pair[1].Case || pair[0].Seed != pair[1].Seed {
			t.Fatal("unmatched case", i)
		}
	}
	for _, edit := range []func([]PilotDraw){
		func(d []PilotDraw) { d[n].Seed++ }, func(d []PilotDraw) { d[0].Seed = d[n].Seed },
		func(d []PilotDraw) { d[n].Run = d[0].Run }, func(d []PilotDraw) { d[n].Device = d[n].Wall + 1 },
		func(d []PilotDraw) { d[n].Case = d[n+2].Case }, func(d []PilotDraw) { d[n], d[n+1] = d[n+1], d[n] },
	} {
		bad := recorded
		bad.Draws = slices.Clone(recorded.Draws)
		edit(bad.Draws)
		if _, _, err := judge.weightPairs(bad); err == nil {
			t.Fatal("accepted changed run, family, charge or order")
		}
	}
	recorded.Draws[0].Image = artifact.ID{}
	recorded.Draws[0].Failure = "lost"
	recorded.Draws = slices.Delete(recorded.Draws, n, n+2)
	pairs, cost, err = judge.weightPairs(recorded)
	if err != nil || len(pairs) != 2*n || pairs[0] != [2]PilotDraw{} || cost.Failures != 1 || cost.Device != time.Duration(5*n-2) {
		t.Fatal("dropped failed source", cost, err)
	}
}
