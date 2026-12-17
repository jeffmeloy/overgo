package evaluation

import (
	"math"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/testcheck"
)

// TestPilotSearchFreezesOnePassAndChargesSharedAttempts exercises the one
// paired seed per family, including a lost fit and an identical later arm.
func TestPilotSearchFreezesOnePassAndChargesSharedAttempts(t *testing.T) {
	t.Parallel()
	id := func(kind artifact.Kind, name string) artifact.ID { return planID(t, kind, name) }
	names := []string{"native", "donor-control", "shuffled-match", "scaled-procrustes", "ridge", "robust"}
	var cases []SliceCase
	for _, family := range []string{"rare", "common"} {
		a, b := family+"1", family+"2"
		for _, pair := range [][2]string{{a, b}, {b, a}} {
			cases = append(cases, SliceCase{Name: pair[0], Swaps: pair[1], Protected: family == "rare", Seed: uint64(len(cases)/2 + 1)})
		}
	}
	charge := pilotExpense{Device: time.Second, CPU: time.Second, Wall: 2 * time.Second, Peak: 5}
	receipt := id(artifact.KindEvidence, "pass")
	projection := id(artifact.KindEvidence, "projection")
	draws := PilotDraws{Projection: projection, Witness: PilotDraw{Run: id(artifact.KindRun, "parity"), pilotExpense: charge}}
	old := charge
	old.Failure = "failed parity"
	judged := PilotJudgments{Projection: projection, PriorFailures: map[string]pilotExpense{id(artifact.KindRun, "old").String(): old}}
	var pool []PilotArm
	for i, name := range names {
		arm := PilotArm{Name: name, Eligible: i >= 3, Factors: id(artifact.KindOutput, name), Trials: []ridgeTrial{{}}}
		reading := PilotReading{Arm: name, Plan: id(artifact.KindProfile, name), Report: id(artifact.KindEvaluation, name), Wall: charge.Wall, CPU: charge.CPU, Device: charge.Device, Peak: 8}
		if i == 4 {
			arm.Eligible, arm.Failure = false, "failed solve"
			reading = PilotReading{Arm: name, Failure: arm.Failure}
		} else {
			source := name
			if i == 5 {
				source = names[3]
				reading.Plan, reading.Report = judged.Arms[3].Plan, judged.Arms[3].Report
			}
			for j, c := range cases {
				d := PilotDraw{Arm: name, Case: testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t), Run: id(artifact.KindRun, source+c.Name), Seed: c.Seed, pilotExpense: charge}
				draws.Draws = append(draws.Draws, d)
				right := j == 0 || i == 1 || i == 2 || i >= 3 && j == 2
				reading.Cases = append(reading.Cases, PilotVerdict{Case: d.Case, Family: c.Name[:len(c.Name)-1], Run: d.Run, Photo: true, Spatial: right})
				reading.Photo++
				if right {
					reading.Spatial++
					reading.Joint++
				}
			}
		}
		pool = append(pool, arm)
		judged.Arms = append(judged.Arms, reading)
	}
	slice := ControlSlice{Declaration: ControlSliceDeclaration{ID: id(artifact.KindProfile, "slice"), Protocol: SliceProtocol{Pool: names, Progression: []ProgressionLevel{{Name: "combined constraints"}}}}, search: map[composition.SearchView][]SliceCase{composition.DevelopmentView: cases}}
	run := func() (PilotSearch, error) {
		return slice.choosePilots(receipt, pilotCost{Wall: charge.Wall, CPU: charge.CPU, Device: charge.Device, Peak: charge.Peak}, pool, draws, judged)
	}
	got := testcheck.Must(run())(t)
	// Four distinct panels of four draws and one judgment, plus setup,
	// the original failed witness and the successful witness.
	if got.Cap != 23*time.Second || got.Combined.Arm != names[3] || got.Combined.Through != 4 || got.Fixed.Through != 6 || got.Fixed.Joint != 2 ||
		got.Fixed.Device != got.Cap || got.Combined.Device != got.Cap || got.Fixed.Peak != 8 || got.Fixed.Wall != 2*got.Cap || got.Fixed.CPU != got.Cap || got.Fixed.Failures != 2 {
		t.Fatal("changed scope, double charge or control selection", got)
	}
	// A fresh later attempt costs another panel even when it scores the same.
	for i := range cases {
		last := &draws.Draws[len(draws.Draws)-len(cases)+i]
		last.Run = id(artifact.KindRun, "new"+cases[i].Name)
		judged.Arms[5].Cases[i].Run = last.Run
	}
	judged.Arms[5].Plan = id(artifact.KindProfile, "new")
	got = testcheck.Must(run())(t)
	if got.Cap != 28*time.Second || got.Combined.Device != 23*time.Second {
		t.Fatal("lost prefix savings", got)
	}
	for _, i := range []int{3, 5} {
		judged.Arms[i].Spatial--
		judged.Arms[i].Joint--
		judged.Arms[i].Cases[2].Spatial = false
	}
	got = testcheck.Must(run())(t)
	if got.Fixed.Arm != "native" || got.Combined != got.Fixed || got.Combined.Through != len(pool) {
		t.Fatal("controls or ties displaced native or claimed early savings", got)
	}
	judged.Arms[1].Arm = "substitute"
	if _, err := run(); err == nil {
		t.Fatal("changed control order accepted")
	}
	judged.Arms[1].Arm = names[1]
	judged.Arms[1].Joint++
	if _, err := run(); err == nil {
		t.Fatal("search accepted totals its case answers do not support")
	}
	judged.Arms[1].Joint--
	draws.Draws[0].Seed++
	if _, err := run(); err == nil {
		t.Fatal("accepted substituted search seed")
	}
	draws.Draws[0].Seed--
	judged.Arms[3].Cases[0].Run = draws.Witness.Run
	if _, err := run(); err == nil {
		t.Fatal("accepted unpaired result")
	}
	judged.Arms[3].Cases[0].Run = draws.Draws[3*len(cases)].Run
	charge.Wall = time.Duration(math.MaxInt64)
	if _, err := run(); err == nil {
		t.Fatal("wrapped search budget")
	}
}
