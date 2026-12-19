//go:build modeltest

package pilot

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/testcheck"
)

// TestQwen4PanelFreezesOpenControls checks the original matched judgments
// before rendering and exercises the stop rule on counterfactual answers.
func TestQwen4PanelFreezesOpenControls(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	_, slice := recordedDevelopment(t)
	q := QualifiedRelease{slice: slice}
	report := studyReading[TemplateResult](t, "matched-donors/result", "matched-donors/result-replay")
	id := report.Receipt
	report.Receipt = artifact.ID{}
	if id.String() != MatchedDonorResult || testcheck.Must(artifact.JSONID(artifact.KindEvidence, report))(t) != id {
		t.Fatal("changed donor panel", id)
	}
	native := report.Controls[0]
	donor := testcheck.Must(artifact.ParseID("recipe:sha256:5b211e325d7054858d3e05d3b3c362c9e479bc90aa939f29c2085f0370b4e7ec"))(t)
	policy := testcheck.Must(q.bridgeAudit(donor, native))(t)
	if policy.Fresh != 10 || policy.Development.Room != 2 || policy.Development.BestTail != 0.25 || policy.Development.Possible() || policy.Tie != "keep native on a tie or uncertainty, no memory exception" || policy.Fallback != slice.Declaration.Native.Recipe {
		t.Fatal("wrong power or fallback", policy)
	}
	var render []string
	panel := TemplateCalibration{Bridge: &policy}
	for _, name := range qwen4Order {
		if panel.renders(name) {
			render = append(render, name)
		}
	}
	if !slices.Equal(render, []string{"native", "matched-2b", "matched-4b", "published-format", "cached-native"}) {
		t.Fatal("changed comparisons", render)
	}
	cases := slice.Cases(composition.DevelopmentView)
	arms := []PilotReading{native, report.Judged.Arms[1], report.Judged.Arms[2], native, native}
	arms[3].Arm = "published-format"
	arms[4].Arm = "cached-native"
	arms[4].Cases = slices.Clone(native.Cases)
	check := func(cost pilotCost, want bool) {
		t.Helper()
		arms[4].countAnswers()
		got := testcheck.Must(screenBridge(cases, arms, cost))(t)
		if got.MayAudit != want || got.Questions != 20 || got.TIFA["matched-2b"] != 9 || got.TIFA["native"] != 7 {
			t.Fatal("changed paired screen", got)
		}
	}
	check(pilotCost{}, false)
	for i := range arms[4].Cases {
		arms[4].Cases[i].Photo = true
	}
	check(pilotCost{}, false)
	for i := range arms[4].Cases {
		arms[4].Cases[i].Spatial = true
	}
	check(pilotCost{}, true)
	check(pilotCost{Failures: 1}, false)
	for i := range arms[4].Cases {
		if native.Cases[i].Spatial {
			arms[4].Cases[i].Spatial = false
			break
		}
	}
	check(pilotCost{}, false)
	if _, err := q.bridgeAudit(donor, PilotReading{Arm: "native", Cases: native.Cases[1:]}); err == nil {
		t.Fatal("accepted partial denominator")
	}
}
