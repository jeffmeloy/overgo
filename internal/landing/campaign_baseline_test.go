package landing

import (
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

func TestCampaignBaselineReportedWithoutRefusal(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{
		"internal/p/p.go": emptyPackage,
		"skill.md":        "# Intent\n- rule one\n",
	})
	baseline := testcheck.Must(plan.MeasureCampaignSize(fixture.repo))(t)
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Baseline = &baseline
		document.Items[0].Class = plan.ClassConsolidation
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "baseline")

	// Growing production code on a consolidation row is no longer refused;
	// instead the rules detail reports the delta against the campaign baseline.
	fixture.write("internal/p/p.go", oneFunction)
	l := fixture.candidate()
	testcheck.NoError(t, l.rules(t.Context()))
	if got := l.details["rules"]; !strings.Contains(got, "vs baseline: production ") || !strings.Contains(got, "(+") {
		t.Fatalf("rules detail = %q, want vs baseline pressure delta", got)
	}
}
