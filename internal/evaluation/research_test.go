package evaluation

import (
	"strings"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestResearchTasksFromLabelledSources exercises the same wire contract as a
// no-tools arm. The modeltest reading checks the complete pinned corpus.
func TestResearchTasksFromLabelledSources(t *testing.T) {
	t.Parallel()
	t.Run("AMI", func(t *testing.T) {
		// Adapted from AMI ES2004a.B.ne.1, ES2004a.sync.101, participant abstracts
		// and topic ontology, https://groups.inf.ed.ac.uk/ami/ (CC BY 4.0).
		const source = `{"kind":"generated-answer","source":"ami","schema":"overgo/ami-entities/v1","transforms":["trim-space","lowercase"],
  "research":[
    {"name":"ES2004a/1","title":"ES2004a/1","media":"file:sha256:3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f","samples":16789675,
     "passages":[{"label":"opening","text":"This was the first meeting of our team, a new project was introduced - the ddesign, manufacture and distribution of a new remote control.","end_sample":16789675}]},
    {"name":"ES2014a/1","title":"ES2014a/1","media":"file:sha256:9d29e308566b8c7be4c328f4a2998e371e5f506384f111042ec91b465f7f792c","samples":18384214,
     "passages":[{"label":"drawing exercise","text":"In this introductory meeting","end_sample":18384214}]}],
  "cases":[{"name":"ES2004a.B.ne.1","group":"ES2004a","prompt":"In ES2004a/1 from sample 175104 to 235792, what words fill the blank in ‘dim the ___ so people can see’?","answers":["lights"],"max_tokens":8}]}`
		suite := testcheck.Must(CompileSuite([]byte(source), ListingAuthorities()))(t)
		store := overgodbtest.Open(t, t.TempDir())
		publishPlanFixtureAuthorities(t, store, suite.plan)
		for answer, want := range map[string]float64{" LIGHTS ": 1, "light": 0, "lights or lamps": 0, "": 0} {
			result := testcheck.Must(suite.execute(t.Context(), store, exactGenerator{pieces: []string{answer}}))(t)
			if result.Metrics[0].Value != want {
				t.Errorf("answer %q scored %v, want %v", answer, result.Metrics, want)
			}
		}
		for from, to := range map[string]string{
			"drawing exercise":             "drawing under LIGHTS.",
			"In this introductory meeting": "lights-out",
			"dim the":                      "lights dim the",
			`"group":"ES2004a"`:            `"group":"unknown"`,
			`"answers":["lights"]`:         `"answers":["blue remote"]`,
			`["lights"]`:                   `["lights","opening"]`,
			`"samples":16789675`:           `"samples":16789674`,
		} {
			changed := strings.Replace(source, from, to, 1)
			if _, err := CompileSuite([]byte(changed), ListingAuthorities()); err == nil {
				t.Errorf("admitted %q in place of %q", to, from)
			}
		}
		changed := strings.Replace(source, "drawing exercise", "closing", 1)
		if testcheck.Must(CompileSuite([]byte(changed), ListingAuthorities()))(t).Descriptor().Plan == suite.Descriptor().Plan {
			t.Error("research documents did not bind the plan")
		}
	})
}
