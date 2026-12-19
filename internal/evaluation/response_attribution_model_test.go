//go:build modeltest

package evaluation

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestResponseAttributionAccountReplaysFromItsRecords holds the account of which activations Qwen3.5-4B's passage
// answers rest on to the records the store exported of its one admitted run, loading no model. Each record is held to
// the digest that names it and to the records it names: the run is of the parent, at the build and in the environment
// the admitted premise was measured in, and asked the inputs the arm declared and no other. Every outcome is counted
// again from the logits each change left, and the unchanged run of a case reads the same beside every layer, so what a
// change did is the change's. The counts are neutral, so the record is no reading of the model's quality.
func TestResponseAttributionAccountReplaysFromItsRecords(t *testing.T) {
	t.Parallel()
	const admitted = "394c98da6c9987a9e2e65c229a796c33cb3f076588ecd4c6281059fac7462589"
	roots := testcheck.Must(dataroot.Resolve())(t)
	read := func(name string) []byte {
		t.Helper()
		return testcheck.Must(os.ReadFile(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), ResponseAttributionKind, admitted[:16], name+".json")))(t)
	}
	named := func(name, digest string) []byte {
		t.Helper()
		data := read(name)
		if held := artifact.SHA256Hex(data); held != digest {
			t.Fatalf("the %s is kept with the digest %s, not %s", name, held, digest)
		}
		return data
	}
	var admission struct {
		Outcome string `json:"outcome"`
		Arm     struct {
			Parent      artifact.ID   `json:"parent"`
			Premise     artifact.ID   `json:"premise"`
			Development []artifact.ID `json:"development"`
		} `json:"arm"`
	}
	testcheck.NoError(t, json.Unmarshal(named("admission", admitted), &admission))
	var premise struct {
		Reference struct {
			Build       string      `json:"build"`
			Environment artifact.ID `json:"environment"`
		} `json:"reference"`
	}
	testcheck.NoError(t, json.Unmarshal(named("premise", admission.Arm.Premise.DigestHex()), &premise))
	record := testcheck.Must(runrecord.ParseEvaluation(read("record")))(t)
	run := testcheck.Must(runrecord.ParseRun(named("run", record.Run.DigestHex())))(t)
	if admission.Outcome != "admitted" || record.Recipe != admission.Arm.Parent || run.Recipe != admission.Arm.Parent || run.Outcome != runrecord.OutcomeSucceeded ||
		run.CodeCommit != premise.Reference.Build || run.Environment != premise.Reference.Environment || len(run.Inputs) == 0 || len(run.Outputs) != 1 {
		t.Fatalf("a %s run of %s at %s in %s, and the arm was %s for %s measured at %s in %s", run.Outcome, run.Recipe, run.CodeCommit, run.Environment,
			admission.Outcome, admission.Arm.Parent, premise.Reference.Build, premise.Reference.Environment)
	}
	named("plan", run.Inputs[0].DigestHex())

	var suite ResponseAttributionSuite
	testcheck.NoError(t, strictjson.DecodeBytes(read("suite"), &suite))
	compiled := testcheck.Must(compileResponseAttribution(suite))(t)
	asked := make([]artifact.ID, len(suite.Cases))
	for index, testCase := range suite.Cases {
		asked[index] = testcheck.Must(artifact.JSONID(artifact.KindEvidence, struct {
			Case string `json:"case"`
		}{testCase.Name}))(t)
	}
	slices.SortFunc(asked, artifact.CompareID)
	if declared := slices.SortedFunc(slices.Values(admission.Arm.Development), artifact.CompareID); !slices.Equal(asked, declared) {
		t.Errorf("the suite asks %v, and the arm declared %v", asked, declared)
	}

	var report ResponseAttributionReport
	testcheck.NoError(t, strictjson.DecodeBytes(named("report", run.Outputs[0].DigestHex()), &report))
	if report.Plan != run.Inputs[0] || report.Dataset != compiled.dataset || record.Dataset != compiled.dataset || len(report.Changes) != 2*len(suite.Layers) {
		t.Fatalf("the report accounts for %d changes of %s under %s, want both scopes of %d layers of %s under %s",
			len(report.Changes), report.Dataset, report.Plan, len(suite.Layers), compiled.dataset, run.Inputs[0])
	}
	for index, change := range report.Changes {
		counted := AttributedChange{Layer: suite.Layers[index/2], Scope: []string{AttributionAtFact, AttributionAtAnswer}[index%2], Cases: change.Cases}
		if counted.read(suite.Cases); !reflect.DeepEqual(counted, change) {
			t.Errorf("layer %d at the %s is kept as %s, and its logits read %s", change.Layer, change.Scope, change.Outcome, counted.Outcome)
		}
		for at, seen := range change.Cases {
			if first := report.Changes[0].Cases[at]; seen.Name != suite.Cases[at].Name || seen.Before != first.Before || seen.ProtectedBefore != first.ProtectedBefore {
				t.Errorf("layer %d at the %s: the unchanged run of %s reads %v and %v, beside the first layer %v and %v", change.Layer, change.Scope, seen.Name,
					seen.Before, seen.ProtectedBefore, first.Before, first.ProtectedBefore)
			}
		}
		t.Logf("layer %2d at the %-6s %-10s %d of %d right answers back, %d lost, %d protected lost", change.Layer, change.Scope, change.Outcome, change.Wins, len(change.Cases), change.Losses, change.ProtectedLosses)
	}
	if counts := responseAttributionMetrics(report.Changes); !reflect.DeepEqual(record.Metrics, counts) {
		t.Errorf("the record keeps %+v, and the account counts %+v", record.Metrics, counts)
	}
}
