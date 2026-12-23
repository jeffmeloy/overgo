package main

import (
	"encoding/json"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestWorkerQualificationReceipts holds the kept table of the worker's qualification to the frozen repairs and to
// the rule, by its own reading of both. Each stage's protocol must bind the cases and controls frozen for that
// stage, the worker and the level the spent ladder measured, and the frozen budget, and digest to the series its
// receipt was published under. Stage two stands only behind a stage one that verified none, and the verdict is the
// rule's: qualified on a verified repair that kept its credit through the audit, a failed premise on none in both
// stages. A table still pending is no result.
func TestWorkerQualificationReceipts(t *testing.T) {
	const rule = "The worker qualifies on the first verified repair of a frozen fresh stage, at the read-only tests level, one budget a task and zero credit. Stage two runs only after stage one verified none. With none verified in both stages the premise has failed, and the steps that build on a qualified worker are retired."
	var table struct {
		Rule string
		Runs []struct {
			Stage                    int
			Protocol                 presenceProtocol
			Series, Receipt          artifact.ID
			Attempts, Tested, Solved int
			Verdict                  string
			Stages                   json.RawMessage
			Audit                    artifact.ID
			Audited                  []json.RawMessage
		}
		Verdict string
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_qualification.json", &table))
	frozen := testcheck.Must(frozenRepairs())(t)
	solved := 0
	for i, run := range table.Runs {
		p := run.Protocol
		if run.Stage != i+1 || solved > 0 {
			t.Fatalf("stage %d stands at place %d, behind %d verified repairs", run.Stage, i+1, solved)
		}
		cases := frozen.stage(run.Stage)
		selection, controls, err := freshBinding(cases)
		testcheck.NoError(t, err)
		if len(cases) != len(presencePins) || p.Selection != selection.String() || p.Controls != controls.DigestHex() || p.Panel != presencePanel ||
			p.Rule != fmt.Sprintf("%s; stage %d of 2", freshRule, run.Stage) {
			t.Fatalf("stage %d ran other cases or controls than the ones frozen for it", run.Stage)
		}
		if p.Search.DigestHex() != freshWorker || p.Information != showTests || p.Wall != frozen.Budget || !p.PositiveControls {
			t.Fatalf("stage %d ran worker %s at level %q for %v a task", run.Stage, p.Search, p.Information, p.Wall)
		}
		if series := testcheck.Must(artifact.JSONID(artifact.KindProfile, p))(t); series != run.Series || run.Receipt == (artifact.ID{}) {
			t.Fatalf("stage %d is not the series %s its protocol binds", run.Stage, series)
		}
		// The audit takes back the credit of a verified patch that broke something else (Withdrawn), and the rule's
		// verified repair is one that kept it.
		var stages struct {
			Verified  int
			Withdrawn []int
		}
		testcheck.NoError(t, json.Unmarshal(run.Stages, &stages))
		if run.Attempts != len(cases) || run.Tested > run.Attempts || run.Solved > run.Tested || run.Solved != stages.Verified || (run.Solved == 0) != (run.Verdict == p.zeroVerdict()) ||
			len(stages.Withdrawn) > run.Solved {
			t.Fatalf("stage %d counts %d solved of %d tested with verdict %q", run.Stage, run.Solved, run.Tested, run.Verdict)
		}
		solved += run.Solved - len(stages.Withdrawn)
	}
	want := "failed premise"
	switch {
	case solved > 0:
		want = "qualified"
	case len(table.Runs) < 2:
		t.Fatalf("the qualification is pending: %d stages ran and verified none", len(table.Runs))
	}
	if table.Rule != rule || table.Verdict != want || len(table.Runs) > 2 {
		t.Fatalf("the table says %q of %d stages that verified %d, and the rule says %q", table.Verdict, len(table.Runs), solved, want)
	}
}
