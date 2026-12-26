package main

import (
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// The untagged gate cannot open the live export. Pin the reading used for the
// per-case analysis and check its stage counts and independent audit here.
func TestRepairEditorBaseline(t *testing.T) {
	scope := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	search := testcheck.Must(heldSearch())(t).Run
	run := scope.Run
	if run == nil || search == nil || scope.Search != search.Receipt || !run.Protocol.identical(search.Protocol) ||
		run.Protocol.Rule != scopedRule || run.Protocol.Worker != presenceWorker ||
		run.Receipt.DigestHex() != "6859edb8d0fd0d533a10773658b3674881fdb8eaf5a4b4689812d2969919de77" {
		t.Fatal("expected the scoped Qwen4-35B-A3B reading used for the editor baseline")
	}
	s := run.Stages
	if run.Attempts != 41 || s.Reproduced != 41 || s.ReadLine != 38 || s.EditedLine != 29 ||
		run.Tested != 34 || s.Submitted != 154 || s.Tested != 95 || s.BuildOrIncomplete != 29 ||
		s.AssertionFailed != 53 || s.Verified != 13 || len(s.WallLimitRanks) != 10 {
		t.Fatalf("%d attempts, %d cases tested, stages %+v", run.Attempts, run.Tested, s)
	}

	audit := solveAudit{Rule: auditRule, Reading: run.Receipt, Reviews: artifact.SHA256Hex(reviewsHeld), Solves: run.Audited}
	if id := testcheck.Must(artifact.JSONID(artifact.KindEvidence, audit))(t); id != run.Audit || len(audit.Solves) != s.Verified {
		t.Fatalf("audit %s covers %d verified patches, want %s covering %d", id, len(audit.Solves), run.Audit, s.Verified)
	}
	var retained, withdrawn []int
	for _, r := range testcheck.Must(frozenPanel())(t).Repairs {
		if r.Case == nil {
			continue
		}
		if audit.withdrawn(r.Case.Base) {
			withdrawn = append(withdrawn, r.Rank)
		} else if slices.ContainsFunc(audit.Solves, func(s auditedSolve) bool { return s.Base == r.Case.Base }) {
			retained = append(retained, r.Rank)
		}
	}
	if !slices.Equal(retained, []int{6, 14, 19, 20, 35, 36, 38, 40, 55, 71, 75}) ||
		!slices.Equal(withdrawn, []int{26, 41}) || !slices.Equal(withdrawn, s.Withdrawn) {
		t.Fatalf("retained ranks %v, withdrawn %v, reported withdrawals %v", retained, withdrawn, s.Withdrawn)
	}

	// Reading.CardWall includes all attempts. The placebo screen needs four net credits at equal cost.
	const card time.Duration = 4494122316566
	const minimum = 4
	t.Logf("card per audited fix %v, at +%d net %v", card/time.Duration(len(retained)), minimum, card/time.Duration(len(retained)+minimum))
	for _, pair := range []struct {
		gained, lost int
		advance      bool
	}{{50, 57, false}, {5, 2, false}, {6, 2, true}} {
		if (pair.gained-pair.lost >= minimum) != pair.advance {
			t.Errorf("wrong screen decision for %+v", pair)
		}
	}
}
