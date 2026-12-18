package pilot

import (
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func repairFixture() (repairSource, []repairCommit) {
	id := func(i int) string { return fmt.Sprintf("%08x%032x", i, i) }
	history := repairSource{Build: id(100), Through: id(8)}
	var commits []repairCommit
	add := func(r repairAttempt) {
		r.Start = time.Unix(int64(len(history.Attempts)+1), 0).UTC()
		r.Wall = 2
		history.Attempts = append(history.Attempts, r)
	}
	for i := 1; i <= 8; i++ {
		c := repairCommit{id: id(i), parent: id(i - 1), rows: fmt.Sprintf("experiment/task-%d", i)}
		if i == 1 {
			c.rows += ",pair/other"
		}
		c.body = fmt.Sprintf("fix\n\nChecked by undoing:\n- with file.go restored to %.12s, go test ./p -run TestHidden%d fails: FAILED on an assertion: caught\n\n", c.parent, i)
		switch i {
		case 1:
			c.body += "Proposer: local\n\nPlan, since the last landing:\n- decision cap answered: question Answer: choice\n\nPredicted effect:\n- throughput\n\nMeasured effect:\n- unresolved\n\n"
			add(repairAttempt{Rows: c.rows, Kind: "commit", Outcome: "verify", CPU: 2})
			add(repairAttempt{Rows: c.rows, Kind: "preflight", Outcome: "preflight"})
			add(repairAttempt{Rows: "other/not-landed", Kind: "commit", Outcome: "test", CPU: 1})
		case 3:
			c.body += "Undo-Evidence: none\n"
		case 4:
			c.body = strings.Replace(c.body, "caught\n", "caught\n- none run: no production Go\n", 1)
		}
		commits = append(commits, c)
		if i != 5 {
			add(repairAttempt{Rows: c.rows, Kind: "commit", Outcome: "landed", Base: c.parent, Commit: c.id, CPU: 3})
		}
	}
	return history, commits
}

func TestRepairPanelFreezesChronologicalWavesAndHarness(t *testing.T) {
	t.Parallel()
	s, commits := repairFixture()
	source := testcheck.Must(artifact.JSONID(artifact.KindEvidence, s))(t)
	p := testcheck.Must(s.assemble(commits, source))(t)
	if p.Summary.Verified != 5 || !slices.Equal(p.Summary.Waves, []int{2, 2, 1}) || p.Summary.Excluded["missing gate record"] != 1 || p.Summary.Excluded["no complete assertion proof"] != 2 {
		t.Fatal("counted an unproved repair", p.Summary)
	}
	for i, n := range []int{0, 1, 5, 6, 7} {
		task := p.Tasks[i]
		if task.Base != commits[n].parent || task.Rows != commits[n].rows || task.Wave != i/2+1 || len(p.Ledger[n].Checks) != 1 {
			t.Fatal("future or wrong family", task)
		}
		body := string(testcheck.Must(json.Marshal(task))(t))
		if strings.Contains(body, commits[n].id) || strings.Contains(body, "Hidden") || strings.Contains(body, "effect") {
			t.Fatal("exposed solution to worker", body)
		}
	}
	h := p.Harness
	store := overgodbtest.Open(t, t.TempDir())
	if err := p.bindManuals(t.Context(), store, false); err == nil {
		t.Fatal("replayed an absent catalog")
	}
	testcheck.NoError(t, p.bindManuals(t.Context(), store, true))
	testcheck.NoError(t, p.bindManuals(t.Context(), store, false))
	for _, m := range h.Manuals {
		if _, found, err := store.ResolveAlias(t.Context(), agenttool.RegisteredAlias(m.Name)); err != nil || found {
			t.Fatal("staging changed an active tool", m.Name, err)
		}
	}
	if h.Coordinator != "internal/agentloop" || h.Turns <= 0 || h.Context <= 0 || h.Capture || len(h.Manuals) != 4 || h.Manuals[2].Effect != agenttool.EffectMutation || testcheck.Must(agenttool.NewCatalogSnapshot(h.Manuals))(t).ID != h.Catalog {
		t.Fatal("unbound manual or budget", h)
	}
	if h.Distillation.Expiry != "base_commit" || h.Distillation.Required[h.Distillation.Expiry] == "" || h.Usage.Required["opt_in_decision"] == "" || h.Usage.Expiry != "model_digest" || h.Usage.Required[h.Usage.Expiry] == "" {
		t.Fatal("missing expiry or consent")
	}
	for _, change := range []func(*repairHarness){
		func(h *repairHarness) { h.Build = s.Through }, func(h *repairHarness) { h.Turns++ }, func(h *repairHarness) { h.Context++ }, func(h *repairHarness) { h.Manuals = h.Manuals[1:] },
	} {
		changed := h
		change(&changed)
		if testcheck.Must(artifact.JSONID(artifact.KindFile, changed))(t) == p.Summary.Series {
			t.Fatal("changed harness reused its series")
		}
	}
	if replay := testcheck.Must(s.assemble(commits, source))(t); !reflect.DeepEqual(p, replay) {
		t.Fatal("non-deterministic panel")
	}
}

func TestRepairLedgerCountsFailuresAndExpiresEvidence(t *testing.T) {
	t.Parallel()
	s, commits := repairFixture()
	source := testcheck.Must(artifact.JSONID(artifact.KindEvidence, s))(t)
	p := testcheck.Must(s.assemble(commits, source))(t)
	a := p.Summary
	v := a.VerifiedCost
	if a.All.Attempts != 10 || a.All.Refused != 2 || a.All.Wall != 20 || a.Unmatched != 1 || a.SolverGPU != nil || v.Attempts != 7 || v.Preflights != 1 || v.Retries != 1 || v.Refused != 1 || v.CPU != 17 || v.MissingCPU != 1 || v.Wall != 14 || a.WallPerFix != 14/5 {
		t.Fatal("wrong denominator, omitted cost or manufactured GPU time", a)
	}
	first := p.Ledger[0]
	if a.Decisions != 1 || !slices.Equal(first.Decisions, []string{"cap"}) || first.Measured != "- unresolved" || first.Predicted != "- throughput" || first.Proposer != "local" || p.Ledger[1].Proposer != "unknown" || p.Ledger[1].Measured != "unknown" {
		t.Fatal("lost or guessed evidence", first)
	}
	for _, edit := range []func(*repairSource, []repairCommit){
		func(s *repairSource, _ []repairCommit) { s.Attempts[0].Wall = 0 },
		func(s *repairSource, _ []repairCommit) { s.Attempts[0].CPU = -1 },
		func(s *repairSource, _ []repairCommit) { s.Attempts[0] = s.Attempts[1] },
		func(s *repairSource, _ []repairCommit) { s.Through = commits[0].id },
		func(s *repairSource, c []repairCommit) { s.Attempts[3].Base = c[1].id },
		func(_ *repairSource, c []repairCommit) { c[1], c[2] = c[2], c[1] },
		func(_ *repairSource, c []repairCommit) { c[1].rows = "other/row" },
	} {
		corrupted := s
		corrupted.Attempts = slices.Clone(s.Attempts)
		history := slices.Clone(commits)
		edit(&corrupted, history)
		if _, err := corrupted.assemble(history, source); err == nil {
			t.Fatal("credited mismatched history")
		}
	}
}
