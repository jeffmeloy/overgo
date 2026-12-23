package main

import (
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestPanelTwosScorableRepairsAreFrozenUnread holds what the repository keeps of the second wave to its rule, by
// its own reading. The wave is sealed: the kept document names the receipt of the full one, the budget of the first
// wave's panel, and the counts. It names no rank, base, check, path or neighbor of the wave, and nothing a worker is
// shown, so nothing a worker's developer reads here can tune a worker to it. A field beyond the receipt and the counts
// fails the strict read. The counts cover all 92 ranks, each refusal under a known class, and every refusal a run in
// the sandbox made was run again before the seal.
func TestPanelTwosScorableRepairsAreFrozenUnread(t *testing.T) {
	const rule = "wave 2, every rank in order, each under the fresh freeze's neighbor rule; a rank is scorable where its base fails each check by assertion and its known repair passes the checks and the neighbor in the sandbox inside one budget, and is refused under its class otherwise; a refusal that a run in the sandbox made, and not the repair's own files or check text, is run again and must repeat; the document is kept in the store and the repository keeps its receipt and its counts"
	read := []string{"a check the judge cannot read", "a new directory", "a deleted file", "no scope the judge assigns"}
	ran := []string{"a known repair that fails in the sandbox", "over the budget", "no neighbor", "a base that does not fail by assertion", "another refusal"}
	var seal struct {
		Panel, Rule string
		Wave        int
		Budget      time.Duration
		Document    artifact.ID
		Repeated    int
		Scorable    int
		Refused     map[string]int
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_panel_sealed.json", &seal))
	first := testcheck.Must(frozenPanel())(t)
	if seal.Panel != presencePanel || seal.Rule != rule || seal.Wave != 2 || seal.Budget != first.Budget || seal.Document == (artifact.ID{}) {
		t.Fatalf("wave %d is not sealed under its rule at the first wave's %v a task: document %s", seal.Wave, first.Budget, seal.Document)
	}
	refused, rerun := 0, 0
	for class, count := range seal.Refused {
		if count <= 0 || !slices.Contains(read, class) && !slices.Contains(ran, class) {
			t.Fatalf("%d ranks are refused as %q", count, class)
		}
		refused += count
		if slices.Contains(ran, class) {
			rerun += count
		}
	}
	if seal.Scorable+refused != 92 || seal.Repeated != rerun {
		t.Fatalf("the seal counts %d scorable and %d refused of the wave's 92 ranks, and %d of the %d refusals a run made were run again", seal.Scorable, refused, seal.Repeated, rerun)
	}
	if want := 58; seal.Scorable != want {
		t.Fatalf("the seal counts %d scorable repairs; sealed at %d", seal.Scorable, want)
	}
}
