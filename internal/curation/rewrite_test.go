package curation

import (
	"encoding/json"
	"maps"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// TestRewriteUnitsMatchPinnedM4 starts from the stage's cleaned messages
// and accepted table. M4 adds two note sources and a phrase override to
// M3, so its work set must be checked against that specific input.
func TestRewriteUnitsMatchPinnedM4(t *testing.T) {
	run := stageRun(t, referenceStageVectorsAndEntries(t), nil)
	table := phraseTable{entries: map[string]*phraseEntry{}}
	for _, change := range pinnedStageEntry(t, "testdata/combine_sharegpt_phrase_accept.jsonl.gz", "018-phrase-accept.jsonl.gz") {
		if change.Op != "+" || change.Table != "phrase_table" {
			continue
		}
		var row struct {
			Accepted      int
			Phrase, Split string
		}
		testcheck.NoError(t, json.Unmarshal(change.Row, &row))
		if row.Accepted == 1 {
			table.entries[row.Phrase] = &phraseEntry{split: row.Split}
			table.matcher.add(row.Phrase)
		}
	}
	units := rewriteUnits{}
	var hits int
	for _, id := range run.keptIDs() {
		hits += table.score(run.conversations[id], units).densities[phraseReward].hits
	}
	want := loadReferencePin(t).Inventory.Files["fixtures/golden/m4/dump/rewrite_unit.jsonl"]
	got := testcheck.Must(units.digest())(t)
	t.Logf("%d reward hits, %d distinct units", hits, len(units))
	if got != want || len(units) != 1103 {
		t.Errorf("rewrite units %s, want %s", got, want)
	}
}

func TestRewriteUnitsKeepContextInsideTheTurn(t *testing.T) {
	table := phraseTable{entries: map[string]*phraseEntry{"say this": {split: phraseReward}, "say * now": {split: phraseReward}, "this now": {split: phraseHeldOut}}}
	for p := range table.entries {
		table.matcher.add(p)
	}
	const text = "Say this now."
	units := rewriteUnits{}
	for _, turn := range []nearTurn{
		{role: dataset.RoleUser, kind: dataset.TurnText, text: "Ignore. " + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "This now."},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Before.\n```\nSay this now.\n```\n" + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Before. " + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: text},
	} {
		table.score(nearConversation{turns: []nearTurn{turn}}, units)
	}
	for _, prev := range []string{"", "Before."} {
		if len(units) != 2 || !maps.Equal(units[rewriteUnit{text, prev}], map[string]bool{"say this": true, "say * now": true}) {
			t.Fatalf("unexpected units %+v", units)
		}
	}
}
