package curation

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// Golden M3 is a projection of the M2 run. Rebuild from M1's cleaned messages
// and the recorded M2 calls and vectors, without reading any M3 output as input.
func TestPhraseStatisticsAndVersionMatchM3(t *testing.T) {
	run, expected := m2NearRun(t)
	cfg, limits := nearSpecSettings(t)
	clusters := runNearStages(t, run, expected, limits, cfg, referenceRelatedSettings).clustering.representative
	ids := run.keptIDs()
	table := testcheck.Must(run.phraseTable(t.Context(), ids, clusters, run.conversationVectors()))(t)
	rows := map[string][]string{}
	add := func(name string, row map[string]any) { rows[name] = append(rows[name], dumpRow(row)) }
	for _, p := range table.entries {
		add("phrase_candidate", map[string]any{"phrase": p.text, "count": p.count, "n": len(strings.Fields(p.text)), "masked": indicator(strings.Contains(p.text, "*"))})
		add("phrase_stat", map[string]any{"phrase": p.text, "count": p.count, "clusters": table.Clusters, "ref_documents": table.Documents, "ref_count": p.reference, "delta": decimals(p.delta), "z": decimals(p.z)})
		add("phrase_topic", map[string]any{"phrase": p.text, "enrichment": decimals(p.enrichment), "null_low": decimals(p.null.low), "null_high": decimals(p.null.high), "null_mean": decimals(p.null.mean), "lift": p.lift})
		var reason, split any
		if p.reason != "" {
			reason = p.reason
		} else {
			split = p.split
		}
		add("phrase_table", map[string]any{"phrase": p.text, "count": p.count, "sources": p.sources, "origin": "data", "z": decimals(p.z), "topic_lift": p.lift, "accepted": indicator(p.reason == ""), "reason": reason, "split": split})
	}
	for _, id := range ids {
		scores := table.score(run.conversations[id], nil)
		for _, h := range scores.hits {
			add("phrase_hit", map[string]any{"conv_id": id, "variant": "original", "turn_idx": h.turn, "start": h.start, "end": h.end, "phrase": h.phrase})
		}
		for set, d := range scores.densities {
			add("phrase_density", map[string]any{"conv_id": id, "phrase_set": set, "hits": d.hits, "words": scores.words, "sentences": scores.sentences, "sentences_hit": d.sentences, "per_1000": decimals(d.perThousand(scores.words)), "sentence_fraction": decimals(float64(d.sentences) / float64(max(scores.sentences, 1)))})
		}
	}
	for key, value := range map[string]string{"phrase_table_version": table.Version, "phrase_reference": table.Reference,
		"phrase_null":         string(canonicalJSON(map[string]any{"alpha": "0.05", "permutations": 199, "threshold": table.Threshold, "largest_null_maximum": table.Largest})),
		"phrase_stability":    string(canonicalJSON(map[string]any{"halves": table.Halves, "accepted": table.byHalf, "low": table.Low, "overlap": table.Overlap})),
		"phrase_hits_phrases": string(canonicalJSON(table.accepted))} {
		add("meta", map[string]any{"key": key, "value": value})
	}
	pin := loadReferencePin(t)
	for _, name := range []string{"phrase_candidate", "phrase_stat", "phrase_topic", "phrase_table", "phrase_hit", "phrase_density", "meta"} {
		lines := rows[name]
		slices.Sort(lines)
		got := artifact.SHA256Hex([]byte(strings.Join(lines, "\n") + "\n"))
		want := pin.Inventory.Files["fixtures/golden/m3/dump/"+name+".jsonl"]
		if name == "meta" {
			// Only the five rows whose keys begin with phrase_ in the pinned meta.jsonl.
			want = "1eff5e3a07eb096db47d7b4b4915ddb0deebc6b2fbe18bd9a36dfa43f707b56a"
		}
		if got != want {
			t.Errorf("M3 %s, %d rows: got %s, want %s", name, len(lines), got, want)
		}
	}
	if table.Version != "1dd6003c8989c5e8498b9cf72e596b9fe4adc6e585f88d3a7d2860134c88239e" || len(table.accepted) != 39 || table.Threshold != "2.894665" {
		t.Errorf("M3 %+v", table.PhraseEvidence)
	}
}

func indicator(b bool) int {
	if b {
		return 1
	}
	return 0
}

// The seven cases in combine_sharegpt 6dfb8ff6 fixtures/spec/match_vectors.json,
// outside the golden inventory, plus protected boundaries and non-ASCII offsets.
func TestPhraseSpansPreserveProseBoundaries(t *testing.T) {
	for _, tc := range []struct {
		text    string
		phrases []string
		want    []phraseHit
	}{
		{"Certainly. It's important to note that the cat sat.", []string{"it's important to note", "the cat sat"}, []phraseHit{{0, 11, 33, "it's important to note"}, {0, 39, 50, "the cat sat"}}},
		{"Use `canvas element` here, then paint the canvas element.", []string{"canvas element", "use here"}, []phraseHit{{0, 42, 56, "canvas element"}}},
		{"The administrations of state matter; tender ministrations help.", []string{"ministrations help", "ministrations of"}, []phraseHit{{0, 44, 62, "ministrations help"}}},
		{"I hope this answer helps. I hope this reply helps too.", []string{"hope this * helps"}, []phraseHit{{0, 2, 24, "hope this * helps"}, {0, 28, 49, "hope this * helps"}}},
		{"It ends here. Here it starts again.", []string{"here here", "it starts"}, []phraseHit{{0, 19, 28, "it starts"}}},
		{"a rich tapestry of a rich tapestry", []string{"a rich tapestry", "rich tapestry of", "tapestry of a"}, []phraseHit{{0, 0, 15, "a rich tapestry"}, {0, 2, 18, "rich tapestry of"}, {0, 7, 20, "tapestry of a"}, {0, 19, 34, "a rich tapestry"}}},
		{"IT’S IMPORTANT TO NOTE this.", []string{"it's important to note"}, []phraseHit{{0, 0, 22, "it's important to note"}}},
		{"Été. Cafe\u0301 à Paris.", []string{"café * paris", "café à paris"}, []phraseHit{{0, 5, 18, "café * paris"}, {0, 5, 18, "café à paris"}}},
	} {
		table := phraseTable{entries: map[string]*phraseEntry{}}
		for _, p := range tc.phrases {
			table.matcher.add(p)
			table.entries[p] = &phraseEntry{split: phraseReward}
		}
		result := table.score(nearConversation{turns: []nearTurn{{role: dataset.RoleAssistant, kind: dataset.TurnText, text: tc.text}, {role: dataset.RoleUser, kind: dataset.TurnText, text: tc.text}}}, nil)
		if !slices.Equal(result.hits, tc.want) {
			t.Errorf("%q: got %v, want %v", tc.text, result.hits, tc.want)
		}
	}
}
