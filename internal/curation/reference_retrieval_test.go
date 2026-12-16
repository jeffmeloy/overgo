package curation

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestSealedFamiliesCannotChangeDevelopmentRetrieval replays combine_sharegpt at 6dfb8ff6, retrieval/measure.py.
// Golden stage 031 has 100 questions per perturbation. The separate 300-conversation stub test has only 88.
// At each rank_of call the reference digest takes the answer, its one-based rank and up to ten ids ordered
// by descending score then ascending id, separated by spaces and terminated by LF, in the original query order.
func TestSealedFamiliesCannotChangeDevelopmentRetrieval(t *testing.T) {
	rows := pinnedStageEntry(t, "testdata/combine_sharegpt_retrieval.jsonl.gz", "031-retrieval-measure.jsonl.gz")
	run := stageRun(t, referenceStageVectorsAndEntries(t), rows)
	settings := readLexicalSettings(t)
	var questions [][2]string
	var records []dataset.Record
	for _, id := range run.keptIDs() {
		records = append(records, dataset.Record{ID: id, Group: id})
		if turns := run.conversations[id].textTurns(dataset.RoleUser); len(turns) == 1 {
			questions = append(questions, [2]string{id, turns[0].text})
		}
	}
	slices.SortStableFunc(questions, func(a, b [2]string) int {
		return cmp.Compare(artifact.HashUniform("retrieval-cases", a[0]), artifact.HashUniform("retrieval-cases", b[0]))
	})
	const count = 100
	preserving := slices.DeleteFunc(slices.Clone(perturbations), func(p perturbation) bool { return p.changing })
	cases := buildCases(questions[:min(count, len(questions))], preserving)
	var texts []string
	for _, c := range cases {
		texts = append(texts, c.text)
	}
	queries := testcheck.Must(run.embedTexts(texts, run.identity.queryTemplate))(t)
	if !slices.Equal(run.calls.askedSince(nil), recordedKeys(t, rows)) || len(cases) != 3*count {
		t.Fatalf("retrieval asked %d calls for %d queries", len(run.calls.asked), len(cases))
	}
	source := testutil.ArtifactID(t, artifact.KindDataset, "retrieval")
	view := testcheck.Must(dataset.NewMembership(source, 0, "development", records))(t)
	index := testcheck.Must(run.retrievalView(view))(t)
	orders := map[string]*strings.Builder{"meaning": {}, "words": {}}
	hits := map[string][3]int{}
	for i, c := range cases {
		for mode, scores := range index.scores(c.text, queries[i], settings) {
			ids := slices.SortedFunc(maps.Keys(scores), func(a, b string) int { return cmp.Or(cmp.Compare(scores[b], scores[a]), strings.Compare(a, b)) })
			rank := slices.Index(ids, c.source) + 1
			if rank == 0 {
				t.Fatalf("case %s mode %s rank %d out of %d", c.id, mode, rank, len(ids))
			}
			fmt.Fprintln(orders[mode], c.source, rank, strings.Join(ids[:min(len(ids), 10)], " "))
			key := mode + "/" + c.kind.name
			hit := hits[key]
			for k, cut := range []int{1, 5, 10} {
				if rank <= cut {
					hit[k]++
				}
			}
			hits[key] = hit
		}
	}
	for mode, want := range map[string]string{"meaning": "5c55f0ee982a5d1c526ad14ed4a0df9fb0547f4ae97e8d5a5b5f56c8428e43bc", "words": "233bc646a15a4b93b546b495d56eed7c2152e40388f74031850184ed5e0fa364"} {
		if got := artifact.SHA256Hex([]byte(orders[mode].String())); got != want {
			t.Errorf("%s retrieval digest %s, want %s", mode, got, want)
		}
	}
	for key, first := range map[string]int{"meaning/whitespace": 91, "meaning/filler_opener": 91, "meaning/filler_closer": 91, "words/whitespace": 94, "words/filler_opener": 94, "words/filler_closer": 90} {
		if hits[key] != [3]int{first, count, count} {
			t.Errorf("%s top 1, 5 and 10 hits %v of %d", key, hits[key], count)
		}
	}

	// Give a sealed family both a rare term and a copy of the query vector.
	// A search over the combined population must see both, and even its scores
	// for the original documents must change. Search only the admitted view.
	const rare = "uniquesealedword"
	challenge := texts[0] + " " + rare
	sealed := []dataset.Record{{ID: "held-a", Group: "held"}, {ID: "held-b", Group: "held"}}
	for _, record := range sealed {
		run.conversations[record.ID] = nearConversation{id: record.ID, turns: []nearTurn{{role: dataset.RoleUser, kind: dataset.TurnText, text: challenge, textHash: rare}}}
	}
	run.vectors[rare] = queries[0]
	split := testcheck.Must(dataset.SplitOf(source, 0, []dataset.PartitionRecords{{Name: "audit", Records: sealed}, {Name: view.Partition, Records: records}}))(t)
	again := testcheck.Must(run.retrievalView(split.Memberships[1]))(t)
	global := testcheck.Must(run.retrievalView(testcheck.Must(dataset.NewMembership(source, 0, "global", slices.Concat(records, sealed)))(t)))(t)
	exposed := global.scores(challenge, queries[0], settings)
	baseline := index.scores(challenge, queries[0], settings)
	if exposed["words"][cases[0].source] == baseline["words"][cases[0].source] {
		t.Fatal("global document frequencies did not move the control score")
	}
	for mode, scores := range again.scores(challenge, queries[0], settings) {
		if _, ok := exposed[mode][sealed[0].ID]; !ok || !maps.Equal(scores, baseline[mode]) {
			t.Errorf("%s scores failed to isolate the sealed family", mode)
		}
	}
}
