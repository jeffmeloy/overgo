package dataset

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// referenceEvalReference is golden m1's one eval_references file (fixtures/golden/stages/config.yaml), the reference's
// fixtures/golden/stages/corpus/eval_reference.txt at the pin, under the path the configuration names it by.
const (
	referenceEvalReferenceFile = "testdata/combine_sharegpt_eval_reference.txt"
	referenceEvalReferencePath = "eval_reference.txt"
)

// readEvalReference reads the eval_references file, held to the pin's digest.
func readEvalReference(t *testing.T) []evalReference {
	t.Helper()
	data := testcheck.Must(os.ReadFile(referenceEvalReferenceFile))(t)
	digest := sha256.Sum256(data)
	if want := loadReferencePin(t).Inventory.Files[referenceCorpus+"/"+referenceEvalReferencePath]; hex.EncodeToString(digest[:]) != want {
		t.Fatalf("%s digests to %x; the pin names %q", referenceEvalReferenceFile, digest, want)
	}
	return []evalReference{{referenceEvalReferencePath, data}}
}

// exactRows are the conversation rows ingest wrote with the clean hash, dup_of and prefix_of the exact stages give
// them, and the conversation_flag rows of dedup-exact and eval-overlap.
func exactRows(t *testing.T, ingest referenceIngest, exact referenceExact) (conversations, flags []string) {
	t.Helper()
	conversations = projected(t, ingest.rows["conversation"], func(row map[string]any) bool {
		id := row["id"].(string)
		row["clean_hash"] = exact.conversations[id].cleanHash
		row["dup_of"], row["prefix_of"] = nil, nil
		if target := exact.dupOf[id]; target != "" {
			row["dup_of"] = target
		}
		if target := exact.prefixOf[id]; target != "" {
			row["prefix_of"] = target
		}
		return true
	})
	for id, marks := range exact.flags {
		for _, mark := range marks {
			flags = append(flags, dumpRow(map[string]any{"conv_id": id, "stage": mark.stage, "flag": mark.flag, "turn_idx": int64(mark.turn), "detail": mark.detail}))
		}
	}
	slices.Sort(flags)
	return conversations, flags
}

// TestExactOverlapKeepsHigherPriorityEvalCopiesOutOfTraining runs the reference's exact eligibility (dedup-exact,
// then eval-overlap) over golden m1's ten text sources, cleaned as the second intake test cleans them, with its
// eval_references file, and holds every conversation row (clean hash, dup_of, prefix_of and the primary occurrence by
// priority) and every dedup-exact and eval-overlap flag row to the dump byte for byte: 5 exact duplicates, 16 prefixes
// and 14 overlaps-eval flags, from evaluation turns and reference lines.
//
// Then a planted training source of higher priority than every m1 source holds four copies of evaluation content and a
// control, and the eligible training view built from the facts holds the control and none of them: eval item 0
// verbatim (one conversation, primary in the planted source, eval-held by its other occurrence), eval item 4 behind
// a zero-width space cleaning strips (its own id, the eval member kept and the training copy dup_of it), eval item 2 continued
// (contains-eval with the eval conversation, which is not prefix_of the longer one) and eval item 3's prompt, too
// short for a run, asked whole (overlaps-eval on that turn). No conversation of the view repeats an eval-held
// conversation's clean hash or holds one as a prefix.
//
// Reviewed differences: prose tokens normalize with NFC, where the reference takes NFKC (Overgo holds no compatibility
// decomposition), and lowercase by Go's simple mapping with Python's capital I with dot above, without Python's final
// sigma; letters, marks and decimal digits are Go's Unicode tables. A run of 13 tokens is keyed by its tokens joined
// by U+001F rather than BLAKE2b-96 of that text, so no two runs share a key; the key is never written. No golden m1
// text tokenizes differently under either rule. The run report's exclusions and notes (stage_exclusion is left out of
// the dump, SPEC §4) wait for the stage runner.
func TestExactOverlapKeepsHigherPriorityEvalCopiesOutOfTraining(t *testing.T) {
	t.Parallel()
	root, files := readReferenceIntake(t)
	registry := referenceRegistry(t, files)
	references := readEvalReference(t)
	corpus := filepath.Join(root, filepath.FromSlash(referenceCorpus))
	sources := referenceTextSources(t, files)
	eligibility := func(sources []referenceSourceRow) (referenceIngest, referenceExact) {
		ingest := testcheck.Must(ingestReferenceSources(corpus, sources))(t)
		return ingest, exactEligibility(testcheck.Must(ingest.cleanedConversations(registry))(t), references)
	}

	ingest, exact := eligibility(sources)
	read := func(column string) func(map[string]any) bool {
		return func(row map[string]any) bool { return ingest.conversations[row[column].(string)] != nil }
	}
	conversations, flags := exactRows(t, ingest, exact)
	sameRows(t, "conversation", conversations, projected(t, dumpLines(files, "conversation"), read("id")))
	sameRows(t, "conversation_flag dedup-exact and eval-overlap", flags, projected(t, dumpLines(files, "conversation_flag"), func(row map[string]any) bool {
		return (row["stage"] == stageDedupExact || row["stage"] == stageEvalOverlap) && read("conv_id")(row)
	}))
	if len(exact.dupOf) == 0 || len(exact.prefixOf) == 0 || !slices.ContainsFunc(flags, func(row string) bool { return strings.Contains(row, referenceEvalReferencePath+":") }) {
		t.Errorf("golden m1 marked %d duplicates and %d prefixes with flags %q; it holds all three and reference-line overlaps", len(exact.dupOf), len(exact.prefixOf), flags)
	}

	evalLines := strings.Split(strings.TrimSpace(string(files[referenceCorpus+"/eval.jsonl"])), "\n")
	evalID := map[int]string{}
	for _, occurrence := range ingest.occurrences {
		if occurrence.source.Path == "eval.jsonl" {
			evalID[occurrence.position] = occurrence.record.ID
		}
	}
	sharegpt := func(turns ...string) string {
		var messages []string
		for index, text := range turns {
			messages = append(messages, `{"from": "`+map[bool]string{true: "human", false: "gpt"}[index%2 == 0]+`", "value": "`+text+`"}`)
		}
		return `{"conversations": [` + strings.Join(messages, ", ") + `]}`
	}
	answer := func(item int) string {
		return evalLines[item][strings.LastIndex(evalLines[item], `"value": "`)+len(`"value": "`) : strings.LastIndex(evalLines[item], `"}`)]
	}
	planted := []string{
		evalLines[0],
		sharegpt("Evaluation item 4?", `\u200b`+answer(4)),
		sharegpt("Evaluation item 2?", answer(2), "And after that?", "Then the kitchen closes for the night."),
		sharegpt("Evaluation item 3?", "Knead the dough and let it rest."),
		sharegpt("Name a planted control.", "A control conversation about trains and harbours."),
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(corpus, "planted.jsonl"), []byte(strings.Join(planted, "\n")+"\n"), 0o644))
	priority := slices.MaxFunc(sources, func(left, right referenceSourceRow) int { return int(left.Priority - right.Priority) }).Priority + 1
	plantedIngest, plantedExact := eligibility(append(slices.Clone(sources), referenceSourceRow{Path: "planted.jsonl", Convention: "sharegpt", Use: "train", Priority: priority}))
	plantedID := map[int]string{}
	for _, occurrence := range plantedIngest.occurrences {
		if occurrence.source.Path == "planted.jsonl" {
			plantedID[occurrence.position] = occurrence.record.ID
		}
	}
	view := plantedExact.trainView()
	held := func(id string) bool { return slices.Contains(view, id) }
	copyOf, ofCopy := plantedExact.conversations[plantedID[1]], plantedExact.conversations[evalID[4]]
	switch {
	case len(plantedID) != len(planted) || plantedID[0] != evalID[0] || plantedIngest.primary(evalID[0]).source.Path != "planted.jsonl":
		t.Fatalf("the planted source read as %v; item 0 must be eval item 0's conversation %s, primary in the planted source", plantedID, evalID[0])
	case copyOf.cleanHash != ofCopy.cleanHash || plantedID[1] == evalID[4]:
		t.Fatalf("the planted copy of eval item 4 (%s, clean %s) must clean to its clean hash %s under its own id", plantedID[1], copyOf.cleanHash, ofCopy.cleanHash)
	}
	if !held(plantedID[4]) {
		t.Errorf("the control %s is not in the training view %v", plantedID[4], view)
	}
	for _, item := range []int{0, 1, 2, 3} {
		if held(plantedID[item]) {
			t.Errorf("planted item %d (%s), a copy of evaluation content, reaches the training view", item, plantedID[item])
		}
	}
	if plantedExact.dupOf[plantedID[1]] != evalID[4] || plantedExact.dupOf[evalID[4]] != "" {
		t.Errorf("eval item 4's group: the training copy is dup_of %q and the eval member dup_of %q; want the eval member %s kept", plantedExact.dupOf[plantedID[1]], plantedExact.dupOf[evalID[4]], evalID[4])
	}
	want := []stageFlag{{stageDedupExact, cleanFlag{flagContainsEval, -1, evalID[2]}}}
	if got := plantedExact.flags[plantedID[2]]; !slices.Contains(got, want[0]) || plantedExact.prefixOf[evalID[2]] != "" {
		t.Errorf("eval item 2 continued: flags %v and the eval conversation prefix_of %q; want %v and none", got, plantedExact.prefixOf[evalID[2]], want)
	}
	if got, want := plantedExact.flags[plantedID[3]], []stageFlag{{stageEvalOverlap, cleanFlag{flagOverlapsEval, 0, "eval.jsonl#" + evalID[3]}}}; !slices.Equal(got, want) {
		t.Errorf("eval item 3's short prompt asked whole: flags %v, want %v", got, want)
	}
	evalHashes := map[string]string{}
	for id, conversation := range plantedExact.conversations {
		if conversation.evalHeld() {
			evalHashes[conversation.cleanHash] = id
		}
	}
	for _, id := range view {
		conversation := plantedExact.conversations[id]
		for _, hash := range append([]string{conversation.cleanHash}, conversation.prefixes...) {
			if eval, found := evalHashes[hash]; found {
				t.Errorf("%s in the training view repeats or continues the eval-held conversation %s", id, eval)
			}
		}
	}
}
