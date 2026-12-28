package trainingworkflow

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
)

// referenceExcerpt is one fixture of testdata/reference_exports and where its lines come from in the pinned reference
// (combine_sharegpt at 476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149, fixtures/qualification_pin.json): the source file and
// its SHA-256 as the pin's inventory holds it, the 1-based lines taken, and each taken line's SHA-256, or none when
// the fixture is the whole file.
type referenceExcerpt struct {
	data                 []byte
	source, sourceSHA256 string
	lines                []int
	lineSHA256           []string
}

// referenceTemplate is fixtures/golden/stages/export-pairs-template.yaml, the template the pinned export-pairs
// manifest binds (template_sha256), written out: YAML folds each single-quoted value's blank line into one newline and
// drops the indentation that follows.
var referenceTemplate = exportTemplate{Message: "<|{role}|>\n{content}\n", Generation: "<|assistant|>\n", End: "<|end|>\n"}

// TestExportReadersPreserveAllFourWireAndTokenBoundaries projects pinned records of the reference's four training
// exports onto Overgo's own readers and loads each through them under a real byte-level BPE vocabulary
// (internal/hfbpe/testdata/kimi_tiny.json): the preference, unpaired and rollout readers learn exactly the tokens after
// the declared context's own, a pair or group whose boundary a merge, whitespace or a special token crosses is declined
// and counted, feedback labels and rewards are read strictly, the rollout evaluator is the evidence that declares the
// reference's reward definition, and every SFT source row is accounted for as a rendered inventory row, by its
// materializer identity and admitted partition, or a skip.
func TestExportReadersPreserveAllFourWireAndTokenBoundaries(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	read := func(data []byte, source, sum string, lines []int, lineSums ...string) referenceExcerpt {
		return referenceExcerpt{data: data, source: source, sourceSHA256: sum, lines: lines, lineSHA256: lineSums}
	}
	excerpts := []referenceExcerpt{
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/pairs.jsonl"))(t),
			"fixtures/golden/m6/export-pairs/pairs/train.jsonl + test.jsonl", "9b45d6533193cb5badece32401cc01e337ec220c4937bb499250e2920be93764 + eaf27d5dad8b65f56a3ef753b7073d22c348620137e823ee0ba58233497c3e67",
			[]int{1, 1}, "4eea967dc313a47e7fe30f66326d950c9efe51d45f96389f375da8a1693bcd84", "2a458a0a8b6b674149becf3876a72c7cd6f829a9dd39a89be8d6be3d9dc4c7b2"),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/pairs.rendered.jsonl"))(t),
			"fixtures/golden/m6/export-pairs/pairs/train.rendered.jsonl + test.rendered.jsonl", "ba98dbe860cfcbe676525e4ae8d4279d04f04e4baa86b5b6e980a0f1b94d606b + a878596709185efc49b8775142a975449ed70ea028b352ff5fc468c84a58c49a",
			[]int{1, 1}, "aa7719af18940a3aa8c57929c998d352669db777d3a9d63b8687963064234d53", "80e7a7d3849a5de3aec5c95a6b5c14827c1300fa5951dfd6fd9295727bf7b32e"),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/unpaired.jsonl"))(t),
			"fixtures/golden/m6/export-unpaired/unpaired/test.jsonl", "b0dc1f48f9812e76610cf589af813b0d2742067343ffe251f7cd640ea0549dcc",
			[]int{1, 2}, "fdd3873586e95641e300bdb924da7e777f7de4ad3a086bdd80c007567d3489c7", "d7ffdd651db3b45039019b85d72d3167f736241ccb61c5dd550bbd94a1870733"),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/rollouts.jsonl"))(t),
			"fixtures/golden/m6/export-rollouts/rollouts/train.jsonl + test.jsonl", "1efe90ffc823e7d6b55fdb902667ec340c4753794324119cf4770dfffe5944a4 + dbc717d9d65aa05d23f401dd12b729fa559f19741e390bb586d7cb67dd8527a5",
			[]int{165, 1}, "b2a63c82e4f949309a5282dda5d332184d457532a4475dd740cc812ecb9c51e8", "57e3d2b951f793d742bc5f5ffcd6f581eff5b51a13d488b8eaac51717d79fc1d"),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/sft.jsonl"))(t),
			"fixtures/golden/m6/export-sft/openai_messages/test.jsonl", "769f2e0cc871d196510458d0ddd79f7d6fd3d8e5fbfee348d2adced630c33eea",
			[]int{1, 2, 7}, "b6226f73f41b1adf69c354977e5310940f174da575ea42a79db4998e2a2f9228", "1416fc8f93018d049f408f92577a2552e047fe36462ef05f30cc2e1810c18860", "87593beee6ed88f497fc170bff5cae5cd9d92994171f2e1b32248e15b5b7e87d"),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/rollouts.manifest.json"))(t),
			"fixtures/golden/m6/export-rollouts/manifest.json", "dde4abfa18cc1baf7ad088f068338907d1b81b89e56fa0276a8dcf912ba4132b", nil),
		read(testcheck.Must(os.ReadFile("testdata/reference_exports/export-pairs-template.yaml"))(t),
			"fixtures/golden/stages/export-pairs-template.yaml", "6616717dcd1975e606a8897a59b36a7ddfa27c28241c95651b2a10fa6ae2483f", nil),
	}
	digest := func(data []byte) string { sum := sha256.Sum256(data); return hex.EncodeToString(sum[:]) }
	for _, excerpt := range excerpts {
		if excerpt.lines == nil {
			if got := digest(excerpt.data); got != excerpt.sourceSHA256 {
				t.Fatalf("the copy of %s has SHA-256 %s, not the pinned %s", excerpt.source, got, excerpt.sourceSHA256)
			}
			continue
		}
		lines := bytes.Split(bytes.TrimSuffix(excerpt.data, []byte("\n")), []byte("\n"))
		if len(lines) != len(excerpt.lineSHA256) || len(excerpt.lines) != len(lines) {
			t.Fatalf("the excerpt of %s holds %d lines, %d traced", excerpt.source, len(lines), len(excerpt.lineSHA256))
		}
		for index, line := range lines {
			if got := digest(line); got != excerpt.lineSHA256[index] {
				t.Fatalf("line %d of the excerpt of %s (its line %d) has SHA-256 %s, not the traced %s", index+1, excerpt.source, excerpt.lines[index], got, excerpt.lineSHA256[index])
			}
		}
	}
	pairs, rendered, unpaired, rollouts, sft, manifest := excerpts[0].data, excerpts[1].data, excerpts[2].data, excerpts[3].data, excerpts[4].data, excerpts[5].data

	// The smallest real byte-level BPE vocabulary in the tree: merges (ĊĊ, Ġthe), byte fallback through its byte
	// alphabet and special tokens (<|open|>) parsed out of the text.
	vocabulary := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(vocabulary, "tokenizer.json"),
		testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "internal/hfbpe/testdata/kimi_tiny.json")))(t), 0o600))
	tokenizer := testcheck.Must(hfbpe.Load(vocabulary))(t)
	encode := tokenizer.Encode
	promptTokens := func(prompt string) int { return len(testcheck.Must(encode(prompt))(t)) }
	learnsAfterPrompt := func(what string, sequence trainingdata.PreferenceSequence, prompt int) {
		t.Helper()
		if !slices.Equal(sequence.Completion, completionMask(len(sequence.Tokens), prompt)) {
			first := slices.Index(sequence.Completion, true)
			t.Errorf("%s learns from token %d of %d, not from the first after the prompt's %d", what, first, len(sequence.Tokens), prompt)
		}
	}

	// Preference pairs: the rendered prompt and full texts are the reference's byte for byte, and the reader learns
	// each response from the first token after the declared prompt's, not after the responses' shared opening.
	projected := testcheck.Must(projectPairs(pairs, rendered, referenceTemplate, encode))(t)
	if projected.read != 2 || len(projected.declined) != 0 {
		t.Fatalf("pairs: read %d, declined %v, want both pinned pairs kept", projected.read, projected.declined)
	}
	var documents []preferenceDocument
	for line := range bytes.Lines(projected.lines) {
		var document preferenceDocument
		testcheck.NoError(t, json.Unmarshal(line, &document))
		documents = append(documents, document)
	}
	for index, line := range bytes.Split(bytes.TrimSuffix(rendered, []byte("\n")), []byte("\n")) {
		var want struct{ ID, Group, Prompt, Chosen, Rejected string }
		testcheck.NoError(t, json.Unmarshal(line, &want))
		got := documents[index]
		if got.ID != want.ID || got.Group != want.Group || got.Prompt != want.Prompt || got.Prompt+got.Chosen != want.Chosen || got.Prompt+got.Rejected != want.Rejected {
			t.Errorf("pair %d projects to %+v, which does not render as the reference's %+v", index+1, got, want)
		}
	}
	batches, units, _, _, err := preferenceBatchesResume(ctx, projected.lines, 0, encode, nil, nil)
	if err != nil || units != 2 {
		t.Fatalf("the preference reader read %d pairs: %v", units, err)
	}
	for index, batch := range batches {
		pair, prompt := batch.Pairs[0], promptTokens(documents[index].Prompt)
		if pair.ID != documents[index].ID || pair.Group != documents[index].Group {
			t.Errorf("pair %d reads as %s in %s", index+1, pair.ID, pair.Group)
		}
		learnsAfterPrompt("pair "+pair.ID+" chosen", pair.Chosen, prompt)
		learnsAfterPrompt("pair "+pair.ID+" rejected", pair.Rejected, prompt)
	}

	// Each tokenizer boundary case, derived from the pinned pair without a system prompt, is declined with its reason
	// and counted; the reader refuses the same record for the same reason.
	var pinned map[string]any
	testcheck.NoError(t, json.Unmarshal(bytes.Split(pairs, []byte("\n"))[1], &pinned))
	variant := func(change func(record map[string]any)) []byte {
		record := map[string]any{}
		maps.Copy(record, pinned)
		change(record)
		return append(testcheck.Must(json.Marshal(record))(t), '\n')
	}
	chosen := pinned["chosen"].(string)
	cases := []struct {
		name     string
		template exportTemplate
		record   []byte
		want     declineReason
	}{
		{"a completion whose newline merges with the prompt's last (ĊĊ)", referenceTemplate,
			variant(func(record map[string]any) { record["chosen"] = "\n" + chosen }), declinePromptBoundary},
		{"a prompt ending in a space its completion's first word takes (Ġthe)", exportTemplate{Message: referenceTemplate.Message, Generation: "<|assistant|> ", End: referenceTemplate.End},
			variant(func(record map[string]any) {
				record["chosen"], record["rejected"] = "the "+chosen, "the "+pinned["rejected"].(string)
			}), declinePromptBoundary},
		{"a special token spanning the prompt and its completion (<|open|>)", exportTemplate{Message: referenceTemplate.Message, Generation: "<|assistant|>\n<|op", End: referenceTemplate.End},
			variant(func(record map[string]any) {
				record["chosen"], record["rejected"] = "en|>"+chosen, "en|>"+pinned["rejected"].(string)
			}), declinePromptBoundary},
		{"an empty response, under a template with no end so the reader sees it empty too", exportTemplate{Message: referenceTemplate.Message, Generation: referenceTemplate.Generation},
			variant(func(record map[string]any) { record["rejected"] = "" }), declineEmptyCompletion},
		{"responses that collapse to the same tokens", referenceTemplate, variant(func(record map[string]any) { record["rejected"] = chosen }), declineCollapsed},
	}
	for _, scenario := range cases {
		got := testcheck.Must(projectPairs(scenario.record, nil, scenario.template, encode))(t)
		if got.read != 1 || got.declined[scenario.want] != 1 || len(got.lines) != 0 {
			t.Errorf("%s: read %d, declined %v, kept %q: want it declined as %s", scenario.name, got.read, got.declined, got.lines, scenario.want)
		}
		var pair exportPair
		testcheck.NoError(t, json.Unmarshal(scenario.record, &pair))
		document := preferenceDocument{ID: pair.ID, Group: pair.Group, Prompt: scenario.template.prompt(pair.Context),
			Chosen: scenario.template.completion(*pair.Chosen), Rejected: scenario.template.completion(*pair.Rejected)}
		_, err := parsePreferences(append(testcheck.Must(json.Marshal(document))(t), '\n'), encode)
		if refused, ok := errors.AsType[declined](err); !ok || refused.reason != scenario.want {
			t.Errorf("%s: the preference reader answered %v, want a %s decline", scenario.name, err, scenario.want)
		}
	}
	mixed := append(slices.Clone(pairs), cases[0].record...)
	if got := testcheck.Must(projectPairs(mixed, nil, referenceTemplate, encode))(t); got.read != 3 || got.read != bytes.Count(got.lines, []byte("\n"))+got.declined[declinePromptBoundary] {
		t.Errorf("pairs: read %d, kept %d, declined %v: every record is kept or declined", got.read, bytes.Count(got.lines, []byte("\n")), got.declined)
	}

	// Unpaired completions: the label is the reference's JSON boolean, the completion is learned after the prompt.
	labelled := testcheck.Must(projectUnpaired(unpaired, referenceTemplate, encode))(t)
	if labelled.read != 2 || len(labelled.declined) != 0 {
		t.Fatalf("unpaired: read %d, declined %v", labelled.read, labelled.declined)
	}
	kto, err := unpairedBatchesResume(ctx, labelled.lines, 0, encode, nil, nil)
	if err != nil || kto.desirable != 1 || kto.undesirable != 1 || len(kto.batches) != 1 {
		t.Fatalf("the unpaired reader read %d desirable and %d undesirable in %d batches: %v", kto.desirable, kto.undesirable, len(kto.batches), err)
	}
	for _, example := range kto.batches[0].Examples {
		var record exportUnpaired
		for line := range bytes.Lines(unpaired) {
			if testcheck.NoError(t, json.Unmarshal(line, &record)); record.ID == example.ID {
				break
			}
		}
		if example.Desirable != *record.Label || example.Group != record.Group {
			t.Errorf("unpaired %s reads desirable %t in %s, the reference labels it %t in %s", example.ID, example.Desirable, example.Group, *record.Label, record.Group)
		}
		learnsAfterPrompt("unpaired "+example.ID, example.Sequence, promptTokens(referenceTemplate.prompt(record.Context)))
	}
	first := bytes.Split(unpaired, []byte("\n"))[0]
	for _, refused := range []struct{ name, from, to string }{
		{"a label given as a string", `"label":false`, `"label":"false"`},
		{"an unknown label", `"label":false`, `"label":"undesirable"`},
		{"no label", `"label":false`, `"label":null`},
		{"a density given as a number", `"density":"54.054054"`, `"density":54.054054`},
		{"a density that is not a number", `"density":"54.054054"`, `"density":"nan"`},
		{"an infinite density", `"density":"54.054054"`, `"density":"inf"`},
		{"a field the export does not declare", `"label":false`, `"label":false,"weight":1`},
	} {
		changed := bytes.Replace(first, []byte(refused.from), []byte(refused.to), 1)
		if bytes.Equal(changed, first) {
			t.Fatalf("%s: the pinned record holds no %s", refused.name, refused.from)
		}
		if _, err := projectUnpaired(changed, referenceTemplate, encode); err == nil {
			t.Errorf("unpaired: %s was coerced, not refused", refused.name)
		}
	}
	if _, _, err := parseUnpaired([]byte(`{"ID":"a","Group":"g","Prompt":"p","Completion":"c","Label":"true"}`), encode); err == nil {
		t.Error("the unpaired reader coerced a label given as a string")
	}

	// Rollouts: the evaluator is the evidence whose content is the reward definition the manifest declares, its digest
	// the reference's evaluator id; rewards read as finite numbers; each rollout is learned after the context's tokens.
	var declared struct {
		Evaluator string `json:"evaluator"`
		rewardDefinition
	}
	testcheck.NoError(t, json.Unmarshal(manifest, &declared))
	evaluator, evaluatorHex, err := declared.evidence()
	if err != nil || evaluatorHex != declared.Evaluator || evaluator.Kind() != artifact.KindEvidence || evaluator.DigestHex() != declared.Evaluator {
		t.Fatalf("the reward definition's evidence is %s (%s, %v), not the manifest's evaluator %s", evaluator, evaluatorHex, err, declared.Evaluator)
	}
	grouped := testcheck.Must(projectRollouts(rollouts, referenceTemplate, encode, declared.rewardDefinition))(t)
	if grouped.read != 2 || len(grouped.declined) != 0 {
		t.Fatalf("rollouts: read %d, declined %v", grouped.read, grouped.declined)
	}
	groups, units, _, _, evaluators, err := groupedRolloutBatchesResume(ctx, grouped.lines, 0, encode, nil)
	if err != nil || units != 2 || !slices.Equal(evaluators, []artifact.ID{evaluator}) {
		t.Fatalf("the rollout reader read %d groups under %v: %v", units, evaluators, err)
	}
	wantRewards := [][]float64{{-125, 0, -10}, {-54.054054, 0}}
	for index, line := range bytes.Split(bytes.TrimSuffix(rollouts, []byte("\n")), []byte("\n")) {
		var group exportRolloutGroup
		testcheck.NoError(t, json.Unmarshal(line, &group))
		read := groups[index]
		if read.ID != group.ID || read.Evaluator != evaluator || len(read.Rollouts) != len(group.Rollouts) {
			t.Fatalf("group %d reads as %s under %s with %d rollouts", index+1, read.ID, read.Evaluator, len(read.Rollouts))
		}
		prompt := promptTokens(referenceTemplate.prompt(group.Context))
		for at, rollout := range read.Rollouts {
			if rollout.ID != group.ID+":"+group.Rollouts[at].Source || rollout.Reward != wantRewards[index][at] {
				t.Errorf("rollout %s has reward %v, want %v", rollout.ID, rollout.Reward, wantRewards[index][at])
			}
			learnsAfterPrompt("rollout "+rollout.ID, rollout.Sequence, prompt)
		}
	}
	firstGroup := bytes.Split(rollouts, []byte("\n"))[0]
	for _, refused := range []struct{ name, from, to string }{
		{"a reward given as a number", `"reward":"-125.000000"`, `"reward":-125`},
		{"a reward that is not a number", `"reward":"-125.000000"`, `"reward":"nan"`},
		{"an infinite reward", `"reward":"-125.000000"`, `"reward":"-inf"`},
		{"a reward with an exponent", `"reward":"-125.000000"`, `"reward":"-1.25e2"`},
		{"an unknown source", `"source":"deslop"`, `"source":"rewrite"`},
		{"a meaning check given as a string", `"meaning_failed":true`, `"meaning_failed":"true"`},
		{"another evaluator", declared.Evaluator, strings.Repeat("0", len(declared.Evaluator))},
	} {
		changed := bytes.Replace(firstGroup, []byte(refused.from), []byte(refused.to), 1)
		if bytes.Equal(changed, firstGroup) {
			t.Fatalf("%s: the pinned group holds no %s", refused.name, refused.from)
		}
		if _, err := projectRollouts(changed, referenceTemplate, encode, declared.rewardDefinition); err == nil {
			t.Errorf("rollouts: %s was coerced, not refused", refused.name)
		}
	}
	readerRollout := `{"ID":"a","Group":"g","Prompt":"p","Completion":"c","Evaluator":"` + evaluator.String() + `","Reward":"-1.0"}`
	if _, _, err := parseRollouts([]byte(readerRollout+"\n"+readerRollout), encode); err == nil {
		t.Error("the rollout reader coerced a reward given as a string")
	}
	if _, _, err := (rewardDefinition{PhraseTableVersion: declared.PhraseTableVersion}).evidence(); err == nil {
		t.Error("a reward definition without the reference's formula declared an evaluator")
	}

	// SFT: the pinned messages shard, a copy of it that renders identically and a conversation left without its reply
	// are read by the conversation reader; every source row is a rendered inventory row's source or a skip, and each
	// row is the record the materializer opens by its identity, in the partition the split admits it to.
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Datasets, "reference-sft")
	testcheck.NoError(t, os.MkdirAll(directory, 0o755))
	var conversation dataset.Conversation
	testcheck.NoError(t, json.Unmarshal(bytes.Split(sft, []byte("\n"))[0], &conversation))
	userless := testcheck.Must(json.Marshal(dataset.Conversation{Messages: conversation.Messages[:1]}))(t)
	written := 0
	for _, shard := range []struct {
		name string
		data []byte
	}{{"m6-test", sft}, {"m6-test-copy", sft}, {"m6-test-userless", userless}} {
		written += testcheck.Must(writeConversationShard(directory, shard.name, shard.data))(t)
	}
	if _, err := writeConversationShard(directory, "refused", []byte(`{"messages":[{"role":"user","content":"a","weight":1}]}`)); err == nil {
		t.Error("a messages line with a field the export does not declare was written")
	}
	source := testcheck.Must(dataset.RegisterDirectoryDatasetAs(ctx, store, "reference-sft", directory, dataset.ModalityStructured))(t)
	tokens := trainableTokenizer{encode: encode, piece: func(id int) string { return tokenizer.Decode([]int{id}) }}
	inventory := testcheck.Must(conversationRecords(ctx, store, source.Dataset, referenceTemplate.renderer(), false, tokens))(t)
	coalesced := 0
	for _, sources := range inventory.sources {
		coalesced += len(sources)
	}
	if written != 7 || len(inventory.records) != 3 || coalesced != 6 || len(inventory.skipped) != 1 || coalesced+len(inventory.skipped) != written ||
		inventory.skipped[0].File != "m6-test-userless-1.json" || !strings.Contains(inventory.skipped[0].Reason, "no assistant reply") {
		t.Fatalf("sft: %d source rows read as %d records from %d sources and skipped %+v", written, len(inventory.records), coalesced, inventory.skipped)
	}
	registered := testcheck.Must(registerRecords(ctx, store, filepath.Join(roots.Datasets, "work"), inventory.records))(t)
	rows := testcheck.Must(conversationRows(registered.Dataset, inventory))(t)
	// This three-record projection exercises the reader only. It cannot support a verdict.
	plan, split, err := conversationSplit(registered.Dataset, inventory.groups, 1)
	testcheck.NoError(t, err)
	alias := testcheck.Must(publishConversationObjective(ctx, store, plan, split.RecordCap))(t)
	objective := testcheck.Must(LoadObjectiveAlias(ctx, store, alias))(t)
	// A seeded order lists the records the run trains on, so the training side is read from the run's own order.
	data, opened, err := textObjectiveData(ctx, store, objective, tokens, conversationWindow, true, 1)
	testcheck.NoError(t, err)
	partitions := map[string]int{}
	for index, row := range rows {
		partitions[row.Partition]++
		if want := []string{fmt.Sprintf("m6-test-%d.json", index+1), fmt.Sprintf("m6-test-copy-%d.json", index+1)}; !slices.Equal(row.Sources, want) {
			t.Errorf("row %d is rendered from %v, want %v", index, row.Sources, want)
		}
		if row.ID != dataset.RecordID(registered.Dataset, dataset.InventoryAssetName, uint64(index)) {
			t.Errorf("row %d is identified %s", index, row.ID)
		}
		var record conversationRecord
		testcheck.NoError(t, json.Unmarshal(inventory.records[index], &record))
		ids, _, err := encodeConversation(tokens, record.Segments)
		testcheck.NoError(t, err)
		if got, found := opened[row.ID]; !found || !slices.Equal(got.tokens, ids) {
			t.Errorf("the materializer opens %s as %d tokens (found %t), not row %d's %d", row.ID, len(got.tokens), found, index, len(ids))
		}
		if training := slices.Contains(data.Order, row.ID); training != (row.Partition == conversationTrain) {
			t.Errorf("row %s is admitted to %s, but the run trains on it %t", row.ID, row.Partition, training)
		}
	}
	if partitions[conversationTrain] != 2 || partitions[conversationHeldout] != 1 {
		t.Errorf("the rows are admitted %v, want two to train and one held out", partitions)
	}
}
