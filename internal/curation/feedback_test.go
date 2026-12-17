package curation

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// pinnedFeedback derives the diagnostic population before reading a single
// export row. The golden stages supply cleaned, exact-deduplicated turns.
// The port rebuilds the near links and families from the recorded calls.
func pinnedFeedback(t *testing.T) (*nearRun, *phraseTable, map[string]int) {
	t.Helper()
	run, table, work, recording := pinnedReplay(t)
	related := recording.related
	ingest := nearEntryRows(t, referenceStageVectorsAndEntries(t)[referenceStageEntries+"000-ingest.jsonl.gz"])
	eval := map[string]bool{}
	for _, row := range tableRows(t, ingest, "source") {
		var source PanelSource
		testcheck.NoError(t, json.Unmarshal([]byte(row), &source))
		eval[source.Path] = source.Use == "eval"
	}
	exact := referenceExact{conversations: map[string]referenceConversation{}, flags: map[string][]stageFlag{}}
	for id, c := range run.conversations {
		conv := referenceConversation{id: id}
		for _, turn := range c.turns {
			conv.cleaned = append(conv.cleaned, dataset.ReferenceTurn{Role: turn.role, Kind: turn.kind, Text: turn.text})
		}
		exact.conversations[id] = conv
	}
	held := map[string]bool{}
	for _, row := range tableRows(t, ingest, "occurrence") {
		var occurrence dumpOccurrence
		testcheck.NoError(t, json.Unmarshal([]byte(row), &occurrence))
		id := occurrence.ConvID
		if c, ok := exact.conversations[id]; ok && eval[occurrence.Source] {
			c.evalSources = append(c.evalSources, occurrence.Source)
			exact.conversations[id] = c
			held[related.family[id]] = true
		}
	}
	exact.overlap(readEvalReference(t))
	linked := map[string]bool{}
	for _, pair := range related.edges {
		for i, id := range pair {
			if exact.conversations[id].evalHeld() {
				linked[pair[1-i]] = true
			}
		}
	}
	excluded := map[string]int{}
	for _, id := range run.keptIDs() {
		group := related.family[id]
		reason := ""
		switch {
		case group == "":
			t.Fatalf("M2: missing family for %s", id)
		case exact.conversations[id].evalHeld():
			reason = "eval-source"
		case len(exact.flags[id]) != 0:
			reason = exact.flags[id][0].flag
		case held[group] || linked[id]:
			reason = "related-to-eval"
		case related.withheld[id]:
			reason = "withheld-bridging"
		default:
			run.fitRecords = append(run.fitRecords, dataset.Record{ID: id, Group: group})
			continue
		}
		excluded[run.conversations[id].source+" "+reason]++
	}
	t.Logf("M6: %d conversations, %d admitted before SFT filters, excluded %v", len(run.conversations), len(run.fitRecords), excluded)
	run.feedback = &FeedbackPolicy{ImprovedPromptFraction: "0.5", Low: 0, High: 20, MeaningPenalty: 10}
	run.systemVariant = "deslop"
	table.Rewrites = testcheck.Must(run.replayRewrites(t.Context(), table, work, run.keptIDs(), rewriteRoundLimit))(t)
	return run, table, excluded
}

func diagnosticPartitions() []artifact.HashPartition {
	return []artifact.HashPartition{{Name: "train", Weight: 8}, {Name: "test", Weight: 1}, {Name: "validation", Weight: 1}}
}

func feedbackReference(t *testing.T) func(string) []byte {
	t.Helper()
	archive := testcheck.Must(zip.OpenReader(filepath.Join(testcheck.RepoRoot(t), "internal/trainingworkflow/testdata/reference_exports/m6.zip")))(t)
	t.Cleanup(func() { testcheck.NoError(t, archive.Close()) })
	files := loadReferencePin(t).Inventory.Files
	return func(path string) []byte {
		t.Helper()
		body := testcheck.Must(fs.ReadFile(&archive.Reader, path))(t)
		if artifact.SHA256Hex(body) != files["fixtures/golden/m6/"+path] {
			t.Fatal("changed reference", path)
		}
		return body
	}
}

// checkFeedbackPartitions compares canonical rows inside each family split.
// SFT carries the family in its companion file instead of the messages.
func checkFeedbackPartitions(t *testing.T, got *FeedbackEvidence, kind string, reference func(string) []byte) {
	t.Helper()
	data := got.files[kind]
	if artifact.SHA256Hex(data) != got.Digests[kind] {
		t.Fatal("wrong digest for", kind)
	}
	index := data
	dir := kind
	if kind == "sft" {
		index, dir = got.files["sft-records"], "openai_messages"
	}
	records := bytes.Split(bytes.TrimSuffix(index, []byte("\n")), []byte("\n"))
	rows := bytes.Split(bytes.TrimSuffix(data, []byte("\n")), []byte("\n"))
	if len(rows) != len(records) {
		t.Fatalf("%s: %d rows and %d record identities", kind, len(rows), len(records))
	}
	parts := diagnosticPartitions()
	split := map[string][]string{}
	for i, raw := range records {
		var r struct{ ID, Group, SHA256 string }
		testcheck.NoError(t, json.Unmarshal(raw, &r))
		if r.ID == "" || r.Group == "" || kind == "sft" && artifact.SHA256Hex(rows[i]) != r.SHA256 {
			t.Fatalf("M6 %s row %d has invalid record binding %+v", kind, i, r)
		}
		part := testcheck.Must(artifact.SelectHashPartition(0, r.Group, parts))(t)
		split[part] = append(split[part], string(rows[i]))
	}
	for _, part := range parts {
		name := "export-" + kind + "/" + dir + "/" + part.Name + ".jsonl"
		body := reference(name)
		want := strings.Split(strings.TrimSuffix(string(body), "\n"), "\n")
		actual := split[part.Name]
		slices.Sort(want)
		slices.Sort(actual)
		if len(actual) != len(want) {
			t.Fatalf("M6 %s: %d rows, expected %d", name, len(actual), len(want))
		}
		for i, line := range want {
			if line == actual[i] {
				continue
			}
			var left, right map[string]json.RawMessage
			testcheck.NoError(t, json.Unmarshal([]byte(line), &left))
			testcheck.NoError(t, json.Unmarshal([]byte(actual[i]), &right))
			for _, field := range slices.Sorted(maps.Keys(left)) {
				if !bytes.Equal(left[field], right[field]) {
					t.Fatalf("M6 %s row %d field %s: got %.150s, expected %.150s", name, i, field, right[field], left[field])
				}
			}
			t.Fatalf("M6 %s row %d: extra field or changed serialization", name, i)
		}
	}
}

func checkFeedbackExclusions(t *testing.T, run *nearRun, table *phraseTable, fully map[string]bool, excluded map[string]int, data []byte) {
	t.Helper()
	var manifest referenceManifest
	testcheck.NoError(t, json.Unmarshal(data, &manifest))
	want := map[string]int{}
	for _, item := range manifest.Excluded {
		want[item.Source+" "+item.Reason] += item.Count
	}
	accepted := map[string]bool{}
	for raw := range bytes.Lines(table.Feedback.files["sft-records"]) {
		var row struct{ ID string }
		testcheck.NoError(t, json.Unmarshal(raw, &row))
		accepted[row.ID] = true
	}
	for _, record := range run.fitRecords {
		id := record.ID
		if accepted[id] {
			continue
		}
		conv := run.conversations[id]
		switch {
		case fully[id]:
			excluded[conv.source+" fully-rewritten"]++
		case table.topics.representatives[id] != "" && table.topics.representatives[id] != id:
			excluded[conv.source+" near-duplicate"]++
		case slices.ContainsFunc(conv.turns, func(turn nearTurn) bool { return turn.kind != dataset.TurnText }):
			excluded[conv.source+" unsupported-kind"]++
		default:
			t.Fatalf("M6: no exclusion for %s from %s", id, conv.source)
		}
	}
	if len(run.conversations) != manifest.Counts.In || len(accepted) != manifest.Counts.Exported || sumValues(excluded) != manifest.Counts.Excluded || !maps.Equal(excluded, want) {
		t.Fatalf("M6 SFT from %d inputs, %d exported, excluded %v, want %+v", len(run.conversations), len(accepted), excluded, manifest)
	}
}

func TestFeedbackMatchesEveryM6RecordOnItsMembership(t *testing.T) {
	run, table, _ := pinnedFeedback(t)
	got := table.Feedback
	if got == nil || got.Turns != 502 || got.Pairs != 81 || got.Groups != 464 || got.Rollouts != 2769 || got.Desirable != 116 || got.Undesirable != 467 || got.Between != 0 {
		t.Fatalf("on %d records got unexpected counts", len(run.fitRecords))
	}
	reference := feedbackReference(t)
	for _, kind := range []string{"pairs", "unpaired", "rollouts"} {
		checkFeedbackPartitions(t, got, kind, reference)
	}
}

// TestM6PublicationResumesFromOneMembership checks SFT with the deslop
// turns M6 selects for M5 (rewrite/system_prompt.py). Only the reference train partition uses improved prompts.
func TestM6PublicationResumesFromOneMembership(t *testing.T) {
	run, table, excluded := pinnedFeedback(t)
	prompts := stageRun(t, referenceStageVectorsAndEntries(t), pinnedPromptStages(t))
	prompts.systemVariant, prompts.rewriter = "deslop", run.rewriter
	roles := []string{"audio_embedder=stub-audio", "embedder=stub-model", "fluency_scorer=stub-scorer", "judge=stub-judge", "rewriter=stub-rewriter", "tokenizer=stub-tokenizer"}
	table.SystemPrompts = testcheck.Must(prompts.systemPrompts(t.Context(), table, run.keptIDs(), roles))(t)
	parts := diagnosticPartitions()
	got := table.Feedback
	for _, r := range run.fitRecords {
		if testcheck.Must(artifact.SelectHashPartition(0, r.Group, parts))(t) != "train" {
			delete(got.improved, r.ID)
		}
	}
	fully := got.fully
	testcheck.NoError(t, run.sftRows(t.Context(), table))
	reference := feedbackReference(t)
	checkFeedbackPartitions(t, got, "sft", reference)
	checkFeedbackExclusions(t, run, table, fully, excluded, reference("export-sft/manifest.json"))
	if !maps.Equal(got.Excluded, map[string]int{"fully-rewritten": 17, "near-duplicate": 27, "unsupported-kind": 16}) || got.Conversations != 237 || got.Prompts != 90 {
		t.Fatalf("M6 got %d conversations, %d improved, %d inputs, excluded %v", got.Conversations, got.Prompts, len(run.fitRecords), got.Excluded)
	}

	// Never publish the diagnostic population. Build a separate projection
	// with one fit family and nonempty examples of all four outputs.
	source := testutil.ArtifactID(t, artifact.KindDataset, "fixture")
	id := strings.Repeat("0", 64)
	fit := testcheck.Must(dataset.NewMembership(source, 0, dataset.SliceViewFit, []dataset.Record{{ID: id, Group: id}}))(t)
	if testcheck.Must(dataset.FamilyView(id))(t) != fit.Partition {
		t.Fatal("expected fit family")
	}
	one := nearRun{feedback: run.feedback, fitRecords: fit.Records, conversations: map[string]nearConversation{id: {turns: []nearTurn{
		{role: dataset.RoleUser, kind: dataset.TurnText, text: "Question"},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Original"},
	}}}}
	small := &phraseTable{changes: map[string]map[int]string{id: {1: "Replacement"}}}
	small.Feedback = testcheck.Must(one.feedbackRows(t.Context(), small, &rewriteWork{}, nil))(t)
	testcheck.NoError(t, one.sftRows(t.Context(), small))
	p := Panel{Input: testutil.ArtifactID(t, artifact.KindDatasetShard, "fixture"), Membership: testutil.ArtifactID(t, artifact.KindDatasetShard, "development"), Families: &FamilyEvidence{FitMembership: fit.ID, Phrases: &small.PhraseEvidence}}
	sources := []PanelSource{{Path: "test.jsonl", Use: "train", Terms: "local"}}
	root := t.TempDir()
	stage := testcheck.Must(os.MkdirTemp(root, ".interrupted.stage-"))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(stage, "sft.jsonl"), []byte("partial"), 0600))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := p.publishFit(ctx, root, sources); !errors.Is(err, context.Canceled) || p.FitGeneration != "" || len(testcheck.Must(os.ReadDir(root))(t)) != 1 {
		t.Fatalf("cancelled attempt published files: %v", err)
	}
	publish := func() error { return p.publishFit(t.Context(), root, sources) }
	testcheck.NoError(t, publish())
	first := p.FitGeneration
	dir := filepath.Join(root, first)
	if len(testcheck.Must(os.ReadDir(dir))(t)) != 6 {
		t.Fatal("incomplete fit output")
	}
	checkFiles := func() map[string]fs.FileInfo {
		t.Helper()
		info := map[string]fs.FileInfo{}
		for name, data := range small.Feedback.files {
			path := filepath.Join(dir, name+".jsonl")
			info[name] = testcheck.Must(os.Stat(path))(t)
			if len(data) == 0 || !bytes.Equal(testcheck.Must(os.ReadFile(path))(t), data) {
				t.Fatalf("missing or mixed %s records", name)
			}
		}
		return info
	}
	before := checkFiles()
	p.FitGeneration = ""
	testcheck.NoError(t, publish())
	if p.FitGeneration != first {
		t.Fatal("lost report did not recover")
	}
	for name, after := range checkFiles() {
		if !os.SameFile(before[name], after) || !before[name].ModTime().Equal(after.ModTime()) {
			t.Fatalf("unmodified %s rewritten", name)
		}
	}
	sources[0].Terms = "private"
	testcheck.NoError(t, publish())
	if p.FitGeneration == first {
		t.Fatal("source terms not bound")
	}
	checkFiles()
	path := filepath.Join(root, p.FitGeneration, "pairs.jsonl")
	body := testcheck.Must(os.ReadFile(path))(t)
	body[0] ^= 1
	testcheck.NoError(t, os.WriteFile(path, body, 0600))
	p.FitGeneration = ""
	if err := publish(); err == nil || p.FitGeneration != "" {
		t.Fatal("accepted a corrupted generation")
	}
	checkFiles()
}
