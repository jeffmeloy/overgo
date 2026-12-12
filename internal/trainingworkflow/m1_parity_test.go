package trainingworkflow

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
)

// m1Archive holds golden m1 of the pinned dataset reference (combine_sharegpt at
// 476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149, reviewed code 6dfb8ff66519282cc8481f4372b9642a34d47827, per
// docs/verification/test-data-origins.json): its SFT export (the manifest and the ShareGPT shards of the three
// partitions) and the dump's conversation and message tables. m1Pinned names each member read and its SHA-256 there.
const m1Archive = "internal/artifact/testdata/combine_sharegpt_identity.tar.gz"

var m1Pinned = map[string]string{
	"fixtures/golden/m1/export/manifest.json":             "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96",
	"fixtures/golden/m1/export/sharegpt/train.jsonl":      "2c133119362d06aef90e6b0a572c48d389a288a908f558ed634515df42d3dfa0",
	"fixtures/golden/m1/export/sharegpt/validation.jsonl": "ce01b9717bcc0c8434aec47a538943ecd64d57df17233d5122c8725993d42cb6",
	"fixtures/golden/m1/export/sharegpt/test.jsonl":       "63364522458685766529e4b76df1e97750dca3928bffa8db31a09df679b73447",
	"fixtures/golden/m1/dump/conversation.jsonl":          "9b729abc477a9278261c06ba0517f9b8ae754a04907342f504014f1dbc00dd27",
	"fixtures/golden/m1/dump/message.jsonl":               "93628deedb7b1e97cdf88574e0da5e34ecf81c8c26a21923f12f84a5fa590ae4",
}

// m1Partitions are the partitions golden m1 exports, in the order the test imports them.
var m1Partitions = []string{"train", "validation", "test"}

// m1Manifest is what the test reads of golden m1's export manifest: its counts, its exclusions by source and reason,
// each source's use, and each exported shard's record count.
type m1Manifest struct {
	Counts   struct{ Excluded, Exported, In int }
	Excluded []struct {
		Count          int
		Reason, Source string
	}
	Sources map[string]struct{ Use string }
	Files   map[string]struct{ Records int }
}

// m1Conversation is one conversation row of golden m1's dump: its record id, clean hash, primary occurrence, and the
// exact-duplicate and prefix targets that leave it out of the export's input.
type m1Conversation struct {
	ID              string
	CleanHash       string  `json:"clean_hash"`
	DupOf           *string `json:"dup_of"`
	PrefixOf        *string `json:"prefix_of"`
	PrimarySource   string  `json:"primary_source"`
	PrimaryPosition int     `json:"primary_position"`
}

// readM1 reads the pinned members of the archive, each held to its SHA-256.
func readM1(t *testing.T) map[string][]byte {
	t.Helper()
	archive := testcheck.Must(os.Open(filepath.Join(testcheck.RepoRoot(t), m1Archive)))(t)
	defer archive.Close()
	reader := tar.NewReader(testcheck.Must(gzip.NewReader(archive))(t))
	files := map[string][]byte{}
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		testcheck.NoError(t, err)
		want, pinned := m1Pinned[header.Name]
		if !pinned {
			continue
		}
		data := testcheck.Must(io.ReadAll(reader))(t)
		if digest := sha256.Sum256(data); hex.EncodeToString(digest[:]) != want {
			t.Fatalf("%s of %s digests to %x; the pin names %s", header.Name, m1Archive, digest, want)
		}
		files[header.Name] = data
	}
	if len(files) != len(m1Pinned) {
		t.Fatalf("%s holds %d of the %d pinned members", m1Archive, len(files), len(m1Pinned))
	}
	return files
}

// m1Rows decodes each line of a golden m1 JSON Lines table.
func m1Rows[Row any](t *testing.T, data []byte) []Row {
	t.Helper()
	var rows []Row
	for line := range bytes.Lines(data) {
		var row Row
		testcheck.NoError(t, json.Unmarshal(line, &row))
		rows = append(rows, row)
	}
	return rows
}

// readerIdentities are the record identities the common-format importer's reader (dataset.ReferenceSource, each
// record in the convention its anchor names) gives the records of data, in order; a record it refuses fails the test.
func readerIdentities(t *testing.T, data []byte) []string {
	t.Helper()
	var reader dataset.ReferenceSource
	var identities []string
	testcheck.NoError(t, dataset.ReadRawRecords(bytes.NewReader(data), dataset.DefaultRecordLimits, func(raw dataset.RawRecord) error {
		record, err := reader.Read(raw)
		identities = append(identities, record.ID)
		return err
	}))
	return identities
}

// refusingRepository is the store with its commit refused, as a publication interrupted at its last durable step.
type refusingRepository struct{ artifact.Repository }

// errCommitRefused is the refused commit.
var errCommitRefused = errors.New("the store refused the commit")

// Commit refuses every batch.
func (refusingRepository) Commit(context.Context, artifact.Batch) (artifact.CommitID, error) {
	return artifact.CommitID{}, errCommitRefused
}

// freeze makes the directory a registered dataset version is located in, and every file in it, read-only, as a
// published version's are, so a replay that wrote one of them again fails; the test's cleanup makes them writable.
func freeze(t *testing.T, store artifact.Reader, version artifact.ID) string {
	t.Helper()
	directory := testcheck.Must(artifact.AvailablePath(t.Context(), store, version, artifact.LocationDirectory))(t)
	entries := testcheck.Must(os.ReadDir(directory))(t)
	for _, entry := range entries {
		testcheck.NoError(t, os.Chmod(filepath.Join(directory, entry.Name()), 0o444))
	}
	testcheck.NoError(t, os.Chmod(directory, 0o555))
	t.Cleanup(func() {
		_ = os.Chmod(directory, 0o755)
		for _, entry := range entries {
			_ = os.Chmod(filepath.Join(directory, entry.Name()), 0o644)
		}
	})
	return directory
}

// preparer prepares conversation datasets as a run does: into the store and work directory, through the renderer,
// learning the prompts too when set, under the tokenizer.
type preparer struct {
	store   *overgodb.Store
	work    string
	render  ConversationRenderer
	prompts bool
	tokens  trainableTokenizer
}

// preparation is one preparation of a conversation dataset for a run: the SFT inventory, the registered records, the
// objective's alias and the run's own read of its data.
type preparation struct {
	inventory  conversationInventory
	registered dataset.RegisteredDataset
	alias      string
	data       ObjectiveData
	opened     map[string]textRecord
}

// prepare reads, registers and publishes a conversation dataset as RunConversationSFT does before it trains, and
// reads the objective's data as the run does.
func (run preparer) prepare(t *testing.T, ctx context.Context, source artifact.ID) preparation {
	t.Helper()
	var prepared preparation
	prepared.inventory = testcheck.Must(conversationRecords(ctx, run.store, source, run.render, run.prompts, run.tokens))(t)
	prepared.registered = testcheck.Must(registerRecords(ctx, run.store, run.work, prepared.inventory.records))(t)
	groups := testcheck.Must(conversationGroups(prepared.inventory.records))(t)
	prepared.alias = testcheck.Must(publishConversationObjective(ctx, run.store, prepared.registered, groups))(t)
	objective := testcheck.Must(LoadObjectiveAlias(ctx, run.store, prepared.alias))(t)
	var err error
	prepared.data, prepared.opened, err = textObjectiveData(ctx, run.store, objective, run.tokens, conversationWindow, true, 1)
	testcheck.NoError(t, err)
	return prepared
}

// TestImportedSFTInventoryMatchesTheAdmittedM1Rows carries golden m1's admitted rows through Overgo's ordinary
// entry points: the common-format importer (dataset.ImportCommonFormat, which the crosswalk binds as the reader of
// the reference's SFT export), the conversation SFT reader (conversationRecords), the records a run registers and
// the objective it publishes, and the materializer's stream.
//
//   - Admitted IDs: each partition's import holds the export's rows in order, each file read back to its row's
//     identity, and those identities are the clean hashes of exactly the conversations m1 exports: 212 distinct
//     conversations of the 266 it counts in, each primarily from a source m1 uses to train.
//   - Exclusions: the 54 conversations m1 counts in and the import does not hold are the manifest's exclusions by
//     source and reason (the eval source's, those holding a tool or media turn, the rest overlapping evaluation).
//   - Source occurrences and inventory: every imported training file is the source of one SFT record or a skip,
//     each record's sources are m1 conversations by primary source and position, and each record is the one the
//     materializer opens by its identity, trained on exactly when the split admits it to training.
//   - An unchanged replay of the import and the preparation resolves the same dataset, records, objective and store
//     head, writing no file of either version again (both are frozen read-only first).
//   - An import interrupted at its commit and resumed in another store is the clean import: the same version on the
//     generation the interrupted one left.
//   - The training stream's order, record digests and groups are the same at batch sizes 1, n-1 and n, and resumed
//     from a batch's stream state halfway through.
//   - Only matching inputs, configuration and producer reuse the prepared artifacts: an edited row, learning the
//     prompts too, or another template prepares other versions.
//
// It reports, for a first and a repeated preparation of a small selected view (m1's validation partition), the
// bytes this process read, the records scanned, the allocations and the time to the run's first batch.
func TestImportedSFTInventoryMatchesTheAdmittedM1Rows(t *testing.T) {
	// Serial: it reports this process's own read bytes and allocations around each preparation, which a test running
	// beside it would add to.
	ctx := t.Context()
	m1 := readM1(t)
	var manifest m1Manifest
	testcheck.NoError(t, json.Unmarshal(m1["fixtures/golden/m1/export/manifest.json"], &manifest))
	conversations := m1Rows[m1Conversation](t, m1["fixtures/golden/m1/dump/conversation.jsonl"])
	kinds := map[string]map[string]bool{}
	for _, message := range m1Rows[struct {
		ConvID string `json:"conv_id"`
		Kind   string
	}](t, m1["fixtures/golden/m1/dump/message.jsonl"]) {
		if kinds[message.ConvID] == nil {
			kinds[message.ConvID] = map[string]bool{}
		}
		kinds[message.ConvID][message.Kind] = true
	}

	roots, store := overgodbtest.DataRoot(t)
	sources := t.TempDir()
	vocabulary := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(vocabulary, "tokenizer.json"),
		testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "internal/hfbpe/testdata/kimi_tiny.json")))(t), 0o600))
	tokenizer := testcheck.Must(hfbpe.Load(vocabulary))(t)
	run := preparer{store: store, work: filepath.Join(roots.Datasets, "work"), render: referenceTemplate.renderer(),
		tokens: trainableTokenizer{encode: tokenizer.Encode, piece: func(id int) string { return tokenizer.Decode([]int{id}) }}}

	// Admitted IDs: the importer reads each partition's export, in order, under the reader's identities.
	shard := func(partition string) string {
		path := filepath.Join(sources, "m1-"+partition+".jsonl")
		testcheck.NoError(t, os.WriteFile(path, m1["fixtures/golden/m1/export/sharegpt/"+partition+".jsonl"], 0o644))
		return path
	}
	imported := map[string]dataset.RegisteredDataset{}
	importedFiles := map[string]string{} // an imported training file's name: its row's identity
	admitted := map[string]string{}      // a row's identity: its partition
	for _, partition := range m1Partitions {
		registered, formats, err := dataset.ImportCommonFormat(ctx, store, "m1-"+partition, shard(partition), roots.Datasets)
		if err != nil || !registered.Changed || !slices.Equal(formats, []string{"sharegpt"}) {
			t.Fatalf("importing m1's %s partition: %+v, formats %v, %v", partition, registered, formats, err)
		}
		imported[partition] = registered
		rows := readerIdentities(t, m1["fixtures/golden/m1/export/sharegpt/"+partition+".jsonl"])
		files := testcheck.Must(conversationFiles(ctx, store, registered.Dataset))(t)
		if len(rows) != manifest.Files["sharegpt/"+partition].Records || len(files) != len(rows) {
			t.Fatalf("m1's %s partition: %d rows and %d imported files, its manifest says %d", partition, len(rows), len(files), manifest.Files["sharegpt/"+partition].Records)
		}
		for index, file := range files {
			if read := readerIdentities(t, testcheck.Must(os.ReadFile(file))(t)); !slices.Equal(read, rows[index:index+1]) {
				t.Errorf("imported %s file %s reads as %v, not its row's %s", partition, filepath.Base(file), read, rows[index])
			}
			if partition == conversationTrain {
				importedFiles[filepath.Base(file)] = rows[index]
			}
			if earlier, held := admitted[rows[index]]; held {
				t.Errorf("row %s is in m1's %s and %s partitions", rows[index], earlier, partition)
			}
			admitted[rows[index]] = partition
		}
	}
	counted := map[string]m1Conversation{} // the conversations m1 counts in, by clean hash
	for _, conversation := range conversations {
		if conversation.DupOf != nil || conversation.PrefixOf != nil {
			continue
		}
		if _, held := counted[conversation.CleanHash]; held {
			t.Fatalf("two conversations m1 counts in share the clean hash %s", conversation.CleanHash)
		}
		counted[conversation.CleanHash] = conversation
	}
	if len(counted) != manifest.Counts.In || len(admitted) != manifest.Counts.Exported {
		t.Fatalf("m1 counts in %d conversations and the import holds %d rows; its manifest says %d in and %d exported", len(counted), len(admitted), manifest.Counts.In, manifest.Counts.Exported)
	}
	for identity := range admitted {
		conversation, found := counted[identity]
		if !found {
			t.Errorf("imported row %s is the clean hash of no conversation m1 counts in", identity)
		} else if manifest.Sources[conversation.PrimarySource].Use != conversationTrain {
			t.Errorf("imported row %s is m1's conversation %s, primarily from %s, which m1 does not train on", identity, conversation.ID, conversation.PrimarySource)
		}
	}

	// Exclusions: the conversations m1 counts in that the import does not hold, by source and reason.
	excluded, wantExcluded := map[string]int{}, map[string]int{}
	for _, entry := range manifest.Excluded {
		wantExcluded[entry.Source+": "+entry.Reason] += entry.Count
	}
	for hash, conversation := range counted {
		if _, held := admitted[hash]; held {
			continue
		}
		reason := "overlaps-eval"
		if manifest.Sources[conversation.PrimarySource].Use == "eval" {
			reason = "eval-source"
		} else if len(kinds[conversation.ID]) != 1 || !kinds[conversation.ID]["text"] {
			reason = "unsupported-kind"
		}
		excluded[conversation.PrimarySource+": "+reason]++
	}
	if !maps.Equal(excluded, wantExcluded) || len(counted)-len(admitted) != manifest.Counts.Excluded {
		t.Errorf("the conversations m1 counts in and the import lacks are %v, its manifest excludes %v", excluded, wantExcluded)
	}

	// Source occurrences and the derived inventory of the training partition.
	trained := run.prepare(t, ctx, imported[conversationTrain].Dataset)
	inventory := trained.inventory
	accounted := len(inventory.skipped)
	for _, files := range inventory.sources {
		accounted += len(files)
	}
	if accounted != len(importedFiles) || len(inventory.records) == 0 {
		t.Fatalf("the SFT reader accounts for %d of the %d imported training files: %d records, skipped %+v", accounted, len(importedFiles), len(inventory.records), inventory.skipped)
	}
	rows := testcheck.Must(conversationRows(trained.registered.Dataset, inventory))(t)
	partitions := map[string]int{}
	for index, row := range rows {
		partitions[row.Partition]++
		for _, file := range row.Sources {
			conversation, found := counted[importedFiles[file]]
			if !found || admitted[conversation.CleanHash] != conversationTrain {
				t.Errorf("record %d is rendered from %s, which is no m1 training conversation", index, file)
			}
		}
		var record conversationRecord
		testcheck.NoError(t, json.Unmarshal(inventory.records[index], &record))
		tokens, _, err := encodeConversation(run.tokens, record.Segments)
		testcheck.NoError(t, err)
		if opened, found := trained.opened[row.ID]; !found || !slices.Equal(opened.tokens, tokens) {
			t.Errorf("the materializer opens %s as %d tokens (found %t), not record %d's %d", row.ID, len(opened.tokens), found, index, len(tokens))
		}
		if training := slices.Contains(trained.data.Order, row.ID); training != (row.Partition == conversationTrain) {
			t.Errorf("record %s is admitted to %s, but the run trains on it: %t", row.ID, row.Partition, training)
		}
	}
	if partitions[conversationTrain] == 0 || partitions[conversationHeldout] == 0 {
		t.Errorf("the training partition's records split %v", partitions)
	}
	first := counted[importedFiles[rows[0].Sources[0]]]
	t.Logf("m1's %d training rows: %d SFT records (%d coalesced into an earlier one, %d skipped), split %v; record 0 is m1's %s#%d",
		len(importedFiles), len(inventory.records), accounted-len(inventory.skipped)-len(inventory.records), len(inventory.skipped), partitions, first.PrimarySource, first.PrimaryPosition)

	// An unchanged replay resolves the same artifacts and writes no file of them again.
	freeze(t, store, imported[conversationTrain].Dataset)
	freeze(t, store, trained.registered.Dataset)
	head, _ := store.Head()
	again, _, err := dataset.ImportCommonFormat(ctx, store, "m1-"+conversationTrain, shard(conversationTrain), roots.Datasets)
	if err != nil || again.Changed || again.Dataset != imported[conversationTrain].Dataset {
		t.Fatalf("the training partition imported again: %+v %v, want %s unchanged", again, err, imported[conversationTrain].Dataset)
	}
	replayed := run.prepare(t, ctx, again.Dataset)
	if after, _ := store.Head(); replayed.registered.Changed || replayed.registered.Dataset != trained.registered.Dataset || replayed.alias != trained.alias ||
		!slices.EqualFunc(replayed.inventory.records, inventory.records, bytes.Equal) || !slices.EqualFunc(replayed.inventory.sources, inventory.sources, slices.Equal) ||
		!slices.Equal(replayed.data.Order, trained.data.Order) || after != head {
		t.Fatalf("the preparation replayed: dataset %s (changed %t) and alias %s, head %s then %s; want %s, %s and the same head, records and order",
			replayed.registered.Dataset, replayed.registered.Changed, replayed.alias, head, after, trained.registered.Dataset, trained.alias)
	}

	// An import interrupted at its commit and resumed is the clean import, on the generation the interruption left.
	resumedRoots, resumedStore := overgodbtest.DataRoot(t)
	validation := shard("validation")
	if _, _, err := dataset.ImportCommonFormat(ctx, refusingRepository{resumedStore}, "m1-validation", validation, resumedRoots.Datasets); !errors.Is(err, errCommitRefused) {
		t.Fatalf("an import whose commit was refused: %v", err)
	}
	// The generation the interrupted import left: the one directory beside the stages under the name's folder.
	var left []string
	folder := filepath.Join(resumedRoots.Datasets, "m1-validation")
	for _, entry := range testcheck.Must(os.ReadDir(folder))(t) {
		if !strings.HasPrefix(entry.Name(), ".") {
			for _, file := range testcheck.Must(os.ReadDir(filepath.Join(folder, entry.Name())))(t) {
				left = append(left, filepath.Join(folder, entry.Name(), file.Name()))
			}
		}
	}
	resumed, _, err := dataset.ImportCommonFormat(ctx, resumedStore, "m1-validation", validation, resumedRoots.Datasets)
	if err != nil || resumed.Dataset != imported["validation"].Dataset || len(left) != manifest.Files["sharegpt/validation"].Records {
		t.Fatalf("the interrupted import resumed: %+v %v, want the clean import's %s over the %d files it left", resumed, err, imported["validation"].Dataset, len(left))
	}
	resumedFiles := testcheck.Must(conversationFiles(ctx, resumedStore, resumed.Dataset))(t)
	for index, file := range resumedFiles {
		if !os.SameFile(testcheck.Must(os.Stat(left[index]))(t), testcheck.Must(os.Stat(file))(t)) {
			t.Errorf("the resumed import's %s is not the file the interrupted one left", filepath.Base(file))
		}
	}

	// Order, digests and groups across batch sizes, and a stream resumed halfway.
	objective := testcheck.Must(LoadObjectiveAlias(ctx, store, trained.alias))(t)
	training, _, err := objectiveMemberships(ctx, store, objective)
	testcheck.NoError(t, err)
	modalities := []recipecontract.Modality{recipecontract.ModalityText}
	processor := testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("overgo/training/text-utf8/v1")))(t)
	materialized := testcheck.Must(trainingdata.Materialize(ctx, store, trainingdata.Authority{
		Dataset: objective.Dataset, Split: training.ID, Processors: []artifact.ID{processor},
		Signature: recipecontract.ModalitySignature{Inputs: modalities, Outputs: modalities},
	}, []trainingdata.ProcessorBinding{{Artifact: processor, Modalities: modalities,
		Process: trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityText, "utf-8")}}))(t)
	defer materialized.Close()
	records := materialized.Records()
	stream := func(size, count int, resume *trainingdata.StreamState) ([]string, trainingdata.StreamState) {
		t.Helper()
		batcher := testcheck.Must(trainingdata.NewBatcher(testcheck.Must(trainingdata.NewStream(materialized, resume))(t),
			trainingdata.BatchPolicy{Examples: size, MicrobatchExamples: size, DecodeWorkers: readAllDecodeWorkers}))(t)
		var read []string
		var state trainingdata.StreamState
		for len(read) < count {
			batch := testcheck.Must(batcher.Next(ctx))(t)
			for _, example := range batch.Examples[:min(len(batch.Examples), count-len(read))] {
				digest := sha256.New()
				for _, value := range example.Values {
					digest.Write(value.Data)
				}
				read = append(read, fmt.Sprintf("%s %s %x", example.ID, example.Group, digest.Sum(nil)))
			}
			state = batch.State
		}
		return read, state
	}
	whole, _ := stream(records, records, nil)
	for _, size := range []int{1, records - 1} {
		if read, _ := stream(size, records, nil); !slices.Equal(read, whole) {
			t.Errorf("batches of %d read the training membership as %v, batches of %d as %v", size, read, records, whole)
		}
	}
	half, state := stream(1, records/2, nil)
	rest, _ := stream(1, records-records/2, &state)
	if !slices.Equal(slices.Concat(half, rest), whole) {
		t.Errorf("a stream resumed after %d records reads %v, the whole stream %v", records/2, slices.Concat(half, rest), whole)
	}
	if len(whole) != len(training.Records) || len(trained.data.Order) != len(whole) {
		t.Errorf("the stream reads %d records, the training membership holds %d and the run trains on %d", len(whole), len(training.Records), len(trained.data.Order))
	}

	// Only matching inputs, configuration and producer reuse what was prepared.
	edited := bytes.Replace(m1["fixtures/golden/m1/export/sharegpt/train.jsonl"], []byte(`"value":"`), []byte(`"value":"Edited. `), 1)
	editedPath := filepath.Join(sources, "m1-train-edited.jsonl")
	testcheck.NoError(t, os.WriteFile(editedPath, edited, 0o644))
	if changed, _, err := dataset.ImportCommonFormat(ctx, store, "m1-"+conversationTrain, editedPath, roots.Datasets); err != nil || !changed.Changed || changed.Dataset == imported[conversationTrain].Dataset {
		t.Errorf("an edited row imported: %+v %v, want a version other than %s", changed, err, imported[conversationTrain].Dataset)
	}
	prompts := run
	prompts.prompts = true
	other := run
	other.render = exportTemplate{Message: "[{role}] {content}\n", Generation: "[assistant] ", End: "\n"}.renderer()
	for name, variant := range map[string]preparer{"learning the prompts too": prompts, "another template": other} {
		inventory := testcheck.Must(conversationRecords(ctx, store, imported[conversationTrain].Dataset, variant.render, variant.prompts, variant.tokens))(t)
		registered := testcheck.Must(registerRecords(ctx, store, run.work, inventory.records))(t)
		if registered.Dataset == trained.registered.Dataset || !registered.Changed {
			t.Errorf("%s registers %+v, want a version other than %s", name, registered, trained.registered.Dataset)
		}
	}

	// A first and a repeated preparation of a small selected view.
	view := imported["validation"].Dataset
	for _, pass := range []string{"first", "repeated"} {
		var memory runtime.MemStats
		runtime.ReadMemStats(&memory)
		allocations, allocated := memory.Mallocs, memory.TotalAlloc
		use, measured, err := processmeasure.ReadUse()
		testcheck.NoError(t, err)
		start := time.Now()
		prepared := run.prepare(t, ctx, view)
		firstBatch := time.Since(start)
		after, _, err := processmeasure.ReadUse()
		testcheck.NoError(t, err)
		runtime.ReadMemStats(&memory)
		files := testcheck.Must(conversationFiles(ctx, store, view))(t)
		t.Logf("%s preparation of m1's validation view: %d bytes read (measured %t), %d conversation files and %d materialized records scanned, %d allocations (%d bytes), %v to the run's first batch",
			pass, after.ReadBytes-use.ReadBytes, measured, len(files), len(prepared.data.Examples), memory.Mallocs-allocations, memory.TotalAlloc-allocated, firstBatch)
	}
}
