package curation

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// The intake fixture holds the golden m1 corpus and dump subset at CrosswalkPinCommit.
const (
	referenceIntakeArchive = "testdata/combine_sharegpt_intake.tar.gz"
	referenceIntakeDigest  = "3b57211c5a78932c0f9cbd4c7b00de677d73df60aa961f966d2159d38e0470d0"
	referenceCorpus        = "fixtures/golden/stages/corpus"
	referenceDump          = "fixtures/golden/m1/dump/"
)

// intakeFiles checks the archive and its exact members, including the canonical rules
// whose digest referenceRegistry compares with the dump's clean_version.
func intakeFiles(t *testing.T) map[string][]byte {
	t.Helper()
	pin := loadReferencePin(t)
	members := pin.members(t, referenceCorpus+"/", "chunks.json", "conv-alpaca.json", "conv-legacy.jsonl", "conv-openai.jsonl",
		"eval.jsonl", "hermes.jsonl", "part-a.json", "part-b.json", "part-c.jsonl", "tools-openai.jsonl", "tools-sharegpt.jsonl",
		"truth.jsonl", "media/audio-0.wav", "media/audio-1.wav", "media/audio-2.wav", "media/audio-3.wav",
		"media/image-0.png", "media/image-1.png", "media/image-2.png", "media/image-3.png")
	maps.Copy(members, pin.members(t, referenceDump, "byte_file.jsonl", "byte_source.jsonl", "clean_event.jsonl", "clean_message.jsonl",
		"conversation.jsonl", "conversation_flag.jsonl", "media.jsonl", "media_location.jsonl", "message.jsonl", "meta.jsonl",
		"occurrence.jsonl", "occurrence_tool.jsonl", "quarantine.jsonl", "record_extra.jsonl", "source.jsonl"))
	version := artifact.SHA256Hex(cleanRules)
	members["clean_version/"+version+".json"] = version
	return readFixtureArchive(t, referenceIntakeArchive, referenceIntakeDigest, members)
}

// readReferenceIntake materializes only the corpus for readers that open source files.
func readReferenceIntake(t *testing.T) (string, map[string][]byte) {
	t.Helper()
	files := intakeFiles(t)
	root := t.TempDir()
	for name, data := range files {
		relative, source := strings.CutPrefix(name, referenceCorpus+"/")
		if !source {
			continue
		}
		path := filepath.Join(root, filepath.FromSlash(relative))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, data, 0o644))
	}
	return root, files
}

// dumpLines are a dump table's rows.
func dumpLines(files map[string][]byte, table string) []string {
	return slices.DeleteFunc(strings.Split(string(files[referenceDump+table+".jsonl"]), "\n"), func(line string) bool { return line == "" })
}

// projected re-encodes each row with its columns changed by edit, sorted; a row edit refuses is left out.
func projected(t *testing.T, rows []string, edit func(map[string]any) bool) []string {
	t.Helper()
	var out []string
	for _, row := range rows {
		value := testcheck.Must(artifact.ParseRecordJSON([]byte(row)))(t).(map[string]any)
		if edit(value) {
			out = append(out, dumpRow(value))
		}
	}
	slices.Sort(out)
	return out
}

// sameRows reports the first rows that differ between got and want, by table.
func sameRows(t *testing.T, table string, got, want []string) {
	t.Helper()
	if slices.Equal(got, want) {
		return
	}
	missing := slices.DeleteFunc(slices.Clone(want), func(row string) bool { return slices.Contains(got, row) })
	extra := slices.DeleteFunc(slices.Clone(got), func(row string) bool { return slices.Contains(want, row) })
	t.Errorf("%s: %d rows, want %d; first missing %.600s; first extra %.600s", table, len(got), len(want), slices.Concat(missing, []string{""})[0], slices.Concat(extra, []string{""})[0])
}

// referenceTextSources are the m1 sources ingest reads as records, as the dump's source table holds them: hermes.jsonl
// names the hermes marker set (fixtures/golden/stages/config.yaml inline_tools). Two are left out: chunks.json is the
// byte-files stage's, read by the third test, and images.parquet, whose row the reference reads as the canonical JSON of
// every column (reader.py _iter_parquet), while Overgo's Parquet reader (OpenParquetRows) reads byte-array columns.
func referenceTextSources(t *testing.T, files map[string][]byte) []PanelSource {
	t.Helper()
	var sources []PanelSource
	for _, line := range dumpLines(files, "source") {
		var source PanelSource
		testcheck.NoError(t, json.Unmarshal([]byte(line), &source))
		if source.Convention == "byte_chunks" || source.Path == "images.parquet" {
			continue
		}
		if source.Path == "hermes.jsonl" {
			source.Hermes = true
		}
		sources = append(sources, source)
	}
	if len(sources) != 10 {
		t.Fatalf("the source table names %d text sources, want 10", len(sources))
	}
	return sources
}

// referenceIntakeRun is the m1 sources read: the archive, the sources and what ingest made of them.
type referenceIntakeRun struct {
	files   map[string][]byte
	sources map[string]bool
	ingest  dumpIngest
}

func runReferenceIntake(t *testing.T) referenceIntakeRun {
	t.Helper()
	corpus, files := readReferenceIntake(t)
	sources := referenceTextSources(t, files)
	ingest := testcheck.Must(ingestReferenceSources(corpus, sources))(t)
	read := map[string]bool{}
	for _, source := range sources {
		read[source.Path] = true
	}
	return referenceIntakeRun{files, read, ingest}
}

// ofReadSource keeps a row of a source read here.
func (run referenceIntakeRun) ofReadSource(row map[string]any) bool {
	return run.sources[row["source"].(string)]
}

// ofReadConversation keeps a row of a conversation read here.
func (run referenceIntakeRun) ofReadConversation(column string) func(map[string]any) bool {
	return func(row map[string]any) bool { return run.ingest.conversations[row[column].(string)] != nil }
}

// TestReaderMatchesM1RepairsQuarantinesAndPositions reads golden m1's ten text sources (JSON arrays and JSON Lines in
// the sharegpt, openai_messages, alpaca and legacy_combine conventions, hermes inline tools among them) and holds every
// row ingest writes to the dump byte for byte: each occurrence by source and position with its record id, raw digest,
// system prompt and tools; each quarantined record with its reason, position, digest and detail; the conversations
// with their primary occurrence ranked by priority, source and position; every turn of every message; the record
// extras and tool occurrences. The counts are the dump's: 368 accepted records of 283 conversations and 24
// quarantined. Repairs are the corpus truth's: each record planted with a trailing user turn is read with it removed,
// each planted split turn merged, and no other record is changed.
//
// Reviewed differences: the detail of invalid-utf8 and invalid-json is Python's codec and parser message, which
// Overgo writes in its own words; the conversation's clean_hash, dup_of and prefix_of are the clean and dedup-exact
// stages' columns (the second test holds clean_hash).
func TestReaderMatchesM1RepairsQuarantinesAndPositions(t *testing.T) {
	t.Parallel()
	run := runReferenceIntake(t)
	parserDetail := func(row map[string]any) bool {
		if reason := row["reason"]; reason == "invalid-utf8" || reason == "invalid-json" {
			row["detail"] = ""
		}
		return run.ofReadSource(row)
	}
	rows := run.ingest.rows
	sameRows(t, "quarantine", projected(t, rows["quarantine"], parserDetail), projected(t, dumpLines(run.files, "quarantine"), parserDetail))
	for _, table := range []string{"occurrence", "record_extra", "occurrence_tool"} {
		sameRows(t, table, rows[table], projected(t, dumpLines(run.files, table), run.ofReadSource))
	}
	laterStages := func(row map[string]any) bool {
		delete(row, "clean_hash")
		delete(row, "dup_of")
		delete(row, "prefix_of")
		return run.ingest.conversations[row["id"].(string)] != nil
	}
	sameRows(t, "conversation", projected(t, rows["conversation"], laterStages), projected(t, dumpLines(run.files, "conversation"), laterStages))
	sameRows(t, "message", rows["message"], projected(t, dumpLines(run.files, "message"), run.ofReadConversation("conv_id")))
	for _, row := range projected(t, dumpLines(run.files, "conversation"), func(row map[string]any) bool { return !run.ofReadConversation("id")(row) }) {
		if !strings.Contains(row, `"primary_source":"images.parquet"`) {
			t.Errorf("golden m1 holds a conversation of a text source the read did not: %s", row)
		}
	}
	if accepted, quarantined, conversations := len(run.ingest.occurrences), len(rows["quarantine"]), len(run.ingest.conversations); accepted != 368 || quarantined != 24 || conversations != 283 {
		t.Errorf("accepted %d records of %d conversations and quarantined %d, want 368 of 283 and 24", accepted, conversations, quarantined)
	}

	planted := map[string]string{"trailing_user": dataset.NoteTrailingUser, "split_turn": dataset.NoteMergedTurns}
	want, got := map[string]string{}, map[string]string{}
	for line := range strings.SplitSeq(strings.TrimSpace(string(run.files[referenceCorpus+"/truth.jsonl"])), "\n") {
		var entry struct {
			File, Kind string
			Position   int
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &entry))
		if note := planted[entry.Kind]; note != "" {
			want[fmt.Sprintf("%s#%d", entry.File, entry.Position)] = note
		}
	}
	for _, occurrence := range run.ingest.occurrences {
		for _, note := range []string{dataset.NoteTrailingUser, dataset.NoteMergedTurns} {
			if occurrence.record.Notes[note] > 0 {
				got[fmt.Sprintf("%s#%d", occurrence.source.Path, occurrence.position)] = note
			}
		}
	}
	if !maps.Equal(got, want) || len(got) == 0 {
		t.Errorf("repaired records %v, want the corpus truth's %v", got, want)
	}
}

// referenceRegistry is the reference's clean rule registry the archive holds under the clean_version golden m1's meta
// records.
func referenceRegistry(t *testing.T, files map[string][]byte) cleanRegistry {
	t.Helper()
	var version struct{ Value string }
	for _, line := range dumpLines(files, "meta") {
		if strings.Contains(line, `"key":"clean_version"`) {
			testcheck.NoError(t, json.Unmarshal([]byte(line), &version))
		}
	}
	rules, found := files["clean_version/"+version.Value+".json"]
	if !found {
		t.Fatalf("the archive holds no registry digesting to the clean_version %q", version.Value)
	}
	if !bytes.Equal(rules, cleanRules) {
		t.Fatal("compiled rules differ from the pinned clean version")
	}
	return testcheck.Must(parseCleanRegistry(cleanRules, referenceCleanPasses))(t)
}

// TestCleanTurnsEventsAndFlagsMatchM1 cleans every conversation the first test reads with the reference's rule
// registry, whose canonical JSON digests to the clean_version golden m1 records, and holds the cleaned turns, the clean
// events and the clean flags to the dump byte for byte, and each conversation's clean hash, the identity of its
// cleaned turns read back without payloads, to its conversation row.
//
// Reviewed differences: the registry's regular expressions run under regexp2's .NET dialect, whose \w and \b add
// combining marks and connector punctuation and drop letter-like and other numbers against Python's; sentence starts
// take a decimal digit where Python's isdigit also takes superscripts and circled digits. Neither occurs in golden m1.
func TestCleanTurnsEventsAndFlagsMatchM1(t *testing.T) {
	t.Parallel()
	run := runReferenceIntake(t)
	registry := referenceRegistry(t, run.files)
	var cleanMessages, events, flags, hashes []string
	for id := range run.ingest.conversations {
		turns := run.ingest.storedTurns(id)
		cleaned, cleanEvents, cleanFlags := registry.cleanTurns(turns)
		identity := make([]artifact.RecordTurn, len(cleaned))
		for index, turn := range cleaned {
			identity[index] = artifact.RecordTurn{Role: turn.Role, Kind: turn.Kind, Text: turn.Text, ToolName: turn.ToolName, ToolCallID: turn.ToolCallID}
			if turn.Text != turns[index].Text {
				cleanMessages = append(cleanMessages, dumpRow(map[string]any{"conv_id": id, "turn_idx": int64(index), "value": turn.Text,
					"text_hash": testcheck.Must(artifact.RecordTextHash(turn.Text))(t)}))
			}
		}
		for _, event := range cleanEvents {
			events = append(events, dumpRow(map[string]any{"conv_id": id, "turn_idx": int64(event.turn), "rule_id": event.rule, "action": event.action,
				"removed": int64(event.removed), "hits": int64(event.hits)}))
		}
		for _, flag := range cleanFlags {
			flags = append(flags, dumpRow(map[string]any{"conv_id": id, "stage": "clean", "flag": flag.flag, "turn_idx": int64(flag.turn), "detail": flag.detail}))
		}
		hashes = append(hashes, id+" "+testcheck.Must(artifact.ConversationHash(identity))(t))
	}
	for _, rows := range [][]string{cleanMessages, events, flags, hashes} {
		slices.Sort(rows)
	}
	ofRead := run.ofReadConversation("conv_id")
	sameRows(t, "clean_message", cleanMessages, projected(t, dumpLines(run.files, "clean_message"), ofRead))
	sameRows(t, "clean_event", events, projected(t, dumpLines(run.files, "clean_event"), ofRead))
	sameRows(t, "conversation_flag", flags, projected(t, dumpLines(run.files, "conversation_flag"), func(row map[string]any) bool {
		return row["stage"] == "clean" && ofRead(row)
	}))
	var wantHashes []string
	for _, row := range projected(t, dumpLines(run.files, "conversation"), run.ofReadConversation("id")) {
		var conversation struct {
			ID        string
			CleanHash string `json:"clean_hash"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(row), &conversation))
		wantHashes = append(wantHashes, conversation.ID+" "+conversation.CleanHash)
	}
	slices.Sort(wantHashes)
	sameRows(t, "conversation clean_hash", hashes, wantHashes)
	if len(cleanMessages) == 0 || len(events) == 0 || len(flags) == 0 {
		t.Errorf("cleaning changed %d turns with %d events and %d flags; golden m1 holds all three", len(cleanMessages), len(events), len(flags))
	}
}

// TestToolAndMediaPayloadsRoundTripWithoutAliasOrChunkLoss holds tool calls and media to golden m1 and to the
// importer's own control. Tools: every call's turn, name, ordinal and source id, its payload as parsed and its
// arguments' source text verbatim, every result's call, and the tool-validate stage's flags match the dump; a record
// defining both getWeather and get_weather and calling each keeps both names and payloads apart, through the reader
// and through tool validation, and differs from the record calling one of them twice. Media: every media turn's bytes
// are identified as the dump's media and media_location rows hold them; the byte-chunks source reassembles into the
// dump's byte_source and byte_file rows, writes again byte for byte and reports its truncated file; a chunk moved out
// of its file is reported as a fragment of unknown type and the file is not read whole, and a record that leaves the
// layout is reported and its source is not written again.
func TestToolAndMediaPayloadsRoundTripWithoutAliasOrChunkLoss(t *testing.T) {
	t.Parallel()
	run := runReferenceIntake(t)
	var toolFlags []string
	for id, occurrences := range run.ingest.conversations {
		if run.ingest.primaryTools(id) == nil && !slices.ContainsFunc(occurrences[0].record.Turns, func(turn dataset.ReferenceTurn) bool {
			return turn.Kind == dataset.TurnToolCall || turn.Kind == dataset.TurnToolResult
		}) {
			continue
		}
		for _, flag := range validateReferenceTools(run.ingest.storedTurns(id), run.ingest.primaryTools(id)) {
			toolFlags = append(toolFlags, dumpRow(map[string]any{"conv_id": id, "stage": "tool-validate", "flag": flag.flag, "turn_idx": int64(flag.turn), "detail": flag.detail}))
		}
	}
	slices.Sort(toolFlags)
	ofRead := run.ofReadConversation("conv_id")
	sameRows(t, "conversation_flag tool-validate", toolFlags, projected(t, dumpLines(run.files, "conversation_flag"), func(row map[string]any) bool {
		return row["stage"] == "tool-validate" && ofRead(row)
	}))
	toolTurn := func(row map[string]any) bool {
		return (row["kind"] == dataset.TurnToolCall || row["kind"] == dataset.TurnToolResult) && ofRead(row)
	}
	sameRows(t, "message tool turns", projected(t, run.ingest.rows["message"], toolTurn), projected(t, dumpLines(run.files, "message"), toolTurn))
	sameRows(t, "occurrence_tool", run.ingest.rows["occurrence_tool"], projected(t, dumpLines(run.files, "occurrence_tool"), run.ofReadSource))
	if len(toolFlags) == 0 || len(run.ingest.rows["occurrence_tool"]) == 0 {
		t.Errorf("read %d tool occurrences and %d tool flags; golden m1 holds both", len(run.ingest.rows["occurrence_tool"]), len(toolFlags))
	}

	tools := `[{"type":"function","function":{"name":"getWeather"}},{"type":"function","function":{"name":"get_weather"}}]`
	call := func(id, name, arguments string) string {
		return `{"id":"` + id + `","type":"function","function":{"name":"` + name + `","arguments":` + arguments + `}}`
	}
	record := func(second string) dataset.RawRecord {
		raw := `{"tools":` + tools + `,"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","tool_calls":[` +
			call("a", "getWeather", `"{\"city\": \"Oslo\"}"`) + `,` + second + `]},{"role":"tool","tool_call_id":"b","content":"cold"},` +
			`{"role":"tool","tool_call_id":"a","content":"mild"},{"role":"assistant","content":"Mild and cold."}]}`
		return dataset.RawRecord{Raw: []byte(raw)}
	}
	source := dataset.ReferenceSource{Convention: &dataset.ConventionOpenAIMessages}
	both := testcheck.Must(source.Read(record(call("b", "get_weather", `{"city":"Lima"}`))))(t)
	once := testcheck.Must(source.Read(record(call("b", "getWeather", `{"city":"Lima"}`))))(t)
	var named []string
	for _, turn := range both.Turns {
		if turn.Kind == dataset.TurnToolCall || turn.Kind == dataset.TurnToolResult {
			named = append(named, *turn.ToolCallID+":"+*turn.ToolName+":"+turn.PayloadText+":"+string(turn.Payload.Bytes()))
		}
	}
	wantNamed := []string{`0:getWeather:{"city": "Oslo"}:{"city":"Oslo"}`, `1:get_weather:{"city":"Lima"}:{"city":"Lima"}`, `1:get_weather::`, `0:getWeather::`}
	definitions := testcheck.Must(artifact.EncodeRecordJSON(testcheck.Must(artifact.ParseRecordJSON([]byte(tools)))(t)))(t)
	if !slices.Equal(named, wantNamed) || both.Tools == nil || *both.Tools != string(definitions.Bytes()) {
		t.Errorf("tool turns %q with tools %v, want %q with both definitions", named, nullable(both.Tools), wantNamed)
	}
	if flags := validateReferenceTools(both.Turns, both.Tools); len(flags) != 0 || both.ID == once.ID {
		t.Errorf("getWeather beside get_weather: flags %v, ids %s and %s; want none and two identities", flags, both.ID, once.ID)
	}

	sameRows(t, "media", run.ingest.rows["media"], projected(t, dumpLines(run.files, "media"), func(row map[string]any) bool {
		return slices.ContainsFunc(run.ingest.rows["message"], func(message string) bool {
			return strings.Contains(message, `"payload":"\"`+row["sha256"].(string)+`\""`)
		})
	}))
	sameRows(t, "media_location", run.ingest.rows["media_location"], projected(t, dumpLines(run.files, "media_location"), run.ofReadSource))
	for _, row := range run.ingest.rows["media_location"] {
		var location struct{ Path, SHA256 string }
		testcheck.NoError(t, json.Unmarshal([]byte(row), &location))
		if digest := sha256.Sum256(run.files[referenceCorpus+"/"+location.Path]); hex.EncodeToString(digest[:]) != location.SHA256 {
			t.Errorf("%s digests to %x, its location row says %s", location.Path, digest, location.SHA256)
		}
	}

	chunks := run.files[referenceCorpus+"/chunks.json"]
	reassembled := testcheck.Must(readByteChunks(chunks))(t)
	byteFiles := byteRows("chunks.json", reassembled)
	ofChunks := func(row map[string]any) bool { return row["source"] == "chunks.json" }
	sameRows(t, "byte_source", byteFiles["byte_source"], projected(t, dumpLines(run.files, "byte_source"), ofChunks))
	sameRows(t, "byte_file", byteFiles["byte_file"], projected(t, dumpLines(run.files, "byte_file"), ofChunks))
	sameRows(t, "byte media", byteFiles["media"], projected(t, dumpLines(run.files, "media"), func(row map[string]any) bool {
		return slices.ContainsFunc(byteFiles["byte_file"], func(file string) bool { return strings.Contains(file, row["sha256"].(string)) })
	}))
	if written := testcheck.Must(writeByteChunks(reassembled))(t); !bytes.Equal(written, chunks) {
		t.Errorf("chunks.json written again is %d bytes and differs from its %d", len(written), len(chunks))
	}
	if !strings.Contains(byteFiles["byte_source"][0], `"truncated":1`) {
		t.Errorf("the truncated file of chunks.json is not reported: %s", byteFiles["byte_source"][0])
	}

	var records []string
	testcheck.NoError(t, dataset.ReadRawRecords(bytes.NewReader(chunks), byteChunkLimits, func(record dataset.RawRecord) error {
		records = append(records, string(record.Raw))
		return nil
	}))
	reordered := "[" + strings.Join(append([]string{records[1], records[0]}, records[2:]...), ", ") + "]"
	moved := byteRows("reordered.json", testcheck.Must(readByteChunks([]byte(reordered)))(t))
	original := "06e73067f6cdd9ddce211421f87a7aab7c68a94a467d1110ce8730502543655e"
	if !slices.ContainsFunc(moved["media"], func(row string) bool { return strings.Contains(row, `"complete":null,"kind":"unknown"`) }) ||
		slices.ContainsFunc(moved["byte_file"], func(row string) bool { return strings.Contains(row, original) }) {
		t.Errorf("swapped chunks: the displaced chunk is not reported as a fragment, or image %s is still read whole: %v", original, moved)
	}
	records[2] = strings.Replace(records[2], `"human"`, `"gpt"`, 1)
	irregular := testcheck.Must(readByteChunks([]byte("[" + strings.Join(records, ", ") + "]")))(t)
	if _, err := writeByteChunks(irregular); err == nil || !slices.Equal(irregular.irregular, []int{2}) {
		t.Errorf("a chunk record outside the layout: irregular %v, write %v; want record 2 reported and the write refused", irregular.irregular, err)
	}
}

// qualificationSliceFile is the real qualification slice's declaration: the sources it reads with their pinned digests,
// terms, use and the limits a record is read under, the families each view holds by digest, the MOSS panel it binds,
// the model roles it needs and the release criteria, each decision with its source.
const qualificationSliceFile = "testdata/qualification_slice.json"

// referenceImagesParquet is the reference corpus's images.parquet, its bytes unchanged under the digest the pin names.
const referenceImagesParquet = "testdata/combine_sharegpt_images.parquet"

// mossControlSliceFile is the MOSS control slice as the evaluation package records it; read as a file, because
// internal/evaluation imports this package.
const mossControlSliceFile = "../evaluation/moss_control_slice.json"

// qualificationSlice is the declaration's document.
type qualificationSlice struct {
	Decisions  []sliceDecision `json:"decisions"`
	Sources    []sliceSource   `json:"sources"`
	References []slicePinned   `json:"eval_references"`
	Limits     sliceLimits     `json:"limits"`
	Families   sliceFamilies   `json:"families"`
	MOSS       sliceMOSSPanel  `json:"moss"`
	Roles      []sliceRole     `json:"roles"`
	Release    sliceRelease    `json:"release"`
}

// sliceDecision is an owner decision the slice follows, the file and entry it is recorded in, and its words.
type sliceDecision struct {
	ID             string `json:"id"`
	Source         string `json:"source"`
	Recommendation string `json:"recommendation"`
}

// sliceSource is a source of the slice as the reference configures it, with its bytes' digest and, for a parquet
// source, the columns read.
type sliceSource struct {
	Path       string   `json:"path"`
	SHA256     string   `json:"sha256"`
	Convention string   `json:"convention"`
	Terms      string   `json:"terms"`
	Use        string   `json:"use"`
	Priority   int64    `json:"priority"`
	Columns    []string `json:"columns,omitempty"`
}

// slicePinned is a file by path and digest.
type slicePinned struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

// sliceLimits are the workload limits: each record's bytes and depth, the decode storage a parquet row group may
// request, and the records the slice admits.
type sliceLimits struct {
	MaxRecordBytes     int64  `json:"max_record_bytes"`
	MaxDepth           int    `json:"max_depth"`
	ParquetDecodeBytes uint64 `json:"parquet_decode_bytes"`
	AdmittedRecords    int    `json:"admitted_records"`
}

// sliceFamilies are the frozen families by view, each by its GroupRelated digest: fit, development and comparison are
// read by qualification; audit is sealed, held by digest only; eval holds the families with eval-only material or an
// eval relation, which no training view may hold.
type sliceFamilies struct {
	Fit         []string `json:"fit"`
	Development []string `json:"development"`
	Comparison  []string `json:"comparison"`
	Audit       []string `json:"audit"`
	Eval        []string `json:"eval"`
}

const sliceViewEval = "eval"

// byView is the families by view name.
func (families sliceFamilies) byView() map[string][]string {
	return map[string][]string{dataset.SliceViewFit: families.Fit, dataset.SliceViewDevelopment: families.Development, dataset.SliceViewComparison: families.Comparison,
		dataset.SliceViewAudit: families.Audit, sliceViewEval: families.Eval}
}

// sliceMOSSPanel binds the MOSS control slice: the evaluation package's declaration by digest, and the TIFA source,
// native and control models it names.
type sliceMOSSPanel struct {
	Declaration slicePinned `json:"declaration"`
	Source      string      `json:"source"`
	Categories  int         `json:"categories"`
	Native      string      `json:"native"`
	Control     string      `json:"control"`
}

// sliceRole is a model role the slice needs: its model by name, the recipe it serves through, its identity once bound
// (empty while pending) and the step that binds it.
type sliceRole struct {
	Role     string `json:"role"`
	Model    string `json:"model"`
	Recipe   string `json:"recipe"`
	Identity string `json:"identity"`
	BoundBy  string `json:"bound_by"`
}

// sliceRelease is the release criteria and the decision they come from.
type sliceRelease struct {
	Decision string   `json:"decision"`
	Criteria []string `json:"criteria"`
}

// frozenSlice is a slice frozen from its sources: the admitted conversations and their occurrences, the families by
// view, the decline (every reason the slice cannot qualify a release yet), and what reading it cost.
type frozenSlice struct {
	admitted map[string][]referenceOccurrence
	families map[string][]string
	views    sliceFamilies
	parquet  parquetRead
	declined []string
	scanned  uint64
	selected uint64
}

// freezeSlice freezes the declared slice through the existing readers: each text source read whole by ReadRawRecords
// and ReferenceSource.Read (ingestReferenceSources), the parquet source row by row by OpenParquetRows in the order
// given, cleaned by the reference's registry, deduplicated and checked for eval overlap by the exact port, grouped by
// GroupRelated and assigned to views. A record is admitted only from a source with documented terms. reverse takes the
// sources in the opposite order of their declaration and reads the parquet rows from the last.
func freezeSlice(t *testing.T, declaration qualificationSlice, corpus string, files map[string][]byte, parquetPath string, reverse bool) frozenSlice {
	t.Helper()
	var frozen frozenSlice
	var text []PanelSource
	sources := slices.Clone(declaration.Sources)
	if reverse {
		slices.Reverse(sources)
	}
	for _, source := range sources {
		if len(source.Columns) > 0 {
			if source.Terms != "" {
				t.Fatalf("%s: a parquet source with documented terms would admit records, and Overgo's reader does not give the reference's record identity for its rows", source.Path)
			}
			frozen.parquet = readParquetRows(t, parquetPath, source.Columns, declaration.Limits.ParquetDecodeBytes, reverse)
			frozen.scanned += frozen.parquet.scannedBytes
			continue
		}
		frozen.scanned += uint64(len(files[referenceCorpus+"/"+source.Path]))
		if source.Terms == "" {
			continue
		}
		text = append(text, PanelSource{Path: source.Path, Convention: source.Convention, Terms: source.Terms, Use: source.Use, Priority: source.Priority})
	}
	ingest := testcheck.Must(ingestReferenceSources(corpus, text))(t)
	frozen.admitted = ingest.conversations
	for _, source := range text {
		admitted := map[int]bool{}
		for _, occurrence := range ingest.occurrences {
			if occurrence.source.Path == source.Path {
				admitted[occurrence.position] = true
			}
		}
		testcheck.NoError(t, dataset.ReadRawRecords(bytes.NewReader(files[referenceCorpus+"/"+source.Path]), dataset.DefaultRecordLimits, func(raw dataset.RawRecord) error {
			if admitted[raw.Position] {
				frozen.selected += uint64(len(raw.Raw))
			}
			return nil
		}))
	}

	conversations := testcheck.Must(ingest.cleanedConversations(referenceRegistry(t, files)))(t)
	exact := exactEligibility(conversations, readEvalReference(t))
	related, evalRelated := exact.relations()
	frozen.families = map[string][]string{}
	for _, record := range testcheck.Must(dataset.GroupRelated(related))(t) {
		frozen.families[record.Group] = append(frozen.families[record.Group], record.ID)
	}
	views := map[string][]string{}
	for _, family := range slices.Sorted(maps.Keys(frozen.families)) {
		view := testcheck.Must(dataset.FamilyView(family))(t)
		if slices.ContainsFunc(frozen.families[family], func(id string) bool { return slices.Contains(evalRelated, id) }) {
			view = sliceViewEval
		}
		views[view] = append(views[view], family)
	}
	frozen.views = sliceFamilies{Fit: views[dataset.SliceViewFit], Development: views[dataset.SliceViewDevelopment], Comparison: views[dataset.SliceViewComparison],
		Audit: views[dataset.SliceViewAudit], Eval: views[sliceViewEval]}
	frozen.declined = sliceDecline(declaration, frozen, conversations)
	return frozen
}

// sliceDecline is every reason the slice cannot qualify a release yet: a role whose identity is pending, a judge that
// is its rewriter, and each release criterion its frozen content does not meet. An empty decline admits the slice.
func sliceDecline(declaration qualificationSlice, frozen frozenSlice, conversations map[string]referenceConversation) []string {
	var declined []string
	identities := map[string]sliceRole{}
	for _, role := range declaration.Roles {
		identities[role.Role] = role
		if role.Identity == "" {
			declined = append(declined, fmt.Sprintf("%s %s: identity pending until %s", role.Role, cmp.Or(role.Model, "(model to choose)"), role.BoundBy))
		}
	}
	judge, rewriter := identities["judge"], identities["rewriter"]
	if judge.Identity != "" && judge.Identity == rewriter.Identity || judge.Model != "" && judge.Model == rewriter.Model {
		declined = append(declined, "the judge is the rewriter")
	}
	admissibleTrain, evalOnly, variants := false, false, false
	for id, occurrences := range frozen.admitted {
		systems := map[string]bool{}
		for _, occurrence := range occurrences {
			systems[fmt.Sprint(nullable(occurrence.record.System))] = true
			switch occurrence.source.Use {
			case "train":
				admissibleTrain = admissibleTrain || !conversations[id].evalHeld()
			case sourceUseEval:
				evalOnly = true
			}
		}
		variants = variants || len(systems) > 1
	}
	met := map[string]bool{
		"an admissible training source":   admissibleTrain,
		"eval-only material":              evalOnly,
		"fresh families for sealed audit": len(frozen.views.Audit) > 0,
		"matched context variants":        variants,
		"a text development comparison":   len(frozen.views.Development) > 0,
	}
	for _, criterion := range declaration.Release.Criteria {
		reached, checked := met[criterion]
		switch {
		case !checked:
			declined = append(declined, "release criterion without a check: "+criterion)
		case !reached:
			declined = append(declined, "release criterion not met: "+criterion)
		}
	}
	slices.Sort(declined)
	return declined
}

// TestQualificationSliceBindsSourceTermsRolesAndIndependentFamilies freezes the real qualification slice its
// declaration records, through the existing readers and the pinned reference corpus, and holds the declaration to what
// the sources give:
//   - each source's bytes digest to the pin's digest, and its convention, terms, use and priority are golden m1's source
//     table's; each record is read under the reference's ingest limits; only a source with documented terms admits
//     records (conv-openai.jsonl, CC-BY-4.0, train; eval.jsonl, evaluation only, eval); images.parquet, with none, is
//     scanned for the reader's report, and each of its rows read by OpenParquetRows is golden m1's record at that
//     position: the image's bytes digest to the media its user turn names and the caption is its assistant turn
//   - the admitted conversations group by GroupRelated over exact duplicates, prefixes and eval relations into the
//     families the declaration lists by digest, each whole family in one view: fit, development, comparison and the
//     sealed audit by its digest, eval for every family holding eval-only material or an eval relation
//   - the MOSS panel is the evaluation package's control slice, by its file's digest and the TIFA source, native and
//     control models it names
//   - the roles are declared by name with their identity pending (the native Qwen3-VL-Embedding-2B embedder and its
//     tokenizer, a judge and a distinct rewriter), so the slice declines, naming each, and every release criterion of the
//     first-release decision the frozen content does not meet; a judge given the rewriter's identity is refused
//   - every admitted occurrence is golden m1's at its source and position, with its record identity and raw digest, and
//     a second freeze, with the sources declared and the parquet rows read in the opposite order, gives identical
//     records, digests, order and views
//
// It reports the selected and scanned bytes, the row groups decoded, the allocation per admitted record and the time to
// the first batch.
func TestQualificationSliceBindsSourceTermsRolesAndIndependentFamilies(t *testing.T) {
	t.Parallel()
	var declaration qualificationSlice
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(qualificationSliceFile))(t), &declaration))
	corpus, files := readReferenceIntake(t)
	pin := loadReferencePin(t)

	table := map[string]PanelSource{}
	for _, line := range dumpLines(files, "source") {
		var source PanelSource
		testcheck.NoError(t, json.Unmarshal([]byte(line), &source))
		table[source.Path] = source
	}
	parquetPath := ""
	for _, source := range declaration.Sources {
		want := pin.Inventory.Files[referenceCorpus+"/"+source.Path]
		data := files[referenceCorpus+"/"+source.Path]
		if len(source.Columns) > 0 {
			data, parquetPath = testcheck.Must(os.ReadFile(referenceImagesParquet))(t), referenceImagesParquet
		}
		if source.SHA256 != want || artifact.SHA256Hex(data) != want {
			t.Errorf("%s: declared %s, its bytes digest to %s, the pin names %s", source.Path, source.SHA256, artifact.SHA256Hex(data), want)
		}
		if row := table[source.Path]; row.Convention != source.Convention || row.Terms != source.Terms || row.Use != source.Use || row.Priority != source.Priority {
			t.Errorf("%s: declared %+v, golden m1's source table has %+v", source.Path, source, row)
		}
	}
	for _, reference := range declaration.References {
		if want := pin.Inventory.Files[referenceCorpus+"/"+reference.Path]; reference.SHA256 != want {
			t.Errorf("eval reference %s: declared %s, the pin names %s", reference.Path, reference.SHA256, want)
		}
	}
	if (dataset.RecordLimits{MaxRecordBytes: declaration.Limits.MaxRecordBytes, MaxDepth: declaration.Limits.MaxDepth}) != dataset.DefaultRecordLimits {
		t.Errorf("the declared record limits %+v are not the ones each record is read under, %+v", declaration.Limits, dataset.DefaultRecordLimits)
	}

	var memory runtime.MemStats
	runtime.ReadMemStats(&memory)
	allocated := memory.TotalAlloc
	start := time.Now()
	first := time.Duration(0)
	for _, source := range declaration.Sources {
		if source.Terms == "" || first > 0 {
			continue
		}
		reader := dataset.ReferenceSource{Convention: map[string]*dataset.ReferenceConvention{"openai_messages": &dataset.ConventionOpenAIMessages, "sharegpt": &dataset.ConventionShareGPT}[source.Convention]}
		errFirst := errors.New("first record admitted")
		err := dataset.ReadRawRecords(bytes.NewReader(files[referenceCorpus+"/"+source.Path]), dataset.DefaultRecordLimits, func(raw dataset.RawRecord) error {
			if _, err := reader.Read(raw); err == nil {
				first = time.Since(start)
				return errFirst
			}
			return nil
		})
		if !errors.Is(err, errFirst) {
			t.Fatalf("%s admits no record: %v", source.Path, err)
		}
	}
	frozen := freezeSlice(t, declaration, corpus, files, parquetPath, false)
	runtime.ReadMemStats(&memory)
	admitted := len(frozen.admitted)
	t.Logf("selected %d of %d scanned bytes; parquet: %d of %d row groups decoded, %d bytes requested; %d admitted records, %d bytes allocated per admitted record, %v to the first batch",
		frozen.selected, frozen.scanned, frozen.parquet.groupsDecoded, frozen.parquet.groups, frozen.parquet.scannedBytes,
		admitted, (memory.TotalAlloc-allocated)/uint64(max(admitted, 1)), first)
	perView := map[string]int{}
	for view, families := range frozen.views.byView() {
		for _, family := range families {
			perView[view] += len(frozen.families[family])
		}
	}
	t.Logf("%d families holding %v records by view; the slice declines: %q", len(frozen.families), perView, frozen.declined)
	if admitted != declaration.Limits.AdmittedRecords || frozen.selected == 0 || frozen.selected >= frozen.scanned {
		t.Errorf("admitted %d records of %d selected bytes of %d scanned; the declaration admits %d", admitted, frozen.selected, frozen.scanned, declaration.Limits.AdmittedRecords)
	}

	// images.parquet's rows are golden m1's records at their positions.
	media := map[string]bool{}
	for _, line := range dumpLines(files, "media") {
		var row struct{ SHA256 string }
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		media[row.SHA256] = true
	}
	conversationAt := map[int64]string{}
	for _, line := range dumpLines(files, "occurrence") {
		var row struct {
			Source   string
			Position int64
			ConvID   string `json:"conv_id"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		if row.Source == "images.parquet" {
			conversationAt[row.Position] = row.ConvID
		}
	}
	turns := map[string]map[string]string{}
	for _, line := range dumpLines(files, "message") {
		var row struct {
			ConvID     string `json:"conv_id"`
			Role, Kind string
			Value      string
			Payload    *string
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		if turns[row.ConvID] == nil {
			turns[row.ConvID] = map[string]string{}
		}
		if row.Kind == "image" && row.Payload != nil {
			turns[row.ConvID]["image"] = strings.Trim(*row.Payload, `"`)
		} else if row.Kind == dataset.TurnText {
			turns[row.ConvID][row.Role] = row.Value
		}
	}
	if len(frozen.parquet.rows) != len(conversationAt) || len(conversationAt) == 0 {
		t.Errorf("images.parquet read %d rows; golden m1 holds %d of its records", len(frozen.parquet.rows), len(conversationAt))
	}
	for position, values := range frozen.parquet.rows {
		conversation := turns[conversationAt[int64(position)]]
		if values["image.bytes"] == nil {
			t.Fatalf("images.parquet row %d is missing its image", position)
		}
		image := artifact.SHA256Hex([]byte(*values["image.bytes"]))
		if image != conversation["image"] || !media[image] || values["generated_caption"] == nil || *values["generated_caption"] != conversation[dataset.RoleAssistant] {
			t.Errorf("images.parquet row %d reads image %s and caption %v; golden m1's record there names %v", position, image, values["generated_caption"], conversation)
		}
	}

	// Select the last physical row without visiting the first group. Its
	// contents must match full traversal, including any nullable fields.
	for _, source := range declaration.Sources {
		if len(source.Columns) == 0 {
			continue
		}
		full := frozen.parquet
		last := uint64(len(full.rows) - 1)
		selected := readParquetRows(t, parquetPath, source.Columns, declaration.Limits.ParquetDecodeBytes, false, last)
		if len(selected.rows) != 1 || !reflect.DeepEqual(selected.rows[last], full.rows[last]) ||
			selected.groupsDecoded != 1 || selected.groupsDecoded >= full.groupsDecoded || selected.scannedBytes >= full.scannedBytes {
			t.Fatalf("sparse read differs or skipped no work for row %d of %d", last, len(full.rows))
		}
		t.Logf("parquet selection: 1 of %d rows, %d of %d groups, %d of %d requested bytes",
			len(full.rows), selected.groupsDecoded, full.groupsDecoded, selected.scannedBytes, full.scannedBytes)
	}

	// The families the declaration lists are the ones the sources give, each whole in one view.
	if !reflect.DeepEqual(frozen.views, declaration.Families) {
		t.Errorf("the sources give families %+v; the declaration lists %+v", frozen.views, declaration.Families)
	}
	// Pass the actual partition assignment through the production split
	// checks. The digest selects the partition directly, with no random seed.
	source := testcheck.Must(artifact.JSONID(artifact.KindDataset, declaration))(t)
	release := func(source artifact.ID, slice frozenSlice) artifact.ID {
		t.Helper()
		var parts []dataset.PartitionRecords
		total := 0
		for view, families := range slice.views.byView() {
			part := dataset.PartitionRecords{Name: view}
			for _, family := range families {
				for _, id := range slice.families[family] {
					if len(slice.admitted[id]) == 0 {
						t.Fatalf("view %s names unadmitted record %s", view, id)
					}
					part.Records = append(part.Records, dataset.Record{ID: id, Group: family})
					total++
				}
			}
			parts = append(parts, part)
		}
		if total != len(slice.admitted) {
			t.Fatalf("views hold %d of %d admitted records", total, len(slice.admitted))
		}
		plan := testcheck.Must(dataset.SplitOf(source, 0, parts))(t)
		testcheck.Must(plan.PublicationBatch("fixture/qualification", nil))(t)
		return plan.Split.ID
	}
	split := release(source, frozen)
	// Compare the candidate's complete split digest to the independent
	// manifest, including the memberships which no model may read.
	request := CandidateSources{References: map[string]string{}}
	for _, src := range declaration.Sources {
		if src.Terms != "" {
			row := table[src.Path]
			row.SHA256 = src.SHA256
			request.Sources = append(request.Sources, row)
		}
	}
	for _, ref := range declaration.References {
		request.References[ref.Path] = ref.SHA256
		testcheck.NoError(t, os.WriteFile(filepath.Join(corpus, ref.Path), readEvalReference(t)[0].data, 0600))
	}
	candidate := testcheck.Must(request.Seal(corpus))(t)
	if candidate.Split != release(candidate.Source, frozen) || candidate.Contexts != 0 {
		t.Fatalf("candidate disagrees with pinned memberships or reports contexts missing from the source: %+v", candidate)
	}
	t.Logf("source %s, sealed split %s, matched contexts %d", candidate.Source, candidate.Split, candidate.Contexts)

	// The MOSS panel is the control slice the evaluation package records.
	moss := testcheck.Must(os.ReadFile(mossControlSliceFile))(t)
	var control struct {
		Native, Control struct{ Model string }
		Sources         []struct {
			Content    string
			Categories []json.RawMessage
		}
	}
	testcheck.NoError(t, json.Unmarshal(moss, &control))
	if artifact.SHA256Hex(moss) != declaration.MOSS.Declaration.SHA256 || len(control.Sources) != 1 || control.Sources[0].Content != declaration.MOSS.Source ||
		len(control.Sources[0].Categories) != declaration.MOSS.Categories || control.Native.Model != declaration.MOSS.Native || control.Control.Model != declaration.MOSS.Control {
		t.Errorf("the MOSS panel binds %+v; the control slice digests to %s and names %+v", declaration.MOSS, artifact.SHA256Hex(moss), control)
	}

	// The slice declines until its roles are bound, naming each, and for the one release criterion its sources do not
	// meet: no admitted conversation arrives under two contexts.
	var want []string
	for _, role := range declaration.Roles {
		want = append(want, fmt.Sprintf("%s %s: identity pending until %s", role.Role, cmp.Or(role.Model, "(model to choose)"), role.BoundBy))
	}
	want = append(want, "release criterion not met: matched context variants")
	slices.Sort(want)
	if !slices.Equal(frozen.declined, want) || len(declaration.Roles) != 4 {
		t.Errorf("the slice declines with %q, want each of its four pending roles and the missing context variants %q", frozen.declined, want)
	}
	// Were part-c.jsonl's terms documented, its occurrence of a conversation conv-openai.jsonl holds under another
	// system prompt would meet the criterion: the check reads the admitted occurrences, not a fixed answer.
	whatIf := declaration
	whatIf.Sources = append(slices.Clone(declaration.Sources), sliceSource{Path: "part-c.jsonl", SHA256: pin.Inventory.Files[referenceCorpus+"/part-c.jsonl"],
		Convention: table["part-c.jsonl"].Convention, Terms: "documented, for this check only", Use: "train"})
	if variants := freezeSlice(t, whatIf, corpus, files, parquetPath, false); slices.Contains(variants.declined, "release criterion not met: matched context variants") {
		t.Errorf("with part-c.jsonl admitted the slice still declines with %q", variants.declined)
	}
	// Every admitted occurrence is golden m1's at its source and position: the same record identity and raw digest.
	m1 := map[string]string{}
	for _, line := range dumpLines(files, "occurrence") {
		var row struct {
			Source   string
			Position int
			ConvID   string `json:"conv_id"`
			RawHash  string `json:"raw_hash"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		m1[fmt.Sprintf("%s#%d", row.Source, row.Position)] = row.ConvID + " " + row.RawHash
	}
	for id, occurrences := range frozen.admitted {
		for _, occurrence := range occurrences {
			if at := fmt.Sprintf("%s#%d", occurrence.source.Path, occurrence.position); m1[at] != id+" "+occurrence.digest {
				t.Errorf("%s reads as %s %s; golden m1 holds %q there", at, id, occurrence.digest, m1[at])
			}
		}
	}
	sameJudge := declaration
	sameJudge.Roles = slices.Clone(declaration.Roles)
	for index := range sameJudge.Roles {
		if sameJudge.Roles[index].Role == "judge" || sameJudge.Roles[index].Role == "rewriter" {
			sameJudge.Roles[index].Identity = "model:sha256:" + strings.Repeat("ab", 32)
		}
	}
	if declined := sliceDecline(sameJudge, frozen, nil); !slices.Contains(declined, "the judge is the rewriter") {
		t.Errorf("a judge with the rewriter's identity declines with %q, want the judge refused", declined)
	}
	for _, decision := range declaration.Decisions {
		if decision.Source == "" || decision.Recommendation == "" {
			t.Errorf("decision %s carries no source or words", decision.ID)
		}
	}

	// Read again in the opposite order: the same records, digests, order and views.
	again := freezeSlice(t, declaration, corpus, files, parquetPath, true)
	if release(source, again) != split || !reflect.DeepEqual(again.views, frozen.views) || !reflect.DeepEqual(again.families, frozen.families) || !reflect.DeepEqual(again.parquet.rows, frozen.parquet.rows) {
		t.Error("reading the sources and rows in the opposite order gives other families, views or parquet rows")
	}
	for id, occurrences := range frozen.admitted {
		other := again.admitted[id]
		if len(other) != len(occurrences) {
			t.Errorf("conversation %s: %d occurrences, %d read again", id, len(occurrences), len(other))
			continue
		}
		for index, occurrence := range occurrences {
			if other[index].digest != occurrence.digest || other[index].position != occurrence.position || other[index].source.Path != occurrence.source.Path {
				t.Errorf("conversation %s occurrence %d differs when read again", id, index)
			}
		}
	}
}

// parquetRead is one read of a parquet source's selected columns, row by row in the order asked, with what it cost:
// the bytes the reader requested (the file's framing and footer, then the selected columns' chunks of each row group
// it decoded, again on every return to a group it had left), the row groups it decoded of the file's, and the time from
// opening the file to its first row.
type parquetRead struct {
	rows          map[uint64]map[string]*string
	scannedBytes  uint64
	groupsDecoded int
	groups        int
}

// readParquetRows reads the rows of a parquet source in order through OpenParquetRows.
func readParquetRows(t *testing.T, path string, columns []string, budget uint64, reverse bool, order ...uint64) parquetRead {
	t.Helper()
	start := time.Now()
	r := testcheck.Must(dataset.OpenParquetRows(t.Context(), path, columns, budget))(t)
	defer r.Close()
	read := parquetRead{rows: map[uint64]map[string]*string{}}
	if len(order) == 0 {
		for row := range r.Rows() {
			order = append(order, row)
		}
		if reverse {
			slices.Reverse(order)
		}
	}
	for index, row := range order {
		values := testcheck.Must(r.Read(t.Context(), row))(t)
		if index == 0 {
			t.Logf("first parquet row after %v", time.Since(start))
		}
		read.rows[row] = values
	}
	read.scannedBytes, read.groupsDecoded, read.groups = r.Scan()
	return read
}
