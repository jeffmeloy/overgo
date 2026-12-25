package curation

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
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
