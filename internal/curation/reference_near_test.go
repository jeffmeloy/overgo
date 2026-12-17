package curation

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"math"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// The near-duplicate stages' fixtures (docs/verification/test-data-origins.json says how each was made):
//   - referenceVectorsArchive: the golden stage run's entries up to dedup-exact, its near-candidate pairs and its text
//     vectors, shared with the embedding index
//   - referenceNearStagesArchive: the golden stage run's near-calibrate, near-verify, related-groups and near-cluster
//     entries, unchanged
//   - referenceNearRecordedArchive: two recordings of the pinned reference with its stub roles: golden m2's run, whose
//     pin keeps neither its vectors nor its model calls, and tests/near/test_split_families.py's chain under two settings
const (
	referenceVectorsArchive        = "../embedding/testdata/combine_sharegpt_vectors.tar.gz"
	referenceVectorsDigest         = "693c2c597293d9ced01243dfa5d3e30ddc6ba2237f15987ff7b760b5353f9c97"
	referenceNearStagesArchive     = "testdata/combine_sharegpt_near_stages.tar.gz"
	referenceNearStagesSHA256      = "4c0178dab6c90ad7f76eb076b516ba62365ce71ac60df199c7055f7ab2cee892"
	referenceNearRecordedArchive   = "testdata/combine_sharegpt_near_recorded.tar.gz"
	referenceNearRecordedSHA256    = "b522f69e1b858980c07fede65d525f670db35d9835197a7214408f1060665cec"
	referenceStageEntries          = "fixtures/golden/stages/entries/"
	referenceStageVectors          = "fixtures/golden/stages/vectors/"
	referenceStageVectorFile       = "text-d64eb8821e5d2f14.f32"
	referenceSplitFamilyVectorFile = "text-ee4df9cece87ffeb.f32"
)

// referenceNearRecordedFiles is each member of the recorded archive and its SHA-256, as the recorders wrote it.
var referenceNearRecordedFiles = map[string]string{
	"m2/entries/007-near-calibrate.jsonl.gz":                         "549c5b3024a06d2f1d9d6ac960c4c49e13032e2c01a48abe97d1d303537dbd5c",
	"m2/entries/008-near-verify.jsonl.gz":                            "4cbb79692f3ad8fd897a39cb287ad291ad8187f7c82890ea244da976fefa6752",
	"m2/entries/009-related-groups.jsonl.gz":                         "9032cb78f7bb991c0a1aa974302fe1c816e0956e49caa4b222a8f2f72ef2ebea",
	"m2/entries/013-near-cluster.jsonl.gz":                           "799bf7e121b19e169d2a9b03291a6ccfaa3524834e3b62a122dbbb6c722aedcf",
	"m2/vectors/caches.jsonl.gz":                                     "7f9927e26518150f32558196cb2a1ac3510e53ebad6acda43e89e487f811deef",
	"m2/vectors/files/" + referenceStageVectorFile:                   "d2947019b2c4ad51023e704452d7de31e4309fd111848f8f54f27eb288fba00f",
	"split_families/entries/000-ingest.jsonl.gz":                     "e397e323224340393ee324b74577da2a6c828bfb492e619a44a43610c5ac0c1b",
	"split_families/entries/002-clean.jsonl.gz":                      "12637892d92392903018692930d02e2a6e399be55db65a6b2e4193c44ecb589b",
	"split_families/withheld/entries/005-related-groups.jsonl.gz":    "d875b724cd3b2b6bb02b6bd143ac43957292da28c6a5a118ee11e38bc5c7602d",
	"split_families/merged/entries/005-related-groups.jsonl.gz":      "c9d950bd1fa72a8c1b267ca8499f1f7e8373989586b829386e737ae730e4b1f7",
	"split_families/vectors/caches.jsonl.gz":                         "e0c83a0526ed28847e9dfbfafc0c102a666ba68c234e078818196f902980fa0b",
	"split_families/vectors/files/" + referenceSplitFamilyVectorFile: "3f309f04b567bc8591bb93325dcdf0fa7904e7e85ef1607aa91d751a69a648f1",
}

// pinnedFixture verifies the file before interpreting its contents.
func pinnedFixture(t *testing.T, path, digest string) []byte {
	t.Helper()
	data := testcheck.Must(os.ReadFile(path))(t)
	if got := artifact.SHA256Hex(data); got != digest {
		t.Fatalf("%s digests to %s, want %s", path, got, digest)
	}
	return data
}

// readFixtureArchive checks the exact set of regular members and each digest.
func readFixtureArchive(t *testing.T, path, digest string, members map[string]string) map[string][]byte {
	t.Helper()
	data := pinnedFixture(t, path, digest)
	gz := testcheck.Must(gzip.NewReader(bytes.NewReader(data)))(t)
	defer gz.Close()
	reader := tar.NewReader(gz)
	files := map[string][]byte{}
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		testcheck.NoError(t, err)
		if header.Typeflag != tar.TypeReg {
			t.Fatalf("%s: non-file member %s", path, header.Name)
		}
		body := testcheck.Must(io.ReadAll(reader))(t)
		if want, named := members[header.Name]; !named || artifact.SHA256Hex(body) != want {
			t.Fatalf("%s: member %s digests to %s, want %q", path, header.Name, artifact.SHA256Hex(body), want)
		}
		if _, duplicate := files[header.Name]; duplicate {
			t.Fatalf("%s repeats member %s", path, header.Name)
		}
		files[header.Name] = body
	}
	if len(files) != len(members) {
		t.Fatalf("%s holds %d members, want %d", path, len(files), len(members))
	}
	return files
}

// members binds each fixture name under prefix to its pinned digest.
func (pin referencePin) members(t *testing.T, prefix string, names ...string) map[string]string {
	t.Helper()
	inventory := pin.Inventory.Files
	members := map[string]string{}
	for _, name := range names {
		if inventory[prefix+name] == "" {
			t.Fatalf("the pin's inventory holds no %s", prefix+name)
		}
		members[prefix+name] = inventory[prefix+name]
	}
	return members
}

// entryRow is one row change of a stage entry or a cache file (golden.py write_entry, save_caches).
type entryRow struct {
	Op    string          `json:"op"`
	Table string          `json:"table"`
	Row   json.RawMessage `json:"row"`
}

// pinnedStageEntry checks a standalone stage recording against the reference inventory before replay.
func pinnedStageEntry(t *testing.T, path, name string) []entryRow {
	t.Helper()
	data := pinnedFixture(t, path, loadReferencePin(t).Inventory.Files[referenceStageEntries+name])
	return nearEntryRows(t, data)
}

// nearEntryRows reads a gzip'd entry file.
func nearEntryRows(t *testing.T, data []byte) []entryRow {
	t.Helper()
	var rows []entryRow
	for line := range bytes.Lines(fixtureBytes(t, data)) {
		var row entryRow
		testcheck.NoError(t, json.Unmarshal(line, &row))
		rows = append(rows, row)
	}
	return rows
}

// tableRows are an entry's added rows of table, each re-encoded canonically as the dump writes it, sorted.
func tableRows(t *testing.T, rows []entryRow, table string) []string {
	t.Helper()
	var found []string
	for _, row := range rows {
		if row.Table == table && row.Op == "+" {
			found = append(found, dumpRow(testcheck.Must(artifact.ParseRecordJSON(row.Row))(t).(map[string]any)))
		}
	}
	slices.Sort(found)
	return found
}

// nearTables is the store state the near stages read, built from rows: sources' priorities, conversations, messages
// and cleaned messages.
type nearTables struct {
	priorities    map[string]int64
	conversations map[string]nearConversationRow
	messages      map[string]map[int]nearMessageRow
	cleaned       map[string]map[int]nearMessageRow
}

// nearConversationRow is a conversation row's columns the near stages read.
type nearConversationRow struct {
	System        *string
	ID            string  `json:"id"`
	PrimarySource string  `json:"primary_source"`
	CleanHash     string  `json:"clean_hash"`
	DupOf         *string `json:"dup_of"`
	PrefixOf      *string `json:"prefix_of"`
}

// nearMessageRow is a message or clean_message row's columns.
type nearMessageRow struct {
	ConvID     string  `json:"conv_id"`
	TurnIdx    int     `json:"turn_idx"`
	Role       string  `json:"role"`
	Kind       string  `json:"kind"`
	Value      string  `json:"value"`
	TextHash   *string `json:"text_hash"`
	ToolName   *string `json:"tool_name"`
	ToolCallID *string `json:"tool_call_id"`
	Payload    *string `json:"payload"`
}

func newNearTables() *nearTables {
	return &nearTables{priorities: map[string]int64{}, conversations: map[string]nearConversationRow{}, messages: map[string]map[int]nearMessageRow{},
		cleaned: map[string]map[int]nearMessageRow{}}
}

// apply applies an entry: an update is a removal and an addition, so its removals apply first.
func (tables *nearTables) apply(t *testing.T, rows []entryRow) {
	t.Helper()
	removals := slices.DeleteFunc(slices.Clone(rows), func(row entryRow) bool { return row.Op != "-" })
	additions := slices.DeleteFunc(slices.Clone(rows), func(row entryRow) bool { return row.Op == "-" })
	for _, row := range slices.Concat(removals, additions) {
		tables.add(t, row.Table, row.Row, row.Op == "-")
	}
}

// add adds (or removes) one row of a table the near stages read; other tables are not read.
func (tables *nearTables) add(t *testing.T, table string, data []byte, remove bool) {
	t.Helper()
	switch table {
	case "source":
		var source struct {
			Path     string `json:"path"`
			Priority int64  `json:"priority"`
		}
		testcheck.NoError(t, json.Unmarshal(data, &source))
		tables.priorities[source.Path] = source.Priority
	case "conversation":
		var conversation nearConversationRow
		testcheck.NoError(t, json.Unmarshal(data, &conversation))
		if remove {
			delete(tables.conversations, conversation.ID)
		} else {
			tables.conversations[conversation.ID] = conversation
		}
	case "message", "clean_message":
		var message nearMessageRow
		testcheck.NoError(t, json.Unmarshal(data, &message))
		into := tables.messages
		if table == "clean_message" {
			into = tables.cleaned
		}
		if into[message.ConvID] == nil {
			into[message.ConvID] = map[int]nearMessageRow{}
		}
		into[message.ConvID][message.TurnIdx] = message
	}
}

// nearRunSetup is what a run's roles and vector search were configured with beyond the tables: the vector caches and
// file, the recorded model calls, and the query side of the search identity.
type nearRunSetup struct {
	caches, vectorFile []byte
	calls              []entryRow
}

// The stub embedder's templates (tests/harness/stub_templates.yaml at the pin, copied into each run as
// embed-text-stub_templates.yaml, the pin's fixtures/golden/stages copy among its configuration digests) write a query
// as "{text}" with no instruction, and embed-text searches at its default precision. The binding the reference
// recorded in each calibration covers them, so the port's binding matches it only with these.
const (
	stubQueryTemplate = "{text}"
	stubPrecision     = "float32"
	stubBatchSize     = 16
	stubEmbedder      = "stub-model"
	stubJudge         = "stub-judge"
)

// newNearRun builds a run from its tables and setup: the kept conversations with their cleaned turns, the stored
// vectors by text hash, the lexical index term-df builds over them, and the recorded calls, each key checked.
func newNearRun(t *testing.T, tables *nearTables, setup nearRunSetup) *nearRun {
	t.Helper()
	run := &nearRun{conversations: map[string]nearConversation{}, vectors: map[string][]float32{}, calls: &nearCalls{responses: map[string]string{}, asked: map[string]int{}},
		embedder: stubEmbedder, judge: stubJudge, batchSize: stubBatchSize}
	var units []lexicalUnit
	for id, row := range tables.conversations {
		if row.DupOf != nil || row.PrefixOf != nil {
			continue
		}
		conversation := nearConversation{id: id, system: row.System, source: row.PrimarySource, priority: tables.priorities[row.PrimarySource]}
		var cleaned []dataset.ReferenceTurn
		for _, index := range slices.Sorted(maps.Keys(tables.messages[id])) {
			message := tables.messages[id][index]
			turn := nearTurn{role: message.Role, kind: message.Kind, text: message.Value}
			if message.TextHash != nil {
				turn.textHash = *message.TextHash
			}
			if clean, held := tables.cleaned[id][index]; held {
				turn.text, turn.textHash = clean.Value, *clean.TextHash
			}
			if message.Kind != dataset.TurnText {
				turn.toolName, turn.toolCallID, turn.payload = message.ToolName, message.ToolCallID, message.Payload
			}
			conversation.turns = append(conversation.turns, turn)
			cleaned = append(cleaned, dataset.ReferenceTurn{Role: turn.role, Kind: turn.kind, Text: turn.text})
		}
		run.conversations[id] = conversation
		units = append(units, conversationLexicalUnit(referenceConversation{id: id, cleanHash: row.CleanHash, cleaned: cleaned}))
	}
	slices.SortFunc(units, func(left, right lexicalUnit) int { return strings.Compare(left.id, right.id) })
	run.lexical = newLexicalIndex()
	run.lexical.pass(units, true)

	var file struct {
		Identity            string `json:"identity"`
		Model               string `json:"model"`
		Form                string `json:"form"`
		DocumentTemplate    string `json:"document_template"`
		DocumentInstruction string `json:"document_instruction"`
		Dimension           int    `json:"dimension"`
		ChunkBytes          int    `json:"chunk_bytes"`
	}
	rowOf := map[string]int{}
	for _, row := range nearEntryRows(t, setup.caches) {
		switch row.Table {
		case "embedding_file":
			testcheck.NoError(t, json.Unmarshal(row.Row, &file))
		case "embedding_row":
			var entry struct {
				TextHash string `json:"text_hash"`
				Row      int    `json:"row"`
			}
			testcheck.NoError(t, json.Unmarshal(row.Row, &entry))
			rowOf[entry.TextHash] = entry.Row
		}
	}
	run.identity = nearVectorIdentity{model: file.Model, form: file.Form, documentTemplate: file.DocumentTemplate, documentInstruction: file.DocumentInstruction,
		dimension: file.Dimension, chunkBytes: file.ChunkBytes, queryTemplate: stubQueryTemplate, precision: stubPrecision}
	if key := testcheck.Must(run.identity.vectorKey())(t); key != file.Identity || file.Model != run.embedder {
		t.Fatalf("the vector file's identity is %s of %s; its fields give %s", file.Identity, file.Model, key)
	}
	if len(setup.vectorFile) != len(rowOf)*file.Dimension*4 {
		t.Fatalf("the vector file holds %d bytes for %d rows of %d", len(setup.vectorFile), len(rowOf), file.Dimension)
	}
	for hash, row := range rowOf {
		vector := make([]float32, file.Dimension)
		for index := range vector {
			vector[index] = math.Float32frombits(binary.LittleEndian.Uint32(setup.vectorFile[(row*file.Dimension+index)*4:]))
		}
		run.vectors[hash] = vector
	}
	for _, conversation := range run.conversations {
		for _, turn := range conversation.turns {
			if _, stored := run.vectors[turn.textHash]; turn.kind == dataset.TurnText && (turn.role == dataset.RoleUser || turn.role == dataset.RoleAssistant) && !stored {
				t.Fatalf("conversation %s has a turn with no stored vector", conversation.id)
			}
		}
	}

	for _, row := range setup.calls {
		if row.Table != "model_call" {
			continue
		}
		var call struct {
			Key, Model, Path, Request, Response string
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &call))
		request := testcheck.Must(artifact.ParseRecordJSON([]byte(call.Request)))(t).(map[string]any)
		if key := testcheck.Must(canonicalDigest(map[string]any{"model": call.Model, "path": call.Path, "request": request}))(t); key != call.Key {
			t.Fatalf("a recorded call's key is %s; its model, path and request give %s", call.Key, key)
		}
		run.calls.responses[call.Key] = call.Response
	}
	return run
}

// recordedKeys are the keys of an entry's model_call rows.
func recordedKeys(t *testing.T, rows []entryRow) []string {
	t.Helper()
	var keys []string
	for _, row := range rows {
		if row.Table == "model_call" {
			var call struct{ Key string }
			testcheck.NoError(t, json.Unmarshal(row.Row, &call))
			keys = append(keys, call.Key)
		}
	}
	slices.Sort(keys)
	return keys
}

// askedSince are the keys asked since a count of them was taken.
func (calls *nearCalls) askedSince(before map[string]int) []string {
	var keys []string
	for key, count := range calls.asked {
		if count > before[key] {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	return keys
}

// referenceDecimal is a decimal string as the reference's golden comparisons read one (golden_m2.py DECIMAL).
var referenceDecimal = regexp.MustCompile(`^-?\d+\.\d+$`)

// closeValues says whether two values are equal, decimal strings and JSON held in strings within tolerance (golden_m2.py
// close, golden.py's rule for entries).
func closeValues(a, b any, tolerance float64) bool {
	switch left := a.(type) {
	case string:
		right, isString := b.(string)
		switch {
		case !isString:
			return false
		case left == right:
			return true
		case referenceDecimal.MatchString(left) && referenceDecimal.MatchString(right):
			x, _ := strconv.ParseFloat(left, 64)
			y, _ := strconv.ParseFloat(right, 64)
			return math.Abs(x-y) <= tolerance
		case strings.HasPrefix(left, "{") || strings.HasPrefix(left, "["):
			parsedLeft, errLeft := artifact.ParseRecordJSON([]byte(left))
			parsedRight, errRight := artifact.ParseRecordJSON([]byte(right))
			return errLeft == nil && errRight == nil && closeValues(parsedLeft, parsedRight, tolerance)
		}
		return false
	case map[string]any:
		right, isMap := b.(map[string]any)
		if !isMap || !slices.Equal(slices.Sorted(maps.Keys(left)), slices.Sorted(maps.Keys(right))) {
			return false
		}
		for key := range left {
			if !closeValues(left[key], right[key], tolerance) {
				return false
			}
		}
		return true
	case []any:
		right, isList := b.([]any)
		if !isList || len(left) != len(right) {
			return false
		}
		for index := range left {
			if !closeValues(left[index], right[index], tolerance) {
				return false
			}
		}
		return true
	}
	return a == b
}

// requireCloseRows fails unless got and want hold as many rows and each sorted pair is close; the rows begin with
// their primary key, so sorting pairs them.
func requireCloseRows(t *testing.T, table string, got, want []string, tolerance float64) {
	t.Helper()
	got, want = slices.Sorted(slices.Values(got)), slices.Sorted(slices.Values(want))
	if len(got) != len(want) {
		sameRows(t, table, got, want)
		return
	}
	for index := range got {
		left := testcheck.Must(artifact.ParseRecordJSON([]byte(got[index])))(t)
		right := testcheck.Must(artifact.ParseRecordJSON([]byte(want[index])))(t)
		if !closeValues(left, right, tolerance) {
			t.Errorf("%s: row %d is %.700s; the reference wrote %.700s", table, index, got[index], want[index])
			return
		}
	}
}

// requireCloseThresholds compares threshold rows by name, close within tolerance.
func requireCloseThresholds(t *testing.T, label string, got, want []string, tolerance float64) {
	t.Helper()
	byName := func(rows []string) map[string]string {
		named := map[string]string{}
		for _, row := range rows {
			var threshold struct{ Name string }
			testcheck.NoError(t, json.Unmarshal([]byte(row), &threshold))
			named[threshold.Name] = row
		}
		return named
	}
	left, right := byName(got), byName(want)
	if !slices.Equal(slices.Sorted(maps.Keys(left)), slices.Sorted(maps.Keys(right))) {
		t.Errorf("%s: thresholds %v, the reference wrote %v", label, slices.Sorted(maps.Keys(left)), slices.Sorted(maps.Keys(right)))
		return
	}
	for name, row := range left {
		requireCloseRows(t, label+" "+name, []string{row}, []string{right[name]}, tolerance)
	}
}

// declaredTolerance is a declared tolerance's value.
func declaredTolerance(t *testing.T, tolerance *DeclaredTolerance) float64 {
	t.Helper()
	return testcheck.Must(strconv.ParseFloat(tolerance.Value, 64))(t)
}

// nearSpecSettings reads from SPEC §17 the settings it states for near-candidates (beside the lexical ones
// readLexicalSettings reads) and near-verify's configured limits.
func nearSpecSettings(t *testing.T) (nearCandidateSettings, nearLimits) {
	t.Helper()
	_, section, _ := strings.Cut(readReferenceSpec(t), "\n## 17. ")
	section, _, _ = strings.Cut(section, "\n## ")
	section = strings.Join(strings.Fields(section), " ")
	value := func(key string) string {
		match := regexp.MustCompile("`" + key + "` \\(([0-9.]+)\\)").FindStringSubmatch(section)
		if match == nil {
			t.Fatalf("SPEC §17 states no %s", key)
		}
		return match[1]
	}
	return nearCandidateSettings{neighbours: testcheck.Must(strconv.Atoi(value("neighbours")))(t), embeddingFloor: value("embedding_floor"),
			questionFloor: value("question_floor"), lexical: readLexicalSettings(t)},
		nearLimits{minJaccard: value("min_jaccard"), minQuestion: value("min_question"), minAnswer: value("min_answer")}
}

// nearExpected are a run's recorded stage rows: each stage's entry, nil for a stage the run did not record.
type nearExpected struct {
	candidates        []string
	calibrate, verify []entryRow
	related, cluster  []entryRow
	tolerance         float64
}

// nearOutcome is what the port's stages gave for a run.
type nearOutcome struct {
	candidates  []nearCandidate
	calibration calibration
	limits      nearLimits
	verdicts    []nearVerdict
	related     relatedResult
	clustering  clustering
}

// runNearStages runs the port's near stages over a run in the reference's order and holds each to the run's recorded
// entry: rows close within the tolerance, the calls each model stage asked exactly those its entry records.
func runNearStages(t *testing.T, run *nearRun, expected nearExpected, configured nearLimits, candidateSettings nearCandidateSettings, related relatedSettings) nearOutcome {
	t.Helper()
	var outcome nearOutcome
	outcome.candidates = testcheck.Must(run.candidates(t.Context(), candidateSettings))(t)
	rows := make([]string, len(outcome.candidates))
	for index, candidate := range outcome.candidates {
		rows[index] = candidate.row()
	}
	requireCloseRows(t, "near_candidate", rows, expected.candidates, expected.tolerance)

	before := maps.Clone(run.calls.asked)
	outcome.calibration = testcheck.Must(run.calibrate(outcome.candidates, configured.minJaccard, configured.minQuestion, configured.minAnswer, referenceCalibrateSettings))(t)
	requireCloseThresholds(t, "near-calibrate", outcome.calibration.rows, tableRows(t, expected.calibrate, "threshold"), expected.tolerance)
	if asked, recorded := run.calls.askedSince(before), recordedKeys(t, expected.calibrate); !slices.Equal(asked, recorded) {
		t.Errorf("near-calibrate asked %d calls, its entry records %d", len(asked), len(recorded))
	}
	var meta []string
	if outcome.calibration.refused != "" {
		meta = append(meta, dumpRow(map[string]any{"key": nearCalibrateStage + ".refused", "value": outcome.calibration.refused}))
	}
	sameRows(t, "near-calibrate meta", meta, tableRows(t, expected.calibrate, "meta"))

	evidence := ThresholdEvidence{}
	evidence.Record(minQuestionLimit, outcome.calibration.binding, outcome.calibration.outcome)
	evidence.Record(minAnswerLimit, outcome.calibration.binding, outcome.calibration.outcome)
	outcome.limits = resolvedLimits(evidence, outcome.calibration.binding, configured)
	outcome.verdicts = run.verify(outcome.candidates, outcome.limits)
	rows = rows[:0]
	for _, verdict := range outcome.verdicts {
		rows = append(rows, verdict.row())
	}
	requireCloseRows(t, "near_verdict", rows, tableRows(t, expected.verify, "near_verdict"), expected.tolerance)
	declared := []string{dumpRow(map[string]any{"name": minJaccardLimit, "value": configured.minJaccard, "status": "uncalibrated", "evidence": "{}"})}
	sameRows(t, "near-verify threshold", declared, tableRows(t, expected.verify, "threshold"))

	before = maps.Clone(run.calls.asked)
	outcome.related = testcheck.Must(run.related(t.Context(), outcome.verdicts, related))(t)
	requireCloseRows(t, "related_group", outcome.related.groupRows(), tableRows(t, expected.related, "related_group"), expected.tolerance)
	requireCloseRows(t, "related_link", outcome.related.linkRows(), tableRows(t, expected.related, "related_link"), expected.tolerance)
	requireCloseThresholds(t, "related-groups", []string{outcome.related.thresholdRow}, tableRows(t, expected.related, "threshold"), expected.tolerance)
	if asked, recorded := run.calls.askedSince(before), recordedKeys(t, expected.related); !slices.Equal(asked, recorded) {
		t.Errorf("related-groups asked %d calls, its entry records %d", len(asked), len(recorded))
	}

	outcome.clustering = run.cluster(outcome.verdicts, outcome.limits)
	clusters, clustered, flags := outcome.clustering.rows()
	sameRows(t, "near_cluster", clusters, tableRows(t, expected.cluster, "near_cluster"))
	sameRows(t, "near_clustered", clustered, tableRows(t, expected.cluster, "near_clustered"))
	sameRows(t, "near-cluster flags", flags, tableRows(t, expected.cluster, "conversation_flag"))
	sameRows(t, "near-cluster meta", []string{dumpRow(map[string]any{"key": "near_clustering", "value": "canonical"})}, tableRows(t, expected.cluster, "meta"))
	return outcome
}

// fixtureBytes reads a gzip recording to EOF, including its checksum.
func fixtureBytes(t *testing.T, compressed []byte) []byte {
	t.Helper()
	gz := testcheck.Must(gzip.NewReader(bytes.NewReader(compressed)))(t)
	defer gz.Close()
	return testcheck.Must(io.ReadAll(gz))(t)
}

// pinnedText checks the digest of the original text stored under gzip.
func pinnedText(t *testing.T, path, want string) string {
	t.Helper()
	data := fixtureBytes(t, testcheck.Must(os.ReadFile(path))(t))
	if got := artifact.SHA256Hex(data); got != want {
		t.Fatalf("%s unpacks to %s, want %s", path, got, want)
	}
	return string(data)
}

// readPinnedNearCandidateRows is golden m2's near_candidate table, every row.
func readPinnedNearCandidateRows(t *testing.T) []string {
	t.Helper()
	data := pinnedText(t, referenceNearCandidateFile, loadReferencePin(t).Inventory.Files[referenceM2Dump+"near_candidate.jsonl"])
	return slices.DeleteFunc(strings.Split(data, "\n"), func(line string) bool { return line == "" })
}

// m2NearRun is golden m2's run when its near stages start: the m1 dump's tables (golden m2 is the m1 corpus through
// every stage, and its state after dedup-exact is the m1 dump's for every table the near stages read), the recorded
// run's vectors and model calls, and its recorded near entries.
func m2NearRun(t *testing.T) (*nearRun, nearExpected) {
	t.Helper()
	intake := intakeFiles(t)
	tables := newNearTables()
	for _, table := range []string{"source", "conversation", "message", "clean_message"} {
		for _, line := range dumpLines(intake, table) {
			tables.add(t, table, []byte(line), false)
		}
	}
	recorded := readFixtureArchive(t, referenceNearRecordedArchive, referenceNearRecordedSHA256, referenceNearRecordedFiles)
	entry := func(name string) []entryRow { return nearEntryRows(t, recorded["m2/entries/"+name+".jsonl.gz"]) }
	expected := nearExpected{candidates: readPinnedNearCandidateRows(t), calibrate: entry("007-near-calibrate"), verify: entry("008-near-verify"),
		related: entry("009-related-groups"), cluster: entry("013-near-cluster"), tolerance: declaredTolerance(t, MilestoneTolerance)}
	run := newNearRun(t, tables, nearRunSetup{caches: recorded["m2/vectors/caches.jsonl.gz"], vectorFile: recorded["m2/vectors/files/"+referenceStageVectorFile],
		calls: slices.Concat(expected.calibrate, expected.related)})
	// The recording is golden m2's run: every near table it wrote is the pin's, byte for byte.
	for table, rows := range map[string][]string{"near_verdict": tableRows(t, expected.verify, "near_verdict"), "related_group": tableRows(t, expected.related, "related_group"),
		"related_link": tableRows(t, expected.related, "related_link"), "near_cluster": tableRows(t, expected.cluster, "near_cluster"),
		"near_clustered": tableRows(t, expected.cluster, "near_clustered")} {
		requirePinnedTable(t, table, rows)
	}
	thresholds := strings.Split(strings.TrimSuffix(string(readReferenceThresholds(t)), "\n"), "\n")
	for _, row := range slices.Concat(tableRows(t, expected.calibrate, "threshold"), tableRows(t, expected.verify, "threshold"), tableRows(t, expected.related, "threshold")) {
		if !slices.Contains(thresholds, row) {
			t.Errorf("the recorded threshold row %.200s is not golden m2's", row)
		}
	}
	return run, expected
}

// referenceStageVectorsAndEntries reads the pinned stage vectors and their inputs.
func referenceStageVectorsAndEntries(t *testing.T) map[string][]byte {
	t.Helper()
	return readFixtureArchive(t, referenceVectorsArchive, referenceVectorsDigest, loadReferencePin(t).members(t, "fixtures/golden/stages/",
		"entries/000-ingest.jsonl.gz", "entries/002-clean.jsonl.gz", "entries/003-dedup-exact.jsonl.gz", "entries/006-near-candidates.jsonl.gz",
		"vectors/caches.jsonl.gz", "vectors/files/"+referenceStageVectorFile))
}

// stageNearRun restores the pinned inputs and expected outputs of the near stages.
func stageNearRun(t *testing.T) (*nearRun, nearExpected) {
	t.Helper()
	vectors := referenceStageVectorsAndEntries(t)
	stages := readFixtureArchive(t, referenceNearStagesArchive, referenceNearStagesSHA256, loadReferencePin(t).members(t, referenceStageEntries,
		"007-near-calibrate.jsonl.gz", "008-near-verify.jsonl.gz", "009-related-groups.jsonl.gz", "013-near-cluster.jsonl.gz"))
	entry := func(name string) []entryRow { return nearEntryRows(t, stages[referenceStageEntries+name+".jsonl.gz"]) }
	expected := nearExpected{candidates: tableRows(t, nearEntryRows(t, vectors[referenceStageEntries+"006-near-candidates.jsonl.gz"]), "near_candidate"),
		calibrate: entry("007-near-calibrate"), verify: entry("008-near-verify"), related: entry("009-related-groups"), cluster: entry("013-near-cluster"),
		tolerance: declaredTolerance(t, GoldenEntryTolerance)}
	return stageRun(t, vectors, slices.Concat(expected.calibrate, expected.related)), expected
}

// stageRun joins the selected stage's call recording with the pinned cleaned conversations and turn vectors.
func stageRun(t *testing.T, vectors map[string][]byte, calls []entryRow) *nearRun {
	t.Helper()
	tables := newNearTables()
	for _, name := range []string{"000-ingest", "002-clean", "003-dedup-exact"} {
		tables.apply(t, nearEntryRows(t, vectors[referenceStageEntries+name+".jsonl.gz"]))
	}
	return newNearRun(t, tables, nearRunSetup{caches: vectors[referenceStageVectors+"caches.jsonl.gz"], vectorFile: vectors[referenceStageVectors+"files/"+referenceStageVectorFile],
		calls: calls})
}

// splitFamilyRun is test_split_families.py's chain as recorded: the run up to related-groups and that stage's entry
// under the named setting.
func splitFamilyRun(t *testing.T, setting string) (*nearRun, []entryRow) {
	t.Helper()
	recorded := readFixtureArchive(t, referenceNearRecordedArchive, referenceNearRecordedSHA256, referenceNearRecordedFiles)
	tables := newNearTables()
	for _, name := range []string{"000-ingest", "002-clean"} {
		tables.apply(t, nearEntryRows(t, recorded["split_families/entries/"+name+".jsonl.gz"]))
	}
	related := nearEntryRows(t, recorded["split_families/"+setting+"/entries/005-related-groups.jsonl.gz"])
	run := newNearRun(t, tables, nearRunSetup{caches: recorded["split_families/vectors/caches.jsonl.gz"],
		vectorFile: recorded["split_families/vectors/files/"+referenceSplitFamilyVectorFile], calls: related})
	return run, related
}

// relatedFamilies reads a related-groups entry's families and withheld conversations.
func relatedFamilies(t *testing.T, rows []entryRow) (map[string]string, map[string]bool) {
	t.Helper()
	family, withheld := map[string]string{}, map[string]bool{}
	for _, row := range rows {
		if row.Table != "related_group" {
			continue
		}
		var group struct {
			ConvID   string `json:"conv_id"`
			Family   string `json:"family"`
			Withheld int    `json:"withheld"`
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &group))
		family[group.ConvID] = group.Family
		if group.Withheld == 1 {
			withheld[group.ConvID] = true
		}
	}
	return family, withheld
}

// crossingEdges are the edges joining two families with neither end withheld; the split family rule leaves none.
func crossingEdges(family map[string]string, withheld map[string]bool, edges [][2]string) [][2]string {
	return slices.DeleteFunc(slices.Clone(edges), func(edge [2]string) bool {
		_, left := family[edge[0]]
		_, right := family[edge[1]]
		return !left || !right || withheld[edge[0]] || withheld[edge[1]] || family[edge[0]] == family[edge[1]]
	})
}

// TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 runs the reference's near-duplicate stages (near-candidates,
// near-calibrate, near-verify, related-groups, near-cluster) over golden m2's kept conversations, the golden stage run's
// and test_split_families.py's chain, and holds every row to the reference's: candidate pairs, the calibrated or
// refused limits with their evidence and binding, verdicts, related groups, links, split families and withheld
// bridges, clusters and flags. Similarities and calibrated values are compared within the tolerance the reference's
// own golden comparisons declare (1e-5, golden_m2.py and golden.py), because the reference takes its dot products in
// float32 through numpy's BLAS, whose order of summation is the library's; every other column is compared exactly, so
// each decision (verified, reason, flag, representative, family, withheld) is the reference's. Every model call is
// answered from the run's recorded calls; a call no row records fails, and each model stage asks exactly the calls its
// entry records. Each recorded binding (input hash with the vector binding, configuration digest, roles) is matched
// byte for byte.
//
// Golden m2 calibrates nothing (near-calibrate refuses: no value reaches a corrected precision of 0.9 at its lower
// bound), so near-verify runs at its configured limits; the stage run calibrates both limits to 0.974347. Then:
//   - a calibration is reused only on its exact binding: changed candidates, a changed judge model and a changed setting
//     each leave the configured limits in force with the reason, switching back to the calibrated inputs reuses the
//     calibration, a refusal after the success restores the configured limits with its reason, and a producer without
//     its judge cannot run; the verdicts under each are the reference's rule for those limits
//   - added and removed pairs merge and split families transitively in a canonical rebuild, an oversized family
//     withholds the later end of each bridge, and near-cluster's append mode differs from a canonical rebuild exactly
//     where a new conversation sorts before an old one, as check-clusters lists it
//   - test_family_rule.py's explicit cases hold on the family rule itself
func TestNearDuplicateFamiliesAndWithheldBridgesMatchM2(t *testing.T) {
	t.Parallel()
	candidateSettings, configured := nearSpecSettings(t)
	if referenceCandidates != candidateSettings || referenceLimits != configured {
		t.Fatal("production family settings differ from the pinned specification")
	}

	t.Run("golden m2", func(t *testing.T) {
		t.Parallel()
		run, expected := m2NearRun(t)
		outcome := runNearStages(t, run, expected, configured, candidateSettings, referenceRelatedSettings)
		if outcome.calibration.refused == "" || outcome.limits != configured {
			t.Errorf("golden m2's near-calibrate gave %+v and limits %+v, want a refusal and the configured %+v", outcome.calibration.outcome, outcome.limits, configured)
		}
		var searched []string
		for _, id := range run.keptIDs() {
			searched = append(searched, dumpRow(map[string]any{"conv_id": id}))
		}
		requirePinnedTable(t, "near_searched", searched)
	})

	t.Run("the golden stage run", func(t *testing.T) {
		t.Parallel()
		run, expected := stageNearRun(t)
		outcome := runNearStages(t, run, expected, configured, candidateSettings, referenceRelatedSettings)
		if outcome.calibration.refused != "" || outcome.limits.minQuestion == configured.minQuestion {
			t.Fatalf("the stage run's near-calibrate gave %+v, want a calibration", outcome.calibration.outcome)
		}
		requireBindingSwitches(t, run, outcome, configured)
		requireCanonicalRebuilds(t, run, outcome, referenceRelatedSettings)
	})

	t.Run("test_split_families.py's chain", func(t *testing.T) {
		t.Parallel()
		for _, setting := range []struct {
			name      string
			maxFamily int
		}{{"merged", referenceRelatedSettings.maxFamily}, {"withheld", 2}} {
			run, entry := splitFamilyRun(t, setting.name)
			settings := referenceRelatedSettings
			settings.minThreshold, settings.maxFamily = "0.6", setting.maxFamily
			before := maps.Clone(run.calls.asked)
			result := testcheck.Must(run.related(t.Context(), nil, settings))(t)
			tolerance := declaredTolerance(t, GoldenEntryTolerance)
			requireCloseRows(t, setting.name+" related_group", result.groupRows(), tableRows(t, entry, "related_group"), tolerance)
			requireCloseRows(t, setting.name+" related_link", result.linkRows(), tableRows(t, entry, "related_link"), tolerance)
			requireCloseThresholds(t, setting.name+" related-groups", []string{result.thresholdRow}, tableRows(t, entry, "threshold"), tolerance)
			if asked, recorded := run.calls.askedSince(before), recordedKeys(t, entry); !slices.Equal(asked, recorded) {
				t.Errorf("%s: related-groups asked %d calls, its entry records %d", setting.name, len(asked), len(recorded))
			}
			family, withheld := relatedFamilies(t, entry)
			sizes := map[string]int{}
			for _, name := range family {
				sizes[name]++
			}
			switch {
			case setting.name == "merged" && (len(withheld) != 0 || slices.Max(slices.Collect(maps.Values(sizes))) != 3):
				t.Errorf("the merged chain's largest family holds %d with %d withheld, want 3 and none", slices.Max(slices.Collect(maps.Values(sizes))), len(withheld))
			case setting.name == "withheld" && len(withheld) != 1:
				t.Errorf("the chain at max_family 2 withholds %v, want its one bridge end", withheld)
			}
		}
	})

	t.Run("test_family_rule.py's cases", func(t *testing.T) {
		t.Parallel()
		requireFamilyRuleCases(t)
	})
}

// requireFamilyRuleCases holds the family rule to tests/near/test_family_rule.py's hand-made edges.
func requireFamilyRuleCases(t *testing.T) {
	t.Helper()
	same := func(label string, got, want map[string]string) {
		if !maps.Equal(got, want) {
			t.Errorf("%s: %v, want %v", label, got, want)
		}
	}
	set := func(ids ...string) map[string]bool {
		held := map[string]bool{}
		for _, id := range ids {
			held[id] = true
		}
		return held
	}
	order, edges := []string{"a", "b", "c", "d"}, [][2]string{{"a", "b"}, {"b", "c"}}
	piece := appendClusters(order, edges, nil, nil)
	same("a chain's pieces", piece, map[string]string{"a": "a", "b": "a", "c": "c", "d": "d"})
	family, withheld, err := splitFamilies(order, edges, piece, 3)
	testcheck.NoError(t, err)
	same("a chain within max_family", family, map[string]string{"a": "a", "b": "a", "c": "a", "d": "d"})
	if len(withheld) != 0 {
		t.Errorf("a chain within max_family withholds %v", withheld)
	}
	family, withheld, err = splitFamilies(order, edges, piece, 2)
	testcheck.NoError(t, err)
	same("an oversized chain", family, map[string]string{"a": "a", "b": "a", "c": "c", "d": "d"})
	if !maps.Equal(withheld, set("c")) || len(crossingEdges(family, withheld, edges)) != 0 {
		t.Errorf("an oversized chain withholds %v, want c, the later end of its bridge, and no crossing edge", withheld)
	}

	order = []string{"h", "a", "b", "c", "x", "y"}
	related, near := [][2]string{{"h", "a"}, {"h", "b"}, {"h", "c"}, {"x", "y"}}, [][2]string{{"a", "x"}}
	piece = appendClusters(order, related, nil, nil)
	same("a hub's pieces", piece, map[string]string{"h": "h", "a": "h", "b": "h", "c": "h", "x": "x", "y": "x"})
	family, withheld, err = splitFamilies(order, slices.Concat(related, near), piece, 4)
	testcheck.NoError(t, err)
	if !maps.Equal(withheld, set("x")) || family["y"] != "x" || family["a"] != "h" || len(crossingEdges(family, withheld, slices.Concat(related, near))) != 0 {
		t.Errorf("a near edge between two leaders gives families %v withholding %v, want x withheld alone and no crossing edge", family, withheld)
	}
	family, withheld, err = splitFamilies(order, slices.Concat(related, near), piece, 6)
	testcheck.NoError(t, err)
	if len(slices.Compact(slices.Sorted(maps.Values(family)))) != 1 || len(withheld) != 0 {
		t.Errorf("within max_family 6 the hub gives families %v withholding %v, want one family and none withheld", family, withheld)
	}

	family, withheld, err = splitFamilies([]string{"a", "b"}, [][2]string{{"a", "zz"}, {"b", "b"}}, map[string]string{"a": "a", "b": "b"}, 1)
	testcheck.NoError(t, err)
	same("edges to unknown records and self edges", family, map[string]string{"a": "a", "b": "b"})
	if len(withheld) != 0 {
		t.Errorf("edges to unknown records and self edges withhold %v", withheld)
	}
}

// requireBindingSwitches holds near-verify's limits to the calibration's binding on the stage run: reused only on its
// exact binding, the configured limits with the reason on any other, on a refusal after the success and without a
// judge, and the verdicts under each the rule's for those limits.
func requireBindingSwitches(t *testing.T, run *nearRun, outcome nearOutcome, configured nearLimits) {
	t.Helper()
	calibrated := outcome.calibration
	evidence := ThresholdEvidence{}
	evidence.Record(minQuestionLimit, calibrated.binding, calibrated.outcome)
	evidence.Record(minAnswerLimit, calibrated.binding, calibrated.outcome)
	resolve := func(producer ProducerState) ResolvedThreshold {
		return evidence.Resolve(minQuestionLimit, configured.minQuestion, producer)
	}
	value := outcome.limits.minQuestion
	if got := resolve(ProducerOn(calibrated.binding)); got != (ResolvedThreshold{Value: value, Calibrated: true}) {
		t.Fatalf("on its own binding the calibration resolves to %+v", got)
	}

	// Changed inputs: one candidate pair fewer, another judge and a sample size
	// beyond the available pairs. The recorded precision lower bound is 1.0,
	// so raising the target as far as 1 cannot produce a refusal.
	calls := maps.Clone(run.calls.asked)
	fewer := testcheck.Must(run.calibrationBinding(outcome.candidates[1:], configured.minJaccard, referenceCalibrateSettings))(t)
	otherJudge := *run
	otherJudge.judge = "another-judge"
	judged := testcheck.Must(otherJudge.calibrationBinding(outcome.candidates, configured.minJaccard, referenceCalibrateSettings))(t)
	stricter := referenceCalibrateSettings
	stricter.minSample = len(outcome.candidates) + 1
	strict := testcheck.Must(run.calibrationBinding(outcome.candidates, configured.minJaccard, stricter))(t)
	notRun := ResolvedThreshold{Value: configured.minQuestion, Reason: nearCalibrateStage + " has not run on the current inputs"}
	for label, binding := range map[string]CalibrationBinding{"one candidate fewer": fewer, "another judge": judged, "more samples required": strict} {
		if binding.Digest() == calibrated.binding.Digest() {
			t.Errorf("with %s the binding is unchanged", label)
		}
		if got := resolve(ProducerOn(binding)); got != notRun {
			t.Errorf("with %s the limit resolves to %+v, want %+v", label, got, notRun)
		}
	}
	if asked := run.calls.askedSince(calls); len(asked) != 0 {
		t.Errorf("resolving and binding made %d model calls, want none", len(asked))
	}
	// A replay under another judge model finds no recording: the model is part of every call's key.
	if _, err := otherJudge.calibrate(outcome.candidates, configured.minJaccard, configured.minQuestion, configured.minAnswer, referenceCalibrateSettings); !errors.Is(err, errUnrecordedCall) {
		t.Errorf("near-calibrate under another judge model gave %v, want an unrecorded call", err)
	}
	// The default limits and the recorded calibration pass the same pairs.
	// Require exact similarity in the fallback so the switch is observable
	// on the recorded non-identical pairs, with the lexical rules unchanged.
	exact := configured
	exact.minQuestion, exact.minAnswer = "1", "1"
	fallback := run.verify(outcome.candidates, resolvedLimits(evidence, fewer, exact))
	flipped := 0
	for index, verdict := range fallback {
		strictVerdict := outcome.verdicts[index]
		wouldPass := strictVerdict.reason == "" || strictVerdict.reason == "question-similarity" || strictVerdict.reason == "answer-similarity"
		passesAtConfigured := wouldPass && (verdict.sq == nil || roundDecimals(*verdict.sq) >= 1) && (verdict.sa == nil || roundDecimals(*verdict.sa) >= 1)
		if (verdict.reason == "") != passesAtConfigured {
			t.Errorf("%s ~ %s at the configured limits: reason %q, the rule says verified=%v", verdict.a, verdict.b, verdict.reason, passesAtConfigured)
		}
		if (verdict.reason == "") != (strictVerdict.reason == "") {
			flipped++
		}
	}
	if flipped == 0 {
		t.Error("no verdict differs between the calibrated and the configured limits; the switch decides nothing")
	}

	// Back on the calibrated inputs, the calibration is reused.
	if got := resolve(ProducerOn(testcheck.Must(run.calibrationBinding(outcome.candidates, configured.minJaccard, referenceCalibrateSettings))(t))); got != (ResolvedThreshold{Value: value, Calibrated: true}) {
		t.Errorf("back on the calibrated inputs the limit resolves to %+v", got)
	}
	// A refusal after the success uses the same calls and its own binding.
	before := maps.Clone(run.calls.asked)
	refused := testcheck.Must(run.calibrate(outcome.candidates, configured.minJaccard, configured.minQuestion, configured.minAnswer, stricter))(t)
	if refused.refused == "" || refused.binding.Digest() != strict.Digest() {
		t.Fatalf("requiring %d pairs gave %+v, want a refusal on the stricter binding", stricter.minSample, refused.outcome)
	}
	evidence.Record(minQuestionLimit, refused.binding, refused.outcome)
	if got := resolve(ProducerOn(refused.binding)); got != (ResolvedThreshold{Value: configured.minQuestion, Reason: refused.refused}) {
		t.Errorf("after a refusal the limit resolves to %+v, want the configured %s with the refusal", got, configured.minQuestion)
	}
	if got := resolve(ProducerOn(calibrated.binding)); !got.Calibrated {
		t.Errorf("the refusal elsewhere withdrew the calibration on its own inputs: %+v", got)
	}
	if got := resolve(ProducerCannotRun(nearCalibrateStage, "models.judge is not configured")); got.Value != configured.minQuestion || got.Calibrated {
		t.Errorf("without a judge the limit resolves to %+v, want the configured value", got)
	}
	// A recorded call missing from the replay is missing evidence, never an answer.
	short := *run
	short.calls = &nearCalls{responses: maps.Clone(run.calls.responses), asked: map[string]int{}}
	asked := run.calls.askedSince(before)
	if len(asked) == 0 {
		t.Fatal("calibration replay requested no recorded calls")
	}
	delete(short.calls.responses, asked[0])
	if _, err := short.calibrate(outcome.candidates, configured.minJaccard, configured.minQuestion, configured.minAnswer, referenceCalibrateSettings); !errors.Is(err, errUnrecordedCall) {
		t.Errorf("near-calibrate with one recorded call missing gave %v, want an unrecorded call", err)
	}
}

// requireCanonicalRebuilds changes the stage run's pairs and holds each rebuild to the transitive rule: a verified pair
// between two families merges them, removing it splits them again, a smaller max_family withholds the later end of each
// bridge, and near-cluster's append mode differs from a rebuild only where check-clusters says.
func requireCanonicalRebuilds(t *testing.T, run *nearRun, outcome nearOutcome, settings relatedSettings) {
	t.Helper()
	members := map[string][]string{}
	for id, name := range outcome.related.family {
		members[name] = append(members[name], id)
	}
	for _, ids := range members {
		slices.Sort(ids)
	}
	names := slices.Sorted(maps.Keys(members))
	if len(names) < 2 {
		t.Fatal("the stage run has fewer than two families")
	}
	first, second := names[0], names[len(names)-1]
	joined := slices.Concat(outcome.verdicts, []nearVerdict{{a: members[first][0], b: members[second][0]}})
	merged := testcheck.Must(run.related(t.Context(), joined, settings))(t)
	for id, name := range outcome.related.family {
		want := name
		if name == first || name == second {
			want = min(first, second)
		}
		if merged.family[id] != want {
			t.Errorf("after a pair joined families %s and %s, %s is in %s, want %s", first, second, id, merged.family[id], want)
		}
	}
	split := testcheck.Must(run.related(t.Context(), outcome.verdicts, settings))(t)
	if !maps.Equal(split.family, outcome.related.family) {
		t.Error("removing the joining pair does not restore the families")
	}

	largest := slices.MaxFunc(names, func(left, right string) int { return len(members[left]) - len(members[right]) })
	if len(members[largest]) < 3 {
		t.Fatalf("the stage run's largest family holds %d, too few to cut", len(members[largest]))
	}
	smaller := settings
	smaller.maxFamily = len(members[largest]) - 1
	cut := testcheck.Must(run.related(t.Context(), outcome.verdicts, smaller))(t)
	edges := cut.edges
	if len(cut.withheld) == 0 || len(crossingEdges(cut.family, cut.withheld, edges)) != 0 {
		t.Errorf("at max_family %d the rebuild withholds %v and leaves crossing edges %v, want bridges withheld and none crossing",
			smaller.maxFamily, cut.withheld, crossingEdges(cut.family, cut.withheld, edges))
	}
	order := run.clusterOrder()
	position := map[string]int{}
	for index, id := range order {
		position[id] = index
	}
	// Several families tie for largest. Each withheld record must be
	// the later end of a bridge in a family that exceeded the new limit.
	bridges := map[string]bool{}
	for _, edge := range crossingEdges(cut.family, nil, edges) {
		a, b := edge[0], edge[1]
		if position[a] > position[b] {
			a, b = b, a
		}
		if !cut.withheld[a] {
			bridges[b] = true
		}
	}
	for id := range cut.withheld {
		name := outcome.related.family[id]
		if len(members[name]) <= smaller.maxFamily || !bridges[id] {
			t.Errorf("%s withheld without an oversized family and an earlier bridge endpoint in %s", id, name)
		}
	}

	// Append mode: the cluster leader first in order arrives last.
	var verified [][2]string
	for _, verdict := range outcome.verdicts {
		if verdict.reason == "" {
			verified = append(verified, [2]string{verdict.a, verdict.b})
		}
	}
	canonical := outcome.clustering.representative
	leader := ""
	for _, id := range order {
		if canonical[id] == id && slices.ContainsFunc(order, func(other string) bool { return other != id && canonical[other] == id }) {
			leader = id
			break
		}
	}
	if leader == "" {
		t.Fatal("the stage run has no cluster")
	}
	without := slices.DeleteFunc(slices.Clone(order), func(id string) bool { return id == leader })
	withoutPairs := slices.DeleteFunc(slices.Clone(verified), func(pair [2]string) bool { return pair[0] == leader || pair[1] == leader })
	earlier := appendClusters(without, withoutPairs, nil, nil)
	assigned := map[string]bool{}
	for _, id := range without {
		assigned[id] = true
	}
	appended := appendClusters(order, verified, assigned, earlier)
	differences := clusterDifferences(order, verified, appended)
	if len(differences) == 0 {
		t.Errorf("appending %s, first in order and a cluster's leader, matches a rebuild; check-clusters lists nothing", leader)
	}
	for _, difference := range differences {
		id, _, _ := strings.Cut(difference, ":")
		if id != leader && canonical[id] != leader {
			t.Errorf("check-clusters lists %s, outside the cluster %s leads in a rebuild", difference, leader)
		}
	}
	if rebuilt := clusterDifferences(order, verified, appendClusters(order, verified, nil, nil)); len(rebuilt) != 0 {
		t.Errorf("a rebuild differs from itself: %v", rebuilt)
	}
}

// row is the pair as a near_candidate row.
func (candidate nearCandidate) row() string {
	measure := func(value *float64) any {
		if value == nil {
			return nil
		}
		return decimals(*value)
	}
	return dumpRow(map[string]any{"a": candidate.a, "b": candidate.b, "embedding": measure(candidate.embedding), "lexical": measure(candidate.lexical)})
}

// row is the verdict as a near_verdict row.
func (verdict nearVerdict) row() string {
	measure := func(value *float64) any {
		if value == nil {
			return nil
		}
		return decimals(*value)
	}
	var reason any
	verified := 1
	if verdict.reason != "" {
		reason, verified = verdict.reason, 0
	}
	return dumpRow(map[string]any{"a": verdict.a, "b": verdict.b, "s_q": measure(verdict.sq), "s_a": measure(verdict.sa), "jaccard": measure(verdict.jaccard),
		"verified": verified, "reason": reason})
}

// clusterDifferences lists every conversation whose stored representative differs from a canonical rebuild of the
// verified pairs (dedup/check.py differences), as "conversation: stored -> canonical".
func clusterDifferences(order []string, verified [][2]string, stored map[string]string) []string {
	canonical := appendClusters(order, verified, nil, nil)
	var found []string
	for _, id := range order {
		mine, held := stored[id]
		if !held {
			mine = id
		}
		if mine != canonical[id] {
			found = append(found, id+": "+mine+" -> "+canonical[id])
		}
	}
	return found
}

// The canonical dumps are only the wire format of the independent oracle.
func (result relatedResult) groupRows() []string {
	var rows []string
	for id, leader := range result.representative {
		withheld := 0
		if result.withheld[id] {
			withheld = 1
		}
		rows = append(rows, dumpRow(map[string]any{"conv_id": id, "representative": leader, "family": result.family[id], "withheld": withheld}))
	}
	slices.Sort(rows)
	return rows
}

func (result relatedResult) linkRows() []string {
	var rows []string
	for _, pair := range result.links {
		rows = append(rows, dumpRow(map[string]any{"a": pair[0], "b": pair[1]}))
	}
	slices.Sort(rows)
	return rows
}

func (c clustering) rows() (clusters, clustered, flags []string) {
	members := map[string]int{}
	for _, leader := range c.representative {
		members[leader]++
	}
	for id, leader := range c.representative {
		if members[leader] > 1 {
			clusters = append(clusters, dumpRow(map[string]any{"conv_id": id, "representative": leader}))
		}
		clustered = append(clustered, dumpRow(map[string]any{"conv_id": id}))
	}
	for id, byFlag := range c.flags {
		for flag, others := range byFlag {
			flags = append(flags, dumpRow(map[string]any{"conv_id": id, "stage": "near-cluster", "flag": flag, "turn_idx": -1, "detail": strings.Join(slices.Sorted(slices.Values(others)), ",")}))
		}
	}
	slices.Sort(clusters)
	slices.Sort(clustered)
	slices.Sort(flags)
	return clusters, clustered, flags
}
