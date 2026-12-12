package artifact

import (
	"archive/tar"
	"bytes"
	"cmp"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"math/big"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// referenceIdentityFiles are the files of the dataset reference (combine_sharegpt at
// 476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149, the commit holding fixtures/qualification_pin.json) that
// testdata/combine_sharegpt_identity.tar.gz carries, by their path there and their SHA-256: the SPEC's vectors of
// canonical text, canonical JSON, identities and hash choices, as the reference's tests/spec read them (outside the
// pin's golden inventory, so bound by the commit), and the golden m1 slice's conversations, messages, cleaned
// messages, prefixes, record extras, tool occurrences and sharegpt export with its manifest, each under the digest the
// pin's inventory names.
var referenceIdentityFiles = map[string]string{
	"fixtures/spec/json_vectors.json":                     "c4fe66085ad6514287536030ea8f774f29f826c914102d42fd73acb382136708",
	"fixtures/spec/id_vectors.json":                       "f9b44b98c94ff1a088825e2972953a35981cba1c49a41efee83f298df5144a8f",
	"fixtures/spec/text_vectors.json":                     "69dfbc49f043d4d8ba9a0e69111782bc744a0b3dd731c2e14e3749838f80424f",
	"fixtures/spec/split_vectors.json":                    "4b9100e7c055808a57ff923f2830362d566f25684497c29f88f32f9725bc0f13",
	"fixtures/spec/uniform_vectors.json":                  "c632011dd91ac8eab865ed3816514b918f9b13995b79743d37d6e4373044875c",
	"fixtures/golden/m1/dump/conversation.jsonl":          "9b729abc477a9278261c06ba0517f9b8ae754a04907342f504014f1dbc00dd27",
	"fixtures/golden/m1/dump/message.jsonl":               "93628deedb7b1e97cdf88574e0da5e34ecf81c8c26a21923f12f84a5fa590ae4",
	"fixtures/golden/m1/dump/clean_message.jsonl":         "239e95ac1d3ae3bbcf4f6a0fe8ac839ef8c29d4cc4a44757608f5fce8cb2e051",
	"fixtures/golden/m1/dump/conversation_prefix.jsonl":   "02069843471cbabf49e84bd13e1f2efbeda7afe4523336397eea8b17964274ba",
	"fixtures/golden/m1/dump/record_extra.jsonl":          "62c6b7698b28187c3426defd93a0fe055766f471947d0418343d76cf3ef86061",
	"fixtures/golden/m1/dump/occurrence_tool.jsonl":       "9b693aa31b28000068e247d514c37ed889ea5d8a9f802c8d268bfef8118942a0",
	"fixtures/golden/m1/export/manifest.json":             "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96",
	"fixtures/golden/m1/export/sharegpt/train.jsonl":      "2c133119362d06aef90e6b0a572c48d389a288a908f558ed634515df42d3dfa0",
	"fixtures/golden/m1/export/sharegpt/validation.jsonl": "ce01b9717bcc0c8434aec47a538943ecd64d57df17233d5122c8725993d42cb6",
	"fixtures/golden/m1/export/sharegpt/test.jsonl":       "63364522458685766529e4b76df1e97750dca3928bffa8db31a09df679b73447",
}

// readReferenceIdentityFiles reads the archive and holds each file to its digest.
func readReferenceIdentityFiles(t *testing.T) map[string][]byte {
	t.Helper()
	archive := testcheck.Must(os.Open("testdata/combine_sharegpt_identity.tar.gz"))(t)
	defer archive.Close()
	reader := tar.NewReader(testcheck.Must(gzip.NewReader(archive))(t))
	files := map[string][]byte{}
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		testcheck.NoError(t, err)
		data := testcheck.Must(io.ReadAll(reader))(t)
		digest := sha256.Sum256(data)
		if want, named := referenceIdentityFiles[header.Name]; !named || hex.EncodeToString(digest[:]) != want {
			t.Fatalf("the archive's %s digests to %x; the reference's is %q", header.Name, digest, want)
		}
		files[header.Name] = data
	}
	if !slices.Equal(slices.Sorted(maps.Keys(files)), slices.Sorted(maps.Keys(referenceIdentityFiles))) {
		t.Fatalf("the archive holds %v, want %v", slices.Sorted(maps.Keys(files)), slices.Sorted(maps.Keys(referenceIdentityFiles)))
	}
	return files
}

// pythonLoaded is what the reference's tests read a vector's JSON value as (Python's json.load): an integer as an
// integer of any size, here int64 or, past it, uint64, which canonical JSON refuses as the reference does; any other
// number as a float.
func pythonLoaded(t *testing.T, value any) any {
	t.Helper()
	switch typed := value.(type) {
	case json.Number:
		if strings.ContainsAny(string(typed), ".eE") {
			return testcheck.Must(typed.Float64())(t)
		}
		if integer, err := typed.Int64(); err == nil {
			return integer
		}
		return testcheck.Must(strconv.ParseUint(string(typed), 10, 64))(t)
	case map[string]any:
		for key, item := range typed {
			typed[key] = pythonLoaded(t, item)
		}
	case []any:
		for index, item := range typed {
			typed[index] = pythonLoaded(t, item)
		}
	}
	return value
}

func decodeVectors[T any](t *testing.T, data []byte) T {
	t.Helper()
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value T
	testcheck.NoError(t, decoder.Decode(&value))
	return value
}

// vectorTurn is a turn of id_vectors.json, with the reference's default kind.
type vectorTurn struct {
	Role       string  `json:"role"`
	Kind       string  `json:"kind"`
	Text       string  `json:"text"`
	ToolName   *string `json:"tool_name"`
	ToolCallID *string `json:"tool_call_id"`
	Payload    any     `json:"payload"`
}

func vectorTurns(t *testing.T, turns []vectorTurn) []RecordTurn {
	t.Helper()
	converted := make([]RecordTurn, len(turns))
	for index, turn := range turns {
		converted[index] = RecordTurn{Role: turn.Role, Kind: cmp.Or(turn.Kind, RecordTurnText), Text: turn.Text, ToolName: turn.ToolName, ToolCallID: turn.ToolCallID}
		if turn.Payload != nil {
			converted[index].Payload = testcheck.Must(EncodeRecordJSON(pythonLoaded(t, turn.Payload)))(t)
		}
	}
	return converted
}

// jsonLines are the lines of a JSON Lines file, each also held to be its own canonical record JSON: every table of
// the reference's dump and every file of its export is written canonically.
func jsonLines(t *testing.T, name string, data []byte) []map[string]any {
	t.Helper()
	if !bytes.HasSuffix(data, []byte("\n")) {
		t.Fatalf("%s does not end its last line", name)
	}
	var rows []map[string]any
	for number, line := range bytes.Split(bytes.TrimSuffix(data, []byte("\n")), []byte("\n")) {
		value := testcheck.Must(ParseRecordJSON(line))(t)
		if encoded := testcheck.Must(EncodeRecordJSON(value))(t); !bytes.Equal(encoded.Bytes(), line) {
			t.Fatalf("%s line %d re-encodes to\n%s\nnot\n%s", name, number+1, encoded.Bytes(), line)
		}
		rows = append(rows, value.(map[string]any))
	}
	return rows
}

// optionalString is a dump column that may be null.
func optionalString(value any) *string {
	if text, isText := value.(string); isText {
		return &text
	}
	return nil
}

// TestCanonicalDatasetIdentitiesMatchReferenceVectors holds the reference identities at the record boundary to the
// reference (bind/identity): canonical text, canonical record JSON, the conversation, prefix and text hashes and the
// hash-derived choices reproduce, byte for byte, the SPEC's vectors and what its tests assert of them, and the whole
// golden m1 slice: every dump and export line and every stored extra value re-encodes to itself, every record id, clean hash, prefix hash and text
// hash is recomputed from the stored turns, and every exported record lands in the partition its export names.
func TestCanonicalDatasetIdentitiesMatchReferenceVectors(t *testing.T) {
	t.Parallel()
	files := readReferenceIdentityFiles(t)

	t.Run("text", func(t *testing.T) {
		for _, vector := range decodeVectors[[]struct {
			Note     string `json:"note"`
			Input    string `json:"input_hex"`
			Expected string `json:"expected_hex"`
			Error    bool   `json:"error"`
		}](t, files["fixtures/spec/text_vectors.json"]) {
			got, err := RecordText(string(testcheck.Must(hex.DecodeString(vector.Input))(t)))
			if vector.Error != (err != nil) || !vector.Error && hex.EncodeToString([]byte(got)) != vector.Expected {
				t.Errorf("%s: RecordText = %x, %v; want %s, refused %v", vector.Note, got, err, vector.Expected, vector.Error)
			}
		}
		// tests/spec/test_canonical.py: a lone surrogate is refused; a Go string holds it only as its encoded bytes.
		if _, err := RecordText("a\xed\xa0\x80b"); err == nil {
			t.Error("a lone surrogate's text is accepted")
		}
	})

	t.Run("json", func(t *testing.T) {
		for _, vector := range decodeVectors[[]struct {
			Note     string `json:"note"`
			Value    any    `json:"value"`
			Expected string `json:"expected"`
			Error    bool   `json:"error"`
		}](t, files["fixtures/spec/json_vectors.json"]) {
			got, err := EncodeRecordJSON(pythonLoaded(t, vector.Value))
			if vector.Error != (err != nil) || !vector.Error && string(got.Bytes()) != vector.Expected {
				t.Errorf("%s: EncodeRecordJSON = %s, %v; want %s, refused %v", vector.Note, got.Bytes(), err, vector.Expected, vector.Error)
			}
		}
		// tests/spec/test_canonical.py: a float anywhere is refused; source numbers keep their text; NaN, Infinity and
		// a number text outside the grammar are refused.
		if _, err := EncodeRecordJSON(map[string]any{"deep": []any{map[string]any{"x": []any{0.25}}}}); err == nil {
			t.Error("a nested float is encoded")
		}
		parsed := testcheck.Must(ParseRecordJSON([]byte(`{"a": 1.50, "b": 1e400, "c": 123456789012345678901234567890, "d": -0.0, "e": 7}`)))(t)
		if got := testcheck.Must(EncodeRecordJSON(parsed))(t); string(got.Bytes()) != `{"a":1.50,"b":1e400,"c":123456789012345678901234567890,"d":-0.0,"e":7}` {
			t.Errorf("source numbers re-encode to %s", got.Bytes())
		}
		if _, isInteger := parsed.(map[string]any)["e"].(int64); !isInteger {
			t.Errorf("7 parses as %T, not an integer", parsed.(map[string]any)["e"])
		}
		for _, refused := range []string{"NaN", "[Infinity]", "-Infinity", `"a\ud800b"`, `"\udc00"`, "1 2", "\"\xff\""} {
			if _, err := ParseRecordJSON([]byte(refused)); err == nil {
				t.Errorf("ParseRecordJSON accepts %q", refused)
			}
		}
		if got := testcheck.Must(ParseRecordJSON([]byte(`"😀\\ud800"`)))(t); got != "😀\\ud800" {
			t.Errorf("an escaped pair and an escaped backslash parse to %q", got)
		}
		// The number grammar canon.py's _NUMBER spells: JsonNumber("01") is refused there; the rest spell out its parts.
		for text, valid := range map[string]bool{
			"01": false, "-": false, "+1": false, "1.": false, ".5": false, "1e": false, "1e+": false, "0x1": false, "١": false,
			"0": true, "-0.0": true, "10": true, "1.50": true, "1e400": true, "1E+5": true, "-2.5e-3": true,
		} {
			if _, err := EncodeRecordJSON(json.Number(text)); valid != (err == nil) {
				t.Errorf("the number text %q is encoded %v, want %v", text, err == nil, valid)
			}
		}
	})

	t.Run("identities", func(t *testing.T) {
		vectors := decodeVectors[struct {
			RecordID []struct {
				Note      string       `json:"note"`
				Turns     []vectorTurn `json:"turns"`
				Canonical string       `json:"canonical"`
				Expected  string       `json:"expected"`
			} `json:"record_id"`
			PrefixHashes []struct {
				Note     string       `json:"note"`
				Turns    []vectorTurn `json:"turns"`
				Expected []string     `json:"expected"`
			} `json:"prefix_hashes"`
			TextHash []struct {
				Text     string `json:"text"`
				Expected string `json:"expected"`
			} `json:"text_hash"`
		}](t, files["fixtures/spec/id_vectors.json"])
		for _, vector := range vectors.RecordID {
			turns := vectorTurns(t, vector.Turns)
			if got := testcheck.Must(ConversationJSON(turns))(t); string(got.Bytes()) != vector.Canonical {
				t.Errorf("%s: forms encode to %s, want %s", vector.Note, got.Bytes(), vector.Canonical)
			}
			if got := testcheck.Must(ConversationHash(turns))(t); got != vector.Expected {
				t.Errorf("%s: ConversationHash = %s, want %s", vector.Note, got, vector.Expected)
			}
		}
		for _, vector := range vectors.PrefixHashes {
			turns := vectorTurns(t, vector.Turns)
			if len(turns) != len(vector.Expected) {
				t.Errorf("%s: %d turns, %d prefix hashes", vector.Note, len(turns), len(vector.Expected))
				continue
			}
			for index, want := range vector.Expected {
				if got := testcheck.Must(ConversationHash(turns[:index+1]))(t); got != want {
					t.Errorf("%s: ConversationHash of the first %d turns = %s, want %s", vector.Note, index+1, got, want)
				}
			}
		}
		for _, vector := range vectors.TextHash {
			if got := testcheck.Must(RecordTextHash(vector.Text))(t); got != vector.Expected {
				t.Errorf("RecordTextHash(%q) = %s, want %s", vector.Text, got, vector.Expected)
			}
		}
		// tests/spec/test_identities.py: a system turn cannot enter the hashed turns.
		if _, err := ConversationHash([]RecordTurn{{Role: "system", Kind: RecordTurnText, Text: "x"}, {Role: "user", Kind: RecordTurnText, Text: "y"}}); err == nil {
			t.Error("a system turn is hashed")
		}
	})

	t.Run("choices", func(t *testing.T) {
		for _, vector := range decodeVectors[[]struct {
			Seed       uint64          `json:"seed"`
			Group      string          `json:"group"`
			Partitions []HashPartition `json:"partitions"`
			Expected   string          `json:"expected"`
		}](t, files["fixtures/spec/split_vectors.json"]) {
			if got := testcheck.Must(SelectHashPartition(vector.Seed, vector.Group, vector.Partitions))(t); got != vector.Expected {
				t.Errorf("SelectHashPartition(%d, %q, %v) = %s, want %s", vector.Seed, vector.Group, vector.Partitions, got, vector.Expected)
			}
		}
		for _, vector := range decodeVectors[[]struct {
			Purpose string `json:"purpose"`
			ID      string `json:"id"`
			Value   string `json:"value"`
		}](t, files["fixtures/spec/uniform_vectors.json"]) {
			if got := strconv.FormatUint(HashUniform(vector.Purpose, vector.ID), 10); got != vector.Value {
				t.Errorf("HashUniform(%q, %q) = %s, want %s", vector.Purpose, vector.ID, got, vector.Value)
			}
		}
		// tests/spec/test_hash_choice.py: the partitions Overgo refuses are refused; chosen compares exactly.
		for name, partitions := range map[string][]HashPartition{
			"one": {{"only", 1}}, "duplicate": {{"a", 1}, {"a", 2}}, "zero-weight": {{"a", 0}, {"b", 1}},
			"leading-space": {{" a", 1}, {"b", 1}}, "backslash": {{"a\\b", 1}, {"c", 1}}, "overflow": {{"a", 1 << 63}, {"b", 1 << 63}},
		} {
			if _, err := SelectHashPartition(0, "g", partitions); err == nil {
				t.Errorf("%s partitions are accepted", name)
			}
		}
		value := new(big.Int).SetUint64(HashUniform("p", "x"))
		two64 := new(big.Int).Lsh(big.NewInt(1), 64)
		for _, choice := range []struct {
			fraction *big.Rat
			want     bool
		}{
			{big.NewRat(0, 1), false}, {big.NewRat(1, 1), true},
			{new(big.Rat).SetFrac(new(big.Int).Add(value, big.NewInt(1)), two64), true}, {new(big.Rat).SetFrac(value, two64), false},
		} {
			if got := testcheck.Must(HashChosen("p", "x", choice.fraction))(t); got != choice.want {
				t.Errorf("HashChosen(p, x, %v) = %v, want %v", choice.fraction, got, choice.want)
			}
		}
		if _, err := HashChosen("p", "x", big.NewRat(3, 2)); err == nil {
			t.Error("a fraction above one is accepted")
		}
	})

	t.Run("golden m1", func(t *testing.T) {
		const dump, export = "fixtures/golden/m1/dump/", "fixtures/golden/m1/export/"
		conversations := map[string]map[string]any{}
		byCleanHash := map[string][]string{}
		for _, row := range jsonLines(t, "conversation.jsonl", files[dump+"conversation.jsonl"]) {
			id := row["id"].(string)
			conversations[id] = row
			if row["dup_of"] == nil {
				byCleanHash[row["clean_hash"].(string)] = append(byCleanHash[row["clean_hash"].(string)], id)
			}
		}
		messages := map[string][]map[string]any{}
		for _, row := range jsonLines(t, "message.jsonl", files[dump+"message.jsonl"]) {
			messages[row["conv_id"].(string)] = append(messages[row["conv_id"].(string)], row)
			// A text turn's text is keyed by its hash; another kind's is not.
			var hash any
			if row["kind"] == RecordTurnText {
				hash = testcheck.Must(RecordTextHash(row["value"].(string)))(t)
			}
			if hash != row["text_hash"] {
				t.Errorf("message %s/%d text hash %v, recomputed %v", row["conv_id"], row["turn_idx"], row["text_hash"], hash)
			}
		}
		cleaned := map[string]string{}
		for _, row := range jsonLines(t, "clean_message.jsonl", files[dump+"clean_message.jsonl"]) {
			key := row["conv_id"].(string) + "/" + strconv.FormatInt(row["turn_idx"].(int64), 10)
			cleaned[key] = row["value"].(string)
			if hash := testcheck.Must(RecordTextHash(cleaned[key]))(t); hash != row["text_hash"] {
				t.Errorf("cleaned message %s text hash %v, recomputed %s", key, row["text_hash"], hash)
			}
		}
		// An extra field is stored as its canonical JSON; a tool call's source text is kept byte for byte, so only its
		// row is canonical.
		for _, row := range jsonLines(t, "record_extra.jsonl", files[dump+"record_extra.jsonl"]) {
			value := row["value"].(string)
			if encoded := testcheck.Must(EncodeRecordJSON(testcheck.Must(ParseRecordJSON([]byte(value)))(t)))(t); string(encoded.Bytes()) != value {
				t.Errorf("record extra %s of %s/%d re-encodes to %s", row["path"], row["source"], row["position"], encoded.Bytes())
			}
		}
		jsonLines(t, "occurrence_tool.jsonl", files[dump+"occurrence_tool.jsonl"])
		prefixes := map[string][]map[string]any{}
		for _, row := range jsonLines(t, "conversation_prefix.jsonl", files[dump+"conversation_prefix.jsonl"]) {
			prefixes[row["conv_id"].(string)] = append(prefixes[row["conv_id"].(string)], row)
		}
		for id, conversation := range conversations {
			rows := slices.SortedFunc(slices.Values(messages[id]), func(left, right map[string]any) int {
				return cmp.Compare(left["turn_idx"].(int64), right["turn_idx"].(int64))
			})
			source, clean := make([]RecordTurn, len(rows)), make([]RecordTurn, len(rows))
			for index, row := range rows {
				source[index] = RecordTurn{Role: row["role"].(string), Kind: row["kind"].(string), Text: row["value"].(string)}
				if source[index].Kind != RecordTurnText {
					source[index].ToolName, source[index].ToolCallID = optionalString(row["tool_name"]), optionalString(row["tool_call_id"])
				}
				// The clean stage hashes turns as the store gives them back, whose payload turn_form does not read.
				clean[index] = source[index]
				if text, changed := cleaned[id+"/"+strconv.Itoa(index)]; changed {
					clean[index].Text = text
				}
				if payload := optionalString(row["payload"]); payload != nil {
					source[index].Payload = testcheck.Must(EncodeRecordJSON(testcheck.Must(ParseRecordJSON([]byte(*payload)))(t)))(t)
				}
			}
			if got := testcheck.Must(ConversationHash(source))(t); got != id {
				t.Errorf("conversation %s: record id recomputed as %s", id, got)
			}
			if hash := testcheck.Must(ConversationHash(clean))(t); hash != conversation["clean_hash"] {
				t.Errorf("conversation %s: clean hash %v, recomputed %s", id, conversation["clean_hash"], hash)
			}
			for _, prefix := range prefixes[id] {
				turns := prefix["turns"].(int64)
				if hash := testcheck.Must(ConversationHash(clean[:turns]))(t); hash != prefix["hash"] {
					t.Errorf("conversation %s: prefix of %d turns %v, recomputed %s", id, turns, prefix["hash"], hash)
				}
			}
		}

		manifest := jsonLines(t, "manifest.json", files[export+"manifest.json"])[0]
		split := manifest["split"].(map[string]any)
		if split["rule"] != "overgo-v1" || split["group"] != "record_id" {
			t.Fatalf("the export splits by %v over %v", split["rule"], split["group"])
		}
		var partitions []HashPartition
		for name, weight := range split["partitions"].(map[string]any) {
			partitions = append(partitions, HashPartition{Name: name, Weight: uint64(weight.(int64))})
		}
		seed := uint64(split["seed"].(int64))
		roles := map[string]string{"human": "user", "gpt": "assistant"}
		for _, partition := range partitions {
			name := "sharegpt/" + partition.Name
			records := jsonLines(t, name, files[export+name+".jsonl"])
			if want := manifest["files"].(map[string]any)[name].(map[string]any)["records"]; int64(len(records)) != want {
				t.Errorf("%s holds %d records, the manifest %v", name, len(records), want)
			}
			for number, record := range records {
				var turns []RecordTurn
				for _, turn := range record["conversations"].([]any) {
					if from := turn.(map[string]any)["from"].(string); from != "system" {
						turns = append(turns, RecordTurn{Role: roles[from], Kind: RecordTurnText, Text: turn.(map[string]any)["value"].(string)})
					}
				}
				representatives := byCleanHash[testcheck.Must(ConversationHash(turns))(t)]
				if len(representatives) != 1 {
					t.Errorf("%s record %d is the clean turns of %d kept conversations", name, number, len(representatives))
					continue
				}
				if got := testcheck.Must(SelectHashPartition(seed, representatives[0], partitions))(t); got != partition.Name {
					t.Errorf("%s record %d (%s) falls in %s", name, number, representatives[0], got)
				}
			}
		}
	})
}
