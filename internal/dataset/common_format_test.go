package dataset

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestCommonFormatsConvert: alpaca, ShareGPT, old combine and OpenAI-messages
// records, as JSON Lines or a JSON array (a byte order mark allowed), convert
// through the reference's reader to one OpenAI messages conversation each,
// text parts as turns of their own joined by a newline, a record repeating an
// earlier one kept once, naming the conventions met; a record in no
// convention, an unknown speaker, a media part with no value or a tool call
// is left out with its position and the reference's reason while the records
// beside it import, and a file left with no conversation is refused with its
// first; an import writes each conversation as its own file of a generation
// under the root and registers it as structured, and refuses a name that is
// not one path element.
func TestCommonFormatsConvert(t *testing.T) {
	t.Parallel()
	alpaca := `{"instruction":"Add","input":"2 and 3","output":"5","system":"Be brief"}`
	shareGPT := `{"conversations":[{"from":"human","value":"Hi"},{"from":"gpt","value":"Hello"}]}`
	openAI := `{"messages":[{"role":"user","content":[{"type":"text","text":"Name "},{"type":"text","text":"a color"}]},{"role":"assistant","content":"Blue"}]}`
	legacy := `{"conversation":[{"from":"human","value":"Ping"},{"from":"gpt","value":"Pong"}]}`
	want := []Conversation{
		{Messages: []ChatMessage{{Role: "system", Content: "Be brief"}, {Role: "user", Content: "Add\n\n2 and 3"}, {Role: "assistant", Content: "5"}}},
		{Messages: []ChatMessage{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello"}}},
		{Messages: []ChatMessage{{Role: "user", Content: "Name \na color"}, {Role: "assistant", Content: "Blue"}}},
		{Messages: []ChatMessage{{Role: "user", Content: "Ping"}, {Role: "assistant", Content: "Pong"}}},
	}
	for name, source := range map[string]string{
		"lines": alpaca + "\n" + shareGPT + "\r\n\n" + openAI + "\n" + shareGPT + "\n" + legacy + "\n",
		"array": byteOrderMark + "  [" + alpaca + "," + shareGPT + "," + openAI + "," + legacy + "]",
	} {
		conversations, read, err := convertCommonFormat(strings.NewReader(source))
		if err != nil || !reflect.DeepEqual(conversations, want) || !slices.Equal(read.Formats, []string{"alpaca", "sharegpt", "openai_messages", "legacy_combine"}) || len(read.Excluded) != 0 {
			t.Fatalf("%s: conversations=%+v read=%+v err=%v", name, conversations, read, err)
		}
	}
	toolCall := `{"conversations":[{"from":"human","value":"Hi"},{"from":"function_call","value":"{\"name\":\"f\"}"},{"from":"observation","value":"1"},{"from":"gpt","value":"One"}]}`
	refused := []string{`{"text":"plain"}`, `{"conversations":[{"from":"tool","value":"x"}]}`, `{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}`, toolCall, toolCall}
	conversations, read, err := convertCommonFormat(strings.NewReader(strings.Join(slices.Insert(refused, 2, shareGPT), "\n")))
	wantExcluded := []RecordExclusion{
		{Position: 0, Reason: "no-convention", Detail: "no-convention: the record is none of alpaca {instruction, output}, ShareGPT {conversations}, old combine {conversation} or OpenAI {messages}"},
		{Position: 1, Reason: "unknown-role", Detail: "unknown-role: turn 0: 'tool'"},
		{Position: 3, Reason: "content-not-a-string", Detail: "content-not-a-string: turn 0: image part"},
		{Position: 4, Reason: UnsupportedKind, Detail: "turn 1 is a tool_call turn; the messages form holds text turns only"},
		{Position: 5, Reason: UnsupportedKind, Detail: "turn 1 is a tool_call turn; the messages form holds text turns only"},
	}
	if err != nil || !reflect.DeepEqual(conversations, want[1:2]) || !reflect.DeepEqual(read.Excluded, wantExcluded) {
		t.Fatalf("records beside refused ones: conversations=%+v excluded=%+v err=%v; want %+v left out", conversations, read.Excluded, err, wantExcluded)
	}
	for source, refusal := range map[string]string{
		strings.Join(refused, "\n"): "the file holds no conversation: 5 records left out, the first: record at position 0: no-convention: the record is none of",
		"  \n":                      "the file holds no records",
	} {
		if _, _, err := convertCommonFormat(strings.NewReader(source)); err == nil || !strings.Contains(err.Error(), refusal) {
			t.Fatalf("source %q: err=%v, want %q", source, err, refusal)
		}
	}

	roots, store := overgodbtest.DataRoot(t)
	source := filepath.Join(t.TempDir(), "chats.jsonl")
	testcheck.NoError(t, os.WriteFile(source, []byte(alpaca+"\n"+shareGPT+"\n"+openAI+"\n"), 0o644))
	root := roots.Datasets
	registered, imported, err := ImportCommonFormat(t.Context(), store, "chats", source, root)
	if err != nil || registered.Files != 3 || !registered.Dataset.Valid() || len(imported.Formats) != 3 {
		t.Fatalf("import = %+v read=%+v err=%v", registered, imported, err)
	}
	var second Conversation
	data, err := os.ReadFile(filepath.Join(generationDirectory(t, store, registered.Dataset), "2.json"))
	if err != nil || json.Unmarshal(data, &second) != nil || !reflect.DeepEqual(second, want[1]) {
		t.Fatalf("second record = %s, %v", data, err)
	}
	catalog, found, err := ResolveCatalog(t.Context(), store)
	if err != nil || !found || !slices.ContainsFunc(catalog.Catalog, func(entry CatalogEntry) bool {
		return entry.Name == "chats" && entry.Modality == ModalityStructured
	}) {
		t.Fatalf("catalog = %+v found=%v err=%v", catalog, found, err)
	}
	if _, _, err := ImportCommonFormat(t.Context(), store, "../escape", source, root); err == nil || !strings.Contains(err.Error(), "one path element") {
		t.Fatalf("an import outside the root: %v", err)
	}
}
