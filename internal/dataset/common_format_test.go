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

// TestCommonFormatsConvert: alpaca, ShareGPT and OpenAI-messages records,
// as JSON Lines or a JSON array (a byte order mark allowed), convert through
// the reference's reader to one OpenAI messages conversation each, text
// parts as turns of their own joined by a newline, a record repeating an
// earlier one kept once, naming the conventions met; a record in no
// convention, an unknown speaker, a media part with no value or a tool call
// is refused with its position and the reference's reason; an import writes
// each conversation as its own file under the root and registers the
// directory as structured, and refuses an existing directory or a name that
// is not one path element.
func TestCommonFormatsConvert(t *testing.T) {
	t.Parallel()
	alpaca := `{"instruction":"Add","input":"2 and 3","output":"5","system":"Be brief"}`
	shareGPT := `{"conversations":[{"from":"human","value":"Hi"},{"from":"gpt","value":"Hello"}]}`
	openAI := `{"messages":[{"role":"user","content":[{"type":"text","text":"Name "},{"type":"text","text":"a color"}]},{"role":"assistant","content":"Blue"}]}`
	want := []Conversation{
		{Messages: []ChatMessage{{Role: "system", Content: "Be brief"}, {Role: "user", Content: "Add\n\n2 and 3"}, {Role: "assistant", Content: "5"}}},
		{Messages: []ChatMessage{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello"}}},
		{Messages: []ChatMessage{{Role: "user", Content: "Name \na color"}, {Role: "assistant", Content: "Blue"}}},
	}
	for name, source := range map[string]string{
		"lines": alpaca + "\n" + shareGPT + "\r\n\n" + openAI + "\n" + shareGPT + "\n",
		"array": byteOrderMark + "  [" + alpaca + "," + shareGPT + "," + openAI + "]",
	} {
		conversations, formats, err := convertCommonFormat(strings.NewReader(source))
		if err != nil || !reflect.DeepEqual(conversations, want) || !slices.Equal(formats, []string{"alpaca", "sharegpt", "openai_messages"}) {
			t.Fatalf("%s: conversations=%+v formats=%v err=%v", name, conversations, formats, err)
		}
	}
	for source, refusal := range map[string]string{
		alpaca + "\n" + `{"text":"plain"}`:                                "record at position 1: no-convention: the record is none of",
		`{"conversations":[{"from":"tool","value":"x"}]}`:                 "record at position 0: unknown-role: turn 0: 'tool'",
		`{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}`: "record at position 0: content-not-a-string: turn 0: image part",
		`{"conversations":[{"from":"human","value":"Hi"},{"from":"function_call","value":"{\"name\":\"f\"}"},{"from":"observation","value":"1"},{"from":"gpt","value":"One"}]}`: "record at position 0 holds a tool_call turn",
		"  \n": "the file holds no records",
	} {
		if _, _, err := convertCommonFormat(strings.NewReader(source)); err == nil || !strings.Contains(err.Error(), refusal) {
			t.Fatalf("source %q: err=%v, want %q", source, err, refusal)
		}
	}

	roots, store := overgodbtest.DataRoot(t)
	source := filepath.Join(t.TempDir(), "chats.jsonl")
	testcheck.NoError(t, os.WriteFile(source, []byte(alpaca+"\n"+shareGPT+"\n"+openAI+"\n"), 0o644))
	root := roots.Datasets
	registered, formats, err := ImportCommonFormat(t.Context(), store, "chats", source, root)
	if err != nil || registered.Files != 3 || !registered.Dataset.Valid() || len(formats) != 3 {
		t.Fatalf("import = %+v formats=%v err=%v", registered, formats, err)
	}
	var second Conversation
	data, err := os.ReadFile(filepath.Join(root, "chats", "2.json"))
	if err != nil || json.Unmarshal(data, &second) != nil || !reflect.DeepEqual(second, want[1]) {
		t.Fatalf("second record = %s, %v", data, err)
	}
	catalog, found, err := ResolveCatalog(t.Context(), store)
	if err != nil || !found || !slices.ContainsFunc(catalog.Catalog, func(entry CatalogEntry) bool {
		return entry.Name == "chats" && entry.Modality == ModalityStructured
	}) {
		t.Fatalf("catalog = %+v found=%v err=%v", catalog, found, err)
	}
	if _, _, err := ImportCommonFormat(t.Context(), store, "chats", source, root); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("a second import into the same directory: %v", err)
	}
	if _, _, err := ImportCommonFormat(t.Context(), store, "../escape", source, root); err == nil || !strings.Contains(err.Error(), "one path element") {
		t.Fatalf("an import outside the root: %v", err)
	}
}
