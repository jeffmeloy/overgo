package dataset

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
	"overgo/internal/textcheck"
)

// The reference's record mapping (combine_sharegpt ingest/mapping.py, structure.py, inline.py, media/parts.py and
// ingest.py process): a source record read through its convention becomes a system prompt, role-tagged turns and its
// top-level extras; the turn grammar repairs what it may and quarantines the rest with a reason; tool calls keep their
// names and payloads as the source gives them, and media values are identified by their bytes.

// ReferenceConvention is one source convention (ingest/mappings/*.yaml). A messages convention names the key of the
// message list, the role and content keys, the role-value map, the system key, the message keys it keeps as extras,
// the tool keys, the media lists with their placeholders, whether content may be OpenAI parts, and the message keys
// naming media; a fields convention maps top-level fields to turns.
type ReferenceConvention struct {
	Name                            string
	Fields                          []ReferenceFieldTurn
	Messages, Role, Content, System string
	Roles                           map[string]string
	MessageKeys                     []string
	Tools, ToolCalls, ToolCallID    string
	MediaLists                      []ReferenceMediaList
	ContentParts                    bool
	MessageMedia                    []ReferenceMessageMedia
}

// ReferenceFieldTurn maps one top-level field to a turn; Append names a field joined to it after a blank line, and a
// media Kind reads the field as a media value.
type ReferenceFieldTurn struct {
	Role, Key, Append, Kind string
}

// ReferenceMediaList is a top-level list of media values, each placed where its placeholder stands in the text.
type ReferenceMediaList struct {
	Key, Kind, Placeholder string
}

// ReferenceMessageMedia is a message key naming media of Kind, placed before the message's text.
type ReferenceMessageMedia struct {
	Key, Kind string
}

// The reference's turn kinds and roles.
const (
	// TurnText identifies a message containing text.
	TurnText = artifact.RecordTurnText
	// TurnToolCall identifies a request to invoke a tool.
	TurnToolCall = "tool_call"
	// TurnToolResult identifies the response to a tool request.
	TurnToolResult = "tool_result"
	// RoleUser marks a turn supplied by the user.
	RoleUser = "user"
	// RoleAssistant marks a turn supplied by the assistant.
	RoleAssistant = "assistant"
	// RoleSystem marks the instructions governing a conversation.
	RoleSystem = "system"
	roleTool   = "tool"
)

// The conventions the reference ships (ingest/mappings/*.yaml); byte_chunks is read by the byte-files stage, not as
// records.
var (
	// ConventionAlpaca is {"instruction", "input", "output"}, a non-empty input appended to the instruction.
	ConventionAlpaca = ReferenceConvention{Name: "alpaca", System: "system", Fields: []ReferenceFieldTurn{
		{Role: RoleUser, Key: "instruction", Append: "input", Kind: TurnText}, {Role: RoleAssistant, Key: "output", Kind: TurnText}}}
	// ConventionImageCaption is an image and its generated caption.
	ConventionImageCaption = ReferenceConvention{Name: "image_caption", Fields: []ReferenceFieldTurn{
		{Role: RoleUser, Key: "image", Kind: "image"}, {Role: RoleAssistant, Key: "generated_caption", Kind: TurnText}}}
	// ConventionLegacyCombine is the old combine_sharegpt output, {"conversation": [{"from", "value"}]}.
	ConventionLegacyCombine = ReferenceConvention{Name: "legacy_combine", Messages: "conversation", Role: "from", Content: "value",
		Roles: map[string]string{"human": RoleUser, "user": RoleUser, "gpt": RoleAssistant, "assistant": RoleAssistant, "system": RoleSystem}}
	// ConventionOpenAIMessages is OpenAI chat messages with tool calls, content parts and message media.
	ConventionOpenAIMessages = ReferenceConvention{Name: "openai_messages", Messages: "messages", Role: "role", Content: "content",
		Roles:       map[string]string{"user": RoleUser, "assistant": RoleAssistant, "system": RoleSystem, "developer": RoleSystem, "tool": TurnToolResult},
		MessageKeys: []string{"name"}, Tools: "tools", ToolCalls: "tool_calls", ToolCallID: "tool_call_id", ContentParts: true,
		MessageMedia: []ReferenceMessageMedia{{Key: "audio", Kind: "audio"}, {Key: "image", Kind: "image"}}}
	// ConventionShareGPT is ShareGPT with LLaMA-Factory's function calls, observations, tools and media lists.
	ConventionShareGPT = ReferenceConvention{Name: "sharegpt", Messages: "conversations", Role: "from", Content: "value", System: "system",
		Roles: map[string]string{"human": RoleUser, "user": RoleUser, "gpt": RoleAssistant, "assistant": RoleAssistant, "system": RoleSystem,
			"function_call": TurnToolCall, "observation": TurnToolResult}, Tools: "tools",
		MediaLists: []ReferenceMediaList{{Key: "images", Kind: "image", Placeholder: "<image>"}, {Key: "audios", Kind: "audio", Placeholder: "<audio>"}, {Key: "videos", Kind: "video", Placeholder: "<video>"}}}
)

// ReferenceInline is an inline tool marker set (ingest/inline/*.yaml): an assistant text turn is split at each call
// block into text and tool-call turns, and each result block becomes a tool-result turn.
type ReferenceInline struct {
	Name                                         string
	CallOpen, CallClose, ResultOpen, ResultClose string
	Roles                                        map[string]string
}

// InlineHermes is the Hermes marker set (ingest/inline/hermes.yaml).
var InlineHermes = ReferenceInline{Name: "hermes", CallOpen: "<tool_call>", CallClose: "</tool_call>",
	ResultOpen: "<tool_response>", ResultClose: "</tool_response>", Roles: map[string]string{"tool": TurnToolResult}}

// knownInlineMarkers are the inline tool markers a record without a marker set is counted for (profile.py KNOWN_MARKERS).
var knownInlineMarkers = []string{"<tool_call>", "<tool_response>", "<functioncall>", "<function=", "[TOOL_CALLS]", "<|python_tag|>", "<|tool_call|>"}

// RecordQuarantine is why a record was not read: the reference's reason and the detail it records, at most
// quarantineDetailRunes long: "reason: what" for a mapping, grammar or media refusal, the parser's message for invalid
// UTF-8 or JSON, and nothing for a problem the reader reports.
type RecordQuarantine struct {
	Reason, Detail string
}

// Error is the quarantine as the reference writes it: its reason, then its detail where the detail does not already
// open with the reason.
func (quarantine *RecordQuarantine) Error() string {
	if quarantine.Detail == "" || strings.HasPrefix(quarantine.Detail, quarantine.Reason) {
		return cmp.Or(quarantine.Detail, quarantine.Reason)
	}
	return quarantine.Reason + ": " + quarantine.Detail
}

// quarantined is a refusal with its detail written as the reference writes an error's text: "reason: what", or the
// reason alone.
func quarantined(reason, what string, arguments ...any) *RecordQuarantine {
	if len(arguments) > 0 {
		what = fmt.Sprintf(what, arguments...)
	}
	detail := reason
	if what != "" {
		detail += ": " + what
	}
	return &RecordQuarantine{Reason: reason, Detail: TruncateRunes(detail, quarantineDetailRunes)}
}

// ReferenceTurn is one parsed turn. A tool call carries its tool name, its ordinal call id, the id its source gave,
// its payload (the parsed arguments, or their text when they do not parse) and the arguments' source text; a media
// turn's payload is its bytes' SHA-256; a text turn carries its text hash.
type ReferenceTurn struct {
	Role, Kind, Text          string
	ToolName, ToolCallID      *string
	SourceCallID              *string
	Payload                   artifact.RecordJSON
	PayloadText               string
	ArgumentsValid            bool
	TextHash                  string
	sourceCallOther, hasMedia bool
	media                     *string
}

// MediaBytes reads the turn's inline media. It resolves no filesystem paths.
func (turn ReferenceTurn) MediaBytes() ([]byte, error) {
	if turn.media == nil {
		return nil, errors.New("dataset: missing inline media")
	}
	return decodeMedia(*turn.media)
}

// ReferenceMedia is one media value a record holds, by its bytes: SHA-256, MIME type, kind, size, and whether the
// format's end is present (nil where the format has none).
type ReferenceMedia struct {
	SHA256, MIME, Kind string
	Size               int
	Complete           *bool
}

// ReferenceMediaLocation is a media file a record names by path, by its bytes' SHA-256 and its path under the data root.
type ReferenceMediaLocation struct {
	SHA256, Path string
}

// ReferenceRecord is a read record: its system prompt, turns, extras by key path (canonical JSON), tool definitions
// (canonical JSON), media, the repairs made (merged-turns, trailing-user-removed) and the markers left unmapped, and
// its record id, the identity of its turns.
type ReferenceRecord struct {
	Convention string
	System     *string
	Turns      []ReferenceTurn
	Extras     map[string]artifact.RecordJSON
	Tools      *string
	Media      []ReferenceMedia
	Locations  []ReferenceMediaLocation
	Notes      map[string]int
	ID         string
}

// The notes a read counts: the repairs of the turn grammar and records holding inline markers no set maps.
const (
	// NoteMergedTurns counts text turns of one role in a row joined into one.
	NoteMergedTurns = "merged-turns"
	// NoteTrailingUser marks a trailing user turn removed, which has no answer to train on.
	NoteTrailingUser = "trailing-user-removed"
	// NoteUnmappedInline marks a record holding a known inline tool marker its source maps with no marker set.
	NoteUnmappedInline = "unmapped-inline-tool-markers"
)

// ReferenceSource says how a source's records are read: its convention (nil: by the record's anchor, the common-format
// importer's rule, where the reference profiles the whole file), its inline marker set, the data root media locations
// are relative to and the media root relative media paths start at.
type ReferenceSource struct {
	Convention          *ReferenceConvention
	Inline              *ReferenceInline
	DataRoot, MediaRoot string
}

// Read reads one raw record, or says with a *RecordQuarantine why it is quarantined (ingest.py process).
func (source ReferenceSource) Read(raw RawRecord) (ReferenceRecord, error) {
	if raw.Problem != "" {
		return ReferenceRecord{}, &RecordQuarantine{Reason: raw.Problem}
	}
	if !utf8.Valid(raw.Raw) {
		return ReferenceRecord{}, &RecordQuarantine{Reason: "invalid-utf8", Detail: fmt.Sprintf("invalid UTF-8 at byte %d", invalidByteAt(raw.Raw))}
	}
	value, err := artifact.ParseRecordJSON(raw.Raw)
	if err != nil {
		return ReferenceRecord{}, &RecordQuarantine{Reason: "invalid-json", Detail: TruncateRunes(err.Error(), quarantineDetailRunes)}
	}
	return source.read(value)
}

// quarantineDetailRunes is the reference's bound on a quarantine detail (ingest.py str(error)[:200]).
const quarantineDetailRunes = 200

// TruncateRunes caps a quarantine detail at the recorded character limit.
func TruncateRunes(text string, limit int) string {
	if runes := []rune(text); len(runes) > limit {
		return string(runes[:limit])
	}
	return text
}

func invalidByteAt(data []byte) int {
	for offset := 0; offset < len(data); {
		character, width := utf8.DecodeRune(data[offset:])
		if character == utf8.RuneError && width == 1 {
			return offset
		}
		offset += width
	}
	return len(data)
}

func (source ReferenceSource) read(value any) (ReferenceRecord, error) {
	object, isObject := value.(map[string]any)
	if !isObject {
		return ReferenceRecord{}, quarantined("not-an-object", "")
	}
	convention := source.Convention
	if convention == nil {
		convention = conventionByAnchor(object)
		if convention == nil {
			return ReferenceRecord{}, quarantined("no-convention", "the record is none of alpaca {instruction, output}, ShareGPT {conversations}, old combine {conversation} or OpenAI {messages}")
		}
	}
	roles := convention.Roles
	if source.Inline != nil {
		roles = maps.Clone(roles)
		maps.Copy(roles, source.Inline.Roles)
	}
	mapped, err := convention.apply(object, roles)
	if err != nil {
		return ReferenceRecord{}, err
	}
	notes := map[string]int{}
	if source.Inline != nil {
		if mapped.Turns, err = source.Inline.apply(mapped.Turns); err != nil {
			return ReferenceRecord{}, err
		}
	} else if slices.ContainsFunc(mapped.Turns, func(turn ReferenceTurn) bool {
		return turn.Kind != TurnToolCall && slices.ContainsFunc(knownInlineMarkers, func(marker string) bool { return strings.Contains(turn.Text, marker) })
	}) {
		notes[NoteUnmappedInline] = 1
	}
	if err := validateReferenceTurns(&mapped, notes); err != nil {
		return ReferenceRecord{}, err
	}
	if err := source.identifyMedia(&mapped); err != nil {
		return ReferenceRecord{}, err
	}
	mapped.Notes = notes
	mapped.Convention = convention.Name
	return identifyConversation(mapped)
}

func identifyConversation(mapped ReferenceRecord) (ReferenceRecord, error) {
	var err error
	identity := make([]artifact.RecordTurn, len(mapped.Turns))
	for index, turn := range mapped.Turns {
		identity[index] = artifact.RecordTurn{Role: turn.Role, Kind: turn.Kind, Text: turn.Text, ToolName: turn.ToolName, ToolCallID: turn.ToolCallID, Payload: turn.Payload}
		if turn.Kind == TurnText {
			if mapped.Turns[index].TextHash, err = artifact.RecordTextHash(turn.Text); err != nil {
				return ReferenceRecord{}, quarantined("invalid-text", err.Error())
			}
		}
	}
	if mapped.ID, err = artifact.ConversationHash(identity); err != nil {
		return ReferenceRecord{}, quarantined("invalid-extra", err.Error())
	}
	return mapped, nil
}

// conventionByAnchor is the convention whose anchor the record holds: a message list, ShareGPT conversations, the
// old combine_sharegpt output's conversation, or alpaca's instruction and output.
func conventionByAnchor(record map[string]any) *ReferenceConvention {
	_, instruction := record["instruction"]
	_, output := record["output"]
	switch {
	case record["messages"] != nil:
		return &ConventionOpenAIMessages
	case record["conversations"] != nil:
		return &ConventionShareGPT
	case record["conversation"] != nil:
		return &ConventionLegacyCombine
	case instruction && output:
		return &ConventionAlpaca
	}
	return nil
}

// PythonIsSpace is Python's str.isspace for one character: Unicode white space and the separators U+001C-U+001F.
func PythonIsSpace(character rune) bool {
	return unicode.IsSpace(character) || character >= 0x1c && character <= 0x1f
}

// PythonStrip strips the reference reader's whitespace from both ends.
func PythonStrip(text string) string {
	return strings.TrimFunc(text, PythonIsSpace)
}

// recordKey is a key's step in a key path (profile.py _key): ".name" for an identifier, else ["name"] in JSON.
func recordKey(name string) string {
	identifier := name != "" && strings.IndexFunc(name, func(character rune) bool {
		return !(character == '_' || character < utf8.RuneSelf && (unicode.IsLetter(character) || unicode.IsDigit(character)))
	}) < 0 && !unicode.IsDigit(rune(name[0]))
	if identifier {
		return "." + name
	}
	encoded, _ := artifact.EncodeRecordJSON(name)
	return "[" + string(encoded.Bytes()) + "]"
}

// pythonRepr writes a parsed JSON scalar as Python's repr does in the reference's details; a list or an object is
// named by its kind.
func pythonRepr(value any) string {
	switch typed := value.(type) {
	case nil:
		return "None"
	case bool:
		if typed {
			return "True"
		}
		return "False"
	case int64:
		return strconv.FormatInt(typed, 10)
	case json.Number:
		return pythonStringRepr(string(typed))
	case string:
		return pythonStringRepr(typed)
	case []any:
		return "a list"
	}
	return "an object"
}

// pythonTypeName is the name of the Python type the reference parses value as.
func pythonTypeName(value any) string {
	switch value.(type) {
	case nil:
		return "NoneType"
	case bool:
		return "bool"
	case int64:
		return "int"
	case json.Number:
		return "JsonNumber"
	case string:
		return "str"
	case []any:
		return "list"
	}
	return "dict"
}

func pythonStringRepr(text string) string {
	quote := "'"
	if strings.Contains(text, "'") && !strings.Contains(text, `"`) {
		quote = `"`
	}
	var out strings.Builder
	out.WriteString(quote)
	for _, character := range text {
		switch {
		case string(character) == quote || character == '\\':
			out.WriteString(`\` + string(character))
		case character == '\n':
			out.WriteString(`\n`)
		case character == '\r':
			out.WriteString(`\r`)
		case character == '\t':
			out.WriteString(`\t`)
		case unicode.IsPrint(character):
			out.WriteRune(character)
		case character <= 0xff:
			fmt.Fprintf(&out, `\x%02x`, character)
		case character <= 0xffff:
			fmt.Fprintf(&out, `\u%04x`, character)
		default:
			fmt.Fprintf(&out, `\U%08x`, character)
		}
	}
	out.WriteString(quote)
	return out.String()
}

// mappedKeys are the top-level keys the convention maps; every other top-level key is an extra.
func (convention *ReferenceConvention) mappedKeys() map[string]bool {
	keys := map[string]bool{}
	if convention.Messages != "" {
		keys[convention.Messages] = true
	}
	for _, field := range convention.Fields {
		keys[field.Key] = true
		if field.Append != "" {
			keys[field.Append] = true
		}
	}
	for _, key := range []string{convention.System, convention.Tools} {
		if key != "" {
			keys[key] = true
		}
	}
	for _, list := range convention.MediaLists {
		keys[list.Key] = true
	}
	return keys
}

// recordText is a mapped text: a string, put into the reference's canonical text.
func recordText(value any, where string) (string, error) {
	text, isText := value.(string)
	if !isText {
		return "", quarantined("content-not-a-string", where)
	}
	canonical, err := artifact.RecordText(text)
	if err != nil {
		return "", quarantined("invalid-text", "%s: %v", where, err)
	}
	return canonical, nil
}

func textTurn(role, text string) ReferenceTurn {
	return ReferenceTurn{Role: role, Kind: TurnText, Text: text}
}

// MediaTurn carries a source media value until its bytes have been identified.
func MediaTurn(role, kind string, value *string) ReferenceTurn {
	return ReferenceTurn{Role: role, Kind: kind, hasMedia: true, media: value}
}

// apply maps one record (mapping.py apply_spec), with roles extending the convention's role map.
func (convention *ReferenceConvention) apply(record map[string]any, roles map[string]string) (ReferenceRecord, error) {
	mapped := ReferenceRecord{Extras: map[string]artifact.RecordJSON{}}
	keys := convention.mappedKeys()
	for key, value := range record {
		if !keys[key] {
			encoded, err := artifact.EncodeRecordJSON(value)
			if err != nil {
				return ReferenceRecord{}, quarantined("invalid-extra", err.Error())
			}
			mapped.Extras["$"+recordKey(key)] = encoded
		}
	}
	if value := record[convention.System]; convention.System != "" && value != nil {
		system, err := recordText(value, "system")
		if err != nil {
			return ReferenceRecord{}, err
		}
		mapped.System = &system
	}
	if convention.Messages == "" {
		return mapped, convention.applyFields(record, &mapped)
	}
	messages, isList := record[convention.Messages].([]any)
	if !isList {
		return ReferenceRecord{}, quarantined("no-messages", "")
	}
	if convention.Tools != "" && record[convention.Tools] != nil {
		encoded, err := artifact.EncodeRecordJSON(record[convention.Tools])
		if err != nil {
			return ReferenceRecord{}, quarantined("invalid-extra", err.Error())
		}
		tools := string(encoded.Bytes())
		mapped.Tools = &tools
	}
	allowed := map[string]bool{convention.Role: true, convention.Content: true}
	for _, key := range convention.messageLevelKeys() {
		allowed[key] = true
	}
	withMedia := slices.ContainsFunc(convention.MediaLists, func(list ReferenceMediaList) bool {
		_, present := record[list.Key]
		return present
	})
	for index, item := range messages {
		message, isObject := item.(map[string]any)
		if !isObject {
			return ReferenceRecord{}, quarantined("message-not-an-object", "turn %d", index)
		}
		for _, key := range slices.Sorted(maps.Keys(message)) {
			if !allowed[key] {
				return ReferenceRecord{}, quarantined("unmapped-key", "turn %d: %s", index, pythonStringRepr(key))
			}
		}
		for _, key := range convention.MessageKeys {
			if value, present := message[key]; present {
				encoded, err := artifact.EncodeRecordJSON(value)
				if err != nil {
					return ReferenceRecord{}, quarantined("invalid-extra", err.Error())
				}
				mapped.Extras[fmt.Sprintf("$%s[%d]%s", recordKey(convention.Messages), index, recordKey(key))] = encoded
			}
		}
		turns, err := convention.message(message, index, roles, withMedia, &mapped)
		if err != nil {
			return ReferenceRecord{}, err
		}
		mapped.Turns = append(mapped.Turns, turns...)
	}
	if withMedia {
		return mapped, convention.fillPlaceholders(record, mapped.Turns)
	}
	return mapped, nil
}

func (convention *ReferenceConvention) messageLevelKeys() []string {
	keys := slices.Clone(convention.MessageKeys)
	for _, key := range []string{convention.ToolCalls, convention.ToolCallID} {
		if key != "" {
			keys = append(keys, key)
		}
	}
	for _, media := range convention.MessageMedia {
		keys = append(keys, media.Key)
	}
	return keys
}

func (convention *ReferenceConvention) applyFields(record map[string]any, mapped *ReferenceRecord) error {
	for _, field := range convention.Fields {
		value, present := record[field.Key]
		if !present {
			return quarantined("missing-field", field.Key)
		}
		if field.Kind != TurnText {
			media, err := mediaField(value, field.Key)
			if err != nil {
				return err
			}
			mapped.Turns = append(mapped.Turns, MediaTurn(field.Role, field.Kind, &media))
			continue
		}
		text, err := recordText(value, field.Key)
		if err != nil {
			return err
		}
		if appended := record[field.Append]; field.Append != "" && appended != nil && appended != "" {
			more, err := recordText(appended, field.Append)
			if err != nil {
				return err
			}
			text += "\n\n" + more
		}
		mapped.Turns = append(mapped.Turns, textTurn(field.Role, text))
	}
	return nil
}

// message maps one message to its turns.
func (convention *ReferenceConvention) message(message map[string]any, index int, roles map[string]string, withMedia bool, mapped *ReferenceRecord) ([]ReferenceTurn, error) {
	roleValue, isText := message[convention.Role].(string)
	role, known := roles[roleValue]
	if !isText || !known {
		return nil, quarantined("unknown-role", "turn %d: %s", index, pythonRepr(message[convention.Role]))
	}
	where := fmt.Sprintf("turn %d", index)
	content := message[convention.Content]
	switch {
	case role == RoleSystem:
		if index != 0 {
			return nil, quarantined("later-system-message", where)
		}
		if mapped.System != nil {
			return nil, quarantined("two-system-prompts", "")
		}
		system, err := recordText(content, where)
		mapped.System = &system
		return nil, err
	case role == TurnToolCall:
		call, err := callFromObject(content, index)
		return []ReferenceTurn{call}, err
	case role == TurnToolResult:
		text, err := recordText(content, where)
		result := ReferenceTurn{Role: roleTool, Kind: TurnToolResult, Text: text}
		if convention.ToolCallID != "" {
			switch id := message[convention.ToolCallID].(type) {
			case string:
				result.SourceCallID = &id
			case nil:
			default:
				result.sourceCallOther = true
			}
		}
		return []ReferenceTurn{result}, err
	case role == RoleAssistant && convention.ToolCalls != "" && message[convention.ToolCalls] != nil:
		calls, isList := message[convention.ToolCalls].([]any)
		if !isList || len(calls) == 0 {
			return nil, quarantined("malformed-tool-call", "%s: tool calls are not a non-empty list", where)
		}
		var turns []ReferenceTurn
		if content != nil && content != "" {
			text, err := recordText(content, where)
			if err != nil {
				return nil, err
			}
			turns = append(turns, textTurn(RoleAssistant, text))
		}
		for _, call := range calls {
			turn, err := openAICall(call, index)
			if err != nil {
				return nil, err
			}
			turns = append(turns, turn)
		}
		return turns, nil
	}
	turns, err := convention.messageMedia(role, message, index)
	if err != nil {
		return nil, err
	}
	if parts, isList := content.([]any); convention.ContentParts && isList {
		more, err := openAIParts(role, parts, index)
		return append(turns, more...), err
	}
	text, err := recordText(content, where)
	if err != nil {
		return nil, err
	}
	if withMedia {
		return append(turns, convention.withPlaceholders(role, text)...), nil
	}
	return append(turns, textTurn(role, text)), nil
}

// mediaField is a media value from a field: a string, or a {bytes, path} struct holding one.
func mediaField(value any, where string) (string, error) {
	if object, isObject := value.(map[string]any); isObject && !slices.ContainsFunc(slices.Collect(maps.Keys(object)), func(key string) bool {
		return key != "bytes" && key != "path"
	}) {
		value = object["bytes"]
		if value == nil {
			value = object["path"]
		}
	}
	if text, isText := value.(string); isText && text != "" {
		return text, nil
	}
	return "", quarantined("content-not-a-string", "%s: no media value", where)
}

func (convention *ReferenceConvention) messageMedia(role string, message map[string]any, index int) ([]ReferenceTurn, error) {
	var turns []ReferenceTurn
	for _, media := range convention.MessageMedia {
		values := message[media.Key]
		if values == nil {
			continue
		}
		list, isList := values.([]any)
		if !isList {
			list = []any{values}
		}
		for _, value := range list {
			text, err := mediaField(value, fmt.Sprintf("turn %d: %s", index, media.Key))
			if err != nil {
				return nil, err
			}
			turns = append(turns, MediaTurn(role, media.Kind, &text))
		}
	}
	return turns, nil
}

// openAIParts maps OpenAI content parts: text, image_url (its url) and input_audio (its data).
func openAIParts(role string, parts []any, index int) ([]ReferenceTurn, error) {
	var turns []ReferenceTurn
	for _, item := range parts {
		part, isObject := item.(map[string]any)
		partType, _ := part["type"].(string)
		var kind string
		var path []string
		switch partType {
		case "text":
			kind, path = TurnText, []string{"text"}
		case "image_url":
			kind, path = "image", []string{"image_url", "url"}
		case "input_audio":
			kind, path = "audio", []string{"input_audio", "data"}
		}
		if !isObject || kind == "" {
			named := pythonStringRepr(pythonTypeName(item))
			if isObject {
				named = pythonRepr(part["type"])
			}
			return nil, quarantined("unsupported-content-part", "turn %d: %s", index, named)
		}
		var value any = part
		for _, key := range path {
			object, _ := value.(map[string]any)
			value = object[key]
		}
		if kind == TurnText {
			text, err := recordText(value, fmt.Sprintf("turn %d", index))
			if err != nil {
				return nil, err
			}
			if PythonStrip(text) != "" {
				turns = append(turns, textTurn(role, text))
			}
			continue
		}
		text, isText := value.(string)
		if !isText {
			return nil, quarantined("content-not-a-string", "turn %d: %s part", index, kind)
		}
		turns = append(turns, MediaTurn(role, kind, &text))
	}
	return turns, nil
}

// withPlaceholders splits text at the media placeholders into text turns and media turns awaiting their values.
func (convention *ReferenceConvention) withPlaceholders(role, text string) []ReferenceTurn {
	placeholders := slices.SortedStableFunc(slices.Values(convention.MediaLists), func(left, right ReferenceMediaList) int {
		return utf8.RuneCountInString(right.Placeholder) - utf8.RuneCountInString(left.Placeholder)
	})
	var turns []ReferenceTurn
	position, matched := 0, false
	for at := 0; at < len(text); {
		index := slices.IndexFunc(placeholders, func(list ReferenceMediaList) bool { return strings.HasPrefix(text[at:], list.Placeholder) })
		if index < 0 {
			at++
			continue
		}
		if before := PythonStrip(text[position:at]); before != "" {
			turns = append(turns, textTurn(role, before))
		}
		turns = append(turns, MediaTurn(role, placeholders[index].Kind, nil))
		at += len(placeholders[index].Placeholder)
		position, matched = at, true
	}
	if !matched {
		return []ReferenceTurn{textTurn(role, text)}
	}
	if after := PythonStrip(text[position:]); after != "" {
		turns = append(turns, textTurn(role, after))
	}
	return turns
}

// fillPlaceholders gives each placeholder turn the next value of its list; the counts must match exactly.
func (convention *ReferenceConvention) fillPlaceholders(record map[string]any, turns []ReferenceTurn) error {
	queues := map[string][]string{}
	var kinds []string
	for _, list := range convention.MediaLists {
		var values []string
		switch typed := record[list.Key].(type) {
		case nil:
		case string:
			values = []string{typed}
		case []any:
			for _, item := range typed {
				text, isText := item.(string)
				if !isText {
					return quarantined("content-not-a-string", "%s: media values are strings", list.Key)
				}
				values = append(values, text)
			}
		default:
			return quarantined("content-not-a-string", "%s: media values are strings", list.Key)
		}
		if _, seen := queues[list.Kind]; !seen {
			kinds = append(kinds, list.Kind)
		}
		queues[list.Kind] = values
	}
	for index := range turns {
		turn := &turns[index]
		if queue, listed := queues[turn.Kind]; listed && turn.hasMedia && turn.media == nil {
			if len(queue) == 0 {
				return quarantined("media-placeholder-mismatch", "more %s placeholders than values", turn.Kind)
			}
			turn.media, queues[turn.Kind] = &queue[0], queue[1:]
		}
	}
	var left []string
	for _, kind := range kinds {
		if count := len(queues[kind]); count > 0 {
			left = append(left, fmt.Sprintf("'%s': %d", kind, count))
		}
	}
	if len(left) > 0 {
		return quarantined("media-placeholder-mismatch", "values without a placeholder: {%s}", strings.Join(left, ", "))
	}
	return nil
}

// toolArguments sets a call's payload from its arguments, keeping their source text: arguments given as a string are
// parsed, and a string that is not JSON is kept as the payload and marked invalid.
func toolArguments(turn *ReferenceTurn, value any, sourceText string) error {
	turn.PayloadText, turn.ArgumentsValid = sourceText, true
	if text, isText := value.(string); isText {
		// Arguments that are no JSON record are invalid, and the turn keeps that verdict.
		parsed, err := artifact.ParseRecordJSON([]byte(text))
		turn.ArgumentsValid = err == nil
		if turn.ArgumentsValid {
			value = parsed
		}
	}
	payload, err := artifact.EncodeRecordJSON(value)
	if err != nil {
		return quarantined("invalid-extra", err.Error())
	}
	turn.Payload = payload
	return nil
}

// callFromObject is a ShareGPT function call: content is the JSON text of {"name", "arguments"}.
func callFromObject(content any, index int) (ReferenceTurn, error) {
	text, isText := content.(string)
	if !isText {
		return ReferenceTurn{}, quarantined("content-not-a-string", "turn %d", index)
	}
	value, err := artifact.ParseRecordJSON([]byte(text))
	if err != nil {
		return ReferenceTurn{}, quarantined("malformed-tool-call", "turn %d: %v", index, err)
	}
	call, isObject := value.(map[string]any)
	name, named := call["name"].(string)
	if !isObject || !named || name == "" {
		return ReferenceTurn{}, quarantined("malformed-tool-call", "turn %d: no tool name", index)
	}
	arguments, present := call["arguments"]
	if !present {
		arguments = map[string]any{}
	}
	turn := ReferenceTurn{Role: RoleAssistant, Kind: TurnToolCall, ToolName: &name}
	return turn, toolArguments(&turn, arguments, text)
}

// openAICall is an OpenAI tool call: {"id", "type": "function", "function": {"name", "arguments": "<JSON>"}}.
func openAICall(value any, index int) (ReferenceTurn, error) {
	call, _ := value.(map[string]any)
	function, isObject := call["function"].(map[string]any)
	name, named := function["name"].(string)
	if !isObject || !named || name == "" {
		return ReferenceTurn{}, quarantined("malformed-tool-call", "turn %d: no function name", index)
	}
	arguments, present := function["arguments"]
	if !present {
		arguments = "{}"
	}
	sourceText, isText := arguments.(string)
	if !isText {
		encoded, err := artifact.EncodeRecordJSON(arguments)
		if err != nil {
			return ReferenceTurn{}, quarantined("invalid-extra", err.Error())
		}
		sourceText = string(encoded.Bytes())
	}
	turn := ReferenceTurn{Role: RoleAssistant, Kind: TurnToolCall, ToolName: &name}
	if id, isID := call["id"].(string); isID {
		turn.SourceCallID = &id
	}
	return turn, toolArguments(&turn, arguments, sourceText)
}

// apply splits the turns at the marker set's blocks (inline.py apply_inline).
func (markers *ReferenceInline) apply(turns []ReferenceTurn) ([]ReferenceTurn, error) {
	var out []ReferenceTurn
	for index, turn := range turns {
		if turn.Kind == TurnToolCall {
			out = append(out, turn)
			continue
		}
		callTurn := turn.Kind == TurnText && turn.Role == RoleAssistant
		opening, closing := markers.ResultOpen, markers.ResultClose
		if callTurn {
			opening, closing = markers.CallOpen, markers.CallClose
		}
		if !strings.Contains(turn.Text, opening) {
			out = append(out, turn)
			continue
		}
		for rest := turn.Text; ; {
			start := strings.Index(rest, opening)
			before := rest
			if start >= 0 {
				before = rest[:start]
			}
			if text := PythonStrip(before); text != "" {
				role := turn.Role
				if turn.Kind != TurnText {
					role = RoleUser
				}
				out = append(out, textTurn(role, text))
			}
			if start < 0 {
				break
			}
			body, after, closed := strings.Cut(rest[start+len(opening):], closing)
			if !closed {
				return nil, quarantined("malformed-tool-call", "turn %d: %s is not closed", index, opening)
			}
			if callTurn {
				call, err := callFromObject(PythonStrip(body), index)
				if err != nil {
					return nil, err
				}
				out = append(out, call)
			} else {
				out = append(out, ReferenceTurn{Role: roleTool, Kind: TurnToolResult, Text: PythonStrip(body)})
			}
			rest = after
		}
	}
	return out, nil
}

// validateReferenceTurns holds the turns to the grammar (structure.py validate): text turns of one role in a row
// merge, a trailing user turn goes, and a conversation that starts elsewhere than a user, holds no answer, or breaks
// the tool exchange is quarantined. Tool calls are then numbered.
func validateReferenceTurns(record *ReferenceRecord, notes map[string]int) error {
	for index, turn := range record.Turns {
		if turn.Kind == TurnText && PythonStrip(turn.Text) == "" {
			return quarantined("empty-turn", "turn %d", index)
		}
	}
	var turns []ReferenceTurn
	for _, turn := range record.Turns {
		if last := len(turns) - 1; last >= 0 && turn.Kind == TurnText && turns[last].Kind == TurnText && turns[last].Role == turn.Role {
			turns[last].Text += "\n" + turn.Text
			notes[NoteMergedTurns]++
			continue
		}
		turns = append(turns, turn)
	}
	if len(turns) > 0 && turns[0].Role != RoleUser {
		return quarantined("does-not-start-with-user", "")
	}
	if len(turns) > 0 && turns[len(turns)-1].Role == RoleUser {
		for len(turns) > 0 && turns[len(turns)-1].Role == RoleUser {
			turns = turns[:len(turns)-1]
		}
		notes[NoteTrailingUser] = 1
	}
	if !slices.ContainsFunc(turns, func(turn ReferenceTurn) bool { return turn.Kind == TurnText && turn.Role == RoleAssistant }) {
		return quarantined("no-assistant-turn", "")
	}
	answers := func(turn ReferenceTurn) bool {
		return turn.Role == RoleAssistant && (turn.Kind == TurnText || turn.hasMedia)
	}
	for index, turn := range turns {
		if index == 0 {
			if turn.Kind == TurnToolResult {
				return quarantined("orphan-tool-result", "turn %d", index)
			}
			continue
		}
		previous := turns[index-1]
		switch {
		case turn.Kind == TurnToolResult && previous.Kind == TurnText:
			return quarantined("orphan-tool-result", "turn %d", index)
		case previous.Kind == TurnToolCall && turn.Kind == TurnText:
			return quarantined("call-not-followed-by-result", "turn %d", index-1)
		case turn.Role == RoleUser && previous.Role != RoleUser && !answers(previous):
			return quarantined("exchange-without-answer", "turn %d", index)
		}
	}
	if last := turns[len(turns)-1]; last.Kind == TurnToolCall {
		return quarantined("call-not-followed-by-result", "turn %d", len(turns)-1)
	} else if !answers(last) {
		return quarantined("ends-without-answer", "")
	}
	numberToolCalls(turns)
	record.Turns = turns
	return nil
}

// numberToolCalls gives each call its ordinal as its call id, and each result the ordinal of the call it answers: by
// the source's call id where the convention has one, else by its place in its run of results.
func numberToolCalls(turns []ReferenceTurn) {
	ordinalOfSource := map[string]string{}
	calls := map[string]*ReferenceTurn{}
	var run []*ReferenceTurn
	results, count := 0, 0
	for index := range turns {
		turn := &turns[index]
		switch turn.Kind {
		case TurnToolCall:
			if results > 0 {
				run, results = nil, 0
			}
			ordinal := strconv.Itoa(count)
			turn.ToolCallID = &ordinal
			calls[ordinal] = turn
			count++
			run = append(run, turn)
			if turn.SourceCallID != nil {
				ordinalOfSource[*turn.SourceCallID] = ordinal
			}
		case TurnToolResult:
			var call *ReferenceTurn
			switch {
			case turn.SourceCallID != nil:
				if ordinal, found := ordinalOfSource[*turn.SourceCallID]; found {
					call = calls[ordinal]
				}
			case !turn.sourceCallOther && results < len(run):
				call = run[results]
			}
			if call != nil {
				turn.ToolCallID, turn.ToolName = call.ToolCallID, call.ToolName
			}
			results++
		default:
			run, results = nil, 0
		}
	}
}

// identifyMedia gives each media turn its bytes' SHA-256 as payload (ingest.py _store_media): a path under the media
// root names a file whose location under the data root is recorded; any other value is decoded (a data URI, hex or
// base64).
func (source ReferenceSource) identifyMedia(record *ReferenceRecord) error {
	found := map[string]ReferenceMedia{}
	locations := map[ReferenceMediaLocation]bool{}
	for index := range record.Turns {
		turn := &record.Turns[index]
		if !turn.hasMedia {
			continue
		}
		value := *turn.media
		var media ReferenceMedia
		if path, isPath := mediaPath(value, source.MediaRoot); isPath {
			read, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if media = IdentifiedMedia(read); media.MIME == "" {
				return quarantined("unknown-media-type", filepath.Base(path))
			}
			location, err := locatedUnder(source.DataRoot, path)
			if err != nil {
				return quarantined("media-outside-data-root", value)
			}
			locations[ReferenceMediaLocation{SHA256: media.SHA256, Path: location}] = true
		} else if looksLikeMediaPath(value) {
			return quarantined("media-file-missing", TruncateRunes(value, quarantineDetailRunes))
		} else {
			decoded, err := decodeMedia(value)
			if err != nil {
				return err
			}
			media = IdentifiedMedia(decoded)
		}
		if media.Kind != turn.Kind {
			return quarantined("media-kind-mismatch", "a %s part holds %s", turn.Kind, media.MIME)
		}
		payload, err := artifact.EncodeRecordJSON(media.SHA256)
		if err != nil {
			return err
		}
		turn.Payload = payload
		found[media.SHA256] = media
	}
	for _, sha := range slices.Sorted(maps.Keys(found)) {
		record.Media = append(record.Media, found[sha])
	}
	record.Locations = slices.SortedFunc(maps.Keys(locations), func(left, right ReferenceMediaLocation) int {
		return strings.Compare(left.SHA256+"\x00"+left.Path, right.SHA256+"\x00"+right.Path)
	})
	return nil
}

// IdentifiedMedia is the media row of bytes that carry a known signature.
func IdentifiedMedia(data []byte) ReferenceMedia {
	mime := SniffMedia(data)
	kind, _, _ := strings.Cut(mime, "/")
	digest := sha256.Sum256(data)
	return ReferenceMedia{SHA256: hex.EncodeToString(digest[:]), MIME: mime, Kind: kind, Size: len(data), Complete: mediaComplete(data, mime)}
}

// mediaPathRunes bounds a value read as a relative media path (parts.py resolve_media_path).
const mediaPathRunes = 4096

// mediaPath is the regular file a relative media path names under root; under no root it names none.
func mediaPath(value, root string) (string, bool) {
	if length := utf8.RuneCountInString(value); root == "" || length == 0 || length >= mediaPathRunes || strings.Contains(value, "\n") || strings.HasPrefix(value, "data:") {
		return "", false
	}
	if strings.HasPrefix(value, "/") || slices.Contains(strings.Split(value, "/"), "..") {
		return "", false
	}
	path := filepath.Join(root, filepath.FromSlash(value))
	info, err := os.Stat(dataroot.ReadPath(path))
	return path, err == nil && info.Mode().IsRegular()
}

// locatedUnder is path's slash path relative to root, both resolved; a path outside root is refused.
func locatedUnder(root, path string) (string, error) {
	resolvedRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", err
	}
	relative, within := pathidentity.Relative(resolvedRoot, resolved)
	if !within {
		return "", errors.New("dataset: media outside the data root")
	}
	return filepath.ToSlash(relative), nil
}

// mediaSuffixes name a media file by its extension (parts.py MEDIA_SUFFIXES).
var mediaSuffixes = []string{".png", ".jpg", ".jpeg", ".gif", ".webp", ".wav", ".flac", ".ogg", ".mp3", ".mp4", ".webm"}

// looksLikeMediaPath says value is a relative path to a media file by its name; base64 may hold "/" but no such suffix.
func looksLikeMediaPath(value string) bool {
	length := utf8.RuneCountInString(value)
	lower := strings.ToLower(value)
	return length > 0 && length < mediaPathRunes && !strings.Contains(value, "\n") && !strings.HasPrefix(value, "data:") &&
		slices.ContainsFunc(mediaSuffixes, func(suffix string) bool { return strings.HasSuffix(lower, suffix) })
}

// decodeMedia decodes a media value: a data URI, else hex, else base64, the first whose bytes carry a known signature.
// A value that decodes to no known signature is unknown-media-type; one that decodes no way, undecodable-media.
func decodeMedia(value string) ([]byte, error) {
	var candidates [][]byte
	if rest, isURI := strings.CutPrefix(value, "data:"); isURI && dataURIMediaType(rest) {
		parameters, payload, _ := strings.Cut(rest, ",")
		if !strings.Contains(parameters, ";base64") {
			candidates = append(candidates, []byte(payload))
		} else if decoded, ok := strictBase64(payload); ok {
			candidates = append(candidates, decoded)
		}
	} else {
		// A value of an even count of hex digits is hex; any other is none.
		if value != "" && len(value)%2 == 0 && textcheck.Only(value, textcheck.HexDigits) {
			decoded, err := hex.DecodeString(value)
			if err != nil {
				return nil, fmt.Errorf("decode hex media: %w", err)
			}
			candidates = append(candidates, decoded)
		}
		if decoded, ok := strictBase64(value); ok {
			candidates = append(candidates, decoded)
		}
	}
	for _, data := range candidates {
		if SniffMedia(data) != "" {
			return data, nil
		}
	}
	if len(candidates) > 0 {
		return nil, quarantined("unknown-media-type", "")
	}
	return nil, quarantined("undecodable-media", "")
}

// dataURIMediaType says a data URI's text after "data:" opens with a media type of [a-zA-Z0-9.+/-] and holds a comma
// (parts.py _DATA_URI).
func dataURIMediaType(rest string) bool {
	head, _, found := strings.Cut(rest, ",")
	mediaType, _, _ := strings.Cut(head, ";")
	return found && strings.IndexFunc(mediaType, func(character rune) bool {
		return !(character < utf8.RuneSelf && (unicode.IsLetter(character) || unicode.IsDigit(character) || strings.ContainsRune(".+/-", character)))
	}) < 0
}

// strictBase64 decodes base64 as Python's b64decode(validate=True): the alphabet with at most two padding characters
// at the end, and whole quanta.
func strictBase64(value string) ([]byte, bool) {
	body := strings.TrimRight(value, "=")
	if len(value)-len(body) > 2 || strings.IndexFunc(body, func(character rune) bool {
		return !(character < utf8.RuneSelf && (unicode.IsLetter(character) || unicode.IsDigit(character) || character == '+' || character == '/'))
	}) >= 0 {
		return nil, false
	}
	decoded, err := base64.StdEncoding.DecodeString(value)
	return decoded, err == nil
}

// SniffMedia is the MIME type a file signature names, or "" (parts.py sniff).
func SniffMedia(data []byte) string {
	riff := len(data) >= 12 && string(data[:4]) == "RIFF"
	switch {
	case bytes.HasPrefix(data, []byte("\x89PNG\r\n\x1a\n")):
		return "image/png"
	case bytes.HasPrefix(data, []byte("\xff\xd8\xff")):
		return "image/jpeg"
	case bytes.HasPrefix(data, []byte("GIF87a")) || bytes.HasPrefix(data, []byte("GIF89a")):
		return "image/gif"
	case riff && string(data[8:12]) == "WEBP":
		return "image/webp"
	case riff && string(data[8:12]) == "WAVE":
		return "audio/wav"
	case bytes.HasPrefix(data, []byte("fLaC")):
		return "audio/flac"
	case bytes.HasPrefix(data, []byte("OggS")):
		return "audio/ogg"
	case bytes.HasPrefix(data, []byte("ID3")) || bytes.HasPrefix(data, []byte("\xff\xfb")) || bytes.HasPrefix(data, []byte("\xff\xf3")) || bytes.HasPrefix(data, []byte("\xff\xf2")):
		return "audio/mpeg"
	case len(data) >= 8 && string(data[4:8]) == "ftyp":
		return "video/mp4"
	case bytes.HasPrefix(data, []byte("\x1a\x45\xdf\xa3")):
		return "video/webm"
	}
	return ""
}

// riffHeaderBytes are the RIFF tag and its length field, which counts the bytes after them.
const riffHeaderBytes = 8

// mediaComplete says whether the format's end is present (PNG IEND, JPEG EOI, GIF trailer, the RIFF length), nil where
// the format has none.
func mediaComplete(data []byte, mime string) *bool {
	var whole bool
	switch mime {
	case "image/png":
		whole = bytes.HasSuffix(data, []byte("IEND\xaeB`\x82"))
	case "image/jpeg":
		whole = bytes.HasSuffix(data, []byte("\xff\xd9"))
	case "image/gif":
		whole = bytes.HasSuffix(data, []byte(";"))
	case "audio/wav", "image/webp":
		whole = len(data) >= riffHeaderBytes && int64(binary.LittleEndian.Uint32(data[4:riffHeaderBytes]))+riffHeaderBytes == int64(len(data))
	default:
		return nil
	}
	return &whole
}
