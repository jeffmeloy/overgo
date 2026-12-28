package modelapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/tokenizer"
)

// ChatToolCallDelta is an incremental update of a tool call a stream parses.
type ChatToolCallDelta struct {
	Index            int
	Name             string
	Arguments        string
	Content          string
	ReasoningContent string
	Started          bool
}

// ChatOutputStream parses generated output as it streams: the tool-call deltas each piece completes, then the whole
// message.
type ChatOutputStream interface {
	Accept(string) ([]ChatToolCallDelta, error)
	Finish() (ChatMessage, error)
}

type ChatOutputStreamProvider interface {
	NewChatOutputStream([]ChatTool) (ChatOutputStream, error)
}

// PromptChatOutputStreamProvider uses the prepared prompt, including projected token IDs.
type PromptChatOutputStreamProvider interface {
	NewChatOutputStreamForPrompt(string, []tokenizer.TokenID, []ChatTool) (ChatOutputStream, error)
}

// ChatOutputTokenDecoder preserves declared protocol controls in native token
// events. Text-only providers may retain their existing event rendering.
type ChatOutputTokenDecoder interface {
	TokenEventDecoder() TokenEventDecoder
}

type chatOutputStream struct {
	template    string
	tools       []ChatTool
	output      strings.Builder
	snapshot    chatToolSnapshot
	toolIndex   int
	toolOffset  int
	scanned     int
	hermes      *hermesStream
	prefixSent  bool
	markers     reasoningMarkers
	markerErr   error
	channel     *reasoningChannelStream
	body        strings.Builder
	reasoning   strings.Builder
	contentSent int
	decoder     TokenEventDecoder
}

type chatToolSnapshot struct {
	name      string
	arguments string
}

// NewChatOutputStream is a stream parser of output under the chat template.
func NewChatOutputStream(
	template string,
	tools []ChatTool,
) ChatOutputStream {
	markers, err := chatReasoningMarkers(template)
	if err == nil && markers.open == selfHeader {
		stream, err := NewChatOutputStreamForPrompt(template, "", tools)
		if err != nil {
			return &chatOutputStream{markerErr: err}
		}
		return stream
	}
	return &chatOutputStream{
		template:  template,
		hermes:    newHermesStream(template),
		tools:     slices.Clone(tools),
		markers:   markers,
		markerErr: err,
	}
}

// NewChatOutputStreamForPrompt emits declared reasoning and visible text as
// they arrive. With no active tools, tool-like prose remains ordinary content.
// An unfinished declared thought remains reasoning at EOF; generation owns its
// token budget and stop reason. Legacy complete-output validation is unchanged.
func NewChatOutputStreamForPrompt(template, prompt string, tools []ChatTool) (ChatOutputStream, error) {
	channel, err := newReasoningChannelStream(template, prompt)
	if err != nil {
		return nil, err
	}
	if channel.recipients != nil {
		channel.recipients.tools = tools
	}
	return &chatOutputStream{template: template, hermes: newHermesStream(template), tools: slices.Clone(tools), channel: channel, prefixSent: true}, nil
}

// NewChatOutputStreamForVocabulary is NewChatOutputStreamForPrompt whose token events keep the template's reasoning
// and tool-call delimiters the vocabulary decodes only as controls.
func NewChatOutputStreamForVocabulary(template, prompt string, tools []ChatTool, vocab *tokenizer.Vocab) (ChatOutputStream, error) {
	output, err := NewChatOutputStreamForPrompt(template, prompt, tools)
	if err != nil {
		return nil, err
	}
	// The package constructor owns this concrete stream; attach its native
	// vocabulary decoder without changing text-only provider construction.
	stream := output.(*chatOutputStream)
	var delimiters []string
	markers := stream.channel.markers
	if stream.channel.recipients != nil {
		delimiters = append(delimiters, assistantPrefix, messageStart, messageEnd, turnEnd)
	}
	if strings.Contains(template, markers.open) && strings.Contains(template, markers.close) {
		delimiters = append(delimiters, markers.open, markers.close)
	}
	if len(tools) != 0 {
		delimiters = append(delimiters, toolCallOpen, toolCallClose)
	}
	stream.decoder = chatTokenDecoder(vocab, delimiters)
	return stream, nil
}

func chatTokenDecoder(vocab *tokenizer.Vocab, delimiters []string) TokenEventDecoder {
	return func(id tokenizer.TokenID) (string, error) {
		text, err := vocab.DecodePiece(id, false)
		if err != nil || text != "" || vocab.IsEOG(id) {
			return text, err
		}
		control, err := vocab.DecodePiece(id, true)
		if err != nil {
			return "", err
		}
		if control != "" {
			for _, delimiter := range delimiters {
				if strings.Contains(delimiter, control) {
					return control, nil
				}
			}
		}
		return "", nil
	}
}

// TokenEventDecoder preserves the selected template's delimiters in generation events.
func (s *chatOutputStream) TokenEventDecoder() TokenEventDecoder { return s.decoder }

// Accept reads the next piece of output and returns the tool-call deltas it completes.
func (s *chatOutputStream) Accept(
	piece string,
) ([]ChatToolCallDelta, error) {
	if s.channel != nil {
		return s.acceptChannel(piece)
	}
	if s.markerErr != nil {
		return nil, s.markerErr
	}
	s.output.WriteString(piece)
	reasoning, body, ready, _, err := s.markers.split(s.output.String(), false)
	if err != nil || !ready {
		return nil, err
	}
	return s.toolDeltas(reasoning, body)
}

func (s *chatOutputStream) toolDeltas(reasoning, body string) ([]ChatToolCallDelta, error) {
	var deltas []ChatToolCallDelta
	for s.toolOffset <= len(body) {
		before, payload, found := strings.Cut(body[s.toolOffset:], toolCallOpen)
		if !found {
			break
		}
		// A closing tag can straddle the last piece. Only its proper prefixes need another look.
		scan := max(0, s.scanned-len(toolCallClose)+1)
		if scan > len(payload) {
			return nil, errors.New("inference: tool call shrank while streaming")
		}
		end := strings.Index(payload[scan:], toolCallClose)
		if end >= 0 {
			payload = payload[:scan+end]
		}
		previous, index := s.snapshot, s.toolIndex
		var snapshot chatToolSnapshot
		var err error
		if s.hermes != nil {
			snapshot, err = s.hermes.read(payload, s.tools)
		} else {
			snapshot, err = jsonToolSnapshot(payload)
		}
		if err != nil {
			return nil, err
		}
		if previous.name != "" && snapshot.name != previous.name {
			return nil, fmt.Errorf(
				"inference: tool call %d name changed while streaming",
				index,
			)
		}
		if !strings.HasPrefix(snapshot.arguments, previous.arguments) {
			return nil, fmt.Errorf(
				"inference: tool call %d arguments changed while streaming",
				index,
			)
		}
		started := previous.name == "" && snapshot.name != ""
		argumentDelta := snapshot.arguments[len(previous.arguments):]
		if started || argumentDelta != "" {
			delta := ChatToolCallDelta{
				Index:     index,
				Name:      snapshot.name,
				Arguments: argumentDelta,
				Started:   started,
			}
			if started && !s.prefixSent {
				if beforeTool, _, ok := strings.Cut(body, toolCallOpen); ok {
					delta.ReasoningContent, delta.Content = reasoning, beforeTool
				}
				s.prefixSent = true
			}
			deltas = append(deltas, delta)
		}
		if end < 0 {
			s.snapshot, s.scanned = snapshot, len(payload)
			break
		}
		s.toolOffset += len(before) + len(toolCallOpen) + len(payload) + len(toolCallClose)
		if snapshot.name != "" {
			s.toolIndex++
		}
		s.snapshot, s.scanned = chatToolSnapshot{}, 0
		if s.hermes != nil {
			*s.hermes = hermesStream{}
		}
	}
	return deltas, nil
}

// Finish ends the stream and returns the parsed message.
func (s *chatOutputStream) Finish() (ChatMessage, error) {
	if s.channel != nil {
		reasoning, content := s.channel.accept("", true)
		s.reasoning.WriteString(reasoning)
		s.body.WriteString(content)
		message := ChatMessage{Role: ChatRoleAssistant, Content: s.body.String(), ReasoningContent: s.reasoning.String(), ReasoningClosed: s.channel.closed}
		if r := s.channel.recipients; r != nil {
			if r.err != nil {
				return ChatMessage{}, r.err
			}
			if r.awaitingCall {
				return ChatMessage{}, &IncompleteToolCall{Prefix: message}
			}
			message.ToolCalls = r.calls
		} else if len(s.tools) != 0 {
			return finishToolOutput(s.template, message.Content, s.tools, message.ReasoningContent, message.ReasoningClosed)
		}
		return message, nil
	}
	return ParseChatOutput(s.template, s.output.String(), s.tools)
}

func (s *chatOutputStream) acceptChannel(piece string) ([]ChatToolCallDelta, error) {
	reasoning, content := s.channel.accept(piece, false)
	s.reasoning.WriteString(reasoning)
	s.body.WriteString(content)
	if r := s.channel.recipients; r != nil {
		if r.err != nil {
			return nil, r.err
		}
		var deltas []ChatToolCallDelta
		if reasoning != "" || content != "" {
			deltas = append(deltas, ChatToolCallDelta{ReasoningContent: reasoning, Content: content})
		}
		for s.toolIndex < len(r.calls) {
			f := r.calls[s.toolIndex].Function
			deltas = append(deltas, ChatToolCallDelta{Index: s.toolIndex, Started: true, Name: f.Name, Arguments: f.Arguments})
			s.toolIndex++
		}
		return deltas, nil
	}
	body := s.body.String()
	prefix := body
	if len(s.tools) != 0 {
		var found bool
		prefix, _, found = strings.Cut(body, toolCallOpen)
		if !found {
			prefix = prefix[:settledPrefix(prefix, toolCallOpen)]
		}
	}
	content = prefix[s.contentSent:]
	s.contentSent = len(prefix)
	var deltas []ChatToolCallDelta
	if reasoning != "" || content != "" {
		deltas = append(deltas, ChatToolCallDelta{ReasoningContent: reasoning, Content: content})
	}
	if len(s.tools) != 0 {
		calls, err := s.toolDeltas("", body)
		if err != nil {
			return nil, err
		}
		deltas = append(deltas, calls...)
	}
	return deltas, nil
}

func jsonToolSnapshot(payload string) (chatToolSnapshot, error) {
	nameStart, ok, err := jsonObjectFieldStart(payload, "name")
	if err != nil || !ok {
		return chatToolSnapshot{}, err
	}
	nameEnd, complete, err := jsonValuePrefixEnd(payload, nameStart)
	if err != nil || !complete {
		return chatToolSnapshot{}, err
	}
	name, isText, err := jsonText(payload[nameStart:nameEnd])
	if err != nil || !isText {
		return chatToolSnapshot{}, err
	}
	argumentsStart, ok, err := jsonObjectFieldStart(payload, "arguments")
	if err != nil || !ok {
		return chatToolSnapshot{name: name}, err
	}
	argumentsEnd, _, err := jsonValuePrefixEnd(payload, argumentsStart)
	if err != nil {
		return chatToolSnapshot{}, err
	}
	return chatToolSnapshot{
		name:      name,
		arguments: payload[argumentsStart:argumentsEnd],
	}, nil
}

func jsonObjectFieldStart(
	input, wanted string,
) (int, bool, error) {
	index := skipJSONSpace(input, 0)
	if index >= len(input) {
		return 0, false, nil
	}
	if input[index] != '{' {
		return 0, false, nil
	}
	index++
	for {
		index = skipJSONSpace(input, index)
		if index >= len(input) || input[index] == '}' {
			return 0, false, nil
		}
		keyEnd, complete, err := jsonValuePrefixEnd(input, index)
		if err != nil || !complete {
			return 0, false, err
		}
		key, isText, err := jsonText(input[index:keyEnd])
		if err != nil || !isText {
			return 0, false, err
		}
		index = skipJSONSpace(input, keyEnd)
		if index >= len(input) || input[index] != ':' {
			return 0, false, nil
		}
		index = skipJSONSpace(input, index+1)
		if index >= len(input) {
			return 0, false, nil
		}
		if key == wanted {
			return index, true, nil
		}
		valueEnd, complete, err := jsonValuePrefixEnd(input, index)
		if err != nil || !complete {
			return 0, false, err
		}
		index = skipJSONSpace(input, valueEnd)
		if index >= len(input) || input[index] != ',' {
			return 0, false, nil
		}
		index++
	}
}

// jsonText reads one complete JSON value of a model's output as a string. A value that is no JSON string, or no valid
// JSON, is the model's own text and names no tool or key: isText is false and there is no error. Only a failure of
// another kind is returned.
func jsonText(value string) (text string, isText bool, err error) {
	var syntax *json.SyntaxError
	var mistyped *json.UnmarshalTypeError
	err = json.Unmarshal([]byte(value), &text)
	if errors.As(err, &syntax) || errors.As(err, &mistyped) {
		return "", false, nil
	}
	return text, err == nil, err
}

func jsonValuePrefixEnd(
	input string,
	start int,
) (int, bool, error) {
	if start >= len(input) {
		return start, false, nil
	}
	switch input[start] {
	case '"':
		escaped := false
		for index := start + 1; index < len(input); index++ {
			switch {
			case escaped:
				escaped = false
			case input[index] == '\\':
				escaped = true
			case input[index] == '"':
				return index + 1, true, nil
			}
		}
		return len(input), false, nil
	case '{', '[':
		open := input[start]
		close := byte('}')
		if open == '[' {
			close = ']'
		}
		depth := 0
		inString := false
		escaped := false
		for index := start; index < len(input); index++ {
			char := input[index]
			if inString {
				switch {
				case escaped:
					escaped = false
				case char == '\\':
					escaped = true
				case char == '"':
					inString = false
				}
				continue
			}
			switch char {
			case '"':
				inString = true
			case open:
				depth++
			case close:
				depth--
				if depth == 0 {
					return index + 1, true, nil
				}
			}
		}
		return len(input), false, nil
	default:
		for index := start; index < len(input); index++ {
			if strings.ContainsRune(",}] \t\r\n", rune(input[index])) {
				return index, true, nil
			}
		}
		return len(input), false, nil
	}
}

// settledPrefix is how much of a stream's pending text stands whatever piece comes next: all of it but a trailing
// proper prefix of delimiter, which the next piece may complete, and a trailing unfinished UTF-8 character.
func settledPrefix(text, delimiter string) int {
	end := len(text)
	for size := min(end, len(delimiter)-1); size > 0; size-- {
		if strings.HasSuffix(text, delimiter[:size]) {
			end -= size
			break
		}
	}
	return reasoningUTF8Prefix(text[:end])
}

func skipJSONSpace(input string, index int) int {
	for index < len(input) && strings.ContainsRune(" \t\r\n", rune(input[index])) {
		index++
	}
	return index
}

// hermesStream retains only the current call. Each snapshot shares the builder's
// immutable prefix. The cursor stays before partial tags, incomplete UTF-8 and
// trailing line breaks until the next piece settles them.
type hermesStream struct {
	name                          string
	arguments                     strings.Builder
	cursor                        int
	inValue, quoted, valueStarted bool
}

func newHermesStream(template string) *hermesStream {
	if declaresHermes(template) {
		return &hermesStream{}
	}
	return nil
}

func (h *hermesStream) read(payload string, tools []ChatTool) (chatToolSnapshot, error) {
	if h.cursor > len(payload) {
		return chatToolSnapshot{}, errors.New("inference: tool payload shrank while streaming")
	}
	if h.name == "" {
		_, rest, found := strings.Cut(payload, functionPrefix)
		if !found {
			return chatToolSnapshot{}, nil
		}
		name, rest, found := strings.Cut(rest, ">")
		if !found || name == "" {
			return chatToolSnapshot{}, nil
		}
		h.name = name
		h.cursor = len(payload) - len(rest)
		h.arguments.WriteByte('{')
	}
	for h.cursor < len(payload) {
		rest := payload[h.cursor:]
		if !h.inValue {
			before, field, found := strings.Cut(rest, parameterPrefix)
			if end := strings.Index(before, functionClose); end >= 0 {
				h.arguments.WriteByte('}')
				h.cursor += end + len(functionClose)
				break
			}
			if !found {
				break
			}
			key, value, ok := strings.Cut(field, ">")
			if !ok {
				break
			}
			if h.arguments.Len() > 1 {
				h.arguments.WriteByte(',')
			}
			// A string always encodes.
			encoded, _ := json.Marshal(key)
			h.arguments.Write(encoded)
			h.arguments.WriteByte(':')
			kind := chatToolParameterType(tools, h.name, key)
			h.quoted = kind == "" || kind == "string"
			if h.quoted {
				h.arguments.WriteByte('"')
			}
			h.inValue, h.valueStarted = true, false
			rest = value
		}
		value, after, complete := strings.Cut(rest, parameterClosing)
		if !complete {
			value = value[:settledPrefix(value, parameterClosing)]
		}
		value = strings.TrimRight(value, "\r\n")
		h.cursor = len(payload) - len(rest) + len(value)
		if !h.valueStarted {
			value = strings.TrimLeft(value, "\r\n")
		}
		if value != "" {
			if h.quoted {
				// A string always encodes.
				encoded, _ := json.Marshal(value)
				h.arguments.Write(encoded[1 : len(encoded)-1])
			} else {
				h.arguments.WriteString(value)
			}
			h.valueStarted = true
		}
		if !complete {
			break
		}
		if h.quoted {
			h.arguments.WriteByte('"')
		}
		h.inValue = false
		h.cursor = len(payload) - len(after)
	}
	return chatToolSnapshot{name: h.name, arguments: h.arguments.String()}, nil
}

func chatToolParameterType(
	tools []ChatTool,
	toolName, parameterName string,
) string {
	for _, tool := range tools {
		if tool.Function.Name != toolName {
			continue
		}
		properties, _ := tool.Function.Parameters["properties"].(map[string]any)
		property, _ := properties[parameterName].(map[string]any)
		kind, _ := property["type"].(string)
		return kind
	}
	return ""
}
