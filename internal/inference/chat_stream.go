package inference

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/tokenizer"
)

// ChatToolCallDelta: incremental function-call update.
type ChatToolCallDelta struct {
	Index            int
	Name             string
	Arguments        string
	Content          string
	ReasoningContent string
	Started          bool
}

// ChatOutputStream: structured tool-output stream.
type ChatOutputStream interface {
	Accept(string) ([]ChatToolCallDelta, error)
	Finish() (ChatMessage, error)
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
	snapshots   []chatToolSnapshot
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

// NewChatOutputStream: template-aware stream parser.
func NewChatOutputStream(
	template string,
	tools []ChatTool,
) ChatOutputStream {
	markers, err := chatReasoningMarkers(template)
	return &chatOutputStream{
		template:  template,
		tools:     slices.Clone(tools),
		markers:   markers,
		markerErr: err,
	}
}

// NewChatOutputStream: loaded-template stream parser.
func (r *Runner) NewChatOutputStream(
	tools []ChatTool,
) (ChatOutputStream, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	return NewChatOutputStream(r.chatTemplateSource(tools), tools), nil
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
	return &chatOutputStream{template: template, tools: slices.Clone(tools), channel: channel, prefixSent: true}, nil
}

// NewChatOutputStreamForPrompt uses the actual prepared token sequence when
// supplied, including a projected-media prompt that differs from its text.
func (r *Runner) NewChatOutputStreamForPrompt(prompt string, ids []tokenizer.TokenID, tools []ChatTool) (ChatOutputStream, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if ids != nil {
		var err error
		prompt, err = r.Detokenize(ids, RenderPrompt)
		if err != nil {
			return nil, err
		}
	}
	template := r.chatTemplateSource(tools)
	output, err := NewChatOutputStreamForPrompt(template, prompt, tools)
	if err != nil {
		return nil, err
	}
	// The package constructor owns this concrete stream; attach its native
	// vocabulary decoder without changing text-only provider construction.
	stream := output.(*chatOutputStream)
	var delimiters []string
	markers := stream.channel.markers
	if strings.Contains(template, markers.open) && strings.Contains(template, markers.close) {
		delimiters = append(delimiters, markers.open, markers.close)
	}
	if len(tools) != 0 {
		delimiters = append(delimiters, toolCallOpen, toolCallClose)
	}
	stream.decoder = func(id tokenizer.TokenID) (string, error) {
		text, err := r.vocab.DecodePiece(id, false)
		if err != nil || text != "" || r.vocab.IsEOG(id) {
			return text, err
		}
		control, err := r.vocab.DecodePiece(id, true)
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
	return stream, nil
}

// TokenEventDecoder preserves the selected template's delimiters in generation events.
func (s *chatOutputStream) TokenEventDecoder() TokenEventDecoder { return s.decoder }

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
	snapshots, err := chatToolSnapshots(
		s.template,
		body,
		s.tools,
	)
	if err != nil {
		return nil, err
	}
	deltas := make([]ChatToolCallDelta, 0, len(snapshots))
	for index, snapshot := range snapshots {
		var previous chatToolSnapshot
		if index < len(s.snapshots) {
			previous = s.snapshots[index]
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
	}
	s.snapshots = snapshots
	return deltas, nil
}

func (s *chatOutputStream) Finish() (ChatMessage, error) {
	if s.channel != nil {
		reasoning, content := s.channel.accept("", true)
		s.reasoning.WriteString(reasoning)
		s.body.WriteString(content)
		message := ChatMessage{Role: ChatRoleAssistant, Content: s.body.String()}
		if len(s.tools) != 0 {
			var err error
			message, err = parseChatToolOutput(s.template, s.body.String(), s.tools)
			if err != nil {
				return ChatMessage{}, err
			}
		}
		message.ReasoningContent = s.reasoning.String()
		message.ReasoningClosed = s.channel.closed
		return message, nil
	}
	return parseChatOutput(s.template, s.output.String(), s.tools)
}

func (s *chatOutputStream) acceptChannel(piece string) ([]ChatToolCallDelta, error) {
	reasoning, content := s.channel.accept(piece, false)
	s.reasoning.WriteString(reasoning)
	s.body.WriteString(content)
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

func chatToolSnapshots(
	template, output string,
	tools []ChatTool,
) ([]chatToolSnapshot, error) {
	hermes := strings.Contains(template, "<function=example_function_name>")
	snapshots := make([]chatToolSnapshot, 0, 1)
	remainder := output
	for {
		_, payload, ok := strings.Cut(remainder, toolCallOpen)
		if !ok {
			break
		}
		if beforeClose, afterClose, ok := strings.Cut(payload, toolCallClose); ok {
			payload = beforeClose
			remainder = afterClose
		} else {
			remainder = ""
		}
		var snapshot chatToolSnapshot
		var err error
		if hermes {
			snapshot, err = hermesToolSnapshot(payload, tools)
		} else {
			snapshot, err = jsonToolSnapshot(payload)
		}
		if err != nil {
			return nil, err
		}
		if snapshot.name != "" {
			snapshots = append(snapshots, snapshot)
		}
		if remainder == "" {
			break
		}
	}
	return snapshots, nil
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

func hermesToolSnapshot(
	payload string,
	tools []ChatTool,
) (chatToolSnapshot, error) {
	const functionPrefix = "<function="
	start := strings.Index(payload, functionPrefix)
	if start < 0 {
		return chatToolSnapshot{}, nil
	}
	nameStart := start + len(functionPrefix)
	nameEnd := strings.IndexByte(payload[nameStart:], '>')
	if nameEnd < 0 {
		return chatToolSnapshot{}, nil
	}
	nameEnd += nameStart
	name := payload[nameStart:nameEnd]
	if name == "" {
		return chatToolSnapshot{}, nil
	}
	arguments := strings.Builder{}
	arguments.WriteByte('{')
	remainder := payload[nameEnd+1:]
	parameterCount := 0
	for {
		const parameterPrefix = "<parameter="
		parameterStart := strings.Index(remainder, parameterPrefix)
		functionEnd := strings.Index(remainder, "</function>")
		if functionEnd >= 0 && (parameterStart < 0 || functionEnd < parameterStart) {
			arguments.WriteByte('}')
			break
		}
		if parameterStart < 0 {
			break
		}
		keyStart := parameterStart + len(parameterPrefix)
		keyEnd := strings.IndexByte(remainder[keyStart:], '>')
		if keyEnd < 0 {
			break
		}
		keyEnd += keyStart
		key := remainder[keyStart:keyEnd]
		if parameterCount != 0 {
			arguments.WriteByte(',')
		}
		encodedKey, _ := json.Marshal(key)
		arguments.Write(encodedKey)
		arguments.WriteByte(':')
		value, rest, complete := strings.Cut(remainder[keyEnd+1:], "</parameter>")
		if !complete {
			// An unfinished value streams only what the whole call will hold: not a piece of the closing tag or an
			// unfinished character, which the next piece may complete into something else (SQA-778).
			value = value[:settledPrefix(value, "</parameter>")]
		}
		value = strings.Trim(value, "\r\n")
		kind := chatToolParameterType(tools, name, key)
		if kind == "" || kind == "string" {
			encodedValue, _ := json.Marshal(value)
			if complete {
				arguments.Write(encodedValue)
			} else {
				arguments.Write(encodedValue[:len(encodedValue)-1])
			}
		} else {
			arguments.WriteString(value)
		}
		parameterCount++
		if !complete {
			break
		}
		remainder = rest
	}
	return chatToolSnapshot{name: name, arguments: arguments.String()}, nil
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
