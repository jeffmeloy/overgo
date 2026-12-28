package modelapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/sampling"
	"overgo/internal/textcheck"
)

// chatToolNameCharacters are what a tool's name may hold.
const chatToolNameCharacters = textcheck.Alphanumeric + "_-"

// beforeClosingTag is the rule for a less-than sign within a value and what follows it, until the text parts from
// the closing tag: after each prefix of the tag, any byte but the tag's next one, or another less-than sign, which
// starts the rule again. A value may hold any text but the tag (loop-proof/tool-value-markup): one whose rule admitted
// no less-than sign at all left the local worker unable to write a Go comparison, a channel receive or <item>.
func beforeClosingTag(again, closing string) string {
	// The tag's last byte would close it, so after the rest of it only another byte follows.
	last := len(closing) - 1
	tail := fmt.Sprintf(`[^%c<\x00] | %s`, closing[last], again)
	for index := last - 1; index >= 1; index-- {
		next := closing[index]
		tail = fmt.Sprintf(`[^%c<\x00] | %s | %s ( %s )`, next, again, strconv.Quote(string(next)), tail)
	}
	return again + ` ::= "<" ( ` + tail + ` )`
}

// grammar puts the template's optional reasoning block before the constrained
// answer. A prompt that already opened the block must close it first.
func (m reasoningMarkers) grammar(source, answer string, opened bool) (string, string) {
	const root = "answer-generation-root"
	prefix := "answer-reasoning " + strconv.Quote(m.close) + " space"
	if !opened {
		prefix = "(" + strconv.Quote(m.open) + " " + prefix + ")?"
	}
	return strings.Join([]string{source,
		root + " ::= " + prefix + " " + answer,
		`answer-reasoning ::= ( [^<\x00] | answer-reasoning-lt )*`,
		beforeClosingTag("answer-reasoning-lt", m.close),
	}, "\n"), root
}

// ChatSchemaGrammar uses the same template and starting channel as the
// reply parser. Hosts without a declared channel keep the JSON root.
func ChatSchemaGrammar(output ChatOutputStream, source string) (string, string, bool) {
	stream, ok := output.(*chatOutputStream)
	if !ok || stream.channel == nil || !(stream.channel.thinking || stream.channel.atStart) {
		return source, "root", false
	}
	source, root := stream.channel.markers.grammar(source, "root", stream.channel.thinking)
	return source, root, true
}

// SupportsChatTools reports whether the template declares a call syntax the grammar can constrain.
func SupportsChatTools(template string) bool {
	return strings.Contains(template, toolCallOpen) || declaresHermes(template)
}

// ChatToolGrammar is the lazy GBNF grammar of tools under the chat template: it activates when the model begins the
// tool-call delimiter the template advertises.
func ChatToolGrammar(template string, tools []ChatTool, required, enableThinking, parallelToolCalls bool) (source, root string, triggerPatterns []string, err error) {
	channel, err := newReasoningChannelStream(template, "")
	if err != nil {
		return "", "", nil, err
	}
	// Without a prepared prompt the parameter-form template has already
	// opened its thought. A native stream knows the actual starting channel.
	if channel.atStart && declaresHermes(template) {
		channel.atStart, channel.thinking = false, true
	}
	if len(tools) == 0 {
		return "", "", nil, errors.New("inference: tool list is empty")
	}
	if !SupportsChatTools(template) {
		return "", "", nil, errors.New("inference: GGUF chat template has no supported tool-call syntax")
	}
	hermes := declaresHermes(template)
	if hermes {
		source, err = hermesToolGrammar(tools, parallelToolCalls)
	} else {
		source, err = jsonToolGrammar(tools, parallelToolCalls)
	}
	if err != nil {
		return "", "", nil, err
	}
	root = "tool-root"
	if !required {
		triggerPatterns = []string{"(" + toolCallOpen + ")"}
	}
	if enableThinking {
		source, root, triggerPatterns = channel.toolGrammar(source, root, triggerPatterns)
	}
	return source, root, triggerPatterns, nil
}

// PromptToolGrammar applies the prepared prompt's starting channel to the
// provider's plain tool grammar, just as ChatSchemaGrammar does for JSON.
func PromptToolGrammar(output ChatOutputStream, source, root string, patterns []string) (string, string, []string) {
	if stream, ok := output.(*chatOutputStream); ok && stream.channel != nil {
		return stream.channel.toolGrammar(source, root, patterns)
	}
	return source, root, patterns
}

func (channel *reasoningChannelStream) toolGrammar(source, root string, patterns []string) (string, string, []string) {
	if !channel.thinking && !channel.atStart {
		return source, root, patterns
	}
	m := channel.markers
	if len(patterns) == 0 {
		source, root = m.grammar(source, root, channel.thinking)
		return source, root, nil
	}
	// Capture only the delimiter. A prompt already inside reasoning
	// has no visible text until the first closing marker.
	if len(patterns) == 1 && patterns[0] == "("+toolCallOpen+")" {
		patterns = []string{sampling.TriggerAfterBlock(m.open, m.close, channel.atStart, patterns[0])}
	}
	return source, root, patterns
}

func jsonToolGrammar(tools []ChatTool, parallelToolCalls bool) (string, error) {
	type nameSchema struct {
		Const string `json:"const"`
	}
	type propertiesSchema struct {
		Name      nameSchema      `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	type callSchema struct {
		Type                 string           `json:"type"`
		Properties           propertiesSchema `json:"properties"`
		Required             []string         `json:"required"`
		AdditionalProperties bool             `json:"additionalProperties"`
	}
	alternatives := make([]callSchema, len(tools))
	for index, tool := range tools {
		if err := validateGrammarTool(tool); err != nil {
			return "", fmt.Errorf("tool %d: %w", index, err)
		}
		parameters, err := json.Marshal(tool.Function.Parameters)
		if err != nil {
			return "", fmt.Errorf("tool %d parameters: %w", index, err)
		}
		alternatives[index] = callSchema{
			Type: "object",
			Properties: propertiesSchema{
				Name:      nameSchema{Const: tool.Function.Name},
				Arguments: parameters,
			},
			Required:             []string{"name", "arguments"},
			AdditionalProperties: false,
		}
	}
	var schema any = alternatives[0]
	if len(alternatives) > 1 {
		schema = struct {
			OneOf []callSchema `json:"oneOf"`
		}{OneOf: alternatives}
	}
	encoded, err := json.Marshal(schema)
	if err != nil {
		return "", err
	}
	jsonGrammar, err := sampling.JSONSchemaToGrammar(encoded)
	if err != nil {
		return "", fmt.Errorf("tool JSON schema: %w", err)
	}
	toolRoot := `tool-root ::= tool-call`
	if parallelToolCalls {
		toolRoot += ` (space tool-call)*`
	}
	return `tool-call ::= "<tool_call>" space root space "</tool_call>"` + "\n" +
		toolRoot + "\n" +
		jsonGrammar, nil
}

func hermesToolGrammar(
	tools []ChatTool,
	parallelToolCalls bool,
) (string, error) {
	rules := make([]string, 0, 2+len(tools)*2)
	functionRules := make([]string, len(tools))
	for index, tool := range tools {
		if err := validateGrammarTool(tool); err != nil {
			return "", fmt.Errorf("tool %d: %w", index, err)
		}
		functionName := fmt.Sprintf("tool-function-%d", index)
		functionRules[index] = functionName
		// Each parameter appears once: the required ones in the order the schema requires them, then each optional one,
		// sorted, or not at all. The parser refuses a call giving a parameter twice (parseHermesParameters) or missing a
		// required one (validateParsedToolArguments), so the grammar draws no call it would refuse.
		properties, _ := tool.Function.Parameters["properties"].(map[string]any)
		required := schemaRequiredNames(tool.Function.Parameters["required"])
		var optional []string
		for name := range properties {
			if !slices.Contains(required, name) {
				optional = append(optional, name)
			}
		}
		slices.Sort(optional)
		var sequence []string
		for propertyIndex, name := range append(slices.Clone(required), optional...) {
			if !textcheck.Only(name, chatToolNameCharacters) {
				return "", fmt.Errorf(
					"tool %d parameter name %q is not tag-safe",
					index,
					name,
				)
			}
			ruleName := fmt.Sprintf(
				"tool-%d-parameter-%d",
				index,
				propertyIndex,
			)
			rules = append(
				rules,
				ruleName+" ::= "+
					strconv.Quote(parameterPrefix+name+">")+
					` tool-parameter-value `+
					strconv.Quote(parameterClosing)+" space",
			)
			if propertyIndex >= len(required) {
				ruleName += "?"
			}
			sequence = append(sequence, ruleName)
		}
		body := ""
		if len(sequence) != 0 {
			body = " " + strings.Join(sequence, " ")
		}
		rules = append(
			rules,
			functionName+" ::= "+
				strconv.Quote(functionPrefix+tool.Function.Name+">")+
				" space"+body+" "+
				strconv.Quote(functionClose),
		)
	}
	toolRoot := `tool-root ::= tool-call`
	if parallelToolCalls {
		toolRoot += ` (space tool-call)*`
	}
	rules = append(
		rules,
		`space ::= | " " | "\n"{1,2} [ \t]{0,20}`,
		`tool-parameter-value ::= ( [^<\x00] | tool-parameter-lt )*`,
		beforeClosingTag("tool-parameter-lt", parameterClosing),
		`tool-call ::= "<tool_call>" space (`+
			strings.Join(functionRules, " | ")+
			`) space "</tool_call>"`,
		toolRoot,
	)
	slices.Sort(rules)
	return strings.Join(rules, "\n"), nil
}

func validateGrammarTool(tool ChatTool) error {
	if err := ValidateChatTool(tool); err != nil {
		return err
	}
	// Dotted manual names such as store.head are literal text in both call syntaxes.
	if !textcheck.Only(tool.Function.Name, chatToolNameCharacters+".") {
		return fmt.Errorf(
			"function name %q is not tag-safe",
			tool.Function.Name,
		)
	}
	return nil
}
