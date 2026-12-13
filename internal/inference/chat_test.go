package inference

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"overgo/internal/gguf"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestChatMessageDecodesTextContentParts(t *testing.T) {
	var message modelapi.ChatMessage
	err := json.Unmarshal(
		[]byte(`{"role":"user","content":[{"type":"text","text":"Hello"},{"type":"input_text","text":" world"}]}`),
		&message,
	)
	testcheck.NoError(t, err)
	if message.Role != "user" || message.Content != "Hello world" {
		t.Fatalf("message = %+v", message)
	}
	var multimodal modelapi.ChatMessage
	err = json.Unmarshal(
		[]byte(`{"role":"user","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"auto"}},{"type":"input_text","text":"after"},{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}`),
		&multimodal,
	)
	testcheck.NoError(t, err)
	if multimodal.Content != "beforeafter" || len(multimodal.Media) != 2 {
		t.Fatalf("multimodal message = %+v", multimodal)
	}
	if multimodal.Media[0].Type != "image" ||
		multimodal.Media[0].TextOffset != len("before") ||
		multimodal.Media[1].Type != "audio" ||
		multimodal.Media[1].Format != "wav" ||
		multimodal.Media[1].TextOffset != len("beforeafter") {
		t.Fatalf("multimodal media = %+v", multimodal.Media)
	}
	for _, data := range []string{
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":""}}]}`,
		`{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA=="}}]}`,
		`{"role":"user","content":[{"type":"text","text":"x","extra":true}]}`,
		`{"role":"user","content":[{"type":"input_file","file_id":"x"}]}`,
		`{"role":"user"}`,
	} {
		if err := json.Unmarshal([]byte(data), &message); err == nil {
			t.Fatalf("message %s was accepted", data)
		}
	}
}

func TestFormatChatRejectsUnprojectedMedia(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: chatTestVocab(t)}}
	_, err := runner.FormatChat([]modelapi.ChatMessage{{
		Role:  "user",
		Media: []modelapi.ChatMediaPart{{Type: "image", Data: "x"}},
	}})
	if err == nil || !strings.Contains(err.Error(), "requires multimodal projection") {
		t.Fatalf("format error = %v", err)
	}
}

func TestChatMessageDecodesToolCallsAndToolResult(t *testing.T) {
	var assistant modelapi.ChatMessage
	err := json.Unmarshal(
		[]byte(`{"role":"assistant","content":null,"reasoning_content":"check","tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":{"city":"Paris"}}}]}`),
		&assistant,
	)
	testcheck.NoError(t, err)
	if assistant.Role != "assistant" ||
		assistant.Content != "" ||
		assistant.ReasoningContent != "check" ||
		len(assistant.ToolCalls) != 1 ||
		assistant.ToolCalls[0].Function.Name != "weather" ||
		assistant.ToolCalls[0].Function.Arguments != `{"city":"Paris"}` {
		t.Fatalf("assistant message = %+v", assistant)
	}
	encoded := testcheck.Must(json.Marshal(assistant))(t)
	if !strings.Contains(string(encoded), `"content":null`) {
		t.Fatalf("encoded assistant tool call = %s", encoded)
	}
	var result modelapi.ChatMessage
	testcheck.NoError(t, json.Unmarshal(
		[]byte(`{"role":"tool","tool_call_id":"call_1","name":"weather","content":"failed","is_error":true}`),
		&result,
	))
	if result.ToolCallID != "call_1" ||
		result.Name != "weather" ||
		!result.ToolResultError {
		t.Fatalf("tool result = %+v", result)
	}
	for _, data := range []string{
		`{"role":"assistant","tool_calls":[]}`,
		`{"role":"assistant","tool_calls":[{"type":"custom","function":{"name":"x","arguments":"{}"}}]}`,
		`{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"","arguments":"{}"}}]}`,
	} {
		if err := json.Unmarshal([]byte(data), &assistant); err == nil {
			t.Fatalf("message %s was accepted", data)
		}
	}
}

func TestFormatChatML(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: chatTestVocab(t)}}
	prompt := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "Hello"},
	}))(t)
	want := "<|im_start|>system\nBe concise.<|im_end|>\n" +
		"<|im_start|>user\nHello<|im_end|>\n" +
		"<|im_start|>assistant\n"
	if prompt != want {
		t.Fatalf("prompt = %q, want %q", prompt, want)
	}
}

// TestADeclaredTemplateOutranksTheBuiltInFormats: the template a model's files declare decides its prompt, over the
// built-in format its vocabulary would select; the built-in stands only where its files declare none.
func TestADeclaredTemplateOutranksTheBuiltInFormats(t *testing.T) {
	t.Parallel()
	vocab := chatTestVocab(t)
	messages := []modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "Hello"}}
	declared := &Runner{preparedModel: preparedModel{vocab: vocab, file: &gguf.File{Metadata: []gguf.Metadata{{
		Key:   "tokenizer.chat_template",
		Value: gguf.Value{Type: gguf.ValueTypeString, Data: `{% for message in messages %}[{{ message['role'] }}]{{ message['content'] }}{% endfor %}`},
	}}}}}
	if prompt, err := declared.FormatChat(messages); err != nil || prompt != "[user]Hello" {
		t.Fatalf("declared prompt = %q, %v", prompt, err)
	}
	builtIn := &Runner{preparedModel: preparedModel{vocab: vocab, file: &gguf.File{}}}
	prompt, err := builtIn.FormatChat(messages)
	if want := "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"; err != nil || prompt != want {
		t.Fatalf("built-in prompt = %q, %v, want %q", prompt, err, want)
	}
}

func TestFormatChatUsesGGUFJinjaTemplateWithoutFilesystemIncludes(t *testing.T) {
	template := `{{ bos_token }}{% for message in messages %}` +
		`[{{ message['role'] }}]{{ message['content'] }}{{ eos_token }}` +
		`{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}`
	runner := &Runner{preparedModel: preparedModel{file: &gguf.File{Metadata: []gguf.Metadata{{
		Key: "tokenizer.chat_template",
		Value: gguf.Value{
			Type: gguf.ValueTypeString,
			Data: template,
		},
	}}},
		vocab: &tokenizer.Vocab{
			Tokens: []tokenizer.Token{
				{Text: "<s>", Type: tokenizer.TokenControl},
				{Text: "</s>", Type: tokenizer.TokenControl},
			},
			BOS:    0,
			EOS:    1,
			EOT:    tokenizer.NullToken,
			EOM:    tokenizer.NullToken,
			FIMPad: tokenizer.NullToken,
			FIMRep: tokenizer.NullToken,
			FIMSep: tokenizer.NullToken,
			AddBOS: true,
		}},
	}
	got := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{
		{Role: "system", Content: "rules"},
		{Role: "user", Content: "hello"},
	}))(t)
	want := "[system]rules</s>[user]hello</s>[assistant]"
	if got != want {
		t.Fatalf("Jinja prompt = %q, want %q", got, want)
	}

	runner.file.Metadata[0].Value.Data = `{% include "C:/Windows/win.ini" %}`
	if _, err := runner.FormatChat([]modelapi.ChatMessage{{
		Role:    "user",
		Content: "hello",
	}}); err == nil {
		t.Fatal("GGUF chat template read a filesystem include")
	}
}

func TestFormatJinjaChatSupportsPinnedRuntimeExtensions(t *testing.T) {
	runner := jinjaChatTestRunner(t,
		`{{ strftime_now('%Y-%m-%d')|length }}:`+
			`{% set ns = namespace(hit=false) %}`+
			`{% for index in range(3) %}`+
			`{% if index == 2 %}{% set ns.hit = true %}{% endif %}`+
			`{% endfor %}{{ ns.hit }}`,
	)
	got := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{{Role: "user", Content: "hi"}}))(t)
	if got != "10:True" {
		t.Fatalf("extension prompt = %q, want %q", got, "10:True")
	}

	runner = jinjaChatTestRunner(t, `{{ raise_exception('roles must alternate') }}`)
	if _, err := runner.FormatChat([]modelapi.ChatMessage{{Role: "user", Content: "hi"}}); err == nil ||
		!strings.Contains(err.Error(), "roles must alternate") {
		t.Fatalf("raise_exception error = %v", err)
	}
}

func TestFormatChatTemplateTimeMatchesPinnedDirectives(t *testing.T) {
	value := time.Date(2026, time.August, 2, 17, 4, 5, 0, time.FixedZone("EDT", -4*60*60))
	got := testcheck.Must(formatChatTemplateTime(
		value,
		"%a|%A|%b|%B|%c|%d|%e|%H|%I|%j|%m|%M|%p|%S|%u|%w|%x|%X|%y|%Y|%z|%Z|%%",
	))(t)
	want := "Sun|Sunday|Aug|August|Sun Aug 02 17:04:05 2026|02| 2|17|05|214|08|04|PM|05|7|0|08/02/26|17:04:05|26|2026|-0400|EDT|%"
	if got != want {
		t.Fatalf("strftime_now = %q, want %q", got, want)
	}
	if _, err := formatChatTemplateTime(value, "%Q"); err == nil {
		t.Fatal("strftime_now accepted unsupported directive")
	}
}

func TestFormatJinjaChatSuppliesToolsAndToolCalls(t *testing.T) {
	template := `{%- for tool in tools %}{{ tool.function.name }}={{ tool.function.parameters | tojson }};{%- endfor %}` +
		`{%- for message in messages %}{{ message.role }}:{{ message.content }}` +
		`{%- for call in message.tool_calls %}[{{ call.id }}:{{ call.function.name }}({{ call.function.arguments }})]{%- endfor %};{%- endfor %}` +
		`thinking={{ enable_thinking }};generate={{ add_generation_prompt }}`
	runner := jinjaChatTestRunner(t, template)
	got := testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{
			{Role: "user", Content: "weather?"},
			{
				Role: "assistant",
				ToolCalls: []modelapi.ChatToolCall{{
					ID:   "call_1",
					Type: "function",
					Function: modelapi.ChatToolFunction{
						Name:      "weather",
						Arguments: `{"city":"Paris"}`,
					},
				}},
			},
			{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
		},
		modelapi.ChatFormatOptions{
			Tools: []modelapi.ChatTool{{
				Type: "function",
				Function: modelapi.ChatToolDefinition{
					Name:        "weather",
					Description: "Get weather",
					Parameters: map[string]any{
						"type": "object",
					},
				},
			}},
			AddGenerationPrompt: true,
			EnableThinking:      false,
		},
	))(t)
	// The call's arguments reach a template as the mapping they hold, and a
	// mapping printed bare is printed as Python prints a dict.
	want := `weather={"type": "object"};user:weather?;assistant:[call_1:weather({'city': 'Paris'})];tool:sunny;thinking=False;generate=True`
	if got != want {
		t.Fatalf("tool-aware Jinja prompt = %q, want %q", got, want)
	}
	// Integer-shaped JSON must not become an approximate float or quoted text.
	for _, args := range []string{"{\"n\":9223372036854775808}", "{\"n\":-9223372036854775809}", "{\"n\":[9223372036854775808]}", "{\"n\":}"} {
		_, err := runner.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleAssistant, ToolCalls: []modelapi.ChatToolCall{{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "number", Arguments: args}}}}}, modelapi.ChatFormatOptions{})
		if err == nil {
			t.Errorf("accepted unsupported tool arguments %s", args)
		}
	}

}

func TestFormatChatSelectsNamedToolUseTemplate(t *testing.T) {
	runner := jinjaChatTestRunner(t, `default`)
	runner.file.Metadata = append(runner.file.Metadata, gguf.Metadata{
		Key: "tokenizer.chat_template.tool_use",
		Value: gguf.Value{
			Type: gguf.ValueTypeString,
			Data: `tool={{ tools[0].function.name }}`,
		},
	})
	plain := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{{Role: "user", Content: "hi"}}))(t)
	if plain != "default" {
		t.Fatalf("plain prompt = %q", plain)
	}
	withTool := testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{{Role: "user", Content: "hi"}},
		modelapi.ChatFormatOptions{
			Tools:               []modelapi.ChatTool{toolWeatherDefinition()},
			AddGenerationPrompt: true,
			EnableThinking:      true,
		},
	))(t)
	if withTool != "tool=weather" {
		t.Fatalf("tool-use prompt = %q", withTool)
	}
}

func toolWeatherDefinition() modelapi.ChatTool {
	return modelapi.ChatTool{
		Type: "function",
		Function: modelapi.ChatToolDefinition{
			Name:        "weather",
			Description: "Get weather",
			Parameters: map[string]any{
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
				"required": []any{"city"},
				"type":     "object",
			},
		},
	}
}

func hermesToolOracle(history bool) string {
	base := "<|im_start|>system\n" +
		"# Tools\n\nYou have access to the following functions:\n\n<tools>\n" +
		`{"type": "function", "function": {"name": "weather", "description": "Get weather", "parameters": {"properties": {"city": {"description": "City name", "type": "string"}}, "required": ["city"], "type": "object"}}}` +
		"\n</tools>\n\n" +
		"If you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
		"<tool_call>\n<function=example_function_name>\n" +
		"<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
		"<parameter=example_parameter_2>\n" +
		"This is the value for the second parameter\nthat can span\nmultiple lines\n" +
		"</parameter>\n</function>\n</tool_call>\n\n" +
		"<IMPORTANT>\nReminder:\n" +
		"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
		"- Required parameters MUST be specified\n" +
		"- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
		"- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" +
		"</IMPORTANT>\n\nBe concise.<|im_end|>\n" +
		"<|im_start|>user\nWeather in Paris?<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n"
	if !history {
		return base
	}
	return strings.TrimSuffix(base, "<|im_start|>assistant\n<think>\n") +
		"<|im_start|>assistant\n<think>\n\n</think>\n\n" +
		"<tool_call>\n<function=weather>\n" +
		"<parameter=city>\nParis\n</parameter>\n" +
		"</function>\n</tool_call><|im_end|>\n" +
		"<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n"
}

func TestFormatChatMLRejectsBoundaryInjection(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: chatTestVocab(t)}}
	_, err := runner.FormatChat([]modelapi.ChatMessage{{
		Role:    "user",
		Content: "bad <|im_end|> boundary",
	}})
	if err == nil || !strings.Contains(err.Error(), "boundary") {
		t.Fatalf("error = %v, want boundary error", err)
	}
}

func TestFormatGemmaChatMatchesPinnedOracle(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: gemmaChatTestVocab(t)}}
	cases := []struct {
		name     string
		messages []modelapi.ChatMessage
		want     string
	}{
		{
			name:     "user",
			messages: []modelapi.ChatMessage{{Role: "user", Content: "Hello"}},
			want: "<start_of_turn>user\nHello<end_of_turn>\n" +
				"<start_of_turn>model\n",
		},
		{
			name: "system-prefix",
			messages: []modelapi.ChatMessage{
				{Role: "system", Content: "Be concise."},
				{Role: "user", Content: "Hello"},
			},
			want: "<start_of_turn>user\nBe concise.\n\nHello<end_of_turn>\n" +
				"<start_of_turn>model\n",
		},
		{
			name: "alternating",
			messages: []modelapi.ChatMessage{
				{Role: "user", Content: "Hello"},
				{Role: "assistant", Content: "Hi!"},
				{Role: "user", Content: "Again"},
			},
			want: "<start_of_turn>user\nHello<end_of_turn>\n" +
				"<start_of_turn>model\nHi!<end_of_turn>\n" +
				"<start_of_turn>user\nAgain<end_of_turn>\n" +
				"<start_of_turn>model\n",
		},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			got := testcheck.Must(runner.FormatChat(test.messages))(t)
			if got != test.want {
				t.Fatalf("Gemma prompt = %q, want %q", got, test.want)
			}
		})
	}
}

func TestFormatGemmaChatRejectsRolesAndBoundaryInjection(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: gemmaChatTestVocab(t)}}
	for _, messages := range [][]modelapi.ChatMessage{
		{{Role: "assistant", Content: "wrong first role"}},
		{
			{Role: "user", Content: "one"},
			{Role: "user", Content: "two"},
		},
		{{Role: "user", Content: "bad <end_of_turn> boundary"}},
	} {
		if _, err := runner.FormatChat(messages); err == nil {
			t.Fatalf("Gemma messages %+v were accepted", messages)
		}
	}
}

func TestFormatLlama3ChatMatchesPinnedTemplateVector(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: llama3ChatTestVocab(t)}}
	prompt := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{
		{Role: "system", Content: "You are a helpful assistant"},
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: "Hi there"},
		{Role: "user", Content: "Who are you"},
	}))(t)
	want := "<|start_header_id|>system<|end_header_id|>\n\n" +
		"You are a helpful assistant<|eot_id|>" +
		"<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>" +
		"<|start_header_id|>assistant<|end_header_id|>\n\nHi there<|eot_id|>" +
		"<|start_header_id|>user<|end_header_id|>\n\nWho are you<|eot_id|>" +
		"<|start_header_id|>assistant<|end_header_id|>\n\n"
	if prompt != want {
		t.Fatalf("Llama 3 prompt = %q, want %q", prompt, want)
	}
}

func TestFormatLlama3ChatRejectsRolesAndBoundaryInjection(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: llama3ChatTestVocab(t)}}
	for _, messages := range [][]modelapi.ChatMessage{
		{{Role: "assistant", Content: "wrong first role"}},
		{
			{Role: "user", Content: "one"},
			{Role: "user", Content: "two"},
		},
		{{Role: "user", Content: "bad <|eot_id|> boundary"}},
	} {
		if _, err := runner.FormatChat(messages); err == nil {
			t.Fatalf("Llama 3 messages %+v were accepted", messages)
		}
	}
}

func chatTestVocab(t *testing.T) *tokenizer.Vocab {
	t.Helper()
	file := &gguf.File{Metadata: []gguf.Metadata{
		{
			Key:   "tokenizer.ggml.model",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "gpt2"},
		},
		{
			Key:   "tokenizer.ggml.pre",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "qwen2"},
		},
		{
			Key: "tokenizer.ggml.tokens",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data:      []string{chatMLStart, chatMLEnd, "x"},
			},
		},
		{
			Key: "tokenizer.ggml.token_type",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeInt32,
				Data:      []int32{int32(tokenizer.TokenControl), int32(tokenizer.TokenControl), int32(tokenizer.TokenNormal)},
			},
		},
		{
			Key: "tokenizer.ggml.merges",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data:      []string{},
			},
		},
	}}
	vocab := testcheck.Must(tokenizer.Load(file))(t)
	return vocab
}

func jinjaChatTestRunner(t *testing.T, template string) *Runner {
	t.Helper()
	return &Runner{preparedModel: preparedModel{file: &gguf.File{Metadata: []gguf.Metadata{{
		Key: "tokenizer.chat_template",
		Value: gguf.Value{
			Type: gguf.ValueTypeString,
			Data: template,
		},
	}}},
		vocab: &tokenizer.Vocab{
			Tokens: []tokenizer.Token{
				{Text: "<s>", Type: tokenizer.TokenControl},
				{Text: "</s>", Type: tokenizer.TokenControl},
			},
			BOS:    0,
			EOS:    1,
			EOT:    tokenizer.NullToken,
			EOM:    tokenizer.NullToken,
			FIMPad: tokenizer.NullToken,
			FIMRep: tokenizer.NullToken,
			FIMSep: tokenizer.NullToken,
			AddBOS: true,
		}},
	}
}

func gemmaChatTestVocab(t *testing.T) *tokenizer.Vocab {
	t.Helper()
	file := &gguf.File{Metadata: []gguf.Metadata{
		{
			Key:   "tokenizer.ggml.model",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "gpt2"},
		},
		{
			Key:   "tokenizer.ggml.pre",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "gpt-2"},
		},
		{
			Key: "tokenizer.ggml.tokens",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data:      []string{gemmaTurnStart, gemmaTurnEnd, "x"},
			},
		},
		{
			Key: "tokenizer.ggml.token_type",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeInt32,
				Data: []int32{
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenNormal),
				},
			},
		},
		{
			Key: "tokenizer.ggml.merges",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data:      []string{},
			},
		},
	}}
	vocab := testcheck.Must(tokenizer.Load(file))(t)
	return vocab
}

func llama3ChatTestVocab(t *testing.T) *tokenizer.Vocab {
	t.Helper()
	file := &gguf.File{Metadata: []gguf.Metadata{
		{
			Key:   "tokenizer.ggml.model",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "gpt2"},
		},
		{
			Key:   "tokenizer.ggml.pre",
			Value: gguf.Value{Type: gguf.ValueTypeString, Data: "llama-bpe"},
		},
		{
			Key:   "tokenizer.ggml.bos_token_id",
			Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(0)},
		},
		{
			Key: "tokenizer.ggml.tokens",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data: []string{
					llama3BeginText,
					llama3HeaderStart,
					llama3HeaderEnd,
					llama3EndTurn,
					"x",
				},
			},
		},
		{
			Key: "tokenizer.ggml.token_type",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeInt32,
				Data: []int32{
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenControl),
					int32(tokenizer.TokenNormal),
				},
			},
		},
		{
			Key: "tokenizer.ggml.merges",
			Value: gguf.Value{
				Type:      gguf.ValueTypeArray,
				ArrayType: gguf.ValueTypeString,
				Data:      []string{},
			},
		},
	}}
	vocab := testcheck.Must(tokenizer.Load(file))(t)
	return vocab
}
