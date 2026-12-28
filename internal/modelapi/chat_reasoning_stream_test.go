package modelapi

import (
	"strings"
	"testing"
	"unicode/utf8"

	"overgo/internal/testcheck"
)

// TestReasoningChannelStream holds a template's reasoning channel to its prompt's state: text streams as reasoning
// or content as it arrives, split anywhere, and a marker the template does not declare stays content.
func TestReasoningChannelStream(t *testing.T) {
	const template = "<|channel>thought\n<channel|>"
	t.Run("progress_before_finish", func(t *testing.T) {
		plain := testcheck.Must(newReasoningChannelStream(template, "assistant"))(t)
		if r, c := plain.accept("answer", false); r != "" || c != "answer" {
			t.Fatalf("ordinary text withheld: %q / %q", r, c)
		}
		thinking := testcheck.Must(newReasoningChannelStream(template, "assistant<|channel>thought\n"))(t)
		if r, c := thinking.accept("確認", false); r != "確認" || c != "" {
			t.Fatalf("reasoning withheld: %q / %q", r, c)
		}
	})
	for _, test := range []struct {
		name, template, prompt, output, reasoning, content string
		closed                                             bool
	}{
		{"muse-glimmer", "<|start|>assistant to=self<|message|><|eom|>", "<|start|>assistant", " to=self<|message|>確認 🙂<|eom|><|start|>assistant to=user<|message|>Mercury<|eot|>", "確認 🙂", "Mercury", true},
		{"explicit", template, "assistant", "<|channel>thought\n確認 🙂\n<channel|>réponse π", "確認 🙂", "réponse π", true},
		{"unicode_leading_space", template, "assistant", "\u2003<|channel>thought\nreason<channel|>answer", "reason", "answer", true},
		{"think", "<think></think>", "assistant", "<think>reason</think>answer", "reason", "answer", true},
		{"inkling", "<|content_thinking|><|content_text|>", "assistant", "<|content_thinking|>reason<|content_text|>answer", "reason", "answer", true},
		{"prompt_open", template, "assistant<|channel>thought\n", "example <tool_call>{}</tool_call>\n<channel|>answer", "example <tool_call>{}</tool_call>", "answer", true},
		{"plain", template, "assistant", "  answer 🙂\n", "", "  answer 🙂\n", false},
		{"prompt_closed", template, "assistant<|channel>thought\n<channel|>\n", "\nanswer", "", "\nanswer", false},
		{"literal", template, "assistant", "guide: <|channel>thought\nquoted<channel|>text", "", "guide: <|channel>thought\nquoted<channel|>text", false},
		{"undeclared", "", "assistant", "<think>literal</think>", "", "<think>literal</think>", false},
		{"historical_marker", template, "user <|channel>thought\ntext\nassistant", "answer", "", "answer", false},
		{"budget_in_thought", template, "assistant<|channel>thought\n", "unfinished thought", "unfinished thought", "", false},
		{"partial_open_literal", template, "assistant", "<|chan", "", "<|chan", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			check := func(pieces []string) {
				stream := testcheck.Must(newReasoningChannelStream(test.template, test.prompt))(t)
				var reasoning, content strings.Builder
				for _, piece := range pieces {
					r, c := stream.accept(piece, false)
					if !utf8.ValidString(r) || !utf8.ValidString(c) {
						t.Fatalf("split UTF-8: %q / %q", r, c)
					}
					reasoning.WriteString(r)
					content.WriteString(c)
				}
				r, c := stream.accept("", true)
				reasoning.WriteString(r)
				content.WriteString(c)
				if stream.closed != test.closed || reasoning.String() != test.reasoning || content.String() != test.content {
					t.Fatalf("pieces=%q: got %q / %q; want %q / %q", pieces, reasoning.String(), content.String(), test.reasoning, test.content)
				}
			}
			var bytes []string
			for index := range len(test.output) {
				bytes = append(bytes, test.output[index:index+1])
			}
			check(bytes)
			for split := range len(test.output) + 1 {
				check([]string{test.output[:split], test.output[split:]})
			}
		})
	}
}
