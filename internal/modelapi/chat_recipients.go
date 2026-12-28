package modelapi

import (
	"errors"
	"fmt"
	"html"
	"strings"
)

// Muse's embedded template (bartowski 3c3ccdaf, render_atem) puts a
// recipient on each message. Only the first assistant prefix is supplied
// by the generation prompt. A tool is addressed by the header, never by
// markup in user-visible text.
const (
	selfHeader      = "to=self<|message|>"
	assistantPrefix = "<|start|>assistant "
	messageStart    = "<|message|>"
	messageEnd      = "<|eom|>"
	turnEnd         = "<|eot|>"
	callsEnd        = "</atem:function_calls>"
)

type recipientStream struct {
	name               string
	done, awaitingCall bool
	tools              []ChatTool
	calls              []ChatToolCall
	block              strings.Builder
	err                error
}

func (s *reasoningChannelStream) receive(final bool) (reasoning, content string) {
	r := s.recipients
	for r.err == nil && s.pending != "" {
		if r.done {
			r.err = errors.New("inference: text after end of turn")
			break
		}
		if r.name == "" {
			header, rest, ok := strings.Cut(s.pending, messageStart)
			if !ok {
				if final {
					r.err = errors.New("inference: incomplete recipient header")
				}
				break
			}
			header, prefixed := strings.CutPrefix(strings.TrimSpace(header), assistantPrefix)
			if !s.atStart && !prefixed {
				r.err = errors.New("inference: missing assistant prefix")
				break
			}
			s.atStart = false
			name, ok := strings.CutPrefix(header, "to=")
			if !ok || name == "" || strings.ContainsAny(name, "<> \t\r\n") {
				r.err = errors.New("inference: invalid recipient header")
				break
			}
			r.awaitingCall = name != "self" && name != "user" && name != "commentary"
			if r.awaitingCall && !chatToolExists(r.tools, name) {
				r.err = fmt.Errorf("inference: undeclared tool recipient %q", name)
				break
			}
			r.name = name
			s.pending = rest
		}
		// Break only at a complete control token. Partial controls and UTF-8
		// stay pending across chunks, including the boundary after a thought.
		end := strings.Index(s.pending, "<|")
		if end < 0 {
			end = len(s.pending)
			if !final {
				end = settledPrefix(s.pending, "<|")
			}
		}
		part := s.pending[:end]
		s.pending = s.pending[end:]
		switch r.name {
		case "self":
			reasoning += part
		case "user", "commentary":
			content += part
		default:
			if !r.awaitingCall && strings.TrimSpace(part) != "" {
				r.err = errors.New("inference: text after function call")
				break
			}
			if r.awaitingCall {
				r.block.WriteString(part)
				if strings.Contains(r.block.String()[max(0, r.block.Len()-len(part)-len(callsEnd)):], callsEnd) {
					call, err := parseRecipientCall(r.name, r.block.String(), r.tools)
					if err != nil {
						r.err = err
						break
					}
					r.calls = append(r.calls, call)
					r.awaitingCall = false
					r.block.Reset()
				}
			}
		}
		if r.err != nil {
			break
		}
		switch {
		case strings.HasPrefix(s.pending, messageEnd):
			s.pending = s.pending[len(messageEnd):]
		case strings.HasPrefix(s.pending, turnEnd):
			s.pending = s.pending[len(turnEnd):]
			r.done = true
		default:
			if strings.HasPrefix(s.pending, "<|") && (final || !strings.HasPrefix(messageEnd, s.pending) && !strings.HasPrefix(turnEnd, s.pending)) {
				r.err = errors.New("inference: unexpected control in recipient body")
			}
			return reasoning, content
		}
		if r.awaitingCall {
			r.err = errors.New("inference: missing function call before end of message")
			break
		}
		if r.name == "self" {
			s.closed = true
		}
		r.name = ""
	}
	return reasoning, content
}

// ATEM escapes attributes but leaves parameter text raw, including newlines,
// ampersands and less-than signs. Decode only the attribute values.
func parseRecipientCall(recipient, body string, tools []ChatTool) (ChatToolCall, error) {
	readName := func(prefix string) (string, bool) {
		start, ok := strings.CutPrefix(strings.TrimSpace(body), prefix)
		if !ok {
			return "", false
		}
		name, rest, ok := strings.Cut(start, `">`)
		body = rest
		return html.UnescapeString(name), ok && name != "" && !strings.ContainsAny(name, "\"<>")
	}
	body, ok := strings.CutPrefix(strings.TrimSpace(body), "<atem:function_calls>")
	name, valid := readName(`<atem:invoke name="`)
	if !ok || !valid || name != recipient {
		return ChatToolCall{}, errors.New("inference: function call does not match recipient")
	}
	args := map[string]any{}
	for strings.HasPrefix(strings.TrimSpace(body), "<atem:parameter") {
		key, ok := readName(`<atem:parameter name="`)
		_, duplicate := args[key]
		value, rest, closed := strings.Cut(body, "</atem:parameter>")
		if !ok || duplicate || !closed {
			return ChatToolCall{}, errors.New("inference: invalid function parameter")
		}
		args[key] = coerceToolParameter(name, key, value, tools)
		body = rest
	}
	tail, ok := strings.CutPrefix(strings.TrimSpace(body), "</atem:invoke>")
	if !ok || strings.TrimSpace(tail) != callsEnd {
		return ChatToolCall{}, errors.New("inference: invalid function ending")
	}
	return parameterCall(name, args, tools)
}
