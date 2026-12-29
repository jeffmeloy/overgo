package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
)

// Ask puts a question to a language model, with pictures as data URLs. The reply is JSON of the shape the schema gives.
type Ask func(ctx context.Context, system, question string, schema map[string]any, pictures ...string) (string, error)

// Chat makes a writer for one operation. Once thinking exhausts the
// reply budget, give the rest of this operation's requests to the JSON
// itself. A new operation starts independently.
func (st *Studio) Chat(model string) Ask {
	var truncated atomic.Bool
	return func(ctx context.Context, system, question string, schema map[string]any, pictures ...string) (string, error) {
		var asked any = question
		if len(pictures) > 0 {
			parts := []map[string]any{{"type": "text", "text": question}}
			for _, url := range pictures {
				parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]string{"url": url}})
			}
			asked = parts
		}
		// The server selects the model's sampling settings for each mode.
		// A direct reply and a thinking one can have different defaults.
		request := map[string]any{
			"model":    model,
			"messages": []map[string]any{{"role": "system", "content": system}, {"role": "user", "content": asked}},
			"response_format": map[string]any{
				"type": "json_schema", "json_schema": map[string]any{"name": "answer", "strict": true, "schema": schema},
			},
			"use_remaining_context": true,
			"chat_template_kwargs":  map[string]any{"enable_thinking": len(pictures) == 0 && system != talkRules && !truncated.Load()},
		}
		// Speaker labels are direct classification. Penalizing a repeated
		// name pushes the next line to an unrelated person.
		if system == talkRules {
			request["temperature"], request["presence_penalty"] = 0, 0
		}
		raw, _, err := st.post(ctx, "/v1/chat/completions", request)
		if err != nil {
			return "", err
		}
		var reply struct {
			Usage struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Message      struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(raw, &reply); err != nil {
			return "", fmt.Errorf("the reply of %s: %w", model, err)
		}
		if len(reply.Choices) == 0 {
			return "", fmt.Errorf("%s gave no answer", model)
		}
		choice := reply.Choices[0]
		switch choice.FinishReason {
		case "stop", "": // Some servers omit the reason. The answer still needs checking.
			return choice.Message.Content, nil
		case "length":
			truncated.Store(true)
			return "", cutOff{reply.Usage.CompletionTokens}
		default:
			return "", fmt.Errorf("%s ended the answer with %s", model, choice.FinishReason)
		}
	}
}

// cutOff is an answer that ran into the token limit.
type cutOff struct{ tokens int }

func (c cutOff) Error() string {
	if c.tokens <= 0 {
		return "the answer was cut off"
	}
	return fmt.Sprintf("the answer was cut off at %d tokens", c.tokens)
}

// better is what could be better about an answer that can be used as it is.
type better struct{ error }

// question is one question to a language model whose answer is a T.
type question[T any] struct {
	rules, about string
	choices      map[string][]string // the values a field tagged one:"name" can have
	spans        map[string][2]int   // the bounds of a number or list size tagged in:"name"
	pictures     []string            // data URLs
	check        func(*T) error      // what is wrong with an answer: the model is told, and asked again
	last         *T                  // an answer to improve on, with what is wrong with it
	wrong        string
	say          func(string) // is told why it is asked again; nil when nobody listens
}

// put asks until an answer needs nothing more. When the last one still does, the newest that can be used as it is is taken.
// Without one it begins anew, once: a book of many parts would have no script for want of one answer.
func (q question[T]) put(ctx context.Context, ask Ask) (T, error) {
	var none T
	schema := shapeOf(reflect.TypeFor[T](), "", q.choices, q.spans)
	last, wrong := "", q.wrong
	if q.last != nil {
		raw, err := json.Marshal(q.last)
		if err != nil {
			return none, err
		}
		last = string(raw)
	}
	var usable *T
	var reason, faulty error
	begun, answers := last, limitsNow().Answers.count()
	for n := range 2 * answers {
		if n == answers && usable != nil {
			break
		}
		if n > 0 && q.say != nil {
			q.say("asked again: " + strings.ReplaceAll(wrong, "\n", "; "))
		}
		if n == answers {
			last, wrong = begun, q.wrong
		}
		about := q.about
		if wrong != "" {
			about += "\n\nYOUR LAST ANSWER:\n" + last + "\n\nWHAT HAS TO CHANGE IN IT:\n" + wrong
		}
		if err := ctx.Err(); err != nil {
			return none, err
		}
		raw, err := ask(ctx, q.rules, about, schema, q.pictures...)
		if canceled := ctx.Err(); canceled != nil {
			return none, canceled
		}
		if _, ok := errors.AsType[cutOff](err); ok {
			reason, last, wrong = err, "", err.Error()+": say it in fewer words, and repeat nothing"
			continue
		}
		if err != nil {
			return none, err
		}
		var answer *T
		reason = strictjson.DecodeBytes([]byte(raw), &answer)
		if reason == nil && answer == nil {
			reason = errors.New("give the requested JSON object instead of null")
		}
		if reason == nil {
			trim(reflect.ValueOf(answer), "")
		}
		if reason == nil && q.check != nil {
			reason = q.check(answer)
		}
		if reason == nil {
			return *answer, nil
		}
		if _, ok := errors.AsType[better](reason); ok {
			usable, faulty = answer, reason
		}
		last, wrong = raw, reason.Error()
	}
	if usable != nil {
		if q.say != nil {
			q.say("taken as it is: " + strings.ReplaceAll(faulty.Error(), "\n", "; "))
		}
		return *usable, nil
	}
	return none, fmt.Errorf("no usable answer in %d: %w", 2*answers, reason)
}

// trim takes the torn end off every text that ran to the most letters its schema allows, back to its last clause, and
// empties one that says "empty": a model that was told to leave it so writes that, and a shot was then lit by "the fire;
// empty".
func trim(v reflect.Value, tag reflect.StructTag) {
	switch v.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			trim(v.Elem(), tag)
		}
	case reflect.Struct:
		for field, value := range v.Fields() {
			trim(value, field.Tag)
		}
	case reflect.Slice:
		for i := range v.Len() {
			trim(v.Index(i), reflect.StructTag(fmt.Sprintf(`max:%q one:%q`, tag.Get("each"), tag.Get("one"))))
		}
	case reflect.String:
		text := stripReasoning(v.String())
		if strings.Trim(text, ` .()"'`) == "empty" {
			v.SetString("")
			return
		}
		if text != v.String() {
			v.SetString(text)
		}
		if most, err := strconv.Atoi(tag.Get("max")); err != nil || utf8.RuneCountInString(text) < most || strings.HasSuffix(text, ".") {
			return
		}
		at := strings.LastIndexAny(text, ".;,")
		for at > 0 && titleEnd.MatchString(text[:at+1]) {
			at = strings.LastIndexAny(text[:at], ".;,")
		}
		if at > 0 {
			v.SetString(text[:at])
		} else if at := strings.LastIndex(text, " "); at > 0 {
			v.SetString(text[:at])
		}
	}
}

// Work in byte offsets of the original string, even when case folding
// would change its length. Discard an unfinished note through end of field.
func stripReasoning(text string) string {
	if !strings.Contains(text, "<") {
		return text
	}
	var parts []string
	from, depth := 0, 0
	for _, at := range thoughtTag.FindAllStringIndex(text, -1) {
		if strings.Contains(text[at[0]:at[1]], "/") {
			if depth == 0 {
				parts = nil
			} else {
				depth--
			}
		} else {
			if depth == 0 {
				parts = append(parts, strings.TrimSpace(text[from:at[0]]))
			}
			depth++
		}
		from = at[1]
	}
	if from == 0 {
		return text
	}
	if depth == 0 {
		parts = append(parts, strings.TrimSpace(text[from:]))
	}
	return strings.TrimSpace(strings.Join(parts, " "))
}

// shapeOf is the JSON schema of a Go type. Its fields' tags bound it: max:"n" is the most letters of a string or entries
// of a list, each:"n" the most letters of a list's entries, one:"name" the choices a string has, in:"name" the span a
// number or list size is in, says:"..." what it is. A field that is left out when it is empty does not have to be given.
func shapeOf(t reflect.Type, tag reflect.StructTag, choices map[string][]string, spans map[string][2]int) map[string]any {
	most, bounded := tag.Lookup("max")
	limit := func(shape map[string]any, key string) map[string]any {
		if !bounded || most == "" {
			return shape
		}
		n, err := strconv.Atoi(most)
		if err != nil {
			panic(fmt.Errorf("a field's max tag: %w", err))
		}
		shape[key] = n
		return shape
	}
	if t == reflect.TypeFor[json.RawMessage]() {
		return map[string]any{}
	}
	if t == reflect.TypeFor[artifact.ID]() {
		return map[string]any{"type": "string"}
	}
	switch t.Kind() {
	case reflect.Pointer:
		return shapeOf(t.Elem(), tag, choices, spans)
	case reflect.Struct:
		var fields inOrder
		names := []string{}
		for field := range t.Fields() {
			name, options, _ := strings.Cut(field.Tag.Get("json"), ",")
			shape := shapeOf(field.Type, field.Tag, choices, spans)
			if says := field.Tag.Get("says"); says != "" {
				shape["description"] = says
			}
			fields = append(fields, Field{name, shape})
			if options == "" {
				names = append(names, name)
			}
		}
		return map[string]any{"type": "object", "properties": fields, "required": names, "additionalProperties": false}
	case reflect.Slice:
		if set := tag.Get("one"); set != "" && len(choices[set]) == 0 {
			// A choice of nothing would let any word through.
			return map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "maxItems": 0}
		}
		entry := reflect.StructTag(fmt.Sprintf(`one:%q max:%q`, tag.Get("one"), tag.Get("each")))
		array := map[string]any{"type": "array", "items": shapeOf(t.Elem(), entry, choices, spans)}
		if span, ok := spans[tag.Get("in")]; ok {
			array["minItems"], array["maxItems"] = span[0], span[1]
		}
		return limit(array, "maxItems")
	case reflect.Bool:
		return map[string]any{"type": "boolean"}
	case reflect.Int:
		if span, bounded := spans[tag.Get("in")]; bounded {
			return map[string]any{"type": "integer", "minimum": span[0], "maximum": span[1]}
		}
		return map[string]any{"type": "integer"}
	case reflect.Float64:
		return map[string]any{"type": "number"}
	}
	// A field that has a longest length too is free where a question gives it no choices.
	if set := tag.Get("one"); set != "" && (choices[set] != nil || most == "") {
		return map[string]any{"type": "string", "enum": slices.Compact(slices.Sorted(slices.Values(choices[set])))}
	}
	return limit(map[string]any{"type": "string"}, "maxLength")
}

// Field is a member of a JSON object, with the shape of its value.
type Field struct {
	Name  string
	Shape map[string]any
}

// inOrder are the members of a JSON object in the order they are written in, which is the order a model answers in: a map's
// would be the alphabet's, and have it describe someone before it says who they are.
type inOrder []Field

// MarshalJSON writes the members in their order.
func (o inOrder) MarshalJSON() ([]byte, error) {
	written := []byte{'{'}
	for i, field := range o {
		name, err := json.Marshal(field.Name)
		if err != nil {
			return nil, err
		}
		shape, err := json.Marshal(field.Shape)
		if err != nil {
			return nil, err
		}
		if i > 0 {
			written = append(written, ',')
		}
		written = append(append(append(written, name...), ':'), shape...)
	}
	return append(written, '}'), nil
}
