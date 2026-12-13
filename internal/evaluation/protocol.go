package evaluation

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/tokenizer"
)

// ProtocolInput is what a protocol acceptance sends through the serving handlers (cmd/recipe verify -protocol): its
// cases, the exact identity of each repository file they send, by its path, and, where the answers they expect were
// read under one, the video sampling the serving holds to.
type ProtocolInput struct {
	Video *ProtocolVideo         `json:"video,omitzero"`
	Media map[string]artifact.ID `json:"media,omitzero"`
	Cases []ProtocolCase         `json:"cases"`
}

// ProtocolVideo is the sampling a protocol's clips are served under: the frames a second the serving reads and the most
// it keeps.
type ProtocolVideo struct {
	FPS       float64 `json:"fps"`
	MaxFrames int     `json:"max_frames"`
}

// ProtocolCase is one request a protocol acceptance sends, with what an independent reader expects of it: one answer,
// or several it accepts (a native reference's float32 and bfloat16 outputs), and where it recorded them, the prompt
// tokens the served request must prepare. A case that cancels hangs up once streamed content reaches it. A body string
// may end in "@base64:<path>", naming a repository file the input holds to its identity, sent there as its bytes in
// base64 (a data URI's payload, or an audio part's data), so a file many cases send is kept once (MediaFiles, Resolve).
type ProtocolCase struct {
	Name      string              `json:"name"`
	Route     string              `json:"route"`
	Body      json.RawMessage     `json:"body"`
	Expected  string              `json:"expected,omitzero"`
	Accepted  []string            `json:"accepted_answers,omitzero"`
	PromptIDs []tokenizer.TokenID `json:"prompt_ids,omitzero"`
	Cancel    bool                `json:"cancel,omitzero"`
}

// protocolMedia ends a body string with the repository file a case sends there in base64.
const protocolMedia = "@base64:"

// ParseProtocolInput reads a protocol input, refusing one that lists no case, sends a file it holds to no identity, or
// holds one its cases do not send.
func ParseProtocolInput(data []byte) (ProtocolInput, error) {
	var input ProtocolInput
	if err := strictjson.DecodeBytes(data, &input); err != nil {
		return ProtocolInput{}, fmt.Errorf("evaluation: protocol input: %w", err)
	}
	if len(input.Cases) == 0 {
		return ProtocolInput{}, errors.New("evaluation: the protocol input lists no cases")
	}
	sent := map[string]bool{}
	if _, err := input.rewrite(func(name string) (string, error) {
		if identity := input.Media[name]; identity.Kind() != artifact.KindFile {
			return "", fmt.Errorf("evaluation: the protocol input sends %s, which it holds to no file identity", name)
		}
		sent[name] = true
		return "", nil
	}); err != nil {
		return ProtocolInput{}, err
	}
	if len(sent) != len(input.Media) {
		return ProtocolInput{}, errors.New("evaluation: the protocol input holds media its cases do not send")
	}
	return input, nil
}

// Answers says whether answer is what the case expects: its one answer, or one of those it accepts.
func (c ProtocolCase) Answers(answer string) bool {
	if len(c.Accepted) > 0 {
		return slices.Contains(c.Accepted, answer)
	}
	return answer == c.Expected
}

// MediaFiles are the repository files the input's cases send, by path: what a run of the protocol reads beside it.
func (p ProtocolInput) MediaFiles() []string {
	return slices.Sorted(maps.Keys(p.Media))
}

// Resolve is the input with every file its cases name sent in base64 where they name it, read by read by the repository
// path the case names and refused unless its bytes are the identity the input holds it to.
func (p ProtocolInput) Resolve(read func(name string) ([]byte, error)) (ProtocolInput, error) {
	return p.rewrite(func(name string) (string, error) {
		data, err := read(name)
		if err != nil {
			return "", err
		}
		if identity, err := artifact.IdentifyBytes(artifact.KindFile, data); err != nil || identity != p.Media[name] {
			return "", errors.Join(err, fmt.Errorf("evaluation: %s is %s, not the %s the protocol input holds it to", name, identity, p.Media[name]))
		}
		return base64.StdEncoding.EncodeToString(data), nil
	})
}

// rewrite is the input with each body string that names a file replaced by what replace gives for it.
func (p ProtocolInput) rewrite(replace func(name string) (string, error)) (ProtocolInput, error) {
	resolved := ProtocolInput{Video: p.Video, Media: p.Media, Cases: make([]ProtocolCase, len(p.Cases))}
	for index, test := range p.Cases {
		var body any
		if err := json.Unmarshal(test.Body, &body); err != nil {
			return ProtocolInput{}, fmt.Errorf("evaluation: protocol case %s body: %w", test.Name, err)
		}
		body, err := rewriteValue(body, replace)
		if err != nil {
			return ProtocolInput{}, fmt.Errorf("evaluation: protocol case %s: %w", test.Name, err)
		}
		test.Body, err = json.Marshal(body)
		if err != nil {
			return ProtocolInput{}, err
		}
		resolved.Cases[index] = test
	}
	return resolved, nil
}

// rewriteValue walks a decoded body, replacing the file each string names by what replace gives for it.
func rewriteValue(value any, replace func(name string) (string, error)) (any, error) {
	switch typed := value.(type) {
	case string:
		if prefix, name, named := strings.Cut(typed, protocolMedia); named {
			encoded, err := replace(name)
			return prefix + encoded, err
		}
	case []any:
		for index, item := range typed {
			rewritten, err := rewriteValue(item, replace)
			if err != nil {
				return nil, err
			}
			typed[index] = rewritten
		}
	case map[string]any:
		for key, item := range typed {
			rewritten, err := rewriteValue(item, replace)
			if err != nil {
				return nil, err
			}
			typed[key] = rewritten
		}
	}
	return value, nil
}
