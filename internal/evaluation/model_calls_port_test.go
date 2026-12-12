package evaluation

// The reference's model calls (combine_sharegpt model/client.py and record.py at the pin) bound to the evaluation
// memo's recordings. It lives beside its test: no command makes a curation stage's model call yet, so the stage that
// first does (the crosswalk names them) moves it into production with its caller, as the gate requires.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
)

// referenceCommit is the reviewed reference code that answered the recorded calls (fixtures/qualification_pin.json).
const referenceCommit = "6dfb8ff66519282cc8481f4372b9642a34d47827"

// referenceConfig is the pinned golden run's configuration, which names each role's model and puts every role in
// replay mode.
var referenceConfig = struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}{"fixtures/golden/stages/config.yaml", "02a46f4c8ebe00883d68e68e9ccdf965e1189d804513661e52931f10d983b8b0"}

// referenceRoleModels is the pinned configuration's models.<role>.model for every role it configures. A role does
// not enter a call's identity: the reference keys a call by its model, path and request, so two roles naming one
// model share its recordings, as they do there.
var referenceRoleModels = map[string]string{
	"embedder": "stub-model", "audio_embedder": "stub-audio", "fluency_scorer": "stub-scorer",
	"judge": "stub-judge", "rewriter": "stub-rewriter", "tokenizer": "stub-tokenizer",
}

// referenceModelDefinition is the fixture definition a pinned model name maps to: the reference's in-repo stub
// server (tests/harness/stub_server.py) serving that name at the reviewed commit under the pinned configuration. A
// stub applies no tokenizer, template or numerical policy of its own beyond what the request carries, so nothing
// else of Overgo's model, recipe or execution enters. A name the configuration does not give a role has none.
func referenceModelDefinition(model string) (artifact.ID, error) {
	for _, configured := range referenceRoleModels {
		if configured == model {
			return artifact.JSONID(artifact.KindModelDefinition, struct {
				Reference string `json:"reference"`
				Config    any    `json:"config"`
				Model     string `json:"model"`
			}{referenceCommit, referenceConfig, model})
		}
	}
	return artifact.ID{}, fmt.Errorf("evaluation: model %q serves no role of the pinned configuration", model)
}

// modelCall is one call to a model as the reference records it: the model's name, the server path, and the request's
// canonical JSON without the model, the text its call key is taken over. Sampling settings, seeds and limits are in
// the request.
type modelCall struct {
	Model   string
	Path    string
	Request string
}

// key is the reference's call key: the SHA-256 of the canonical JSON of {model, path, request} (record.py
// call_key). The request is spliced as recorded, already canonical; the model and path are written as canonical JSON
// writes a string that needs no escape, and one that would need one is refused (none in the pin does).
func (call modelCall) key() (string, error) {
	for _, name := range []string{call.Model, call.Path} {
		if name == "" || !utf8.ValidString(name) || strings.ContainsFunc(name, func(r rune) bool { return r < 0x20 || r == '"' || r == '\\' }) {
			return "", fmt.Errorf("evaluation: %q is not a plain model name or path", name)
		}
	}
	sum := sha256.Sum256([]byte(`{"model":"` + call.Model + `","path":"` + call.Path + `","request":` + call.Request + `}`))
	return hex.EncodeToString(sum[:]), nil
}

// asked names the call's recording: the model's fixture definition and the reference's call key, which covers the
// model's name, the path and the request.
func (call modelCall) asked() (artifact.ID, error) {
	definition, err := referenceModelDefinition(call.Model)
	if err != nil {
		return artifact.ID{}, err
	}
	key, err := call.key()
	if err != nil {
		return artifact.ID{}, err
	}
	return artifact.JSONID(artifact.KindProfile, struct {
		ModelDefinition artifact.ID `json:"model_definition"`
		Call            string      `json:"call"`
	}{definition, key})
}

// recordedCall is a row of the reference's model_call table (record.py record_row): the call, its key, and the
// response as the reference stored it.
type recordedCall struct {
	Key      string `json:"key"`
	Model    string `json:"model"`
	Path     string `json:"path"`
	Request  string `json:"request"`
	Response string `json:"response"`
}

// errCallKeyMismatch is a recorded call whose key is not its own call's.
var errCallKeyMismatch = errors.New("evaluation: a recorded call's key is not of its call")

// importRecordedCall writes a recorded call into the store as the recording of its call, by its own content identity:
// a row whose key does not recompute from its model, path and request is refused. The response is kept as the text
// the reference stored.
func importRecordedCall(ctx context.Context, repository artifact.Repository, row recordedCall) (modelCall, error) {
	call := modelCall{Model: row.Model, Path: row.Path, Request: row.Request}
	key, err := call.key()
	if err != nil {
		return modelCall{}, err
	}
	if key != row.Key {
		return modelCall{}, fmt.Errorf("%w: %s recomputes as %s", errCallKeyMismatch, row.Key, key)
	}
	observed, err := call.asked()
	if err != nil {
		return modelCall{}, err
	}
	held := &answers[string]{recording: recording[string]{observed: observed, values: []string{row.Response}}, repository: repository}
	return call, held.write(ctx)
}

// replayCall is the response recorded for a call, read through a reader alone: it is built with no model and no
// client, so a call with no recording is missing evidence (errUnrecorded) and cannot be made.
func replayCall(ctx context.Context, reader artifact.Reader, call modelCall) (string, error) {
	observed, err := call.asked()
	if err != nil {
		return "", err
	}
	held, err := readRecording[string](ctx, reader, observed)
	if err != nil {
		return "", err
	}
	return held.recorded(0)
}
