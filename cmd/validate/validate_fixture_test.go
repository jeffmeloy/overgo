package main

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// validateFixture heads each committed fixture of this package's: the layout it is written in and, in words, where
// its data came from and how much of it was kept.
type validateFixture struct {
	Schema string `json:"schema"`
	Source string `json:"source"`
}

// readValidateFixture decodes the committed fixture at path, beneath fixtures/, into target, which embeds
// validateFixture, and refuses a fixture written in another layout than schema or holding a field target lacks. A
// fixture names an artifact by a label, "@kind:label", where the store named it by its identity; the label decodes as
// the identity an artifact of that kind holding the label's bytes has, so every identity a test compares is the
// fixture's own and none is the store's.
func readValidateFixture(t *testing.T, path, schema string, target any) {
	t.Helper()
	data := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, path)))(t)
	var header validateFixture
	testcheck.NoError(t, json.Unmarshal(data, &header))
	if header.Schema != schema || header.Source == "" {
		t.Fatalf("%s is written as %q, saying where its data came from in %d bytes; this test reads %q, which says", path, header.Schema, len(header.Source), schema)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var document any
	testcheck.NoError(t, decoder.Decode(&document))
	labelled := testcheck.Must(json.Marshal(labelledIdentities(t, document)))(t)
	testcheck.NoError(t, strictjson.DecodeBytes(labelled, target))
}

// labelledIdentities is value, decoded JSON, with each label "@kind:label" it holds as a whole string in place of the
// identity it stands for.
func labelledIdentities(t *testing.T, value any) any {
	t.Helper()
	switch typed := value.(type) {
	case map[string]any:
		for key, inner := range typed {
			typed[key] = labelledIdentities(t, inner)
		}
	case []any:
		for index, inner := range typed {
			typed[index] = labelledIdentities(t, inner)
		}
	case string:
		name, label, labelled := strings.Cut(strings.TrimPrefix(typed, "@"), ":")
		if kind, err := artifact.ParseKind(name); labelled && err == nil && strings.HasPrefix(typed, "@") {
			return testutil.ArtifactID(t, kind, label).String()
		}
	}
	return value
}
