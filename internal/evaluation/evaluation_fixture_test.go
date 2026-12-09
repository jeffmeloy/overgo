package evaluation

import (
	"encoding/json"
	"os"
	"testing"

	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// evaluationFixture heads each committed fixture of this package's: the layout it is written in and, in words, where
// its data came from and how much of it was kept.
type evaluationFixture struct {
	Schema string `json:"schema"`
	Source string `json:"source"`
}

// readEvaluationFixture decodes the committed fixture at path, beneath fixtures/, into target, which embeds
// evaluationFixture, and refuses a fixture written in another layout than schema or holding a field target lacks.
func readEvaluationFixture(t *testing.T, path, schema string, target any) {
	t.Helper()
	data := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, path)))(t)
	var header evaluationFixture
	testcheck.NoError(t, json.Unmarshal(data, &header))
	if header.Schema != schema || header.Source == "" {
		t.Fatalf("%s is written as %q, saying where its data came from in %d bytes; this test reads %q, which says", path, header.Schema, len(header.Source), schema)
	}
	testcheck.NoError(t, strictjson.DecodeBytes(data, target))
}
