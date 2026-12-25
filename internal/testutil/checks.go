package testutil

import (
	"encoding/json"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// ParseID parses value as an artifact identity, ending the test when it is none.
func ParseID(t testing.TB, value string) artifact.ID {
	t.Helper()
	id, err := artifact.ParseID(value)
	testcheck.NoError(t, err)
	return id
}

// JSON is value encoded as JSON.
func JSON(t testing.TB, value any) string {
	t.Helper()
	encoded, err := json.Marshal(value)
	testcheck.NoError(t, err)
	return string(encoded)
}

// Closer closes what a test opened, for the test's cleanup, reporting a close that fails.
func Closer(t testing.TB, opened interface{ Close() error }) func() {
	return func() {
		if err := opened.Close(); err != nil {
			t.Error(err)
		}
	}
}
