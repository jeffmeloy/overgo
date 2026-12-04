package overgodb

import "testing"

// TestRSIStorageClassContract holds the ownership rules to their
// definitions: coordination-shaped schemas are operational signals.
func TestRSIStorageClassContract(t *testing.T) {
	t.Parallel()
	for _, schema := range []string{
		"overgo/agent-heartbeat/v1", "overgo/session-wakeup/v1",
		"overgo/queue-poll/v1", "overgo/partial-output/v1", "overgo/liveness-probe/v1",
	} {
		if !IsOperationalSignalSchema(schema) {
			t.Fatalf("signal schema %q is not an operational signal", schema)
		}
	}
}
