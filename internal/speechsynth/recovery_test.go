package speechsynth

import (
	"testing"

	"overgo/internal/overgodb"
)

func closeSpeechTestStore(t *testing.T, store **overgodb.Store) {
	t.Helper()
	if *store != nil {
		if err := (*store).Close(); err != nil {
			t.Error(err)
		}
	}
}
