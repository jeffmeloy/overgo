package main

import (
	"strings"
	"testing"
)

// TestATimedTranscriptionRefusesAProfile holds evaluate to refusing, before any file is made, a CPU profile of a timed
// transcription evaluation and two transcription manifests at once. The refusal was tested from internal/evaluation by
// go run ../../cmd/evaluate, which keyed that package's tests on the whole tree (register/sqa-699-commands).
func TestATimedTranscriptionRefusesAProfile(t *testing.T) {
	t.Parallel()
	for _, flags := range []struct {
		transcription, resource, profile, refusal string
	}{
		{"", "corpus.json", "profile.pprof", "CPU profiling is not allowed during timed transcription evaluation"},
		{"speech.json", "corpus.json", "", "select one transcription manifest"},
		{"", "corpus.json", "", ""},
		{"speech.json", "", "profile.pprof", ""},
	} {
		err := transcriptionFlagsRefused(flags.transcription, flags.resource, flags.profile)
		if flags.refusal == "" && err != nil || flags.refusal != "" && (err == nil || !strings.Contains(err.Error(), flags.refusal)) {
			t.Errorf("evaluate %+v refused with %v; want %q", flags, err, flags.refusal)
		}
	}
}
