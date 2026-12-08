package plan

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestControlVocabularyNamesNoPerson holds the control records' codes free of persons, as the doctrine is.
func TestControlVocabularyNamesNoPerson(t *testing.T) {
	t.Parallel()
	for _, code := range append(slices.Clone(stopKinds), ResumeCode) {
		for part := range strings.SplitSeq(code, "-") {
			if slices.Contains([]string{"user", "operator", "owner", "human"}, part) {
				t.Errorf("control code %q names a person", code)
			}
		}
	}
}

// TestLegacyStopKeepsItsIdentity holds a stop file written in the codes the current ones replaced to the identity its
// stop was issued with: the stop reads with its written ID, shows in the current codes, and its written ID resumes it,
// writing the current codes alone.
func TestLegacyStopKeepsItsIdentity(t *testing.T) {
	t.Parallel()
	root, event := stopFixture(t)
	event.ReasonCode = "user-stop"
	stop := testcheck.Must(identify(event))(t)
	data := testcheck.Must(json.MarshalIndent(stopState{Current: event}, "", "  "))(t)
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	path := filepath.Join(root, processlock.StateDirectory, processlock.StopRecord.Name())
	testcheck.NoError(t, os.WriteFile(path, data, stopFileMode))
	current, err := ReadStop(t.Context(), root, orchestrationHead, ExecutionInteractive)
	if err != nil || current.State != stopActive || !current.Blocked || current.ID != stop.ID {
		t.Fatalf("a stop written as user-stop reads as %+v (%v), want the active stop %s", current, err, stop.ID)
	}
	if shown := current.String(); !strings.Contains(shown, "reason="+StopRequested+": ") || strings.Contains(shown, "user-stop") {
		t.Fatalf("the stop shows as %s, want the current codes", shown)
	}
	resume := event
	resume.Kind, resume.ReasonCode, resume.Detail, resume.Previous = ControlResume, ResumeCode, "continue", stop.ID
	recordStop(t, resume)
	written := testcheck.Must(os.ReadFile(path))(t)
	if strings.Contains(string(written), "user-stop") || !strings.Contains(string(written), `"reason_code": "resume"`) {
		t.Fatalf("the resume wrote %s, want the current codes alone", written)
	}
	resumed, err := ReadStop(t.Context(), root, orchestrationHead, ExecutionInteractive)
	if err != nil || resumed.State != stopResumed || resumed.Blocked || resumed.RequireExecution() != nil {
		t.Fatalf("the resumed stop reads as %+v (%v)", resumed, err)
	}
}
