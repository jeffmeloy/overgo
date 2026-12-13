package servingattempt

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAHandoffIsReadInEitherFormItsBuildWrote holds ReadHandoff to the two forms builds have written: the list builds
// write since SQA-739, and the one attempt ID, a JSON string, builds wrote before it. Each is read strictly: a number,
// a string that names no attempt, a value with more after it and an object are refused, and a file no build wrote is the
// error that says it is not there.
func TestAHandoffIsReadInEitherFormItsBuildWrote(t *testing.T) {
	t.Parallel()
	first, second := testutil.ArtifactID(t, artifact.KindEvidence, "first attempt"), testutil.ArtifactID(t, artifact.KindEvidence, "second attempt")
	dir := t.TempDir()
	write := func(name, data string) string {
		path := filepath.Join(dir, name)
		testcheck.NoError(t, os.WriteFile(path, []byte(data), 0o600))
		return path
	}
	for path, want := range map[string][]artifact.ID{
		write("list.json", `["`+first.String()+`","`+second.String()+`"]`): {first, second},
		write("one.json", ` "`+first.String()+`"`+"\n"):                    {first},
	} {
		if got, err := ReadHandoff(path); err != nil || !slices.Equal(got, want) {
			t.Errorf("%s reads as %v (%v), want %v", filepath.Base(path), got, err, want)
		}
	}
	for _, data := range []string{`7`, `"not an attempt"`, `"` + first.String() + `" "` + second.String() + `"`, `{"attempt":"` + first.String() + `"}`} {
		if got, err := ReadHandoff(write("refused.json", data)); err == nil {
			t.Errorf("the handoff %s reads as %v, want it refused", data, got)
		}
	}
	if _, err := ReadHandoff(filepath.Join(dir, "absent.json")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a handoff no build wrote reads as %v, want it not there", err)
	}
}
