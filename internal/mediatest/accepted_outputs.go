package mediatest

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// AcceptedCoveragePath is the image and video coverage, whose cases bind each frozen generation request to the output
// accepted for it, its run and its review. A frozen generation test reads the output it is held to there
// (AcceptedOutput), never a copy of its digest.
const AcceptedCoveragePath = "docs/verification/image-video-coverage.json"

// acceptedCase is one case of the coverage: the frozen request's name and the output accepted for it.
type acceptedCase struct {
	Case   string
	Output artifact.ID
}

// AcceptedOutput is the SHA-256 of the output the coverage accepted for the case named name (for example
// "Wan2.1-T2V-1.3B/video-gen/1"), the name of its sample under assets.
func AcceptedOutput(t testing.TB, name string) string {
	t.Helper()
	var coverage struct{ Cases []acceptedCase }
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), AcceptedCoveragePath)))(t), &coverage))
	at := slices.IndexFunc(coverage.Cases, func(accepted acceptedCase) bool { return accepted.Case == name })
	if at < 0 {
		t.Fatalf("%s accepts no output for the case %s", AcceptedCoveragePath, name)
	}
	return coverage.Cases[at].Output.DigestHex()
}
