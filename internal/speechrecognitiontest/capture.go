package speechrecognitiontest

import (
	"context"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// capturePath returns where the capture file source records as id lies,
// failing when no recorded location exists or source cannot be read.
func capturePath(ctx context.Context, source artifact.Reader, id artifact.ID) (string, error) {
	if _, err := source.Locations(ctx, id); err != nil {
		return "", err
	}
	return artifact.AvailablePath(ctx, source, id, artifact.LocationFile)
}

// CaptureFile returns where the speech capture file source records as id lies,
// failing the test when its bytes are missing or the source cannot be read.
func CaptureFile(t testing.TB, source artifact.Reader, id artifact.ID) string {
	t.Helper()
	return testcheck.Must(capturePath(t.Context(), source, id))(t)
}
