package speechrecognitiontest

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// locationReader is a capture source that records each capture's locations and nothing else, failing where refusal is
// set.
type locationReader struct {
	artifact.Reader
	locations map[artifact.ID][]artifact.Location
	refusal   error
}

func (r locationReader) Locations(_ context.Context, id artifact.ID) ([]artifact.Location, error) {
	return r.locations[id], r.refusal
}

// TestCapturePathRequiresAvailableBytes verifies that CaptureFile resolves
// present capture bytes and fails when recorded bytes are missing or unreadable.
func TestCapturePathRequiresAvailableBytes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	present := filepath.Join(root, "tensors.safetensors")
	testcheck.NoError(t, os.WriteFile(present, []byte("captured"), 0o600))
	missing := testcheck.Must(artifact.ParseID("file:sha256:" + strings.Repeat("b", 64)))(t)
	kept := testcheck.Must(artifact.ParseID("file:sha256:" + strings.Repeat("c", 64)))(t)
	reader := locationReader{locations: map[artifact.ID][]artifact.Location{
		missing: {{Artifact: missing, Kind: artifact.LocationFile, Value: filepath.Join(root, "removed", "tensors.safetensors")}},
		kept:    {{Artifact: kept, Kind: artifact.LocationFile, Value: present}},
	}}
	if path, err := capturePath(t.Context(), reader, kept); !strings.HasSuffix(path, "tensors.safetensors") || err != nil {
		t.Errorf("present capture gives %q, %v; want its file", path, err)
	}
	if _, err := capturePath(t.Context(), reader, missing); err == nil {
		t.Errorf("missing capture returned nil error; want hard failure")
	}
	refusing := reader
	refusing.refusal = errors.New("the store cannot be read")
	if _, err := capturePath(t.Context(), refusing, kept); err == nil {
		t.Errorf("unreadable source returned nil error; want its error")
	}
}
