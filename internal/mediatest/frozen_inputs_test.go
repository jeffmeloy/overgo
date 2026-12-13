package mediatest

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestAFrozenInputMatchesItsDigest holds a frozen request to the bytes its name gives (store-pins/frozen-inputs): read
// from the first folder that keeps it, as JSON content of its own identity; bytes that are not the named request, or a
// request no folder keeps, fail.
func TestAFrozenInputMatchesItsDigest(t *testing.T) {
	t.Parallel()
	request := []byte(`{"prompt":"a fox","steps":4}`)
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, request))(t)
	fixtures, references := t.TempDir(), t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(references, id.DigestHex()), request, 0o600))
	content := testcheck.Must(frozenInput(id, fixtures, references))(t)
	if content.Descriptor.ID != id || content.Descriptor.Size != uint64(len(request)) || content.Descriptor.MediaType != artifact.JSONMediaType || string(content.Data) != string(request) {
		t.Fatalf("the frozen input reads as %+v", content.Descriptor)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(fixtures, id.DigestHex()), []byte(`{"prompt":"a hen","steps":4}`), 0o600))
	if _, err := frozenInput(id, fixtures, references); err == nil {
		t.Fatal("bytes that are not the named request were read as it")
	}
	missing := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte(`{}`)))(t)
	if _, err := frozenInput(missing, fixtures, references); err == nil {
		t.Fatal("a request no folder keeps was read")
	}
}
