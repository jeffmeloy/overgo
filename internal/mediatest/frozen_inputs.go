package mediatest

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// frozenInputs is the folder a frozen generation request is kept in by the SHA-256 of its bytes: the repository's
// fixtures hold the requests the store had kept inline, a few kilobytes, and the data root's references the ones it had
// kept as blobs, up to 22 MB, hard-linked there from the store once (store-pins/frozen-inputs).
const frozenInputs = "frozen-inputs"

// FrozenInput is the frozen generation request id names, read from the repository's fixtures or else the data root's
// references (frozenInputs) and held to its digest. A frozen generation test reads its inputs here: it had read them
// from the live store.
func FrozenInput(t testing.TB, id artifact.ID) artifact.Content {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	return testcheck.Must(frozenInput(id, filepath.Join(testcheck.RepoRoot(t), "fixtures", frozenInputs), filepath.Join(roots.RoleRoot(dataroot.RoleReferences), frozenInputs)))(t)
}

// frozenInput reads id's bytes from the first of directories that holds them, named by their digest, as a JSON content
// held to id.
func frozenInput(id artifact.ID, directories ...string) (artifact.Content, error) {
	for _, directory := range directories {
		data, err := os.ReadFile(dataroot.ReadPath(filepath.Join(directory, id.DigestHex())))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return artifact.Content{}, err
		}
		content := artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: artifact.JSONMediaType}, Data: data}
		return content, content.Validate()
	}
	return artifact.Content{}, fmt.Errorf("mediatest: no frozen input %s in %v", id, directories)
}
