package speechrecognitiontest

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// CaptureTensors opens the tensors of the speech capture labelled label where cmd/speech-capture writes them, the data
// root's references, read by name and held to the SHA-256 the capture's record names; the test's cleanup closes them.
// The audio acceptances had located them through the live store (store-pins/audio-references).
func CaptureTensors(t testing.TB, label, digest string) *safetensors.Source {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	tensors := testcheck.Must(safetensors.OpenSource(filepath.Join(roots.References(), "speech-captures", label)))(t)
	t.Cleanup(func() { testcheck.NoError(t, tensors.Close()) })
	digests := testcheck.Must(tensors.ShardDigests())(t)
	if len(digests) != 1 || hex.EncodeToString(digests[0].Digest[:]) != digest {
		t.Fatalf("the capture %s's tensors are not the one file of SHA-256 %s its record names", label, digest)
	}
	return tensors
}

// ModelDirectory is the folder of the data root's models root that holds model, by the name internal/audioparity's
// registrations give it (testdata/registered_models.json): the audio acceptances read a model's files there by name,
// read-only, where they had located them through the live store. The caller holds the files to the identities its
// record names; a model no registration names fails the test.
func ModelDirectory(t testing.TB, model artifact.ID) string {
	t.Helper()
	var registrations []struct {
		Directory string      `json:"directory"`
		Model     artifact.ID `json:"model"`
	}
	data := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "internal", "audioparity", "testdata", "registered_models.json")))(t)
	testcheck.NoError(t, json.Unmarshal(data, &registrations))
	for _, registration := range registrations {
		if registration.Model == model {
			return filepath.Join(testcheck.Must(dataroot.Resolve())(t).Models, registration.Directory)
		}
	}
	t.Fatalf("no audio model registration names %s", model)
	return ""
}
