package speechactivity

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAPagesRequestIsGivenItsRecordingAndTheServersBounds holds CarriedRequest (page-voice/hears-stop). A page's
// request names a recording the store holds, and the detector's carries the recording's bytes and the bounds it runs
// within: the named recording's bytes are read from the store and the bounds are the server's, none of them the
// page's. A request that carries its recording is returned as it came, so every other caller's runs as it did. A
// name of what is no sound, and of what the store does not hold, is refused by what it names.
func TestAPagesRequestIsGivenItsRecordingAndTheServersBounds(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	kept := func(data []byte, mediaType string) artifact.ID {
		id := testutil.ArtifactBytesID(t, artifact.KindFile, data)
		testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{
			Key: "carried/" + id.String(), Contents: []artifact.Content{{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: mediaType}, Data: data}},
		}))(t)
		return id
	}
	sound := []byte("the bytes of a recording")
	recording, picture := kept(sound, "audio/wav"), kept([]byte("the bytes of a picture"), "image/png")
	named := func(id artifact.ID) string { return `{"recording":"` + id.String() + `"}` }

	var carried DetectionRequest
	testcheck.NoError(t, json.Unmarshal([]byte(testcheck.Must(CarriedRequest(t.Context(), store, named(recording)))(t)), &carried))
	if !bytes.Equal(carried.Audio, sound) || carried.MaximumSamples != PageSamples || carried.MemoryBytes != PageMemoryBytes || len(carried.Policy) != 0 {
		t.Fatalf("the page's request became %d bytes of sound within %d samples and %d bytes of memory, policy %s", len(carried.Audio), carried.MaximumSamples, carried.MemoryBytes, carried.Policy)
	}
	if err := ValidateDetectionRequest(carried); err != nil {
		t.Fatalf("the request made for a page is refused: %v", err)
	}
	whole := `{"audio":"AAAA","maximum_samples":3,"memory_bytes":4096}`
	if same := testcheck.Must(CarriedRequest(t.Context(), store, whole))(t); same != whole {
		t.Fatalf("a request that carries its recording became %s", same)
	}
	if _, err := CarriedRequest(t.Context(), store, named(picture)); err == nil || !strings.Contains(err.Error(), "not sound") {
		t.Fatalf("a request that names a picture: %v", err)
	}
	if _, err := CarriedRequest(t.Context(), store, named(testutil.ArtifactID(t, artifact.KindFile, "never stored"))); err == nil || !strings.Contains(err.Error(), "absent") {
		t.Fatalf("a request that names what the store does not hold: %v", err)
	}
}
