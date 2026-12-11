package modeltest

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
	"overgo/internal/testutil"
)

// lookupChild names, to a process of this test binary, the store whose models TestATestStatsOnlyTheModelItNames looks up.
const lookupChild = "OVERGO_MODELTEST_LOOKUP_STORE"

// TestATestStatsOnlyTheModelItNames holds a test's lookup of a registered model to looking at the model it names alone
// (SQA-745): a model directory found by its name, and a GGUF found by its architecture, leave every other registered
// model unread in the test's log, the log go test keeps a pass by, so an edit to another model owes the test nothing.
// Every registered model had been looked at, and 150 real-model tests were owed a rerun by an edit to any of 35 models
// they never used. The lookup runs in a process of this binary that keeps such a log.
func TestATestStatsOnlyTheModelItNames(t *testing.T) {
	t.Parallel()
	if store := os.Getenv(lookupChild); store != "" {
		models := dataroot.ForBase(filepath.Dir(store)).Models
		if directory := testcheck.Must(registeredDirectory(t.Context(), store, "wanted"))(t); directory != filepath.Join(models, "wanted") {
			t.Fatalf("the model named wanted is found at %q", directory)
		}
		locations := testcheck.Must(registeredLocations(t.Context(), store))(t)
		if smallest := testcheck.Must(smallestGGUF(locations, "fixture"))(t); smallest != filepath.Join(models, "wanted.gguf") {
			t.Fatalf("the GGUF declaring the fixture architecture is found at %q", smallest)
		}
		return
	}
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	var header bytes.Buffer
	testcheck.NoError(t, gguf.Write(&header, []gguf.Metadata{{Key: architectureKey, Value: gguf.Value{Type: gguf.ValueTypeString, Data: "fixture"}}}, nil, gguf.WriteOptions{}))
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "wanted"), "weights.bin", "weights")
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "other"), "weights.bin", "other weights")
	testcheck.WriteTextFile(t, roots.Models, "wanted.gguf", header.String())
	testcheck.WriteTextFile(t, roots.Models, "other.bin", "other single-file weights")
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	for name, location := range map[string]artifact.Location{
		"wanted":      {Kind: artifact.LocationDirectory, Value: filepath.Join(roots.Models, "wanted")},
		"other":       {Kind: artifact.LocationDirectory, Value: filepath.Join(roots.Models, "other")},
		"wanted.gguf": {Kind: artifact.LocationFile, Value: filepath.Join(roots.Models, "wanted.gguf")},
		"other.bin":   {Kind: artifact.LocationFile, Value: filepath.Join(roots.Models, "other.bin")},
	} {
		component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte(name))
		manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: component}}))(t)
		location.Artifact = manifest.ID
		_, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "fixture/modeltest/" + name,
			Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(name))}}, Manifests: []artifact.Manifest{manifest},
			Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}})
		testcheck.NoError(t, err)
	}
	testcheck.NoError(t, store.Close())
	testLog := filepath.Join(t.TempDir(), "test.log")
	child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestATestStatsOnlyTheModelItNames$", "-test.testlogfile="+testLog)
	child.Env = append(os.Environ(), lookupChild+"="+roots.Store)
	if output, err := child.CombinedOutput(); err != nil {
		t.Fatalf("the lookup failed: %v\n%s", err, output)
	}
	reads := testcheck.Must(testevidence.LoggedReads(testLog, testcheck.Must(os.Getwd())(t)))(t)
	for _, paths := range []map[string]bool{reads.Opened, reads.Looked} {
		for path := range paths {
			if strings.Contains(path, filepath.Join(roots.Models, "other")) {
				t.Errorf("the lookup of the model named wanted and the fixture GGUF read %s", path)
			}
		}
	}
}
