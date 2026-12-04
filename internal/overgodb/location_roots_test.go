package overgodb

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestAStoreRefusesAbsoluteLocationsOnWrite verifies SQA-622: the store records
// only managed:<role>/<relative> file/directory locations and refuses any
// absolute or host path on write while still permitting remote locations and
// removals.
func TestAStoreRefusesAbsoluteLocationsOnWrite(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	store := testcheck.Must(Create(filepath.Join(base, "overgodb-store")))(t)
	defer store.Close()

	located := func(name string, kind artifact.LocationKind, value string, action artifact.LocationAction) error {
		descriptor := fixtureDescriptor(t, artifact.KindFile, name)
		_, err := store.Commit(t.Context(), artifact.Batch{
			Key: fmt.Sprintf("fixture/managed/%s/%d", name, action), Artifacts: []artifact.Descriptor{descriptor},
			Locations: []artifact.LocationEvent{{Location: artifact.Location{Artifact: descriptor.ID, Kind: kind, Value: value}, Action: action}},
		})
		return err
	}

	if err := located("managed-file", artifact.LocationFile, "managed:models/wan/weights.safetensors", artifact.LocationAdd); err != nil {
		t.Errorf("a managed file location was refused: %v", err)
	}
	if err := located("managed-dir", artifact.LocationDirectory, "managed:models/wan", artifact.LocationAdd); err != nil {
		t.Errorf("a managed directory location was refused: %v", err)
	}
	if err := located("remote", artifact.LocationRemote, "remote://lane/model", artifact.LocationAdd); err != nil {
		t.Errorf("a remote location was refused: %v", err)
	}

	for name, bad := range map[string]string{
		"host-path":    filepath.Join(base, "models", "wan", "weights.safetensors"),
		"windows-path": `C:\Users\jeffm\overgo_data\models\wan`,
		"plain-rel":    "models/wan",
	} {
		if err := located(name, artifact.LocationFile, bad, artifact.LocationAdd); err == nil || !strings.Contains(err.Error(), bad) {
			t.Errorf("%s (%q): err = %v, want refusal naming path", name, bad, err)
		}
		_, found, err := store.Artifact(t.Context(), fixtureDescriptor(t, artifact.KindFile, name).ID)
		testcheck.NoError(t, err)
		if found {
			t.Errorf("%s: refused batch's artifact was committed", name)
		}
	}

	// Removing a historical absolute path is not refused by the write gate.
	removeBatch := artifact.Batch{
		Key: "fixture/managed/remove-legacy",
		Locations: []artifact.LocationEvent{{
			Location: artifact.Location{Artifact: fixtureDescriptor(t, artifact.KindFile, "remove-legacy").ID, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\old.gguf`},
			Action:   artifact.LocationRemove,
		}},
	}
	if err := refuseAbsoluteLocations(removeBatch); err != nil {
		t.Errorf("removing a historical path was refused by the write gate: %v", err)
	}
}
