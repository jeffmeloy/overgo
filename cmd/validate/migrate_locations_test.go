package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestMigrateLocationsPaginatesAndVerifiesDirectoryViews(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	base := t.TempDir()
	storeRoot := filepath.Join(base, "overgodb-store")
	modelsRoot := filepath.Join(base, "models_base")
	datasetsRoot := filepath.Join(base, "datasets")
	modelDir := filepath.Join(modelsRoot, "gemma-4-12B-it-fp8")
	amiDir := filepath.Join(datasetsRoot, "ami")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	testcheck.NoError(t, os.MkdirAll(amiDir, 0o700))

	fileOne := filepath.Join(modelsRoot, "one.bin")
	fileTwo := filepath.Join(modelsRoot, "two.bin")
	testcheck.NoError(t, os.WriteFile(fileOne, []byte("alpha-bytes"), 0o600))
	testcheck.NoError(t, os.WriteFile(fileTwo, []byte("beta-bytes"), 0o600))
	idOne := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, fileOne))(t)
	idTwo := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, fileTwo))(t)
	idSuperseded := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("older-alpha-bytes")))(t)
	idAMI := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, []byte("ami")))(t)
	idView := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("gemma-view")))(t)

	store := overgodbtest.Create(t, storeRoot)
	_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key: "fixture/migrate-locations/seed",
		Artifacts: []artifact.Descriptor{
			{ID: idOne, Size: uint64(len("alpha-bytes"))},
			{ID: idTwo, Size: uint64(len("beta-bytes"))},
			{ID: idSuperseded, Size: uint64(len("older-alpha-bytes"))},
			{ID: idAMI, Size: 3},
			{ID: idView, Size: 10},
		},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: idOne, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\one.bin`}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: idOne, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\legacy_home\models\one.bin`}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: idSuperseded, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\one.bin`}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: idTwo, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\two.bin`}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: idAMI, Kind: artifact.LocationDirectory, Value: `C:\Users\jeffm\legacy_home\docs\repodb\content\ami`}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: idView, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\legacy_home\models\gemma-4-12B-it-fp8`}, Action: artifact.LocationAdd},
		},
	}))(t)
	testcheck.NoError(t, store.Close())

	roots := dataroot.Roots{Store: storeRoot, Models: modelsRoot, Datasets: datasetsRoot}
	mappings := []artifact.LegacyPathMapping{
		{Prefix: `C:\Users\jeffm\overgo_data\models`, Role: dataroot.RoleModels},
		{Prefix: `C:\Users\jeffm\legacy_home\models`, Role: dataroot.RoleModels},
		{Prefix: `C:\Users\jeffm\legacy_home\docs\repodb\content\ami`, Role: dataroot.RoleDatasets, Relative: "ami"},
	}

	// Mismatched directory view identity refuses migration even on dry run.
	wrongID := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("wrong-view")))(t)
	var rejected bytes.Buffer
	if err := migrateLocations(ctx, roots, storeRoot, locationMigrationSpec{Mappings: mappings, Write: false}, 2, func(string) (artifact.ID, error) {
		return wrongID, nil
	}, &rejected); err == nil || !strings.Contains(err.Error(), "identity mismatch") {
		t.Fatalf("mismatched directory view migration = %v, want identity mismatch error", err)
	}

	// Dry run paginates over 4 artifacts with pageSize=2 and writes nothing.
	var dry bytes.Buffer
	testcheck.NoError(t, migrateLocations(ctx, roots, storeRoot, locationMigrationSpec{Mappings: mappings, Write: false}, 2, func(string) (artifact.ID, error) {
		return idView, nil
	}, &dry))
	var dryReport locationMigrationReport
	testcheck.NoError(t, json.Unmarshal(dry.Bytes(), &dryReport))
	if dryReport.Migrated != 5 || len(dryReport.Superseded) != 1 || dryReport.Written {
		t.Fatalf("dry-run report = %+v, want Migrated=5 Superseded=1 Written=false", dryReport)
	}

	// Live write migrates all 5 valid locations across pages (deduplicating the
	// duplicate LocationAdd for idOne), leaves the superseded record unmigrated,
	// and converts the verified HF-directory LocationFile into a portable
	// LocationDirectory.
	var written bytes.Buffer
	testcheck.NoError(t, migrateLocations(ctx, roots, storeRoot, locationMigrationSpec{Mappings: mappings, Write: true}, 2, func(string) (artifact.ID, error) {
		return idView, nil
	}, &written))
	var writeReport locationMigrationReport
	testcheck.NoError(t, json.Unmarshal(written.Bytes(), &writeReport))
	if writeReport.Migrated != 5 || len(writeReport.Superseded) != 1 || !writeReport.Written {
		t.Fatalf("write report = %+v, want Migrated=5 Superseded=1 Written=true", writeReport)
	}

	reopened := testcheck.Must(overgodb.OpenReadOnly(storeRoot))(t)
	defer reopened.Close()
	viewLocs := testcheck.Must(reopened.RawLocations(ctx, idView))(t)
	if len(viewLocs) != 1 || viewLocs[0].Kind != artifact.LocationDirectory || viewLocs[0].Value != "managed:models/gemma-4-12B-it-fp8" {
		t.Fatalf("migrated directory view locations = %+v, want single managed:models/gemma-4-12B-it-fp8 directory", viewLocs)
	}
	amiLocs := testcheck.Must(reopened.RawLocations(ctx, idAMI))(t)
	if len(amiLocs) != 1 || amiLocs[0].Value != "managed:datasets/ami" {
		t.Fatalf("migrated ami locations = %+v, want single managed:datasets/ami", amiLocs)
	}
}
