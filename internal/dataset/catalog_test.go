package dataset

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

type compiledCatalog struct {
	Catalog     Document
	Datasets    []Document
	Inventories []Inventory
	Locations   []artifact.Location
}

func publishCatalog(ctx context.Context, repository artifact.Repository, bundle compiledCatalog) error {
	if ctx == nil || repository == nil {
		return errors.New("dataset: nil catalog context or repository")
	}
	var pending []artifact.Location
	for _, location := range bundle.Locations {
		recorded, err := repository.Locations(ctx, location.Artifact)
		if err != nil {
			return err
		}
		if !slices.Contains(recorded, location) {
			pending = append(pending, location)
		}
	}
	batch := artifact.Batch{}
	for _, inventory := range bundle.Inventories {
		content, err := inventoryCodec().Content(inventory)
		if err != nil {
			return err
		}
		batch.Contents = append(batch.Contents, content)
	}
	for _, document := range append(slices.Clone(bundle.Datasets), bundle.Catalog) {
		content, err := document.Content()
		if err != nil {
			return err
		}
		batch.Contents = append(batch.Contents, content)
		batch.Lineage = append(batch.Lineage, document.Lineage()...)
	}
	for _, location := range pending {
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	bindings := make([]struct {
		name   string
		target artifact.ID
	}, 0, len(bundle.Catalog.Catalog)+1)
	bindings = append(bindings, struct {
		name   string
		target artifact.ID
	}{CatalogAlias, bundle.Catalog.ID})
	for _, entry := range bundle.Catalog.Catalog {
		bindings = append(bindings, struct {
			name   string
			target artifact.ID
		}{registeredAlias(entry.Name), entry.Dataset})
	}
	digest := sha256.New()
	for _, location := range pending {
		fmt.Fprintf(digest, "location\x00%s\x00%d\x00%s\x00", location.Artifact, location.Kind, location.Value)
	}
	for _, binding := range bindings {
		alias, moved, err := artifact.MoveAlias(ctx, repository, binding.name, binding.target)
		if err != nil {
			return err
		}
		fmt.Fprintf(digest, "%s\x00%s\x00", binding.name, binding.target)
		if !moved {
			continue
		}
		if alias.Previous != nil {
			fmt.Fprintf(digest, "previous=%s\x00", *alias.Previous)
		}
		batch.Aliases = append(batch.Aliases, alias)
	}
	batch.Key = fmt.Sprintf("dataset/catalog/%x", digest.Sum(nil))
	_, err := artifact.CommitBatch(ctx, repository, batch)
	return err
}

func testCompiledCatalog(t *testing.T, path string) compiledCatalog {
	t.Helper()
	inventory := testcheck.Must(NewInventory([]InventoryFile{{
		Path: filepath.Base(path), OriginalName: filepath.Base(path), Modality: "text", Format: "txt", Bytes: 1,
	}}))(t)
	version := testcheck.Must(NewVersion([]Asset{{Name: "inventory", Artifact: inventory.ID, Records: 1}}))(t)
	catalog := testcheck.Must(NewCatalog([]CatalogEntry{{
		Name: "fixture", Dataset: version.ID, Inventory: inventory.ID, StorageKind: "file",
		Source: "fixture", Modality: "text", Formats: []string{"txt"}, Files: 1, Bytes: 1,
	}}))(t)
	location := testcheck.Must(artifact.CanonicalLocalLocation(version.ID, artifact.LocationFile, path))(t)
	return compiledCatalog{Catalog: catalog, Datasets: []Document{version}, Inventories: []Inventory{inventory}, Locations: []artifact.Location{location}}
}

// TestInspectCatalogResolvesManagedDatasetLocations verifies SQA-622: datasets
// recorded under managed:datasets/... resolve at the store read boundary so
// InspectCatalog reports Available=true with the local filesystem path.
func TestInspectCatalogResolvesManagedDatasetLocations(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	corpus := filepath.Join(roots.Datasets, "fixture.txt")
	testcheck.NoError(t, os.WriteFile(corpus, []byte("x"), 0o600))
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))

	ctx := t.Context()
	compiled := testCompiledCatalog(t, corpus)
	compiled.Locations[0].Value = "managed:datasets/fixture.txt"
	testcheck.NoError(t, publishCatalog(ctx, store, compiled))

	coverage := testcheck.Must(InspectCatalog(ctx, store))(t)
	if len(coverage.Entries) != 1 || !coverage.Entries[0].Available || coverage.Entries[0].Location != corpus {
		t.Fatalf("InspectCatalog(managed:datasets/fixture.txt) = %+v, want Available=true Location=%q", coverage.Entries, corpus)
	}
}

// TestResolverProbesAreReads holds the catalog inspection's asking after each registered dataset's local file to the
// read notes a covered run's credit is carried on (SQA-929): an inspection that found a dataset's file gone and
// reported it unavailable notes where it asked, so the file's arrival moves what the run is held by. The file is one
// kept beside a model: a location under the datasets is noted as its path is taken (artifact.ManagedLocation.Path),
// and one under the models was noted nowhere.
func TestResolverProbesAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	roots, store := overgodbtest.DataRoot(t)
	testcheck.WriteTextFile(t, roots.Models, "bundled/fixture.txt", "x")
	corpus := filepath.Join(roots.Models, "bundled", "fixture.txt")
	ctx := t.Context()
	testcheck.NoError(t, publishCatalog(ctx, store, testCompiledCatalog(t, corpus)))
	testcheck.NoError(t, os.Remove(corpus))
	base, notes := filepath.Dir(roots.Store), filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	coverage := testcheck.Must(InspectCatalog(ctx, store))(t)
	if len(coverage.Entries) != 1 || coverage.Entries[0].Available {
		t.Fatalf("a dataset whose file is gone is inspected as %+v; want it registered and unavailable", coverage.Entries)
	}
	if noted, want := testcheck.Must(dataroot.ReadNotes(notes, base))(t), "models/bundled/fixture.txt"; !slices.Contains(noted, want) {
		t.Errorf("the asking after the absent %s is not noted; the notes are %q", want, noted)
	}
}
