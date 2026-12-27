// Package trainingdatatest supplies input declarations in private test stores.
package trainingdatatest

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func File(t testing.TB, root, path string) {
	t.Helper()
	Raw(t, root, testcheck.Must(os.ReadFile(path))(t))
}

func Raw(t testing.TB, root string, data []byte) {
	t.Helper()
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, data))(t)
	declare(t, root, dataset.CatalogSource{Name: id.String(), Dataset: id})
}

func Source(t testing.TB, store *overgodb.Store, source artifact.ID) {
	t.Helper()
	declare(t, store.DataRoots().Store, binding(t, store, source))
}

// Licensed ties a private acceptance fixture to the exact local dataset card.
// These declarations are confined to that fixture and do not authorize a live run.
func Licensed(t testing.TB, store *overgodb.Store, source artifact.ID, card, name, license string) {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(dataroot.ReadPath(card)))(t)
	header, _, ok := strings.Cut(strings.TrimPrefix(strings.ReplaceAll(string(raw), "\r\n", "\n"), "---\n"), "\n---\n")
	if !ok || (!strings.Contains("\n"+header+"\n", "\nlicense: "+license+"\n") && !strings.Contains("\n"+header+"\n", "\nlicense:\n- "+license+"\n")) {
		t.Fatalf("%s has no %s declaration", card, license)
	}
	grant := binding(t, store, source)
	grant.Source, grant.Terms = name, fmt.Sprintf("%s (dataset card sha256 %x)", license, sha256.Sum256(raw))
	declare(t, store.DataRoots().Store, grant)
}

func binding(t testing.TB, store *overgodb.Store, source artifact.ID) dataset.CatalogSource {
	t.Helper()
	grant := dataset.CatalogSource{Dataset: source, Name: source.String()}
	catalog, _, err := dataset.ResolveCatalog(t.Context(), store)
	testcheck.NoError(t, err)
	for _, entry := range catalog.Catalog {
		if entry.Dataset == source {
			grant.Name, grant.Inventory = entry.Name, entry.Inventory
			break
		}
	}
	return grant
}

func declare(t testing.TB, store string, grant dataset.CatalogSource) {
	t.Helper()
	var proof struct {
		Sources []dataset.CatalogSource `json:"sources"`
		Scored  []map[string]string     `json:"scored"`
	}
	path := filepath.Join(filepath.Dir(store), "training-use.json")
	if _, err := os.Stat(path); err == nil {
		testcheck.NoError(t, jsonfile.DecodeStrict(path, &proof))
	} else if !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	if grant.Source == "" {
		grant.Source, grant.Terms = "test author", "synthetic fixture"
	}
	grant.Use, grant.TrainingPermitted = dataset.UseTrain, true
	proof.Sources = append(proof.Sources, grant)
	proof.Scored = []map[string]string{{"reference": "independent fixture", "sha256": fmt.Sprintf("%x", sha256.Sum256([]byte("independent fixture")))}}
	testcheck.NoError(t, jsonfile.Write(path, proof, 0600))
}
