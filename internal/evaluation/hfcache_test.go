package evaluation

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestHFCacheBenchmarkCatalog pins the cache-scan import: a
// HuggingFace-layout cache derives its benchmark seeds from the
// directory structure alone, unrecognized directories and scratch
// files are skipped, the derived seeds import through the arrow
// reader, and the active benchmark catalog publishes with one entry
// per split.
func TestHFCacheBenchmarkCatalog(t *testing.T) {
	t.Parallel()
	fixture := testcheck.Must(os.ReadFile(filepath.Join("..", "dataset", "testdata", "mmlu-dev.arrow")))(t)
	root := t.TempDir()
	place := func(parts ...string) {
		t.Helper()
		path := filepath.Join(append([]string{root}, parts...)...)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, fixture, 0o644))
	}
	place("cais___mmlu", "abstract_algebra", "0.0.0", "aa11", "mmlu-test.arrow")
	place("cais___mmlu", "abstract_algebra", "0.0.0", "aa11", "cache-deadbeef.arrow")
	place("TAUR-Lab___mu_sr", "default", "0.0.0", "bb22", "mu_sr-murder_mysteries.arrow")
	place("carbon-pretraining-corpus", "README.md")
	place("unrelated___scratch", "default", "0.0.0", "cc33", "scratch-test.arrow")

	seeds := testcheck.Must(deriveHFCacheBenchmarks(root))(t)
	if len(seeds) != 2 {
		t.Fatalf("seeds = %+v, want mmlu test and musr murder_mysteries only", seeds)
	}
	if seeds[0].Name != "mmlu/abstract_algebra/test" || seeds[0].Spec.Split != "test" ||
		seeds[0].Spec.Format != dataset.BenchmarkFormatArrow ||
		seeds[1].Name != "musr/default/murder_mysteries" {
		t.Fatalf("seeds = %+v", seeds)
	}

	store := overgodbtest.Open(t, t.TempDir())
	// The musr seed binds fields the mmlu fixture bytes do not carry;
	// importing it must refuse rather than fabricate, so the catalog
	// publishes from the mmlu seed alone.
	ctx := t.Context()
	if _, _, err := CatalogHFCacheBenchmarks(ctx, store, root); err == nil {
		t.Fatal("mismatched fields imported")
	}
	testcheck.NoError(t, os.RemoveAll(filepath.Join(root, "TAUR-Lab___mu_sr")))
	catalog, count, err := CatalogHFCacheBenchmarks(ctx, store, root)
	testcheck.NoError(t, err)
	if count != 1 || !catalog.Valid() {
		t.Fatalf("catalog = (%s, %d)", catalog, count)
	}
	active, bound, err := artifact.ResolveAlias(ctx, store, "evaluation/catalogs/active")
	if err != nil || !bound || active != catalog {
		t.Fatalf("active alias = (%s, %t, %v)", active, bound, err)
	}
}

// TestBenchmarkReadsStayWithinTheirFamilies checks the discovery log and
// the isolated benchmark's reads under the same monitored data root.
func TestBenchmarkReadsStayWithinTheirFamilies(t *testing.T) {
	// Serial because the log is bound to the process environment.
	base := t.TempDir()
	root := filepath.Join(base, "datasets")
	const family = "TIGER-Lab___mmlu-pro"
	split := filepath.Join(family, "default", "1", "pin", "mmlu-pro-test.arrow")
	testcheck.WriteTextFile(t, root, split, "first")
	for _, single := range []bool{false, true} {
		log := filepath.Join(t.TempDir(), "notes")
		testcheck.NoError(t, dataroot.StartReadNotes(log, base))
		t.Setenv(dataroot.ReadsEnvironment, log)
		discover := func() []benchmarkSeed {
			if single {
				return testcheck.Must(deriveFamilySeeds(filepath.Join(root, family), hfCacheFamilies[family]))(t)
			}
			return testcheck.Must(deriveHFCacheBenchmarks(root))(t)
		}
		before := discover()
		notes := testcheck.Must(dataroot.ReadNotes(log, base))(t)
		if len(before) != 1 || len(notes) == 0 || !slices.Contains(notes, "datasets/"+family) {
			t.Fatal("missing family read", notes)
		}
		for _, name := range notes {
			if name == "datasets" || single && name != "datasets/"+family && !strings.HasPrefix(name, "datasets/"+family+"/") {
				t.Errorf("pinned unrelated dataset input %s", name)
			}
		}
		testcheck.WriteTextFile(t, root, "other/download", "unrelated")
		if !reflect.DeepEqual(discover(), before) {
			t.Fatal("unrelated data changed the benchmark")
		}
		testcheck.WriteTextFile(t, root, split, "different split")
		if discover()[0].Spec.SHA256 == before[0].Spec.SHA256 {
			t.Fatal("changed benchmark kept its digest")
		}
		testcheck.WriteTextFile(t, root, split, "first")
	}
}
