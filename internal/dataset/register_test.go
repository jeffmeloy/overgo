package dataset

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func registerFixtureIn(t *testing.T, root string) string {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(root, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "clip-a.mp4"), make([]byte, 4096), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "clip-b.mp4"), make([]byte, 4096), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "captions.json"), []byte(`[{"vid":"clip-a","caption":"a"}]`), 0o600))
	return root
}

// TestRegisterDirectoryDataset pins the new-dataset path: a directory
// registers with its exact modality set (mixed here), the active
// catalog carries the entry beside existing ones, re-registration is
// idempotent, and coverage reports the dataset available on disk.
func TestRegisterDirectoryDataset(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	seedFile := filepath.Join(roots.Datasets, "seed.txt")
	testcheck.NoError(t, os.WriteFile(seedFile, []byte("x"), 0o600))
	testcheck.NoError(t, publishCatalog(ctx, store, testCompiledCatalog(t, seedFile)))
	before := testcheck.Must(InspectCatalog(ctx, store))(t)
	root := registerFixtureIn(t, filepath.Join(roots.Datasets, "clip-corpus"))
	registered := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "clip-corpus", root, ""))(t)
	if !registered.Changed || registered.Files != 3 {
		t.Fatalf("registration = %+v", registered)
	}
	coverage := testcheck.Must(InspectCatalog(ctx, store))(t)
	if coverage.Registered != before.Registered+1 || !coverage.Complete {
		t.Fatalf("coverage = registered %d complete %t, want the legacy entries plus the new one",
			coverage.Registered, coverage.Complete)
	}
	var entry *CatalogCoverageEntry
	for index := range coverage.Entries {
		if coverage.Entries[index].Entry.Name == "clip-corpus" {
			entry = &coverage.Entries[index]
		}
	}
	if entry == nil || entry.Status != CatalogEntryPublished || !entry.Available {
		t.Fatalf("entry = %+v, want the corpus published and available", entry)
	}
	if entry.Entry.Modality != MixedModality || !slices.Equal(entry.Entry.Modalities, []string{"structured", "video"}) {
		t.Fatalf("modality = %q set = %v, want a mixed corpus with the exact set, not a byte-volume winner",
			entry.Entry.Modality, entry.Entry.Modalities)
	}
	repeat := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "clip-corpus", root, ""))(t)
	if repeat.Changed {
		t.Fatalf("idempotent re-registration changed the store: %+v", repeat)
	}
}

// TestRegisterContentIdentity pins the reopened finding: two files
// with identical size and modification time but different bytes must
// produce different dataset identities, because identity follows a
// content digest, not path plus metadata.
func TestRegisterContentIdentity(t *testing.T) {
	ctx := t.Context()
	build := func(payload []byte) artifact.ID {
		roots, store := overgodbtest.DataRoot(t)
		root := filepath.Join(roots.Datasets, "clip-corpus")
		testcheck.NoError(t, os.MkdirAll(root, 0o700))
		path := filepath.Join(root, "clip.mp4")
		testcheck.NoError(t, os.WriteFile(path, payload, 0o600))
		fixed := time.Unix(1700000000, 0)
		testcheck.NoError(t, os.Chtimes(path, fixed, fixed))
		registered := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "clip-corpus", root, ""))(t)
		return registered.Dataset
	}
	first := build(bytes.Repeat([]byte{0xAA}, 4096))
	second := build(bytes.Repeat([]byte{0xBB}, 4096))
	if first == second {
		t.Fatal("changed content with identical metadata kept the same dataset identity")
	}
}

// TestRegisterTouchDoesNotReidentify pins the other half of content
// identity: bumping an unchanged file's modification time must leave
// the dataset identity untouched -- re-registration after a touch is
// an idempotent no-op, because identity follows bytes alone.
func TestRegisterTouchDoesNotReidentify(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	root := filepath.Join(roots.Datasets, "clip-corpus")
	testcheck.NoError(t, os.MkdirAll(root, 0o700))
	path := filepath.Join(root, "clip.mp4")
	testcheck.NoError(t, os.WriteFile(path, bytes.Repeat([]byte{0xCC}, 4096), 0o600))
	first := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "clip-corpus", root, ""))(t)
	touched := time.Unix(1800000000, 0)
	testcheck.NoError(t, os.Chtimes(path, touched, touched))
	second := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "clip-corpus", root, ""))(t)
	if second.Changed || second.Dataset != first.Dataset {
		t.Fatalf("touch re-identified: first=%s second=%s changed=%t", first.Dataset, second.Dataset, second.Changed)
	}
}

// TestRegisterModalitySetAndDeclaration pins the modality-set contract:
// a single-modality corpus reports that modality, a declaration selects
// the primary when present and is refused when absent, and the primary
// of an undeclared mixed corpus is "mixed", never a byte-volume winner.
func TestRegisterModalitySetAndDeclaration(t *testing.T) {
	ctx := t.Context()
	mixedCorpus := func(root string) string {
		testcheck.NoError(t, os.MkdirAll(root, 0o700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "a.mp4"), make([]byte, 2048), 0o600))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "b.json"), []byte("[]"), 0o600))
		return root
	}
	primaryOf := func(store *overgodb.Store, name string) CatalogEntry {
		catalog, found, err := ResolveCatalog(ctx, store)
		if err != nil || !found {
			t.Fatalf("catalog = (%t, %v)", found, err)
		}
		for _, entry := range catalog.Catalog {
			if entry.Name == name {
				return entry
			}
		}
		t.Fatalf("entry %q absent", name)
		return CatalogEntry{}
	}

	declaredRoots, declaredStore := overgodbtest.DataRoot(t)
	if _, err := RegisterDirectoryDatasetAs(ctx, declaredStore, "corpus", mixedCorpus(filepath.Join(declaredRoots.Datasets, "mixed-a")), "video"); err != nil {
		t.Fatal(err)
	}
	if entry := primaryOf(declaredStore, "corpus"); entry.Modality != "video" ||
		!slices.Equal(entry.Modalities, []string{"structured", "video"}) {
		t.Fatalf("declared entry = %+v, want video primary over the full set", entry)
	}
	if _, err := RegisterDirectoryDatasetAs(ctx, declaredStore, "corpus", mixedCorpus(filepath.Join(declaredRoots.Datasets, "mixed-b")), "audio"); err == nil {
		t.Fatal("declared modality absent from the corpus was accepted")
	}

	undeclaredRoots, undeclaredStore := overgodbtest.DataRoot(t)
	if _, err := RegisterDirectoryDatasetAs(ctx, undeclaredStore, "corpus", mixedCorpus(filepath.Join(undeclaredRoots.Datasets, "mixed")), ""); err != nil {
		t.Fatal(err)
	}
	if entry := primaryOf(undeclaredStore, "corpus"); entry.Modality != MixedModality {
		t.Fatalf("undeclared mixed primary = %q, want %q", entry.Modality, MixedModality)
	}
	single := filepath.Join(undeclaredRoots.Datasets, "single")
	testcheck.NoError(t, os.MkdirAll(single, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(single, "only.mp4"), make([]byte, 1024), 0o600))
	if _, err := RegisterDirectoryDatasetAs(ctx, undeclaredStore, "single", single, ""); err != nil {
		t.Fatal(err)
	}
	if entry := primaryOf(undeclaredStore, "single"); entry.Modality != "video" ||
		!slices.Equal(entry.Modalities, []string{"video"}) {
		t.Fatalf("single-modality entry = %+v, want video primary and set", entry)
	}
}

// TestAdminTreesAreNotData holds a dataset's inventory to its own files (SQA-752): its checkout's administration, .git
// and .cache at any depth, is no file of it, so a fetch is no new version of the dataset.
func TestAdminTreesAreNotData(t *testing.T) {
	t.Parallel()
	root := registerFixtureIn(t, t.TempDir())
	for _, name := range []string{".git/lfs/objects/clip", ".cache/huggingface/download/clip-a.mp4.metadata", "nested/.git/HEAD"} {
		testcheck.WriteTextFile(t, root, name, "fetched")
	}
	files, _, _, err := walkDirectoryInventory(root)
	testcheck.NoError(t, err)
	var paths []string
	for _, file := range files {
		paths = append(paths, file.Path)
	}
	if want := []string{"captions.json", "clip-a.mp4", "clip-b.mp4"}; !slices.Equal(paths, want) {
		t.Errorf("the inventory holds %q, want the dataset's own files %q", paths, want)
	}
}

func TestPinDirectoryPreservesRegistration(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	dir := registerFixtureIn(t, filepath.Join(roots.Datasets, "legacy"))
	files, formats, total, err := walkDirectoryInventory(dir)
	testcheck.NoError(t, err)
	for i := range files {
		info := testcheck.Must(os.Stat(filepath.Join(dir, files[i].Path)))(t)
		files[i].ModifiedUnix = info.ModTime().Unix()
		files[i].Digest = ""
		files[i].Attributes = "retained"
	}
	inv := testcheck.Must(NewInventory(files))(t)
	old := testcheck.Must(registerInventory(ctx, store, "legacy", dir, inv, formats, total, "video"))(t)
	if _, err := CheckTrainingUse(ctx, store, old.Dataset, nil); err == nil {
		t.Fatal("accepted an unpinned source")
	}
	extra := filepath.Join(dir, "unexpected.txt")
	testcheck.NoError(t, os.WriteFile(extra, []byte("x"), 0600))
	if _, err := PinDirectory(ctx, store, "legacy", old.Dataset); err == nil {
		t.Fatal("pinned changed directory")
	}
	testcheck.NoError(t, os.Remove(extra))
	current := testcheck.Must(PinDirectory(ctx, store, "legacy", old.Dataset))(t)
	if got := testcheck.Must(VerifiedDirectory(ctx, store, "legacy", current))(t); got != dir {
		t.Fatalf("verified %s, want %s", got, dir)
	}
	if current == old.Dataset {
		t.Fatal("legacy inventory unchanged")
	}
	if _, err := CheckTrainingUse(ctx, store, current, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := PinDirectory(ctx, store, "legacy", old.Dataset); err == nil {
		t.Fatal("stale version published")
	}
	before, _ := store.Head()
	if id := testcheck.Must(PinDirectory(ctx, store, "legacy", current))(t); id != current {
		t.Fatal("pin moved on replay")
	}
	if after, _ := store.Head(); before != after {
		t.Fatal("replay wrote to store")
	}
	got := testcheck.Must(InspectCatalog(ctx, store))(t).Entries[0].Entry
	pinned, ok, err := LoadInventory(ctx, store, got.Inventory)
	if err != nil || !ok || got.Modality != "video" || pinned.Files[0].Attributes != "retained" {
		t.Fatalf("registration changed: %+v %v", got, err)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip-a.mp4"), bytes.Repeat([]byte{1}, 4096), 0600))
	if _, err := PinDirectory(ctx, store, "legacy", current); err == nil {
		t.Fatal("accepted changed bytes")
	}
	if _, err := VerifiedDirectory(ctx, store, "legacy", current); err == nil {
		t.Fatal("read changed bytes")
	}
}
