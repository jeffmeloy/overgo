package dataset

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// errInterrupted is the store refusing a publication's commit, as a write interrupted at that step fails it.
var errInterrupted = errors.New("the store refused the commit")

// refusingStore is the store with its commit refused: the publication's last durable step fails.
type refusingStore struct{ *overgodb.Store }

// Commit refuses every batch.
func (refusingStore) Commit(context.Context, artifact.Batch) (artifact.CommitID, error) {
	return artifact.CommitID{}, errInterrupted
}

// generationDirectory is the one directory the store locates the dataset version in.
func generationDirectory(t *testing.T, store artifact.Reader, version artifact.ID) string {
	t.Helper()
	locations := testcheck.Must(store.Locations(t.Context(), version))(t)
	if len(locations) != 1 || locations[0].Kind != artifact.LocationDirectory {
		t.Fatalf("version %s is located at %+v, want one directory", version, locations)
	}
	return locations[0].Value
}

// TestInterruptedPublicationKeepsThePriorReadableGeneration holds the common-format import to publishing whole
// generations (PublishGeneration). Two sources with one stem, imported under one name, are two versions in two
// directories, neither holding the other's records. A publish interrupted at each durable step -- the stage refused
// by a folder that takes no writes, a stage a killed publish left behind, the store refusing the commit after the
// generation's rename, a generation on disk holding other bytes than its name says -- leaves the name resolving to
// the version it did, every file of it reading back to its inventory's digest; the retry publishes and reuses the
// generation the refused commit left, writing none of its files again. Republishing the version the name resolves
// to changes nothing and keeps the earlier generation; republishing the earlier one moves the name back to it,
// reusing its files.
func TestInterruptedPublicationKeepsThePriorReadableGeneration(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	sources := t.TempDir()
	source := func(directory string, records ...string) string {
		path := filepath.Join(sources, directory, "chats.jsonl")
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, []byte(strings.Join(records, "\n")+"\n"), 0o644))
		return path
	}
	first := source("first", `{"instruction":"Add","input":"2 and 3","output":"5"}`)
	second := source("second", `{"instruction":"Name a color","output":"Blue"}`, `{"instruction":"Name a sea","output":"Baltic"}`)
	folder := filepath.Join(roots.Datasets, "chats")
	resolved := func() artifact.ID {
		t.Helper()
		document, found, err := Resolve(ctx, store, RegisteredAliasPrefix+"chats")
		if err != nil || !found {
			t.Fatalf("the name resolves to nothing: found=%v err=%v", found, err)
		}
		return document.ID
	}
	// readable reads the version as a reader does, by its inventory in its directory, and answers the directory.
	readable := func(version artifact.ID, records int) string {
		t.Helper()
		document, found, err := Load(ctx, store, version)
		if err != nil || !found || len(document.Assets) != 1 {
			t.Fatalf("version %s is %+v (found=%v err=%v)", version, document, found, err)
		}
		inventory, found, err := LoadInventory(ctx, store, document.Assets[0].Artifact)
		if err != nil || !found || len(inventory.Files) != records {
			t.Fatalf("version %s lists %+v (found=%v err=%v), want %d records", version, inventory.Files, found, err, records)
		}
		directory := generationDirectory(t, store, version)
		for _, file := range inventory.Files {
			if digest, err := HashFile(filepath.Join(directory, file.Path)); err != nil || digest != file.Digest {
				t.Fatalf("version %s: %s reads back %s (%v), its inventory says %s", version, file.Path, digest, err, file.Digest)
			}
		}
		return directory
	}
	generations := func() []string {
		t.Helper()
		var names []string
		for _, entry := range testcheck.Must(os.ReadDir(folder))(t) {
			if !strings.HasPrefix(entry.Name(), ".") {
				names = append(names, entry.Name())
			}
		}
		return names
	}

	published, _, err := ImportCommonFormat(ctx, store, "chats", first, roots.Datasets)
	if err != nil || !published.Changed {
		t.Fatalf("the first import: %+v %v", published, err)
	}
	prior := published.Dataset
	priorDirectory := readable(prior, 1)

	// The stage refused: the name's folder takes no writes.
	testcheck.NoError(t, os.Chmod(folder, 0o555))
	_, _, refused := ImportCommonFormat(ctx, store, "chats", second, roots.Datasets)
	testcheck.NoError(t, os.Chmod(folder, 0o755))
	if refused == nil || resolved() != prior || readable(prior, 1) != priorDirectory {
		t.Fatalf("an import whose stage was refused: %v; the name resolves to %s, want %s", refused, resolved(), prior)
	}
	// A stage a killed publish left behind, holding part of a file.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(folder, ".stage-killed"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(folder, ".stage-killed", "1.json"), []byte(`{"messages":[`), 0o644))
	// The store refuses the commit after the generation's rename.
	if _, _, err := ImportCommonFormat(ctx, refusingStore{store}, "chats", second, roots.Datasets); !errors.Is(err, errInterrupted) || resolved() != prior || readable(prior, 1) != priorDirectory {
		t.Fatalf("an import whose commit was refused: %v; the name resolves to %s, want %s", err, resolved(), prior)
	}
	left := slices.DeleteFunc(generations(), func(name string) bool { return name == filepath.Base(priorDirectory) })
	if len(left) != 1 {
		t.Fatalf("the refused commit left the generations %v beside %s, want the one it renamed", left, filepath.Base(priorDirectory))
	}
	renamed := filepath.Join(folder, left[0], "1.json")
	// A generation on disk holding other bytes than its name says is refused, not published or written over.
	held := testcheck.Must(os.ReadFile(renamed))(t)
	testcheck.NoError(t, os.WriteFile(renamed, append(slices.Clone(held), ' '), 0o644))
	if _, _, err := ImportCommonFormat(ctx, store, "chats", second, roots.Datasets); err == nil || !strings.Contains(err.Error(), "holds other files") || resolved() != prior || readable(prior, 1) != priorDirectory {
		t.Fatalf("an import over a generation holding other bytes: %v; the name resolves to %s, want %s", err, resolved(), prior)
	}
	testcheck.NoError(t, os.WriteFile(renamed, held, 0o644))
	renamedInfo := testcheck.Must(os.Stat(renamed))(t)

	// The retry publishes the second source as a version of its own, reusing the generation the refused commit left.
	published, _, err = ImportCommonFormat(ctx, store, "chats", second, roots.Datasets)
	if err != nil || !published.Changed || published.Dataset == prior || resolved() != published.Dataset {
		t.Fatalf("the retried import: %+v %v, the name resolves to %s", published, err, resolved())
	}
	current := published.Dataset
	if directory := readable(current, 2); directory == priorDirectory || !os.SameFile(renamedInfo, testcheck.Must(os.Stat(filepath.Join(directory, "1.json")))(t)) {
		t.Fatalf("the retry published %s, want the generation %s the refused commit left, its files not written again", directory, filepath.Dir(renamed))
	}
	readable(prior, 1)

	// Republishing the version the name resolves to changes nothing and keeps the earlier generation.
	head, _ := store.Head()
	again, _, err := ImportCommonFormat(ctx, store, "chats", second, roots.Datasets)
	if after, _ := store.Head(); err != nil || again.Changed || again.Dataset != current || after != head || len(generations()) != 2 {
		t.Fatalf("the same import again: %+v %v, head %s then %s, generations %v", again, err, head, after, generations())
	}
	readable(prior, 1)
	// Republishing the earlier source moves the name back to its version, reusing its files.
	before := testcheck.Must(os.Stat(filepath.Join(priorDirectory, "1.json")))(t)
	back, _, err := ImportCommonFormat(ctx, store, "chats", first, roots.Datasets)
	if err != nil || !back.Changed || back.Dataset != prior || resolved() != prior ||
		!os.SameFile(before, testcheck.Must(os.Stat(filepath.Join(readable(prior, 1), "1.json")))(t)) {
		t.Fatalf("the earlier import again: %+v %v, the name resolves to %s, want %s on its own files", back, err, resolved(), prior)
	}
	readable(current, 2)
}
