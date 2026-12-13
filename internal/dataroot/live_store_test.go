package dataroot

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestATestBinaryCannotResolveTheLiveStore holds what a process holds of a data root (reach): a test binary built with
// the real-data tags holds the live one, the root it was started with outside the temporary directory, with its
// models, checkpoints, datasets and references where they lie and a store no system call opens or creates, so it
// neither reads nor writes the live store nor makes one under it; one built without the tags is refused the live root;
// and a fixture's root, as any root a program that is no test opens, is held whole; nor does the layout a test builds
// from the live root's base name its store (ForBase) (store-pins/no-live-path). Tests had read the live store through
// holes a syntax rule over their files could not see.
func TestATestBinaryCannotResolveTheLiveStore(t *testing.T) {
	// Serial: it sets the temporary directory, which the live root stands outside, as the machine's does.
	live := t.TempDir()
	t.Setenv("TMPDIR", t.TempDir())
	testcheck.NoError(t, os.Mkdir(ForBase(live).Store, 0o700))
	whole := ForBase(live)
	// The layout built from the live root's base names no store a test opens either.
	started := liveRoot
	liveRoot = live
	t.Cleanup(func() { liveRoot = started })
	if rebuilt := ForBase(live); rebuilt.Store == whole.Store || rebuilt.Models != whole.Models || rebuilt.References() != whole.References() {
		t.Errorf("a test built the live root's layout from its base as %+v; want its folders and no store, against %+v", rebuilt, whole)
	}
	held := testcheck.Must(reach(whole, true, true, live))(t)
	if held.Models != whole.Models || held.Checkpoints != whole.Checkpoints || held.Datasets != whole.Datasets || held.References() != whole.References() {
		t.Errorf("a real-data test holds the live root as %+v; want its folders where they lie, %+v", held, whole)
	}
	if held.Store == whole.Store {
		t.Fatalf("a real-data test holds the live store %s", held.Store)
	}
	for name, use := range map[string]func() error{
		"read":   func() error { _, err := os.ReadDir(held.Store); return err },
		"create": func() error { return os.MkdirAll(filepath.Join(held.Store, "objects"), 0o700) },
	} {
		if err := use(); err == nil {
			t.Errorf("a real-data test could %s the store it holds of the live root", name)
		}
	}
	if entries := testcheck.Must(os.ReadDir(live))(t); len(entries) != 1 {
		t.Errorf("the live root holds %d entries after a real-data test used its store; want its store alone", len(entries))
	}
	if _, err := reach(whole, true, false, live); err == nil {
		t.Error("a test built without the real-data tags was given the live root")
	}
	fixture := ForBase(t.TempDir())
	for name, roots := range map[string]Roots{
		"a fixture's root in a test":           testcheck.Must(reach(fixture, true, true, live))(t),
		"the live root in a program":           testcheck.Must(reach(whole, false, true, live))(t),
		"the live root in an untagged program": testcheck.Must(reach(whole, false, false, live))(t),
	} {
		if filepath.Base(roots.Store) != string(RoleStore) {
			t.Errorf("%s holds the store %q; want its own", name, roots.Store)
		}
	}
}
