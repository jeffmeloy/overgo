package overgodbtest

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestATestThatReadsRealDataIsNamed verifies that, where the gate names a record file, staging a live file and
// opening a store write the top-level test that did it, a subtest's included, its package and the path it read; that
// a read on a goroutine no test runs writes nothing; and that without the setting nothing is written.
func TestATestThatReadsRealDataIsNamed(t *testing.T) {
	live := t.TempDir()
	model := filepath.Join(live, "models", "tiny.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(model), 0o755))
	testcheck.NoError(t, os.WriteFile(model, []byte("weights"), 0o600))
	roots := ScratchDataRootDir(t, live)
	store := filepath.Join(t.TempDir(), "store")
	_ = Create(t, store)
	noted := filepath.Join(t.TempDir(), "readers.txt")
	t.Setenv(dataroot.ReadersEnvironment, noted)
	StageFile(t, filepath.Join(roots.Models, "tiny.bin"), model)
	t.Run("a subtest", func(t *testing.T) {
		_ = OpenReadOnly(t, store)
	})
	done := make(chan struct{})
	go func() {
		defer close(done)
		noteRead(t, model)
	}()
	<-done
	prefix := "overgo/internal/overgodbtest\tTestATestThatReadsRealDataIsNamed\t"
	want := []string{prefix + model, prefix + store}
	if got := strings.Split(strings.TrimSuffix(string(testcheck.Must(os.ReadFile(noted))(t)), "\n"), "\n"); !slices.Equal(got, want) {
		t.Fatalf("the record holds %q, want %q", got, want)
	}

	t.Setenv(dataroot.ReadersEnvironment, "")
	before := testcheck.Must(os.ReadFile(noted))(t)
	_ = OpenReadOnly(t, store)
	if after := testcheck.Must(os.ReadFile(noted))(t); string(after) != string(before) {
		t.Fatalf("a read without the setting changed the record to %q", after)
	}
}
