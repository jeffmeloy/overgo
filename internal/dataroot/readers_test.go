package dataroot

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheDataRootNamesTheTestThatResolvedIt verifies that, where the gate names a record file, a resolution of the data
// root writes the top-level test whose goroutine made it, a subtest's included, and a resolution outside any test its
// package and no test, and that without the setting nothing is written.
func TestTheDataRootNamesTheTestThatResolvedIt(t *testing.T) {
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "overgodb-store"), 0o755))
	noted := filepath.Join(t.TempDir(), "readers.txt")
	t.Setenv(Env, root)
	t.Setenv(ReadersEnvironment, noted)
	if _, err := Resolve(); err != nil {
		t.Fatal(err)
	}
	t.Run("a subtest", func(t *testing.T) {
		if _, _, err := ResolveEnvironment(); err != nil {
			t.Error(err)
		}
	})
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = Resolve()
	}()
	<-done
	written := testcheck.Must(os.ReadFile(noted))(t)
	test := "overgo/internal/dataroot\tTestTheDataRootNamesTheTestThatResolvedIt"
	want := []string{test, test, "overgo/internal/dataroot\t"}
	if got := strings.Split(strings.TrimSuffix(string(written), "\n"), "\n"); !slices.Equal(got, want) {
		t.Fatalf("the record holds %q, want %q", got, want)
	}

	t.Setenv(ReadersEnvironment, "")
	if _, err := Resolve(); err != nil {
		t.Fatal(err)
	}
	if after, err := os.ReadFile(noted); err != nil || string(after) != string(written) {
		t.Fatalf("a resolution without the setting changed the record to %q: %v", after, err)
	}
}
