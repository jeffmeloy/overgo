package dataroot

import (
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestStoreRoot proves the shared resolver: a non-empty -repo flag overrides
// the contract verbatim (trimmed), and an empty flag resolves
// OVERGO_DATA_ROOT/overgodb-store.
func TestStoreRoot(t *testing.T) {
	t.Run("flag overrides the contract", func(t *testing.T) {
		root := testcheck.Must(StoreRoot("  C:/somewhere/overgodb-store  "))(t)
		if root != "C:/somewhere/overgodb-store" {
			t.Fatalf("flag not honored verbatim after trim: %q", root)
		}
	})

	t.Run("empty flag resolves OVERGO_DATA_ROOT store", func(t *testing.T) {
		dir := makeDataRoot(t)
		t.Setenv(Env, dir)
		root := testcheck.Must(StoreRoot(""))(t)
		roots := testcheck.Must(Resolve())(t)
		if root != roots.Store {
			t.Fatalf("resolved %q differs from roots.Store %q", root, roots.Store)
		}
		if root != filepath.Join(dir, "overgodb-store") {
			t.Fatalf("store %q is not under %s", root, Env)
		}
	})
}
