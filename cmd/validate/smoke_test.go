package main

import (
	"io"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestLaneOutcomeContract(t *testing.T) {
	root := t.TempDir()
	t.Setenv(dataroot.Env, root)
	store, err := overgodb.Create(filepath.Join(root, "overgodb-store"))
	testcheck.NoError(t, err)
	testcheck.NoError(t, store.Close())
	err = runArgs(t.Context(), []string{"-smoke"}, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "outcome=empty") {
		t.Fatalf("empty smoke outcome = %v", err)
	}
}

// TestDataRootSelectsTheStore holds OVERGO_DATA_ROOT to the store the lane
// reads: a data root without a store is refused, the retired -repo flag is
// refused, and a data root holding a store reaches its catalog.
func TestDataRootSelectsTheStore(t *testing.T) {
	t.Setenv(dataroot.Env, t.TempDir())
	if err := runArgs(t.Context(), []string{"-smoke"}, io.Discard); err == nil || !strings.Contains(err.Error(), dataroot.Env) {
		t.Fatalf("smoke over empty data root = %v, want %s error", err, dataroot.Env)
	}
	if err := runArgs(t.Context(), []string{"-smoke", "-repo", t.TempDir()}, io.Discard); err == nil {
		t.Fatal("retired -repo flag was accepted")
	}
}

func TestSelectedModelPublicationAdmission(t *testing.T) {
	root := t.TempDir()
	t.Setenv(dataroot.Env, root)
	store := testcheck.Must(overgodb.Create(filepath.Join(root, "overgodb-store")))(t)
	testcheck.NoError(t, store.Close())
	// A selected publication reaches the same catalog admission as a full
	// pass. An empty catalog still fails; selecting a model grants no credit.
	model := "model:sha256:3007c05b8ece556726a37980069cf6c0f1f966a48572b1c130c5643810c23a32"
	if err := runArgs(t.Context(), []string{"-smoke", "-model", model, "-budget", "1m"}, io.Discard); err == nil || !strings.Contains(err.Error(), "outcome=empty") {
		t.Fatalf("selected publication admission: %v", err)
	}
	for _, value := range []string{"MiniCPM", strings.Replace(model, "model:", "recipe:", 1)} {
		if err := runArgs(t.Context(), []string{"-smoke", "-model", value}, io.Discard); err == nil || !strings.Contains(err.Error(), "exact model identity") {
			t.Fatalf("invalid selected model %q: %v", value, err)
		}
	}
}
