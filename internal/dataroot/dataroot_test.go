package dataroot

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func makeDataRoot(t *testing.T) string {
	t.Helper()
	base := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(base, "overgodb-store"), 0o755))
	return base
}

func TestEnvBaseWinsAndNamesAllRoots(t *testing.T) {
	base := makeDataRoot(t)
	t.Setenv(Env, base)
	roots := testcheck.Must(Resolve())(t)
	if roots.Store != filepath.Join(base, "overgodb-store") ||
		roots.Models != filepath.Join(base, "models") ||
		roots.Datasets != filepath.Join(base, "datasets") ||
		roots.Checkpoints != filepath.Join(base, "checkpoints") ||
		roots.References() != filepath.Join(base, "references") ||
		roots.Libraries() != filepath.Join(base, "libraries") ||
		roots.Scratch() != filepath.Join(base, "scratch") {
		t.Fatalf("env resolution wrong: %+v", roots)
	}
	for role, want := range map[Role]string{
		RoleModels:      roots.Models,
		RoleCheckpoints: roots.Checkpoints,
		RoleDatasets:    roots.Datasets,
		RoleReferences:  roots.References(),
		RoleStore:       roots.Store,
	} {
		if got := roots.RoleRoot(role); got != want {
			t.Errorf("RoleRoot(%q) = %q, want %q", role, got, want)
		}
	}
}

func TestEnvUnsetOrMissingStoreFailsLoudly(t *testing.T) {
	t.Setenv(Env, "")
	if _, err := Resolve(); err == nil || !strings.Contains(err.Error(), Env) {
		t.Fatalf("unset %s = %v; want error naming %s", Env, err, Env)
	}
	t.Setenv(Env, filepath.Join(t.TempDir(), "absent"))
	if _, err := Resolve(); err == nil || !strings.Contains(err.Error(), Env) {
		t.Fatalf("absent %s = %v; want error naming %s", Env, err, Env)
	}
	noStore := t.TempDir()
	t.Setenv(Env, noStore)
	if _, err := Resolve(); err == nil || !strings.Contains(err.Error(), Env) {
		t.Fatalf("folder without overgodb-store = %v; want error naming %s", err, Env)
	}
}

func TestResolveModelPathIgnoresWorkingDirectory(t *testing.T) {
	work := t.TempDir()
	roots := ForBase(work)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(roots.Models, "qwen"), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(roots.Checkpoints, "tuned"), 0o755))
	cwd := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(cwd, "qwen"), 0o755))
	t.Chdir(cwd)
	if got := roots.ResolveModelPath("qwen"); got != filepath.Join(roots.Models, "qwen") {
		t.Fatalf("bare name should resolve under models root rather than CWD: %q", got)
	}
	if got := roots.ResolveModelPath("tuned"); got != filepath.Join(roots.Checkpoints, "tuned") {
		t.Fatalf("checkpoint name should resolve under checkpoints root: %q", got)
	}
	if got := roots.ResolveModelPath("missing-model"); got != "missing-model" {
		t.Fatalf("unresolvable reference must return unchanged: %q", got)
	}
	existing := filepath.Join(work, "here.gguf")
	testcheck.NoError(t, os.WriteFile(existing, []byte("x"), 0o644))
	if got := roots.ResolveModelPath(existing); got != existing {
		t.Fatalf("absolute path must win unchanged: %q", got)
	}
}

func TestOvergoDBRuntimeAuthority(t *testing.T) {
	base := makeDataRoot(t)
	t.Setenv(Env, base)
	legacy := filepath.Join(base, "repodb-store")
	testcheck.NoError(t, os.MkdirAll(legacy, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(legacy, "repodb.log"), []byte("legacy"), 0o600))
	roots := testcheck.Must(Resolve())(t)
	want := filepath.Join(base, "overgodb-store")
	if roots.Store != want {
		t.Fatalf("store = %q, want %q", roots.Store, want)
	}
}
