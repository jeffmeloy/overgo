package dataroot

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
)

func TestEnvBaseWinsAndNamesAllRoots(t *testing.T) {
	base := t.TempDir()
	t.Setenv(Env, base)
	roots := testcheck.Must(Resolve(t.TempDir()))(t)
	if roots.Source != Env || roots.Models != filepath.Join(base, "models") ||
		roots.Store != filepath.Join(base, "overgodb-store") ||
		roots.Checkpoints != filepath.Join(base, "checkpoints") {
		t.Fatalf("env resolution wrong: %+v", roots)
	}
}

func TestEnvPointingNowhereFailsLoudly(t *testing.T) {
	t.Setenv(Env, filepath.Join(t.TempDir(), "absent"))
	if _, err := Resolve(t.TempDir()); err == nil {
		t.Fatal("absent env base resolved silently")
	}
}

func TestConfigFileOverridesPerRootWithDefaultsForOmitted(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	elsewhere := t.TempDir()
	config := `{"models":"` + filepath.ToSlash(filepath.Join(elsewhere, "weights")) + `"}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(config), 0o644))
	roots := testcheck.Must(Resolve(work))(t)
	if roots.Source != ConfigFile {
		t.Fatalf("expected config source, got %q", roots.Source)
	}
	if roots.Models != filepath.Join(elsewhere, "weights") {
		t.Fatalf("models override lost: %q", roots.Models)
	}
	if roots.Store != filepath.Join(work, "overgodb-store") {
		t.Fatalf("omitted store should default to working directory: %q", roots.Store)
	}
}

func TestUnknownConfigFieldFailsLoudly(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(`{"modles":"/typo"}`), 0o644))
	if _, err := Resolve(work); err == nil {
		t.Fatal("unknown field accepted; a typo would silently lose the override")
	}
}

func TestConfigRejectsTrailingDocument(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(`{} {}`), 0o644))
	if _, err := Resolve(work); err == nil {
		t.Fatal("trailing config document accepted")
	}
}

func TestConfigReadFailureDoesNotSelectDefaults(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(work, ConfigFile), 0o755))
	if _, err := Resolve(work); err == nil {
		t.Fatal("unreadable config selected defaults")
	}
}

func TestRelativeConfigRootsResolveFromConfigDirectory(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(`{"models":"weights"}`), 0o644))
	roots := testcheck.Must(Resolve(work))(t)
	if roots.Models != filepath.Join(work, "weights") {
		t.Fatalf("relative models root = %q", roots.Models)
	}
}

func TestDefaultsPreservePreContractBehavior(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	roots := testcheck.Must(Resolve(work))(t)
	if roots.Source != "defaults" || roots.Store != filepath.Join(work, "overgodb-store") {
		t.Fatalf("fallback wrong: %+v", roots)
	}
}

func TestResolveModelPathPrefersExistingThenRoots(t *testing.T) {
	t.Setenv(Env, "")
	work := t.TempDir()
	roots := testcheck.Must(Resolve(work))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(roots.Models, "qwen"), 0o755))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(roots.Checkpoints, "tuned"), 0o755))
	if got := roots.ResolveModelPath("qwen"); got != filepath.Join(roots.Models, "qwen") {
		t.Fatalf("bare name should resolve under models root: %q", got)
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
		t.Fatalf("existing path must win unchanged: %q", got)
	}
}

// TestAModelBesideTheStoreWinsOverTheConfiguredRoot holds the order models are
// found in when a checkout's configuration points the models root at another
// home: a model that both hold resolves beside the store, so a copy brought
// there is read without the original being moved or the configuration
// edited, and a model only the configured root holds still resolves there.
func TestAModelBesideTheStoreWinsOverTheConfiguredRoot(t *testing.T) {
	t.Setenv(Env, "")
	work, elsewhere := t.TempDir(), t.TempDir()
	config := `{"models":` + strconv.Quote(filepath.ToSlash(elsewhere)) + `}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(config), 0o644))
	roots := testcheck.Must(Resolve(work))(t)
	beside := filepath.Join(work, "models")
	for _, directory := range []string{filepath.Join(elsewhere, "both"), filepath.Join(beside, "both"), filepath.Join(elsewhere, "outside-only")} {
		testcheck.NoError(t, os.MkdirAll(directory, 0o755))
	}
	if got := roots.ResolveModelPath("both"); got != filepath.Join(beside, "both") {
		t.Fatalf("a model both roots hold resolved to %q, want the copy beside the store", got)
	}
	if got := roots.ResolveModelPath("outside-only"); got != filepath.Join(elsewhere, "outside-only") {
		t.Fatalf("a model only the configured root holds resolved to %q", got)
	}
	// What overgo is compared against is kept beside the store too, wherever
	// the configuration points the models.
	if got := roots.References(); got != filepath.Join(work, "references") {
		t.Fatalf("references = %q, want the directory beside the store", got)
	}
}

func TestOvergoDBRuntimeAuthority(t *testing.T) {
	base := t.TempDir()
	t.Setenv(Env, base)
	legacy := filepath.Join(base, "repodb-store")
	testcheck.NoError(t, os.MkdirAll(legacy, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(legacy, "repodb.log"), []byte("legacy"), 0o600))
	roots := testcheck.Must(Resolve(t.TempDir()))(t)
	want := filepath.Join(base, "overgodb-store")
	if roots.Store != want {
		t.Fatalf("store = %q, want %q", roots.Store, want)
	}
}

func TestManagedLocationsResolveThroughBoundRoots(t *testing.T) {
	t.Setenv(Env, "")
	work, elsewhere := t.TempDir(), t.TempDir()
	modelsBase := filepath.Join(elsewhere, "models_base")
	checkpointsBase := filepath.Join(elsewhere, "checkpoints_base")
	config := `{"models":` + strconv.Quote(filepath.ToSlash(modelsBase)) + `,"checkpoints":` + strconv.Quote(filepath.ToSlash(checkpointsBase)) + `}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, ConfigFile), []byte(config), 0o644))

	roots := testcheck.Must(Resolve(work))(t)
	besideCkpt := filepath.Join(work, "checkpoints")
	for _, dir := range []string{
		filepath.Join(besideCkpt, "shared"),
		filepath.Join(checkpointsBase, "shared"),
		filepath.Join(checkpointsBase, "base-only"),
	} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o755))
	}
	if got := roots.CheckpointRoots(); len(got) != 2 || got[0] != besideCkpt || got[1] != checkpointsBase {
		t.Fatalf("CheckpointRoots() = %v, want [%q %q]", got, besideCkpt, checkpointsBase)
	}
	if got := roots.RoleRoots(RoleCheckpoints); len(got) != 2 || got[0] != besideCkpt || got[1] != checkpointsBase {
		t.Fatalf("RoleRoots(checkpoints) = %v", got)
	}
	if got := roots.RoleRoots(RoleModels); len(got) != 2 || got[0] != filepath.Join(work, "models") || got[1] != modelsBase {
		t.Fatalf("RoleRoots(models) = %v", got)
	}
	if got := roots.RoleRoots(RoleDatasets); len(got) != 1 || got[0] != filepath.Join(work, "datasets") {
		t.Fatalf("RoleRoots(datasets) = %v", got)
	}
	if got := roots.RoleRoots(RoleReferences); len(got) != 1 || got[0] != roots.References() {
		t.Fatalf("RoleRoots(references) = %v", got)
	}
	if got := roots.ResolveModelPath("shared"); got != filepath.Join(besideCkpt, "shared") {
		t.Fatalf("ResolveModelPath(shared) = %q, want checkpoint beside store", got)
	}
	if got := roots.ResolveModelPath("base-only"); got != filepath.Join(checkpointsBase, "base-only") {
		t.Fatalf("ResolveModelPath(base-only) = %q, want configured checkpoints root", got)
	}

	// Bound environment preserves StoreModels and StoreCheckpoints for child processes.
	_, env, err := ResolveEnvironment(work)
	testcheck.NoError(t, err)
	for _, entry := range env {
		key, value, _ := cutEnv(entry)
		t.Setenv(key, value)
	}
	inherited := testcheck.Must(Resolve(t.TempDir()))(t)
	if inherited.StoreModels != roots.StoreModels || inherited.StoreCheckpoints != roots.StoreCheckpoints {
		t.Fatalf("inherited bound roots lost store-side roots: got (%q, %q), want (%q, %q)",
			inherited.StoreModels, inherited.StoreCheckpoints, roots.StoreModels, roots.StoreCheckpoints)
	}

	// Resolving from a nested package directory inside the checkout finds the
	// checkout's local-models.json without OVERGO_DATA_ROOT.
	t.Setenv(Env, "")
	nested := filepath.Join(work, "cmd", "validate")
	testcheck.NoError(t, os.MkdirAll(nested, 0o755))
	fromNested := testcheck.Must(Resolve(nested))(t)
	if fromNested.Models != modelsBase || fromNested.Checkpoints != checkpointsBase {
		t.Fatalf("nested Resolve(%q) = %+v, want models=%q checkpoints=%q", nested, fromNested, modelsBase, checkpointsBase)
	}
}

func cutEnv(entry string) (string, string, bool) {
	for i := 0; i < len(entry); i++ {
		if entry[i] == '=' {
			return entry[:i], entry[i+1:], true
		}
	}
	return entry, "", false
}
