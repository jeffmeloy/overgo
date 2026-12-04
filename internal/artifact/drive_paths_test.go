package artifact

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

// TestADrivePathIsMappedInOnePlace verifies Windows drive-path recognition,
// slash normalization, and POSIX-drive rewriting live in internal/artifact.
func TestADrivePathIsMappedInOnePlace(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		raw  string
		want bool
	}{
		{`C:\Users\jeffm\overgo_data\models\wan`, true},
		{`c:/Users/jeffm/overgo_data/models/wan`, true},
		{`Z:\weights.safetensors`, true},
		{`1:\not-a-drive`, false},
		{`C:relative`, false},
		{`/home/ai/overgo_data/models/wan`, false},
		{`relative/path`, false},
		{``, false},
	} {
		if got := IsWindowsDrivePath(tc.raw); got != tc.want {
			t.Errorf("IsWindowsDrivePath(%q) = %t, want %t", tc.raw, got, tc.want)
		}
	}

	if got := NormalizeSlashes(`C:\Users\jeffm\overgo_data\models`); got != "C:/Users/jeffm/overgo_data/models" {
		t.Errorf("NormalizeSlashes = %q, want forward slashes", got)
	}

	posix := "/c/Users/jeffm/file.txt"
	if runtime.GOOS == "windows" {
		if got := POSIXDriveToWindows(posix); got != "c:/Users/jeffm/file.txt" {
			t.Errorf("POSIXDriveToWindows(%q) on windows = %q, want c:/Users/jeffm/file.txt", posix, got)
		}
	} else {
		if got := POSIXDriveToWindows(posix); got != posix {
			t.Errorf("POSIXDriveToWindows(%q) off windows = %q, want unchanged", posix, got)
		}
	}
}

func TestManagedLocationsResolveThroughSingleRoot(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	for _, dir := range []string{
		roots.Store,
		filepath.Join(roots.Models, "wan-local"),
		filepath.Join(roots.Checkpoints, "overgo-hfconvert"),
		filepath.Join(roots.Datasets, "mmlu"),
		filepath.Join(roots.References(), "comfy"),
	} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	ckptFile := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "Qwen3.5-4B-f16.gguf")
	testcheck.NoError(t, os.WriteFile(ckptFile, []byte("weights"), 0o600))
	refFile := filepath.Join(roots.References(), "comfy", "ref.json")
	testcheck.NoError(t, os.WriteFile(refFile, []byte("{}"), 0o600))

	// Recording a file under a managed role produces a portable managed location.
	ckptID := identifyLocationFixture(t, KindModel, ckptFile)
	recorded := testcheck.Must(CanonicalManagedLocation(roots, ckptID, LocationFile, ckptFile))(t)
	wantPortable := "managed:checkpoints/overgo-hfconvert/Qwen3.5-4B-f16.gguf"
	if recorded.Value != wantPortable {
		t.Fatalf("CanonicalManagedLocation = %q, want %q", recorded.Value, wantPortable)
	}
	parsed, ok := ParseManagedLocation(recorded.Value)
	if !ok || parsed.Role != dataroot.RoleCheckpoints || parsed.Relative != "overgo-hfconvert/Qwen3.5-4B-f16.gguf" {
		t.Fatalf("ParseManagedLocation(%q) = (%+v, %t)", recorded.Value, parsed, ok)
	}
	resolved := testcheck.Must(parsed.Resolve(roots))(t)
	if testcheck.Must(pathidentity.Canonical(resolved))(t) != testcheck.Must(pathidentity.Canonical(ckptFile))(t) {
		t.Fatalf("Resolve(%q) = %q, want %q", recorded.Value, resolved, ckptFile)
	}

	// Recording a file outside the data root is refused.
	outside := filepath.Join(t.TempDir(), "escape.gguf")
	testcheck.NoError(t, os.WriteFile(outside, []byte("escape"), 0o600))
	outsideID := identifyLocationFixture(t, KindModel, outside)
	if _, err := CanonicalManagedLocation(roots, outsideID, LocationFile, outside); err == nil {
		t.Fatal("CanonicalManagedLocation accepted path outside data root")
	}

	// ResolveLocationsFor resolves managed entries and fails on uninitialized roots.
	got := testcheck.Must(ResolveLocationsFor(roots, []Location{
		{Artifact: ckptID, Kind: LocationFile, Value: wantPortable},
		{Artifact: ckptID, Kind: LocationFile, Value: "managed:references/comfy/ref.json"},
	}))(t)
	if len(got) != 2 || got[0].Value != ckptFile || got[1].Value != refFile {
		t.Fatalf("ResolveLocationsFor = %+v, want [%q %q]", got, ckptFile, refFile)
	}
	if _, err := ResolveLocationsFor(dataroot.Roots{}, []Location{{Artifact: ckptID, Kind: LocationFile, Value: wantPortable}}); err == nil {
		t.Fatal("ResolveLocationsFor with empty roots succeeded; want error")
	}

	// Traversal and unknown roles are rejected.
	for _, bad := range []string{
		"managed:unknown/file.bin",
		"managed:models/../escape",
		"managed:models//",
		"managed:models/C:/escape",
		"managed:",
	} {
		if _, ok := ParseManagedLocation(bad); ok {
			t.Errorf("ParseManagedLocation(%q) unexpectedly accepted", bad)
		}
	}
}
