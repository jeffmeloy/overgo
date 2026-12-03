package artifact

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

// TestADrivePathIsMappedInOnePlace verifies that Windows drive-path recognition,
// slash normalization, POSIX-drive rewriting, cross-OS location equivalence,
// and local candidate mapping all work through internal/artifact without mount guesses.
func TestADrivePathIsMappedInOnePlace(t *testing.T) {
	// Serial: uses t.Setenv for OVERGO_DATA_ROOT.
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

	if runtime.GOOS != "windows" {
		base := t.TempDir()
		t.Setenv(dataroot.Env, base)
		candidates := LocalLocationCandidates(`C:\Users\jeffm\overgo_data\models\wan`)
		wantDataRoot := filepath.Join(base, "models", "wan")
		if !slices.Contains(candidates, wantDataRoot) {
			t.Errorf("LocalLocationCandidates = %v, want %q", candidates, wantDataRoot)
		}
		for _, candidate := range candidates {
			if strings.Contains(NormalizeSlashes(candidate), "/mnt/windows") {
				t.Errorf("LocalLocationCandidates guessed a /mnt/windows mount: %q", candidate)
			}
		}
		if unmapped := LocalLocationCandidates(`C:\Users\jeffm\unmanaged\secret.bin`); len(unmapped) != 0 {
			t.Errorf("LocalLocationCandidates on unmapped Windows path = %v, want empty", unmapped)
		}
		if nonDrive := LocalLocationCandidates(`1:\not-a-drive`); len(nonDrive) != 1 {
			t.Errorf("LocalLocationCandidates on non-letter drive = %v, want unmapped single element", nonDrive)
		}
		if !SameRecordedLocation(`C:\Users\jeffm\overgo_data\models\wan`, `/home/ai/overgo_data/models/wan`) {
			t.Errorf("SameRecordedLocation did not match Windows-recorded model path to Linux data-root path")
		}
		if SameRecordedLocation(`C:\Users\jeffm\overgo_data\models\wan`, `/home/ai/overgo_data/models/other`) {
			t.Errorf("SameRecordedLocation falsely matched distinct model directories")
		}
	}
}

func TestManagedLocationsResolveThroughBoundRoots(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	storeDir := filepath.Join(base, "overgodb-store")
	storeModels := filepath.Join(base, "models")
	modelsBase := filepath.Join(base, "models_base")
	storeCheckpoints := filepath.Join(base, "checkpoints")
	checkpointsBase := filepath.Join(base, "checkpoints_base")
	datasetsDir := filepath.Join(base, "datasets")
	referencesDir := filepath.Join(base, "references")
	for _, dir := range []string{
		storeDir,
		filepath.Join(storeModels, "wan-local"),
		filepath.Join(modelsBase, "wan-base"),
		filepath.Join(storeCheckpoints, "local-run"),
		filepath.Join(checkpointsBase, "overgo-hfconvert"),
		filepath.Join(datasetsDir, "mmlu"),
		filepath.Join(referencesDir, "comfy"),
	} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	ckptFile := filepath.Join(checkpointsBase, "overgo-hfconvert", "Qwen3.5-4B-f16.gguf")
	testcheck.NoError(t, os.WriteFile(ckptFile, []byte("weights"), 0o600))
	refFile := filepath.Join(referencesDir, "comfy", "ref.json")
	testcheck.NoError(t, os.WriteFile(refFile, []byte("{}"), 0o600))

	roots := dataroot.Roots{
		Store:            storeDir,
		Models:           modelsBase,
		StoreModels:      storeModels,
		Checkpoints:      checkpointsBase,
		StoreCheckpoints: storeCheckpoints,
		Datasets:         datasetsDir,
	}

	// Recording a file under a bound root produces a portable managed location.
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
	resolved := testcheck.Must(ResolveRecordedLocation(roots, recorded.Value))(t)
	if testcheck.Must(pathidentity.Canonical(resolved))(t) != testcheck.Must(pathidentity.Canonical(ckptFile))(t) {
		t.Fatalf("ResolveRecordedLocation(%q) = %q, want %q", recorded.Value, resolved, ckptFile)
	}

	// Managed references and datasets resolve through their bound roles.
	refResolved := testcheck.Must(ResolveRecordedLocation(roots, "managed:references/comfy/ref.json"))(t)
	if testcheck.Must(pathidentity.Canonical(refResolved))(t) != testcheck.Must(pathidentity.Canonical(refFile))(t) {
		t.Fatalf("resolved reference = %q, want %q", refResolved, refFile)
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

	// SameRecordedLocation matches legacy Windows paths against bound roots
	// (including models_base / checkpoints_base) and portable managed locations.
	legacyCkpt := `C:\Users\jeffm\legacy_home\checkpoints\overgo-hfconvert\Qwen3.5-4B-f16.gguf`
	if !SameRecordedLocationFor(roots, legacyCkpt, ckptFile) {
		t.Errorf("SameRecordedLocationFor did not match legacy checkpoint path to bound checkpoints_base file")
	}
	if !SameRecordedLocationFor(roots, legacyCkpt, wantPortable) {
		t.Errorf("SameRecordedLocationFor did not match legacy checkpoint path to portable managed location")
	}
	if SameRecordedLocationFor(roots, legacyCkpt, refFile) {
		t.Errorf("SameRecordedLocationFor falsely matched distinct roles")
	}

	if runtime.GOOS != "windows" {
		// Legacy Windows checkpoint path resolves directly through bound checkpoints_base
		// with zero /mnt/windows candidates.
		got := testcheck.Must(ResolveRecordedLocation(roots, legacyCkpt))(t)
		if testcheck.Must(pathidentity.Canonical(got))(t) != testcheck.Must(pathidentity.Canonical(ckptFile))(t) {
			t.Fatalf("ResolveRecordedLocation(%q) = %q, want %q", legacyCkpt, got, ckptFile)
		}
		for _, candidate := range LocalLocationCandidatesFor(roots, legacyCkpt) {
			if strings.Contains(NormalizeSlashes(candidate), "/mnt/windows") {
				t.Errorf("LocalLocationCandidatesFor guessed /mnt/windows: %q", candidate)
			}
		}
		// An unmapped Windows path is refused naming its path.
		unmapped := `C:\Users\jeffm\outside_everything\weights.bin`
		if _, err := ResolveRecordedLocation(roots, unmapped); err == nil || !strings.Contains(err.Error(), unmapped) {
			t.Errorf("ResolveRecordedLocation(%q) = %v, want refusal naming path", unmapped, err)
		}
	}
}

func TestLegacyPathsMigrateWithVerifiedIdentity(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	modelsBase := filepath.Join(base, "models_base")
	checkpointsBase := filepath.Join(base, "checkpoints_base")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(modelsBase, "Wan2.1-T2V-1.3B"), 0o700))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(checkpointsBase, "overgo-hfconvert"), 0o700))

	weightsPath := filepath.Join(checkpointsBase, "overgo-hfconvert", "Qwen3.5-4B-f16.gguf")
	testcheck.NoError(t, os.WriteFile(weightsPath, []byte("verified-qwen-bytes"), 0o600))
	weightsID := identifyLocationFixture(t, KindModel, weightsPath)

	roots := dataroot.Roots{
		Store:       filepath.Join(base, "overgodb-store"),
		Models:      modelsBase,
		Checkpoints: checkpointsBase,
		Datasets:    filepath.Join(base, "datasets"),
	}
	mappings := []LegacyPathMapping{
		{Prefix: `C:\Users\jeffm\legacy_home\models`, Role: dataroot.RoleModels},
		{Prefix: `C:\Users\jeffm\legacy_home\checkpoints`, Role: dataroot.RoleCheckpoints},
	}

	// Valid file migration succeeds and records portable role + relative path.
	legacyFile := Location{
		Artifact: weightsID,
		Kind:     LocationFile,
		Value:    `C:\Users\jeffm\legacy_home\checkpoints\overgo-hfconvert\Qwen3.5-4B-f16.gguf`,
	}
	migrated := testcheck.Must(MigrateLegacyLocation(roots, legacyFile, mappings))(t)
	want := "managed:checkpoints/overgo-hfconvert/Qwen3.5-4B-f16.gguf"
	if migrated.Value != want || migrated.Artifact != weightsID || migrated.Kind != LocationFile {
		t.Fatalf("MigrateLegacyLocation = %+v, want Value=%q", migrated, want)
	}

	// Already-managed location re-verifies identity and stays portable.
	reverified := testcheck.Must(MigrateLegacyLocation(roots, migrated, nil))(t)
	if reverified != migrated {
		t.Fatalf("re-verified managed location = %+v, want %+v", reverified, migrated)
	}

	// Directory migration verifies live directory kind.
	dirID := testcheck.Must(IdentifyBytes(KindModel, []byte("wan-manifest")))(t)
	legacyDir := Location{
		Artifact: dirID,
		Kind:     LocationDirectory,
		Value:    `C:\Users\jeffm\legacy_home\models\Wan2.1-T2V-1.3B`,
	}
	migratedDir := testcheck.Must(MigrateLegacyLocation(roots, legacyDir, mappings))(t)
	if migratedDir.Value != "managed:models/Wan2.1-T2V-1.3B" {
		t.Fatalf("migrated directory = %q, want managed:models/Wan2.1-T2V-1.3B", migratedDir.Value)
	}

	// Mismatched bytes at target fail verification and refuse migration.
	wrongID := testcheck.Must(IdentifyBytes(KindModel, []byte("different-bytes")))(t)
	tampered := Location{Artifact: wrongID, Kind: LocationFile, Value: legacyFile.Value}
	if _, err := MigrateLegacyLocation(roots, tampered, mappings); err == nil || !strings.Contains(err.Error(), "identity mismatch") {
		t.Errorf("MigrateLegacyLocation on mismatched bytes = %v, want identity mismatch error", err)
	}

	// Wrong kind (directory recorded for a file) is refused.
	wrongKind := Location{Artifact: weightsID, Kind: LocationDirectory, Value: legacyFile.Value}
	if _, err := MigrateLegacyLocation(roots, wrongKind, mappings); err == nil {
		t.Errorf("MigrateLegacyLocation accepted file as LocationDirectory")
	}

	// LegacyPathMapping.Relative maps a specific legacy subdirectory under a bound role.
	amiDir := filepath.Join(roots.Datasets, "ami")
	testcheck.NoError(t, os.MkdirAll(amiDir, 0o700))
	amiID := testcheck.Must(IdentifyBytes(KindDataset, []byte("ami-manifest")))(t)
	amiMappings := append(mappings, LegacyPathMapping{
		Prefix:   `C:\Users\jeffm\legacy_home\docs\repodb\content\ami`,
		Role:     dataroot.RoleDatasets,
		Relative: "ami",
	})
	migratedAMI := testcheck.Must(MigrateLegacyLocation(roots, Location{
		Artifact: amiID,
		Kind:     LocationDirectory,
		Value:    `C:\Users\jeffm\legacy_home\docs\repodb\content\ami`,
	}, amiMappings))(t)
	if migratedAMI.Value != "managed:datasets/ami" {
		t.Fatalf("migrated relative dataset dir = %q, want managed:datasets/ami", migratedAMI.Value)
	}

	// Unmapped legacy path is refused without guessing.
	unmapped := Location{Artifact: weightsID, Kind: LocationFile, Value: `C:\Users\jeffm\other_place\Qwen3.5-4B-f16.gguf`}
	if _, err := MigrateLegacyLocation(roots, unmapped, mappings); err == nil {
		t.Errorf("MigrateLegacyLocation accepted unmapped path")
	}
}
