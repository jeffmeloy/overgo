package latentimage

import (
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestMOSSRefinementVerificationRejectsChangedContract(t *testing.T) {
	for _, name := range []string{"checkpoint.json", "oracle-contract.json"} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			for _, file := range []string{"checkpoint.json", "oracle-contract.json"} {
				data := testcheck.Must(os.ReadFile(filepath.Join("..", "..", "fixtures", "moss", file)))(t)
				if file == name {
					data = append(data, ' ')
				}
				testcheck.NoError(t, os.WriteFile(filepath.Join(root, file), data, 0600))
			}
			err := VerifyMOSSTransformer(t.Context(), "absent-checkpoint", "absent-reference", root, "refinement", io.Discard)
			if err == nil || !strings.Contains(err.Error(), "identity differs") || !strings.Contains(err.Error(), name) {
				t.Fatalf("changed %s reached model/device execution: %v", name, err)
			}
		})
	}
}

// TestMOSSVerifierFailsExactBoundaries holds the generation verifier to the bits
// of an exact boundary: either signed zero against the other fails though the
// distance is zero and both passes repeat it, equal bits pass, and a boundary
// with a frozen tolerance keeps it.
func TestMOSSVerifierFailsExactBoundaries(t *testing.T) {
	t.Parallel()
	negative := float32(math.Copysign(0, -1))
	tolerance := mossStageTolerance{Absolute: 1e-3}
	for _, test := range []struct {
		boundary     string
		actual, want float32
		accepted     bool
	}{
		{"initial_latents", negative, 0, false},
		{"schedule.sigmas", 0, negative, false},
		{"conditioning.0.hidden", negative, 0, false},
		{"latents.3", negative, 0, false},
		{"prediction.0", 1, 1.0005, false},
		{"initial_latents", 1, 1, true},
		{"latents.3", 1, 1, true},
		{"pixels", negative, 0, true},
		{"pixels", 1, 1.0005, true},
		{"pixels", 1, 1.01, false},
	} {
		applied := tolerance
		if mossExactBoundary(test.boundary) {
			applied = mossStageTolerance{}
		}
		failed, unequal, _ := compareMOSSValues([]float32{test.actual}, []float32{test.want}, applied)
		if got := mossBoundaryAccepted(test.boundary, failed, unequal, true); got != test.accepted {
			t.Fatalf("%s %v against %v accepted %v, want %v", test.boundary, test.actual, test.want, got, test.accepted)
		}
	}
	if mossBoundaryAccepted("latents.3", 0, 0, false) {
		t.Fatal("a boundary that did not repeat was accepted")
	}
}

// TestMOSSNumericEnvKeyAndHardFailureOnMissingGolden verifies that MOSS goldens
// are keyed by (cublasLtGetVersion, gpu_arch, sm_count) and fail hard — naming
// both the environment key and the recording command — when no matching golden
// or provenance exists.
func TestMOSSNumericEnvKeyAndHardFailureOnMissingGolden(t *testing.T) {
	t.Parallel()
	env := MOSSNumericEnv{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114}
	if got := env.Key(); got != "cublaslt-130800-sm89-114sm" {
		t.Fatalf("Key() = %q, want cublaslt-130800-sm89-114sm", got)
	}
	base := filepath.Join(t.TempDir(), "goldens-797fa8e678b4f")
	unknown := MOSSNumericEnv{CuBLASLtVersion: 140100, GPUArch: "sm_100", SMCount: 160}
	if _, _, err := resolveMOSSReference(base, unknown); err == nil ||
		!strings.Contains(err.Error(), "cublaslt-140100-sm100-160sm") ||
		!strings.Contains(err.Error(), "record_moss_golden.py") {
		t.Fatalf("unregistered env error = %v, want key and recording command", err)
	}
	// Registered env whose directory is absent on disk must also fail hard.
	if _, _, err := resolveMOSSReference(base, env); err == nil ||
		!strings.Contains(err.Error(), "cublaslt-130800-sm89-114sm") ||
		!strings.Contains(err.Error(), "record_moss_golden.py") {
		t.Fatalf("absent golden dir error = %v, want key and recording command", err)
	}
	// Registered env with missing provenance.json must fail hard.
	dir := filepath.Join(filepath.Dir(base), "goldens-797fa8e678b4f-cublaslt-130800-sm89-114sm")
	testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	if _, _, err := resolveMOSSReference(base, env); err == nil ||
		!strings.Contains(err.Error(), "provenance") ||
		!strings.Contains(err.Error(), "record_moss_golden.py") {
		t.Fatalf("absent provenance error = %v, want provenance failure and recording command", err)
	}
}
