package latentimage

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/cuda/cublas"
	"overgo/internal/mediatest"
	"overgo/internal/testcheck"
)

// comfyProjectionPin is the name of the Turbo block's projection order in the exact pin record (mediatest.ExactPinsPath),
// as TestAMOSSBlockIsHeldToComfyUIs holds it where it parts from ComfyUI's product.
func comfyProjectionPin(order int) string {
	return fmt.Sprintf("latentimage/TestAMOSSBlockIsHeldToComfyUIs/projection %d", order)
}

// TestAnExactPinIsKeyedByItsNumericEnvironment holds what latentimage keys by numeric environment to the one shared
// environment (cublas.NumericEnvironment: the loaded cuBLASLt build, the GPU's architecture and its SM count):
//   - its key keeps the values MOSS's upstream goldens are registered under, each of them resolving there
//   - an environment no golden was recorded on, a registered one whose golden directory is absent, and one whose
//     provenance is absent each fail, naming the key and the command that records the golden from upstream
//   - the feed down projection's pin is found in the record on the environment it holds for, and on none that differs
//     from it in its cuBLASLt build, its architecture or its SM count alone, where the test compares with ComfyUI again
func TestAnExactPinIsKeyedByItsNumericEnvironment(t *testing.T) {
	t.Parallel()
	recorded := cublas.NumericEnvironment{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114}
	if got := recorded.Key(); got != "cublaslt-130800-sm89-114sm" {
		t.Fatalf("the environment keys as %q, want cublaslt-130800-sm89-114sm", got)
	}
	for _, version := range []int{120604, 120901, 130800} {
		environment := cublas.NumericEnvironment{CuBLASLtVersion: version, GPUArch: "sm_89", SMCount: 114}
		if _, registered := mossEnvironmentGoldens[environment.Key()]; !registered {
			t.Errorf("MOSS's goldens of %s are registered under no key the shared environment gives", environment.Key())
		}
	}

	base := filepath.Join(t.TempDir(), "goldens-797fa8e678b4f")
	unknown := cublas.NumericEnvironment{CuBLASLtVersion: 140100, GPUArch: "sm_100", SMCount: 160}
	for _, row := range []struct {
		rule        string
		environment cublas.NumericEnvironment
		prepare     func()
		want        []string
	}{
		{"an environment no golden was recorded on", unknown, func() {}, []string{"cublaslt-140100-sm100-160sm", "record_moss_golden.py"}},
		{"a registered environment whose golden directory is absent", recorded, func() {}, []string{"cublaslt-130800-sm89-114sm", "record_moss_golden.py"}},
		{"a registered environment whose provenance is absent", recorded, func() {
			testcheck.NoError(t, os.MkdirAll(filepath.Join(filepath.Dir(base), "goldens-797fa8e678b4f-cublaslt-130800-sm89-114sm"), 0o700))
		}, []string{"provenance", "record_moss_golden.py"}},
	} {
		row.prepare()
		_, _, err := resolveMOSSReference(base, row.environment)
		if err == nil {
			t.Errorf("%s resolved a MOSS golden", row.rule)
			continue
		}
		for _, named := range row.want {
			if !strings.Contains(err.Error(), named) {
				t.Errorf("%s fails with %q, which does not name %s", row.rule, err, named)
			}
		}
	}

	pins := testcheck.Must(mediatest.ReadExactPins(testcheck.RepoRoot(t)))(t)
	feedDown := comfyProjectionPin(3)
	if _, found := pins.Lookup(feedDown, recorded); !found {
		t.Errorf("the record holds no pin of %s on %s, the environment it was recorded on", feedDown, recorded.Key())
	}
	for _, other := range []cublas.NumericEnvironment{
		{CuBLASLtVersion: 130900, GPUArch: "sm_89", SMCount: 114},
		{CuBLASLtVersion: 130800, GPUArch: "sm_90", SMCount: 114},
		{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 128},
	} {
		if pin, found := pins.Lookup(feedDown, other); found {
			t.Errorf("the pin of %s recorded on %s is found on %s too", feedDown, pin.Environment, other.Key())
		}
	}
}
