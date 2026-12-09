package landing

import (
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestACachedCUDAPassIsKeyedOnItsDriver holds every lane's command to the environment that names the CUDA driver the
// host runs, which driver.hostTestReach reads, so go test keys a cached CUDA pass on the driver it ran on. A fixture module
// pins go test's keying: a test that reads an environment value replays its pass under the same value and runs again
// under another, as a CUDA test does under a driver update.
func TestACachedCUDAPassIsKeyedOnItsDriver(t *testing.T) {
	t.Parallel()
	identity := driver.IdentityEnvironment + "=" + driver.LibraryIdentity()
	for _, candidate := range lanes {
		env := testcheck.Must(laneEnvironment(candidate, "OVERGO_DATA_DIGEST=sha256:fixture"))(t)
		if !slices.Contains(env, identity) {
			t.Errorf("the %s lane runs without %s", candidate.name, identity)
		}
		if !slices.ContainsFunc(env, func(entry string) bool { return strings.HasPrefix(entry, dataroot.DataDigestEnvironment+"=") }) {
			t.Errorf("the %s lane runs without %s", candidate.name, dataroot.DataDigestEnvironment)
		}
		if (candidate.name == "models" || candidate.name == "models-host") && slices.Contains(candidate.command, "-count=1") {
			t.Errorf("the %s lane passes -count=1, defeating cached pass reuse across retries (SQA-640)", candidate.name)
		}
	}
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":      "module fixture\n\ngo 1.26\n",
		"p/p.go":      "package p\n",
		"p/p_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestReadsIdentity(t *testing.T) { _ = os.Getenv(\"FIXTURE_DRIVER\") }\n",
	})
	run := func(value string) string {
		t.Helper()
		output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"test", "./p"}, Dir: repo, Env: append(os.Environ(), "FIXTURE_DRIVER="+value, "GOFLAGS=")})
		if err != nil {
			t.Fatalf("go test under %s: %v\n%s", value, err, output)
		}
		return string(output)
	}
	run("first")
	if output := run("first"); !strings.Contains(output, cachedMarker) {
		t.Errorf("under the same value the pass ran again: %s", output)
	}
	if output := run("second"); strings.Contains(output, cachedMarker) {
		t.Errorf("under another value the pass replayed: %s", output)
	}
}
