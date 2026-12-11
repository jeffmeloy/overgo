package processcontrol

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

const turnCacheProbeEnv = "OVERGO_TEST_TURN_CACHE_PROBE"

// TestHeldTurnsDoesNotKeyGoTestCache verifies SQA-609: reading envsetting.TurnEnvironment
// in heldTurns parses the inherited turns without recording a getenv entry in
// go test's testlogfile, so per-attempt turn PIDs do not bust go test's cache.
func TestHeldTurnsDoesNotKeyGoTestCache(t *testing.T) {
	if os.Getenv(turnCacheProbeEnv) == "1" {
		turns := heldTurns()
		if turns["overgo-commit-attempt:42"] != 42 {
			t.Fatalf("heldTurns() = %v, want overgo-commit-attempt:42=42", turns)
		}
		return
	}
	t.Parallel()
	exe := testcheck.Must(os.Executable())(t)
	logPath := filepath.Join(t.TempDir(), "testlog.txt")
	cmd := exec.CommandContext(t.Context(), exe, "-test.run=^TestHeldTurnsDoesNotKeyGoTestCache$", "-test.testlogfile="+logPath)
	env := slices.DeleteFunc(os.Environ(), func(entry string) bool {
		return strings.HasPrefix(entry, envsetting.TurnEnvironment+"=")
	})
	cmd.Env = append(env, turnCacheProbeEnv+"=1", envsetting.TurnEnvironment+`={"overgo-commit-attempt:42":42}`)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("probe failed: %v\n%s", err, out)
	}
	logBytes := testcheck.Must(os.ReadFile(logPath))(t)
	for line := range strings.Lines(string(logBytes)) {
		if strings.TrimSpace(line) == "getenv "+envsetting.TurnEnvironment {
			t.Fatalf("testlogfile recorded %q; heldTurns must not key go test cache on %s\n%s", strings.TrimSpace(line), envsetting.TurnEnvironment, logBytes)
		}
	}
}
