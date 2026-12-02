package server

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestThePageReadsTheExplicitRunRequest verifies SQA-572: the generation page
// reads the explicit run.request reference returned by /runs?id=... (resolved
// via runrecord.ResolveRunRequest on the server) instead of guessing from
// run.inputs or duplicating promptEnhancementSchema in JavaScript.
func TestThePageReadsTheExplicitRunRequest(t *testing.T) {
	t.Parallel()
	script := string(testcheck.Must(os.ReadFile(filepath.Join(testutil.RepoRoot(t), "internal", "server", "webui", "mod", "generation.js")))(t))
	if !strings.Contains(script, "run.request") {
		t.Error("generation.js does not read run.request from /runs?id=...")
	}
	if strings.Contains(script, promptEnhancementSchema) || strings.Contains(script, "input_schemas") {
		t.Error("generation.js still guesses request input using promptEnhancementSchema or input_schemas")
	}
}
