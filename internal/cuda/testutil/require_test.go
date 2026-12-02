package testutil

import (
	"os/exec"
	"slices"
	"strings"
	"testing"
)

// TestCUDAHelperDoesNotImportRunRecordClosure keeps internal/cuda/testutil
// free of internal/testevidence and the run-record/sampler/CLI closure so
// CPU-only edits do not invalidate CUDA kernel tests (SQA-588).
func TestCUDAHelperDoesNotImportRunRecordClosure(t *testing.T) {
	t.Parallel()
	out, err := exec.CommandContext(t.Context(), "go", "list", "-f", `{{join .Deps "\n"}}`, ".").CombinedOutput()
	if err != nil {
		t.Fatalf("go list deps: %v\n%s", err, out)
	}
	deps := strings.Fields(string(out))
	for _, forbidden := range []string{
		"overgo/internal/testevidence",
		"overgo/internal/runrecord",
		"overgo/internal/clioptions",
		"overgo/internal/sampling",
		"overgo/internal/model",
	} {
		if slices.Contains(deps, forbidden) {
			t.Errorf("internal/cuda/testutil transitively imports %s", forbidden)
		}
	}
}
