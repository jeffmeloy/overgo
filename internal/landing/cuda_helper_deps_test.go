package landing

import (
	"os/exec"
	"slices"
	"strings"
	"testing"
)

// TestCUDAHelperDoesNotImportRunRecordClosure holds the CUDA kernel packages'
// test closure free of the run-record, sampler, model, and CLI packages that
// internal/cuda/testutil previously pulled in through internal/testevidence
// (SQA-588).
func TestCUDAHelperDoesNotImportRunRecordClosure(t *testing.T) {
	t.Parallel()
	out, err := exec.CommandContext(t.Context(), "go", "list", "-test", "-deps", "../cuda/cublas", "../cuda/cudnn", "../cuda/kernel", "../cuda/device", "../cuda/testutil").CombinedOutput()
	if err != nil {
		t.Fatalf("go list -test -deps: %v\n%s", err, out)
	}
	deps := strings.Fields(string(out))
	for _, forbidden := range []string{
		"overgo/internal/testevidence",
		"overgo/internal/runrecord",
		"overgo/internal/clioptions",
		"overgo/internal/sampling",
		"overgo/internal/latentvideo",
		"overgo/internal/model",
	} {
		if slices.Contains(deps, forbidden) {
			t.Errorf("CUDA kernel test closure transitively imports %s", forbidden)
		}
	}
}
