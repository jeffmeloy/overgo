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
	// SQA-598: internal/model and internal/cuda/executor must stay free of
	// internal/sampling so sampler/guidance edits never trigger the 16-minute
	// executor cuda lane run.
	execOut, err := exec.CommandContext(t.Context(), "go", "list", "-test", "-deps", "../model", "../cuda/executor").CombinedOutput()
	if err != nil {
		t.Fatalf("go list -test -deps ../model ../cuda/executor: %v\n%s", err, execOut)
	}
	if slices.Contains(strings.Fields(string(execOut)), "overgo/internal/sampling") {
		t.Error("internal/model or internal/cuda/executor test closure transitively imports overgo/internal/sampling")
	}
	// SQA-628: kernel and pure host packages must not link internal/artifact,
	// internal/dataroot, or internal/testutil through test helpers, and
	// internal/testcheck must import no overgo packages.
	checkOut, err := exec.CommandContext(t.Context(), "go", "list", "-deps", "../testcheck").CombinedOutput()
	if err != nil {
		t.Fatalf("go list -deps ../testcheck: %v\n%s", err, checkOut)
	}
	for dep := range strings.FieldsSeq(string(checkOut)) {
		if strings.HasPrefix(dep, "overgo/") && dep != "overgo/internal/testcheck" {
			t.Errorf("internal/testcheck imports overgo package %s", dep)
		}
	}
	pureOut, err := exec.CommandContext(t.Context(), "go", "list", "-test", "-tags", "cudatest,modeltest,integration", "-deps",
		"../cuda/cublas", "../devicemath", "../devicegrad", "../englishnorm", "../hfhub", "../hfrepo",
		"../hostmath", "../hostoptimizer", "../peft", "../protection", "../torchrng", "../workflowclock",
	).CombinedOutput()
	if err != nil {
		t.Fatalf("go list pure/kernel test closures: %v\n%s", err, pureOut)
	}
	pureDeps := strings.Fields(string(pureOut))
	for _, forbidden := range []string{"overgo/internal/artifact", "overgo/internal/dataroot", "overgo/internal/testutil"} {
		if slices.Contains(pureDeps, forbidden) {
			t.Errorf("pure/kernel test closure transitively imports %s", forbidden)
		}
	}
}
