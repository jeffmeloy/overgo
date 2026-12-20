package repoanalysis

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// listDependencies are the import paths go list names for arguments over the tree, started through processcontrol, so
// a guard over them is keyed on the tree (TestNoTestStartsGoOutsideProcesscontrol). The guards over the tree's import
// graph live here, beside the rules that read the whole tree, so the tree's identity keys these tests and not the
// packages they guard (SQA-692: in internal/landing and internal/clioptions their go list replayed passes over broken
// boundaries, and reading the identity there would have run those packages' whole tests at every edit).
func listDependencies(t *testing.T, arguments ...string) []string {
	t.Helper()
	root := testcheck.Must(filepath.Abs(checkoutRoot))(t)
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: append([]string{"list"}, arguments...), Dir: root})
	if err != nil {
		t.Fatalf("go list %v: %v\n%s", arguments, err, output)
	}
	return strings.Fields(string(output))
}

// TestRecordReadersExcludeModelExecution keeps changes to live model code and
// embedded kernels from rebuilding the tools that only read their records.
func TestRecordReadersExcludeModelExecution(t *testing.T) {
	t.Parallel()
	// Following product imports here would again interrupt pinned sweeps
	// whenever the model under test changes.
	runner := listDependencies(t, "-deps", "./internal/lanerunner")
	for _, name := range []string{"runrecord", "dataset", "evaluation", "scorecard", "trainingprogram", "inference", "cuda/executor", "latentvideo", "latentimage", "safetensors", "media", "quant"} {
		if slices.Contains(runner, "overgo/internal/"+name) {
			t.Errorf("lane runner reaches internal/%s through a production import", name)
		}
	}
	deps := listDependencies(t, "-deps", "./cmd/loop", "./cmd/overgodb", "./internal/scorecard")
	for _, name := range []string{"cuda/kernel", "cuda/executor", "inference", "projector", "speechrecognition", "adaptertrain", "optimizer"} {
		if slices.Contains(deps, "overgo/internal/"+name) {
			t.Errorf("loop, overgodb or scorecard reaches internal/%s through a production import", name)
		}
	}
}

// TestCUDATestClosuresStayFreeOfTheRunRecordClosure holds the CUDA kernel packages' test closure free of the
// run-record, sampler, model and CLI packages internal/cuda/testutil once pulled in through internal/testevidence
// (SQA-588); internal/model and internal/cuda/executor free of internal/sampling, so a sampler edit never runs the
// executor's cuda lane (SQA-598); internal/testcheck free of every other overgo package but the rounding home
// (roundoffHome), a leaf its deps would show importing any other; and the kernel and pure host
// packages' test closures free of internal/artifact, internal/dataroot and internal/testutil (SQA-628).
func TestCUDATestClosuresStayFreeOfTheRunRecordClosure(t *testing.T) {
	t.Parallel()
	kernels := listDependencies(t, "-test", "-deps", "./internal/cuda/cublas", "./internal/cuda/cudnn", "./internal/cuda/kernel", "./internal/cuda/device", "./internal/cuda/testutil")
	for _, forbidden := range []string{"overgo/internal/testevidence", "overgo/internal/runrecord", "overgo/internal/clioptions", "overgo/internal/sampling", "overgo/internal/latentvideo", "overgo/internal/model"} {
		if slices.Contains(kernels, forbidden) {
			t.Errorf("the CUDA kernel test closure imports %s", forbidden)
		}
	}
	if slices.Contains(listDependencies(t, "-test", "-deps", "./internal/model", "./internal/cuda/executor"), "overgo/internal/sampling") {
		t.Error("internal/model's or internal/cuda/executor's test closure imports overgo/internal/sampling")
	}
	for _, dependency := range listDependencies(t, "-deps", "./internal/testcheck") {
		if strings.HasPrefix(dependency, "overgo/") && dependency != "overgo/internal/testcheck" && dependency != "overgo/"+roundoffHome {
			t.Errorf("internal/testcheck imports overgo package %s", dependency)
		}
	}
	pure := listDependencies(t, "-test", "-tags", "cudatest,modeltest,integration", "-deps",
		"./internal/cuda/cublas", "./internal/devicemath", "./internal/devicegrad", "./internal/englishnorm", "./internal/hfhub", "./internal/hfrepo",
		"./internal/hostmath", "./internal/hostoptimizer", "./internal/peft", "./internal/protection", "./internal/torchrng", "./internal/workflowclock")
	for _, forbidden := range []string{"overgo/internal/artifact", "overgo/internal/dataroot", "overgo/internal/testutil"} {
		if slices.Contains(pure, forbidden) {
			t.Errorf("a pure or kernel test closure imports %s", forbidden)
		}
	}
}

// TestCLIInferenceDependencyBoundary holds the generic CLI consumers free of internal/inference, and the CLI helpers of
// the CUDA driver, while the model opener keeps it; an overlay seeding the former coupling into internal/clioptions,
// without changing the checkout, shows the check sees a transitive import.
func TestCLIInferenceDependencyBoundary(t *testing.T) {
	t.Parallel()
	const inference = "overgo/internal/inference"
	listing := []string{"-deps", "-f", "{{.ImportPath}}"}
	for _, target := range []string{"./internal/clioptions", "./cmd/plan", "./cmd/cuda-info"} {
		got := listDependencies(t, append(listing, target)...)
		if slices.Contains(got, inference) {
			t.Errorf("the generic consumer %s imports inference", target)
		}
		if target == "./internal/clioptions" && slices.Contains(got, "overgo/internal/cuda/driver") {
			t.Error("the generic CLI helpers import the CUDA driver")
		}
	}
	if !slices.Contains(listDependencies(t, append(listing, "./internal/modelcli")...), inference) {
		t.Error("the model opener lost its inference implementation")
	}
	// The overlay's keys are absolute, as go resolves them.
	original := testcheck.Must(filepath.Abs(filepath.Join(checkoutRoot, "internal", "clioptions", "command.go")))(t)
	source := string(testcheck.Must(os.ReadFile(original))(t))
	probe := filepath.Join(t.TempDir(), "command.go")
	testcheck.NoError(t, os.WriteFile(probe, []byte(strings.Replace(source, "package clioptions", "package clioptions\nimport _ \""+inference+"\"", 1)), 0o600))
	overlay := filepath.Join(t.TempDir(), "overlay.json")
	testcheck.NoError(t, os.WriteFile(overlay, testcheck.Must(json.Marshal(struct{ Replace map[string]string }{map[string]string{original: probe}}))(t), 0o600))
	if !slices.Contains(listDependencies(t, append(listing, "-overlay", overlay, "./cmd/plan")...), inference) {
		t.Error("a seeded inference coupling escaped the dependency check")
	}
}

// TestOnlyStudyCommandsReachPilots keeps the research package outside
// the command and serving closures that share scorecard execution.
func TestOnlyStudyCommandsReachPilots(t *testing.T) {
	t.Parallel()
	// Only main packages may import pilot, so no other command can
	// reach the study code transitively.
	const imports = `{{range .Imports}}{{if eq . "overgo/internal/pilot"}}{{$.ImportPath}}{{end}}{{end}}
{{if or (eq .ImportPath "overgo/internal/pilot") (eq .ImportPath "overgo/cmd/seam-align")}}
{{range .Deps}}{{if or (eq . "overgo/internal/landing") (eq . "overgo/internal/repoanalysis")}}{{$.ImportPath}}->{{.}} {{end}}{{end}}{{end}}`
	got := listDependencies(t, "-f", imports, "./...")
	slices.Sort(got)
	if !slices.Equal(got, []string{"overgo/cmd/evaluate", "overgo/cmd/seam-align"}) {
		t.Errorf("pilot dependencies %v, want only evaluate and seam-align as importers and no gate in pilot or seam-align", got)
	}
}
