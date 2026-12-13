//go:build modeltest

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

func TestSharedModelValidationAdmission(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "Qwen2.5-0.5B-f16.gguf")
	// The model opens from its own file over a store of the test's own: what the live store records of it is no input.
	private, _ := overgodbtest.DataRoot(t)
	runner := testcheck.Must(modelcli.OpenRunner(t.Context(), private.Store, path, inference.OpenOptions{}))(t)
	defer runner.Close()
	if runner.ModelID().String() != "model:sha256:2164ee6535ced88ef8f705243eecaad686de45521f7a33e84bff5ba7643587e8" {
		t.Fatal("shared-model fixture identity differs")
	}
	const prompt = "The capital of France is"
	options := modelapi.GenerateOptions{MaxNewTokens: 32, ContinueAfterEOG: true, DeviceGreedy: true}
	generated := 0
	options.OnToken = func(modelapi.TokenEvent) error { generated++; return nil }
	before, _, err := runner.Generate(t.Context(), prompt, options)
	if err != nil || generated != options.MaxNewTokens {
		t.Fatalf("initial generation: generated=%d: %v", generated, err)
	}
	// Start the validator itself through processcontrol so a covered lane
	// records it and its consumers. A nested go test owns a private folder.
	const pkg, check = "internal/cuda/device", "TestCUDAContextSharedAdmission"
	binary := filepath.Join(t.TempDir(), artifact.ExecutableName("device.test"))
	if out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
		Path: "go", Dir: root, Args: []string{"test", "-c", "-tags=cudatest", "-o", binary, "./" + pkg},
	}); err != nil {
		t.Fatalf("build CUDA validation: %v\n%s", err, out)
	}
	out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
		Path: binary, Dir: filepath.Join(root, pkg), Env: append(os.Environ(), "OVERGO_CUDA_TEST=1"),
		Args: []string{"-test.v=test2json", "-test.paniconexit0", "-test.run=^" + check + "$"},
	})
	if err != nil {
		t.Fatalf("CUDA validation: %v\n%s", err, out)
	}
	report := testcheck.Must(testevidence.RunGoTestCommand(t.Context(), processcontrol.Command{
		Path: "go", Dir: root, Args: []string{"tool", "test2json", "-p", "overgo/" + pkg}, Stdin: bytes.NewReader(out),
	}, testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes}))(t)
	testcheck.NoError(t, testevidence.RequiredPass(report, []string{"./" + pkg}, func(name string) bool { return name == check }))
	generated = 0
	after, _, err := runner.Generate(t.Context(), prompt, options)
	if err != nil || generated != options.MaxNewTokens || !slices.Equal(before, after) {
		t.Fatalf("generation after independent GPU tests: %v", err)
	}
	testcheck.NoError(t, runner.Close())
	t.Log("one exact registered 0.5B model stayed resident through independent CUDA validation; both 32-token greedy generations matched; no performance or full-quality claim")
}
