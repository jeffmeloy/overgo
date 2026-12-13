//go:build modeltest

package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelcli"
	"overgo/internal/projector"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// TestE4BHTTPModalities sends E4B's committed protocol input, six input modes each over the three serving routes,
// through recipe verify's protocol acceptance with one resident model: every case must prepare the prompt the
// independent native SDPA capture recorded and answer as it did. E4B and its projector are read by name and activated
// in a store of the test's own, and nothing is published: validate's projection proof re-acquires by recipe verify
// -protocol over the same input (TestE4BProofsAreProducedByValidate). The test had read its model, its projector and a
// LibriSpeech row through the live store and published its proof there when asked (store-pins/producers).
func TestE4BHTTPModalities(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	converted := filepath.Join(roots.Checkpoints, dataroot.ConversionDirectory)
	model, projectorPath := filepath.Join(converted, "gemma-4-E4B-it-bf16.gguf"), filepath.Join(converted, "gemma-4-E4B-it-mmproj-bf16.gguf")
	activatedRoots, store := activated.Root(t)
	activation := activated.Inference(t, store, model, projectorPath, filepath.Join(roots.Models, "gemma-4-E4B-it"))
	raw := testcheck.Must(artifact.ReadContentFile(testcheck.FixturePath(t, "fixtures/e4b_protocol/cases.json")))(t)
	input, _, err := readProtocol(string(raw), func(name string) ([]byte, error) {
		return artifact.ReadContentFile(testcheck.FixturePath(t, name))
	})
	testcheck.NoError(t, err)
	runner := testcheck.Must(modelcli.OpenRunner(ctx, activatedRoots.Store, model, inference.OpenOptions{}))(t)
	defer func() {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
	}()
	projection := testcheck.Must(projector.OpenSession(ctx, projectorPath, projector.OpenOptions{CUDA: true, MediaPreprocess: activation.Projection.Processor}))(t)
	defer func() {
		if err := projection.Close(); err != nil {
			t.Error(err)
		}
	}()
	cases, err := serveProtocol(ctx, runner, projectionServing(projection), input)
	for _, test := range cases {
		t.Logf("%s: HTTP %d answered %q, finishing %q", test.Name, test.Status, test.Answer, test.Finish)
	}
	testcheck.NoError(t, err)
}
