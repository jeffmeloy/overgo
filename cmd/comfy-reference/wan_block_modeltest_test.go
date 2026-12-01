//go:build modeltest

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

var wanBlockCaptureFiles = []string{
	"fixtures/comfy/wan-official/blocks/camera.json",
	"fixtures/comfy/wan-official/blocks/control.json",
	"fixtures/comfy/wan-official/blocks/inp.json",
	"fixtures/comfy/wan-official/blocks/t2v.json",
}

func TestTheWanBlockCapturesParseStrictly(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	refRoot := filepath.Join(roots.References(), "comfy", "wan-official")

	requiredTensors := []string{"block_input", "block_output", "context", "modulation", "rope"}

	for _, rel := range wanBlockCaptureFiles {
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, rel)))(t)
		var capture wanBlockCapture
		if err := strictjson.Decode(bytes.NewReader(raw), &capture); err != nil {
			t.Fatalf("%s did not parse strictly: %v", rel, err)
		}
		if capture.Workflow == "" || capture.WorkflowFile == "" || capture.WorkflowSHA256 == "" {
			t.Errorf("%s: missing workflow provenance %+v", rel, capture)
		}
		wfBytes := testcheck.Must(os.ReadFile(filepath.Join(root, wanOfficialFixture, capture.WorkflowFile)))(t)
		if hashOf(wfBytes) != capture.WorkflowSHA256 {
			t.Errorf("%s: workflow sha256 %s != %s", rel, capture.WorkflowSHA256, hashOf(wfBytes))
		}
		if capture.BlockIndex != wanBlockIndex || capture.CallIndex != wanBlockCall {
			t.Errorf("%s: captured block=%d call=%d; want block=%d call=%d", rel, capture.BlockIndex, capture.CallIndex, wanBlockIndex, wanBlockCall)
		}
		if len(capture.CondOrUncond) == 0 || capture.WeightDType == "" {
			t.Errorf("%s: missing cond_or_uncond or weight_dtype", rel)
		}

		// Verify the linked pass-1 recording parses strictly and produced the
		// exact same sampler node 3 latent tensor payload bit-for-bit.
		recBytes := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(capture.Recording))))(t)
		var taken recording
		testcheck.NoError(t, strictjson.Decode(bytes.NewReader(recBytes), &taken))
		variant := strings.TrimSuffix(filepath.Base(capture.Recording), ".json")
		pass1Latent := testcheck.Must(recordedLatentTensorSHA256(filepath.Join(refRoot, "pass-1"), variant, taken))(t)
		if capture.LatentSHA256 != pass1Latent {
			t.Errorf("%s: capture latent_sha256 %s != pass-1/%s latent tensor %s", rel, capture.LatentSHA256, variant, pass1Latent)
		}

		// Verify the captured safetensors file on disk matches its hash, size,
		// and every declared tensor shape/dtype.
		sfPath := filepath.Join(refRoot, "blocks", capture.SafetensorsFile)
		sfBytes := testcheck.Must(os.ReadFile(sfPath))(t)
		if len(sfBytes) != capture.SafetensorsBytes || hashOf(sfBytes) != capture.SafetensorsSHA256 {
			t.Errorf("%s: safetensors %s mismatch (got %d bytes / %s, want %d bytes / %s)",
				rel, sfPath, len(sfBytes), hashOf(sfBytes), capture.SafetensorsBytes, capture.SafetensorsSHA256)
		}
		sf := testcheck.Must(safetensors.OpenFile(sfPath))(t)
		for _, name := range requiredTensors {
			meta, ok := capture.Tensors[name]
			if !ok {
				t.Errorf("%s: receipt missing tensor %s", rel, name)
				continue
			}
			tensor, ok := sf.Tensors[name]
			if !ok {
				t.Errorf("%s: safetensors %s missing tensor %s", rel, capture.SafetensorsFile, name)
				continue
			}
			gotShape := make([]int, len(tensor.Shape))
			for i, dim := range tensor.Shape {
				gotShape[i] = int(dim)
			}
			if !slices.Equal(gotShape, meta.Shape) {
				t.Errorf("%s: tensor %s shape %v != receipt %v", rel, name, gotShape, meta.Shape)
			}
			if len(tensor.Shape) == 0 || meta.SavedDType == "" || meta.OrigDType == "" {
				t.Errorf("%s: tensor %s invalid metadata %+v", rel, name, meta)
			}
		}
		if !slices.Equal(capture.Tensors["block_input"].Shape, capture.Tensors["block_output"].Shape) {
			t.Errorf("%s: block_input shape %v != block_output shape %v",
				rel, capture.Tensors["block_input"].Shape, capture.Tensors["block_output"].Shape)
		}
		testcheck.NoError(t, sf.Close())
	}
}
