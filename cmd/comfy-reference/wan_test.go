package main

import (
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWanVariantRequestsMatchOfficialTemplates verifies that all 12 official
// Wan 2.1 recording variants build valid ComfyUI API graphs with official
// negative prompts, expected guidance chains, required intermediate saves, and
// non-intrusive block capture attachment.
func TestWanVariantRequestsMatchOfficialTemplates(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)
	fixtureDir := filepath.Join(root, wanOfficialFixture)

	variants := wanVariants()
	if len(variants) != 12 {
		t.Fatalf("wanVariants returned %d variants; want 12", len(variants))
	}
	blockWorkflows := map[string]bool{}
	for _, spec := range variants {
		neg, wfHash, err := readTemplateNegativePrompt(filepath.Join(fixtureDir, spec.WorkflowFile))
		testcheck.NoError(t, err)
		if neg == "" || len(wfHash) != 64 {
			t.Fatalf("%s: bad template negative/hash (%d chars, hash=%q)", spec.Name, len(neg), wfHash)
		}
		req := spec.Build(spec.Seed1, neg)
		if _, ok := req["3"]; !ok || req["3"].ClassType != "KSampler" {
			t.Fatalf("%s: missing KSampler node 3", spec.Name)
		}
		for _, mustSave := range []string{"overgo-save-pos", "overgo-save-neg", "overgo-save-init", "overgo-save-frames-png"} {
			if _, ok := req[mustSave]; !ok {
				t.Errorf("%s: missing required save node %s", spec.Name, mustSave)
			}
		}
		if spec.WorkflowKind == "camera" {
			if _, ok := req["overgo-save-camera"]; !ok {
				t.Errorf("%s: missing overgo-save-camera node", spec.Name)
			}
		}
		if spec.WorkflowKind == "control" {
			if _, ok := req["overgo-save-canny"]; !ok {
				t.Errorf("%s: missing overgo-save-canny node", spec.Name)
			}
		}
		// Verify guidance ablation topology on Fun InP.
		switch spec.Name {
		case "inp-published":
			for _, id := range []string{"65", "66", "67", "68"} {
				if _, ok := req[id]; !ok {
					t.Errorf("inp-published missing guidance node %s", id)
				}
			}
		case "inp-guidance-off":
			for _, id := range []string{"65", "66", "68"} {
				if _, ok := req[id]; ok {
					t.Errorf("inp-guidance-off unexpectedly has guidance node %s", id)
				}
			}
		case "inp-only-slg":
			if _, ok := req["65"]; !ok {
				t.Errorf("inp-only-slg missing SLG node 65")
			}
			for _, id := range []string{"66", "68"} {
				if _, ok := req[id]; ok {
					t.Errorf("inp-only-slg unexpectedly has node %s", id)
				}
			}
		case "inp-only-cfg-zero-star":
			if _, ok := req["66"]; !ok {
				t.Errorf("inp-only-cfg-zero-star missing CFGZeroStar node 66")
			}
			for _, id := range []string{"65", "68"} {
				if _, ok := req[id]; ok {
					t.Errorf("inp-only-cfg-zero-star unexpectedly has node %s", id)
				}
			}
		case "inp-only-temp-attn":
			if _, ok := req["68"]; !ok {
				t.Errorf("inp-only-temp-attn missing TempAttn node 68")
			}
			for _, id := range []string{"65", "66"} {
				if _, ok := req[id]; ok {
					t.Errorf("inp-only-temp-attn unexpectedly has node %s", id)
				}
			}
		}
		if spec.BlockWorkflow != "" {
			blockWorkflows[spec.BlockWorkflow] = true
			testcheck.NoError(t, attachWanBlockCapture(req, "block-"+spec.BlockWorkflow))
			hook, ok := req["overgo-block-capture"]
			if !ok || hook.ClassType != "OvergoCaptureWanBlock" {
				t.Fatalf("%s: attachWanBlockCapture did not insert hook", spec.Name)
			}
			if modelLink, ok := req["3"].Inputs["model"].([]any); !ok || len(modelLink) != 2 || modelLink[0] != "overgo-block-capture" {
				t.Fatalf("%s: KSampler model input = %#v; want link to overgo-block-capture", spec.Name, req["3"].Inputs["model"])
			}
		}
	}
	wantBlocks := []string{"camera", "control", "inp", "t2v"}
	var gotBlocks []string
	for wf := range blockWorkflows {
		gotBlocks = append(gotBlocks, wf)
	}
	slices.Sort(gotBlocks)
	if !slices.Equal(gotBlocks, wantBlocks) {
		t.Fatalf("block capture workflows = %v; want %v", gotBlocks, wantBlocks)
	}
}
