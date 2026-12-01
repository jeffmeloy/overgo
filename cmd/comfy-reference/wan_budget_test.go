package main

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type wanPassBudget struct {
	Measured  string                  `json:"measured"`
	Workflows []wanWorkflowPassBudget `json:"workflows"`
}

type wanWorkflowPassBudget struct {
	Variant        string          `json:"variant"`
	Workflow       string          `json:"workflow"`
	WorkflowFile   string          `json:"workflow_file"`
	Pass1Recording string          `json:"pass1_recording"`
	Pass2Recording string          `json:"pass2_recording"`
	Steps          int             `json:"steps"`
	Pass1MS        int64           `json:"pass1_ms"`
	Pass2MS        int64           `json:"pass2_ms"`
	SpreadMS       int64           `json:"spread_ms"`
	ComfyColdMS    float64         `json:"comfy_cold_ms"`
	ComfyWarmMS    float64         `json:"comfy_warm_ms"`
	ComfyStepMS    float64         `json:"comfy_step_ms"`
	Parts          []wanBudgetPart `json:"parts"`
	StepMS         []float64       `json:"step_ms"`
}

type wanBudgetPart struct {
	Part    string   `json:"part"`
	Nodes   []string `json:"nodes"`
	Pass1MS float64  `json:"pass1_ms"`
	Pass2MS float64  `json:"pass2_ms"`
}

func TestTheWanPassBudgetAddsUpToItsRecording(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)
	raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, "fixtures/comfy/wan-official/pass_budget.json")))(t)
	var budget wanPassBudget
	testcheck.NoError(t, strictjson.Decode(bytes.NewReader(raw), &budget))
	if budget.Measured == "" || len(budget.Workflows) == 0 {
		t.Fatalf("wan pass_budget.json missing measured provenance or workflows")
	}

	requiredParts := []string{"prompt", "conditioning", "sampler", "decode", "clip", "instrumentation"}
	seenWorkflows := map[string]bool{}
	var seenVariants []string

	for _, entry := range budget.Workflows {
		seenWorkflows[entry.Workflow] = true
		seenVariants = append(seenVariants, entry.Variant)

		var p1, p2 recording
		p1Raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(entry.Pass1Recording))))(t)
		p2Raw := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(entry.Pass2Recording))))(t)
		testcheck.NoError(t, strictjson.Decode(bytes.NewReader(p1Raw), &p1))
		testcheck.NoError(t, strictjson.Decode(bytes.NewReader(p2Raw), &p2))

		if entry.Pass1MS != p1.Milliseconds || entry.Pass2MS != p2.Milliseconds {
			t.Errorf("%s: recorded totals (%d, %d) != budget (%d, %d)",
				entry.Variant, p1.Milliseconds, p2.Milliseconds, entry.Pass1MS, entry.Pass2MS)
		}
		wantSpread := p1.Milliseconds - p2.Milliseconds
		if wantSpread < 0 {
			wantSpread = -wantSpread
		}
		if entry.SpreadMS != wantSpread {
			t.Errorf("%s: spread_ms %d != |pass1 - pass2| %d", entry.Variant, entry.SpreadMS, wantSpread)
		}
		prog := p2.Progress["3"]
		if len(prog) == 0 || entry.Steps != prog[len(prog)-1].Max {
			t.Errorf("%s: steps %d != pass-2 sampler progress max", entry.Variant, entry.Steps)
		}

		assigned := map[string]string{}
		partNames := map[string]bool{}
		var sumP1, sumP2, coldNoInst, warmNoInst, samplerP2 float64
		for _, part := range entry.Parts {
			partNames[part.Part] = true
			var nodeSumP1, nodeSumP2 float64
			for _, node := range part.Nodes {
				if prev, dup := assigned[node]; dup {
					t.Errorf("%s: node %s assigned to both %s and %s", entry.Variant, node, prev, part.Part)
				}
				assigned[node] = part.Part
				nodeSumP1 += p1.NodeSeconds[node] * 1000
				nodeSumP2 += p2.NodeSeconds[node] * 1000
			}
			if math.Abs(part.Pass1MS-nodeSumP1) > 0.05 || math.Abs(part.Pass2MS-nodeSumP2) > 0.05 {
				t.Errorf("%s/%s: part ms (%.2f, %.2f) != node sums (%.2f, %.2f)",
					entry.Variant, part.Part, part.Pass1MS, part.Pass2MS, nodeSumP1, nodeSumP2)
			}
			sumP1 += part.Pass1MS
			sumP2 += part.Pass2MS
			if part.Part != "instrumentation" {
				coldNoInst += part.Pass1MS
				warmNoInst += part.Pass2MS
			}
			if part.Part == "sampler" {
				samplerP2 = part.Pass2MS
			}
		}
		for _, wantPart := range requiredParts {
			if !partNames[wantPart] {
				t.Errorf("%s: missing required part %q", entry.Variant, wantPart)
			}
		}
		for node := range p1.NodeSeconds {
			if assigned[node] == "" {
				t.Errorf("%s: pass-1 node %s is not accounted for in parts", entry.Variant, node)
			}
		}
		for node := range p2.NodeSeconds {
			if assigned[node] == "" {
				t.Errorf("%s: pass-2 node %s is not accounted for in parts", entry.Variant, node)
			}
		}

		// Parts must sum to each recorded whole within both the pass-1/pass-2
		// spread and a tight 25 ms wall-clock accounting tolerance.
		limit := math.Min(float64(entry.SpreadMS), 25.0)
		if math.Abs(sumP1-float64(entry.Pass1MS)) > limit {
			t.Errorf("%s: pass-1 parts sum %.2f ms differs from recorded %d ms by more than %.2f ms",
				entry.Variant, sumP1, entry.Pass1MS, limit)
		}
		if math.Abs(sumP2-float64(entry.Pass2MS)) > limit {
			t.Errorf("%s: pass-2 parts sum %.2f ms differs from recorded %d ms by more than %.2f ms",
				entry.Variant, sumP2, entry.Pass2MS, limit)
		}
		if math.Abs(entry.ComfyColdMS-coldNoInst) > 0.1 || math.Abs(entry.ComfyWarmMS-warmNoInst) > 0.1 {
			t.Errorf("%s: comfy cold/warm bars (%.2f, %.2f) != non-instrumentation sums (%.2f, %.2f)",
				entry.Variant, entry.ComfyColdMS, entry.ComfyWarmMS, coldNoInst, warmNoInst)
		}

		if len(entry.StepMS) != entry.Steps {
			t.Errorf("%s: %d step timings != %d steps", entry.Variant, len(entry.StepMS), entry.Steps)
		}
		var stepSum float64
		for i, ms := range entry.StepMS {
			if ms <= 0 {
				t.Errorf("%s: step %d duration %.2f ms must be positive", entry.Variant, i+1, ms)
			}
			stepSum += ms
		}
		if math.Abs(stepSum-samplerP2) > 0.1 {
			t.Errorf("%s: step_ms sum %.2f ms != sampler pass-2 %.2f ms", entry.Variant, stepSum, samplerP2)
		}
		if math.Abs(entry.ComfyStepMS-samplerP2/float64(entry.Steps)) > 0.05 {
			t.Errorf("%s: comfy_step_ms %.2f != %.2f", entry.Variant, entry.ComfyStepMS, samplerP2/float64(entry.Steps))
		}
	}

	for _, wf := range []string{"t2v", "inp", "control", "camera"} {
		if !seenWorkflows[wf] {
			t.Errorf("wan pass_budget.json missing official workflow %q", wf)
		}
	}
	var wantRepeated []string
	for _, spec := range wanVariants() {
		if spec.RecordWarm {
			wantRepeated = append(wantRepeated, spec.Name)
		}
	}
	slices.Sort(seenVariants)
	slices.Sort(wantRepeated)
	if !slices.Equal(seenVariants, wantRepeated) {
		t.Errorf("budget covers variants %v; want all warm-repeated variants %v", seenVariants, wantRepeated)
	}
}
