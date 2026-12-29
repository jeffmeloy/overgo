//go:build modeltest

package main

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/benchmarkrecord/sequencebatch"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// Match the 92c3ec960 development panel. The first request contains
// the failing checks and assigned paths. No source, later turn or tool run.
func originalRepairPrompts(t *testing.T, r *inference.Runner, tools []modelapi.ChatTool) [][]tokenizer.TokenID {
	t.Helper()
	held := testcheck.Must(originalReading(testcheck.Must(dataroot.Resolve())(t)))(t)
	if len(held.Cases) != 12 || len(held.Attempts) != len(held.Cases) {
		t.Fatal("incomplete calibration reading")
	}
	prompts := make([][]tokenizer.TokenID, len(held.Cases))
	longest := 0
	for i, c := range held.Cases {
		a := held.Attempts[i]
		if a.Base != c.Base || len(a.Undo) == 0 {
			t.Fatalf("missing failure for %s", c.Base)
		}
		q := repairRequest{prompt: sourcePrompt, paths: c.Paths, failure: "failed " + strings.Join(a.Undo, ", "), instruction: patchInstruction, turn: 1, turns: held.Protocol.Turns}
		prompts[i] = solverPrompt(t, r, q.messages()[0].Content, tools...)
		if len(prompts[i]) > len(prompts[longest]) {
			longest = i
		}
	}
	t.Logf("cases=%d longest=%d decode=%d", len(prompts), len(prompts[longest]), solverLimit)

	t.Logf("selection=%s reading=%s inputs=%s", held.Protocol.Selection, testcheck.Must(artifact.JSONID(artifact.KindEvidence, held))(t), testcheck.Must(artifact.JSONID(artifact.KindEvidence, prompts))(t))
	return prompts
}

func logPanelSource(t *testing.T) {
	t.Helper()
	t.Logf("development speed rounds SignPower=%+v", evaluation.SignPower(panelRounds))
	ctx := t.Context()
	root := testcheck.Must(gitauthority.RepositoryRoot(ctx, "../.."))(t)
	// A landing replays the test with the candidate staged on its base.
	// Keep that replay distinct from a measurement on committed source.
	head, clean, err := gitauthority.CleanHead(ctx, root)
	testcheck.NoError(t, err)
	if !clean {
		diff := testcheck.Must(gitauthority.Query(ctx, root, "diff", "--binary", "--no-renames", "HEAD"))(t)
		t.Logf("uncommitted replay base=%s tracked_diff=%s", head, testcheck.Must(artifact.JSONID(artifact.KindEvidence, diff))(t))
	} else {
		t.Logf("commit=%s", head)
	}
}

// Use the original solver's active recipe without changing its width.
func openRepairPanel(t *testing.T, tools ...modelapi.ChatTool) (*sequencePanel, *inference.Runner) {
	t.Helper()
	logPanelSource(t)
	ctx := t.Context()
	path := modeltest.Directory(t, "Qwen3.5-9B-Q8_0.gguf")
	start := processmeasure.NewStopwatch()
	r := openSolverFixture(t, path, "model:sha256:896a878974e5de3ba5d60acbe0029ecbb025b8e499d51bbbebb5437818cbf8f4")
	identity := testcheck.Must(r.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
	load := testcheck.Must(start.Elapsed())(t)
	device := testcheck.Must(r.DeviceUUID(ctx))(t)
	env := testcheck.Must(runrecord.CurrentEnvironment(device, "cuda"))(t)
	free := testcheck.Must(r.DeviceMemory(ctx))(t).FreeBytes
	t.Logf("model=%s recipe=%s policy=%s residency=%s projections=%s environment=%s %+v load_ns=%d free_bytes=%d",
		identity.Model, identity.Recipe, r.RuntimePolicy().ID, r.RealizedResidency(), testcheck.Must(r.Projections())(t), env.ID, env, load, free)
	t.Cleanup(func() {
		t.Logf("attempt_ns=%d peak_device_bytes=%d peak_host_rss_bytes=%d", testcheck.Must(start.Elapsed())(t),
			testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
	})
	prompts := originalRepairPrompts(t, r, tools)
	lengths := make([]int, len(prompts))
	for i, ids := range prompts {
		lengths[i] = len(ids)
	}
	t.Logf("batch-sequences greedy continue-after-eog prompt_tokens=%v output_per_row=%d decode_appends_per_row=%d", lengths, solverLimit, solverLimit-1)
	return &sequencePanel{environment: env.ID, prompts: prompts, tokens: solverLimit, free: free, usable: r.UsableContext,
		open: func(width int, arm panelArm) (sequencebatch.Batch, error) {
			return sequencebatch.Open(r, inference.ContinuousBatchOptions{MaxSequences: width, PackCellRows: arm.packed}, true, 0)
		},
		start: benchmarkrecord.StartGenerationTiming,
	}, r
}

func TestConcurrentSequencesAgainstSequential(t *testing.T) {
	panel, r := openRepairPanel(t)
	width := panel.screen(t)
	if panel.compare(t, panelArm{name: "sequential", width: 1}, panelArm{name: "concurrent", width: width, packed: true}) {
		id := testcheck.Must(r.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
		qualified := testcheck.Must(r.RuntimePolicy().RepairPanelWidth(id, panel.environment))(t)
		t.Logf("proposed width=%d recorded=%d model=%s recipe=%s", width, qualified, id.Model, id.Recipe)
	} else {
		t.Log("no win over sequential")
	}
}

// Compare a cold common prefix against reading that same prefix in each
// prompt. Each group starts a new batch, without seeding it from a previous
// timing. Keep the input order and the panel's sequential feedback unchanged.
func TestSharedPrefixAgainstSeparateReads(t *testing.T) {
	// The worker supplies the same tool declarations before each user
	// request. Render them for both arms, with no tool invocation.
	tools := testcheck.Must(repairTools(testcheck.Must(agenttool.RepairManuals())(t)))(t)
	panel, r := openRepairPanel(t, tools...)
	id := testcheck.Must(r.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
	width := testcheck.Must(r.RuntimePolicy().RepairPanelWidth(id, panel.environment))(t)
	if width < 2 || width > len(panel.prompts) {
		t.Fatalf("no qualified width for %s on %s", id.Recipe, panel.environment)
	}
	// Replay the same two-part requests sequentially and in both arms.
	// At 0878c914c an unsplit prompt changed picks on six of twelve
	// requests. This is a cache reuse comparison only.
	panel.boundary = len(panel.prompts[0])
	for _, ids := range panel.prompts[1:] {
		panel.boundary = min(panel.boundary, len(ids))
		for i := range panel.boundary {
			if ids[i] != panel.prompts[0][i] {
				panel.boundary = i
				break
			}
		}
	}
	for _, ids := range panel.prompts {
		if panel.boundary == 0 || panel.boundary >= len(ids) {
			t.Fatalf("invalid common opening %d of %d tokens", panel.boundary, len(ids))
		}
	}
	t.Logf("common opening=%d tokens, cold split prompts on all arms", panel.boundary)
	separate := panelArm{name: "separate", width: width, packed: true}
	shared := panelArm{name: "shared", width: width, packed: true, shared: true}
	for _, arm := range []panelArm{{name: "sequential", width: 1}, separate, shared} {
		_, err := panel.measure(t, arm, 0)
		testcheck.NoError(t, err)
	}
	if !panel.compare(t, separate, shared) {
		t.Log("no shared prefix win over separate reads")
	}
}

// The whole-prompt sequential arm on 0878c914c predates this scheduler.
// Replay all twelve spent requests with their tools and free-running picks.
func TestPanelAtWidthReproducesSequentialOutputs(t *testing.T) {
	tools := testcheck.Must(repairTools(testcheck.Must(agenttool.RepairManuals())(t)))(t)
	panel, runner := openRepairPanel(t, tools...)
	id := testcheck.Must(runner.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
	ctx := t.Context()
	width := testcheck.Must((searchPlan{}).panelWidth(ctx, runner, id))(t)
	if width <= 1 || width > len(panel.prompts) {
		t.Fatalf("unqualified panel width %d for %s on %s", width, id.Recipe, panel.environment)
	}
	g := testcheck.Must(runner.NewContinuousGenerator(panelBatch(width)))(t)
	defer func() { testcheck.NoError(t, g.(io.Closer).Close()) }()
	rows := make([][]tokenizer.TokenID, len(panel.prompts))
	failures := panelAttempts(0, len(rows), width, func(i int) error {
		ids := panel.prompts[i]
		opts := panelOptions(ids, panel.tokens)
		opts.ContinueAfterEOG = true
		var read modelapi.PromptEvaluation
		opts.OnPromptEvaluated = func(e modelapi.PromptEvaluation) { read = e }
		got, _, err := g.Generate(ctx, "", opts)
		if err != nil {
			return err
		}
		if len(got) != len(ids)+panel.tokens || !slices.Equal(got[:len(ids)], ids) || read.Tokens != len(ids) || read.Cached != 0 {
			return fmt.Errorf("prompt of %d tokens evaluated %+v, returned %d tokens", len(ids), read, len(got))
		}
		rows[i] = got[len(ids):]
		return nil
	})
	for i, err := range failures {
		if err != nil {
			t.Errorf("row %d: %v", i, err)
		}
	}
	const sequential = "evidence:sha256:980c7ef6695d60f3ac22a70e3715c56fde6f695a38949f258be0636c5cc1bf33"
	got := testcheck.Must(artifact.JSONID(artifact.KindEvidence, rows))(t)
	t.Logf("width=%d rows=%d picks=%d output=%s", width, len(rows), panel.tokens*len(rows), got)
	if got.String() != sequential {
		t.Fatalf("concurrent panel differs from sequential %s", sequential)
	}
}
