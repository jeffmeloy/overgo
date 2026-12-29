//go:build modeltest

package main

import (
	"errors"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

// Exposure labels describe the panel before ordinary search. Join the actual
// attempts by base, including attempts that never reached a patch or a test.
func spentRepairPrompt(t *testing.T) (repairRequest, presenceProtocol) {
	t.Helper()
	panel := testcheck.Must(frozenPanel())(t)
	held := checkedPanelExport(t, "search")
	run := testcheck.Must(heldSearch())(t).Run
	if run == nil || held.Receipt != run.Receipt || held.AuditReceipt != run.Audit || held.Reading.Protocol != run.Protocol {
		t.Fatal("repair comparison needs the frozen search and audit")
	}
	seen := map[string]int{}
	for i, a := range held.Reading.Attempts {
		if _, duplicate := seen[a.Base]; duplicate {
			t.Fatal("repeated search base", a.Base)
		}
		seen[a.Base] = i
	}
	var first *panelRepair
	var a presenceAttempt
	fresh := 0
	for i := range panel.Repairs {
		r := &panel.Repairs[i]
		if r.Case == nil {
			continue
		}
		j, ok := seen[r.Case.Base]
		if !ok {
			fresh++
			continue
		}
		if !reflect.DeepEqual(held.Reading.Cases[j], *r.Case) {
			t.Fatal("changed first-wave case", r.Rank)
		}
		if first == nil && r.Exposure == exposureSpent {
			first, a = r, held.Reading.Attempts[j]
		}
		delete(seen, r.Case.Base)
	}
	power := evaluation.ModelSignPower(fresh, 2)
	t.Logf("fresh first-wave pairs against each of two controls: %s", power.WinDesign())
	if len(seen) != 0 || fresh != 0 || power.Wins != 0 || first == nil || first.Rank != 3 {
		t.Fatal("first-wave supply changed, recheck eligibility before any comparison")
	}

	// Read production at the base and only the read-only tests from the fix.
	// Never send another worker's reply, solution text or a later revision.
	ctx := t.Context()
	root := testcheck.Must(gitauthority.RepositoryRoot(ctx, "../.."))(t)
	c := testcheck.Must(repairFiles(ctx, root, presenceCase{Base: first.Case.Base, solution: "3862007169be4df1a903b08f1bfd47decb45acd7"}))(t)
	if !slices.Equal(c.Paths, first.Case.Paths) {
		t.Fatal("changed assigned files")
	}
	j := repairJudge{tree: filepath.Join(t.TempDir(), "base"), task: c, shows: panel.Shows}
	files := testcheck.Must(j.checkout(ctx, root))(t)
	p := run.Protocol
	q := repairRequest{prompt: p.Prompt, turn: 1, turns: p.Turns, paths: c.Paths, tests: c.tests, inputBytes: p.inputLimit(), instruction: patchInstruction, output: a.UndoOutput, failure: "failed " + strings.Join(a.Undo, ", ")}
	if len(a.Hints) > 0 {
		q.failure += "\nTerms from the base failure also found in assigned source: " + strings.Join(a.Hints, ", ")
	}
	q.pages = q.excerpts(files)
	prompt := testcheck.Must(artifact.JSONID(artifact.KindEvidence, q.messages()))(t)
	if prompt.DigestHex() != "6178c852cb23654c8dc5e4ac8ec7036b0f51cbf04afb959bbd3eb45f608c1480" {
		t.Fatal("changed first-turn prompt", prompt)
	}
	t.Logf("dry run spent rank=%d prompt=%s per-model budget=%s", first.Rank, prompt, p.Wall)
	return q, p
}

// One shared first turn only. No tool executes, no solve is scored and
// none of these already exposed tasks can assign a repair role.
func TestMuseGlimmerOnTheRepairPanel(t *testing.T) {
	q, protocol := spentRepairPrompt(t)
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	if testcheck.Must(agenttool.NewCatalogSnapshot(manuals))(t).ID != protocol.Tools {
		t.Fatal("changed repair tools")
	}
	tools := testcheck.Must(repairTools(manuals))(t)
	for _, arm := range []struct{ name, path, model string }{
		{"glimmer", "Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-Q6_K.gguf", "model:sha256:d279a5a4a4832d8e6f1e551c7b3ba6e75081199ea952bf358ab64eb1aa357cb3"},
		{"qwen38", "Qwen3.8-27B-UD-Q6_K/Qwen3.8-27B-UD-Q6_K.gguf", solverEditorID},
		{"qwen4", "Qwen4-35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", presenceModel},
	} {
		t.Run(arm.name, func(t *testing.T) {
			ctx := t.Context()
			start := time.Now()
			r := openSolverFixture(t, modeltest.Directory(t, arm.path), arm.model)
			p := protocol
			// UsableContext weighs the cache alone. Reserving the full 262144
			// positions left no room for Qwen4's prefill on the 48 GiB card.
			// Keep its proven panel window and allow all remaining positions.
			if arm.model != presenceModel {
				p.Context = int(testcheck.Must(r.UsableContext(testcheck.Must(r.DeviceMemory(ctx))(t).FreeBytes))(t))
			}
			p.Output = p.Context
			if p.inputLimit() <= 0 {
				t.Fatal("insufficient room for the shared source window", p.Context)
			}
			t.Logf("open=%s usable context=%d policy=%s", time.Since(start), p.Context, r.RuntimePolicy().ID)
			bounded, cancel := clioptions.Limited(ctx, p.Wall, errors.New("repair dry run exhausted its panel budget"))
			defer cancel()
			turn := testcheck.Must(nativeRepairTurn(bounded, r, tools, q, p))(t)
			if !reflect.DeepEqual(turn.window, q.messages()) || turn.OutputTokens <= 0 || turn.PromptTokens+turn.OutputTokens > p.Context {
				t.Fatal("changed source window or token accounting")
			}
			var names []string
			for _, call := range turn.Reply.ToolCalls {
				if !slices.ContainsFunc(tools, func(tool modelapi.ChatTool) bool { return tool.Function.Name == call.Function.Name }) {
					t.Fatal("tool outside repair catalog", call.Function.Name)
				}
				names = append(names, call.Function.Name)
			}
			t.Logf("prompt=%d output=%d generation=%s calls=%v result=%q", turn.PromptTokens, turn.OutputTokens, turn.Generation, names, turn.Result)
			if turn.Result != "" || !validRepairCalls(turn.Reply.ToolCalls) {
				t.Fatal("missing or malformed repair call")
			}
		})
	}
}
