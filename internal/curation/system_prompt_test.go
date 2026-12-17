package curation

import (
	"errors"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// The stages use deslop turns. The independent M5 run uses the same
// population with the original turns. Never pool their expected outputs.
func pinnedPromptStages(t *testing.T) []entryRow {
	t.Helper()
	leakage := pinnedStageEntry(t, "testdata/combine_sharegpt_025-system-leakage.jsonl.gz", "025-system-leakage.jsonl.gz")
	prompts := pinnedStageEntry(t, "testdata/combine_sharegpt_026-system-prompt.jsonl.gz", "026-system-prompt.jsonl.gz")
	return slices.Concat(leakage, prompts)
}

func TestSystemPromptReplayMatchesM5AndExcludesProtectedContexts(t *testing.T) {
	stages := pinnedPromptStages(t)
	// combine_sharegpt 6dfb8ff6 tests/e2e/golden_m5.py run_m5.
	// All six outputs matched the pin. Keep only model_call additions for
	// system requests and their judges whose keys were absent in 025/026.
	data := testcheck.Must(os.ReadFile("testdata/combine_sharegpt_m5_extra.jsonl.gz"))(t)
	if artifact.SHA256Hex(data) != "ad0819f2bab870bce9845e92fc7be3b4c22cf615062e23b210333e0e9036ee31" {
		t.Fatal("changed M5 calls")
	}
	extra := nearEntryRows(t, data)
	fit, table, work, _, _ := pinnedReplay(t)
	fit.systemVariant = "deslop"
	ids := fit.keptIDs()
	replay := testcheck.Must(fit.replayRewrites(t.Context(), table, work, ids, rewriteRoundLimit))(t)
	if !replay.Settled || len(table.changes) == 0 {
		t.Fatalf("missing M4 changes %+v", replay)
	}
	pins := loadReferencePin(t).Inventory.Files
	for _, variant := range []string{"deslop", "original"} {
		t.Run(variant, func(t *testing.T) {
			rows := stages
			if variant == "original" {
				rows = slices.Concat(rows, extra)
			}
			run := stageRun(t, referenceStageVectorsAndEntries(t), rows)
			run.systemVariant, run.rewriter = variant, fit.rewriter
			roles := []string{"audio_embedder=stub-audio", "embedder=stub-model", "fluency_scorer=stub-scorer", "judge=stub-judge", "rewriter=stub-rewriter", "tokenizer=stub-tokenizer"}
			got := testcheck.Must(run.systemPrompts(t.Context(), table, ids, roles))(t)
			t.Logf("%d eligible, %d attempts, %d accepted, %d exhausted, %d distinct calls", got.Eligible, got.Attempts, got.Accepted, got.Exhausted, len(run.calls.asked))
			if got.Eligible != 286 || got.Eligible+got.Excluded != len(ids) || got.Accepted+got.Exhausted != got.Eligible || got.Limit != "0.5" || got.Refusal == "" {
				t.Fatalf("wrong census or leakage decision %+v", got)
			}
			threshold := dumpRow(map[string]any{"name": "system-prompt.leakage", "value": got.Limit, "status": "uncalibrated", "evidence": dumpRow(map[string]any{"inputs": testcheck.Must(bindingValue(got.Binding))(t), "refused": got.Refusal})})
			meta := dumpRow(map[string]any{"key": "system-leakage.bound-refused", "value": got.Refusal})
			for name, digest := range map[string]string{"system_attempt": got.AttemptDigest, "system_prompt": got.PromptDigest, "conversation_flag": got.FlagDigest, "threshold": dumpDigest([]string{threshold}), "meta": dumpDigest([]string{meta})} {
				want := pins["fixtures/golden/m5/dump/"+name+".jsonl"]
				if variant == "deslop" {
					want = dumpDigest(tableRows(t, stages, name))
				}
				if digest != want {
					t.Errorf("%s %s, want %s", name, digest, want)
				}
			}
			if variant == "original" {
				if got.Attempts != 505 || got.Accepted != 243 || !maps.Equal(got.Failures, map[string]int{"length": 96, "phrase": 76, "role-reference": 81, "leakage": 9}) {
					t.Errorf("M5 mismatch %+v", got)
				}
				for _, key := range recordedKeys(t, extra) {
					if run.calls.asked[key] == 0 {
						t.Errorf("unused M5 request %s", key)
						break
					}
				}
			} else if !slices.Equal(run.calls.askedSince(nil), recordedKeys(t, stages)) {
				t.Fatal("wrong stage requests")
			}
			for key, n := range run.calls.asked {
				if n != 1 && strings.Contains(run.calls.responses[key], "stub-rewriter") {
					t.Fatalf("attempt %s replayed %d times", key, n)
				}
			}
			// A change outside the fit must not alter the prompts or the
			// document frequencies used to judge them.
			run.lexical.apply(lexicalUnit{id: "outside", texts: []string{"I am a careful guide"}})
			again := testcheck.Must(run.systemPrompts(t.Context(), table, ids, roles))(t)
			if digestOf(got) != digestOf(again) {
				t.Fatal("outside data changed system prompt evidence")
			}
			clear(run.calls.responses)
			if _, err := run.systemPrompts(t.Context(), table, ids, roles); !errors.Is(err, errUnrecordedCall) {
				t.Errorf("missing recordings: %v", err)
			}
		})
	}
}

func TestPromptSelectionKeepsCharacterBudgetsAndOriginalContexts(t *testing.T) {
	var turns []nearTurn
	for range 6 {
		turns = append(turns, nearTurn{role: "user", kind: "text", text: "日"}, nearTurn{role: "assistant", kind: "text", text: "本"})
	}
	// Select the first two exchanges and the earlier middle of [2,6).
	if got := selectedExchanges(turns, 6); !slices.Equal(got, [][2]int{{0, 1}, {2, 3}, {6, 7}}) {
		t.Fatalf("selected %v", got)
	}
	turns[0].text = strings.Repeat("A", 10)
	if got := selectedExchanges(turns, 6); !slices.Equal(got, [][2]int{{2, 3}, {4, 5}, {6, 7}}) {
		t.Fatalf("oversized lead blocked a later exchange %v", got)
	}
	system := "Original"
	run := nearRun{conversations: map[string]nearConversation{"id": {system: &system, turns: turns}}, systemVariant: "deslop"}
	table := phraseTable{changes: map[string]map[int]string{"id": {1: "Changed"}}}
	unit := run.promptUnit("id", &table, nil)
	if unit.first != "Changed" || turns[1].text != "本" || system != "Original" || !strings.Contains(unit.prompt, "Current system prompt: Original") {
		t.Fatal("rewrite damaged a protected context")
	}
	run.systemVariant = "original"
	if clean := run.promptUnit("id", &table, nil); clean.first != "本" || strings.Contains(clean.prompt, "Changed") {
		t.Fatal("original prompt used edited text")
	}
	lex := systemLexicon{documents: 100, df: map[string]int{"copied": 1, "known": 1, "common": 100}}
	if got := lex.leakage("copied copied unknown common known", "copied"); got != 0.5 {
		t.Fatalf("leakage %v", got)
	}
	if got := lex.leakage("copied", "a `copied` token"); got != 0 {
		t.Fatalf("protected token counted: %v", got)
	}
}
