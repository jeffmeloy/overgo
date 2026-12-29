//go:build modeltest

package main

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/strataspec"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type lookupEdit struct {
	Prompt []tokenizer.TokenID
	Tokens int
}

// Alternate by original repair, never splitting turns from one case across
// calibration and measurement. Use the first proposed edit per case. The
// replay asks for the edited source, never executing any proposed change.
func lookupEdits(t *testing.T, r *inference.Runner, reading presenceReading, parity int) []lookupEdit {
	t.Helper()
	var edits []lookupEdit
cases:
	for i := parity; i < len(reading.Attempts); i += 2 {
		for _, turn := range reading.Attempts[i].Turns {
			for _, call := range turn.Reply.ToolCalls {
				if call.Function.Name != "repair.patch" {
					continue
				}
				raw := testcheck.Must(repairCalls(call.Function))(t)
				var edit struct{ Path, Old, New string }
				testcheck.NoError(t, strictjson.DecodeBytes(raw[0], &edit))
				old, next := []rune(edit.Old), []rune(edit.New)
				prefix := 0
				for prefix < min(len(old), len(next)) && old[prefix] == next[prefix] {
					prefix++
				}
				for len(old) > prefix && len(next) > prefix && old[len(old)-1] == next[len(next)-1] {
					old, next = old[:len(old)-1], next[:len(next)-1]
				}
				request := fmt.Sprintf("In %s replace %q by %q at character %d. Return the edited Go fragment only.\nBefore:\n%s\nAfter:\n", edit.Path, string(old[prefix:]), string(next[prefix:]), prefix, edit.Old)
				ids := testcheck.Must(r.TokenizeText(request, true, true))(t)
				size := len(testcheck.Must(r.TokenizeText(edit.New, false, false))(t))
				edits = append(edits, lookupEdit{ids, size})
				continue cases
			}
		}
		t.Fatalf("missing edit on case %d", i)
	}
	return edits
}

type lookupRead struct {
	rows         [][]tokenizer.TokenID
	spans        [][][2]int
	window, kept [strataspec.LookupWindow + 1]int
	tokens       int
	elapsed      time.Duration
}

func (a *lookupRead) run(t *testing.T, r *inference.Runner, edits []lookupEdit, trial *strataspec.LookupTrial) {
	t.Helper()
	for _, edit := range edits {
		var spans [][2]int
		if trial.Calibrate {
			spans = make([][2]int, 0, edit.Tokens)
		}
		opts := modelapi.GenerateOptions{PromptTokenIDs: edit.Prompt, MaxNewTokens: edit.Tokens, DeviceGreedy: true, ContinueAfterEOG: true, StrataRound: true, Lookup: trial,
			OnDraftSpan: func(n, accepted int) {
				a.window[n+1]++
				a.kept[n+1] += accepted
				if trial.Calibrate {
					spans = append(spans, [2]int{n, accepted})
				}
			},
		}
		start := time.Now()
		ids, _, err := r.Generate(t.Context(), "", opts)
		a.elapsed += time.Since(start)
		testcheck.NoError(t, err)
		if len(ids) != len(edit.Prompt)+edit.Tokens || !slices.Equal(ids[:len(edit.Prompt)], edit.Prompt) {
			t.Fatal("short edit or changed prompt")
		}
		a.rows = append(a.rows, ids[len(edit.Prompt):])
		if trial.Calibrate {
			a.spans = append(a.spans, spans)
		}
		a.tokens += edit.Tokens
	}
}

func TestLookupDraftsOnRepairEdits(t *testing.T) {
	const rounds = panelRounds
	logPanelSource(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	reading := testcheck.Must(originalReading(roots))(t)
	const dir = "Qwen3.8-Flash-Next/unsloth-UD-IQ4_XS/"
	path := roots.ResolveModelPath(dir + "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")
	draft := roots.ResolveModelPath(dir + "Qwen3.8-Flash-Next-MTP-q2_0.gguf")
	start := time.Now()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative))(t)
	defer loaded.Close()
	r := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{Draft: draft, StrataRound: true, HoldExperts: true, LookupBursts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	load := time.Since(start)
	env := testcheck.Must(runrecord.CurrentEnvironment(testcheck.Must(r.DeviceUUID(t.Context()))(t), "cuda"))(t)
	t.Logf("model=%s draft=%s policy=%s environment=%s load=%s", r.ModelID(), testcheck.Must(artifact.IdentifyFile(artifact.KindDraft, draft))(t), r.RuntimePolicy().ID, env.ID, load)
	if !r.SpeculatesByDefault() || r.SpeculativeDraftTokens() != strataspec.LookupWindow-1 {
		t.Fatal("missing full verifier")
	}
	dev := lookupEdits(t, r, reading, 0)
	// Holding experts prevents promotion, but graph allocation can still
	// move experts to host memory. Exercise every development width before
	// comparing runs. The longest prompt alone left 375 evictions to come.
	cardExperts := func() uint64 {
		memory := testcheck.Must(r.DeviceMemory(t.Context()))(t)
		if memory.Experts == nil || memory.Experts.CardExperts == 0 {
			t.Fatal("missing device experts")
		}
		return memory.Experts.CardExperts
	}
	before := cardExperts()
	var warm, calibration lookupRead
	warm.run(t, r, dev, &strataspec.LookupTrial{Calibrate: true})
	fixed := cardExperts()
	t.Logf("graph setup elapsed=%s card experts %d to %d", warm.elapsed, before, fixed)
	checkPlacement := func() {
		t.Helper()
		if got := cardExperts(); got != fixed {
			t.Fatalf("device expert count changed from %d to %d", fixed, got)
		}
	}
	if before != fixed {
		// A run spanning two placements cannot be the reference. Allow
		// one setup pass only, never retry a token or timing mismatch.
		warm = lookupRead{}
		warm.run(t, r, dev, &strataspec.LookupTrial{Calibrate: true})
		checkPlacement()
	}
	probe := strataspec.LookupTrial{Calibrate: true}
	calibration.run(t, r, dev, &probe)
	checkPlacement()
	for i, row := range warm.rows {
		for j, id := range row {
			if got := calibration.rows[i][j]; got != id {
				t.Fatalf("calibration edit %d token %d changed from %d to %d", i, j, id, got)
			}
		}
		if !slices.Equal(warm.spans[i], calibration.spans[i]) {
			t.Fatalf("calibration edit %d changed draft lengths or acceptances from %v to %v", i, warm.spans[i], calibration.spans[i])
		}
	}
	frozen := probe.Profile
	t.Logf("calibration=%s prompts=%d tokens=%d windows=%v accepted=%v elapsed=%v samples=%v runs=%v", testcheck.Must(artifact.JSONID(artifact.KindEvidence, dev))(t), len(dev), calibration.tokens, calibration.window, calibration.kept, frozen.Elapsed, frozen.Rounds, frozen.Runs)
	if slices.Contains(frozen.Rounds[1:], 0) {
		t.Fatal("missing window timings during calibration")
	}
	held := lookupEdits(t, r, reading, 1)
	ordinary := []lookupEdit{{solverPrompt(t, r, "Explain how a refrigerator keeps food cold."), solverLimit}}
	for j, inputs := range [][]lookupEdit{held, ordinary} {
		t.Logf("group=%d prompts=%d inputs=%s", j, len(inputs), testcheck.Must(artifact.JSONID(artifact.KindEvidence, inputs))(t))
		var reference [][]tokenizer.TokenID
		var controls, gains [rounds]float64
		var nets [rounds]int64
		var exercised, faster int
		for i := range rounds {
			var runs [2]lookupRead
			for _, arm := range []int{i % 2, 1 - i%2} {
				trial := strataspec.LookupTrial{}
				if arm == 1 {
					trial.Profile = frozen
				}
				initial := trial.Profile
				a := &runs[arm]
				a.run(t, r, inputs, &trial)
				checkPlacement()
				if trial.Profile != initial {
					t.Fatal("comparison modified calibration")
				}
				t.Logf("group=%d pair=%d arm=%d tokens=%d elapsed_ns=%d tps=%.3f windows=%v accepted=%v output=%s", j, i, arm, a.tokens, a.elapsed, float64(a.tokens)/a.elapsed.Seconds(), a.window, a.kept, testcheck.Must(artifact.JSONID(artifact.KindEvidence, a.rows))(t))
				if reference == nil {
					reference = a.rows
				}
				if !slices.EqualFunc(reference, a.rows, slices.Equal[[]tokenizer.TokenID]) {
					t.Fatalf("group %d pair %d arm %d changed picks", j, i, arm)
				}
			}
			if runs[0].window[7]+runs[0].window[8] != 0 {
				t.Fatal("control exceeded its five draft tokens")
			}
			if runs[1].window[7]+runs[1].window[8] > 0 {
				exercised++
			}
			controls[i] = float64(runs[0].elapsed)
			gains[i] = float64(runs[0].elapsed - runs[1].elapsed)
			if gains[i] > 0 {
				nets[i] = 1
				faster++
			} else if gains[i] < 0 {
				nets[i] = -1
			}
		}
		t.Logf("group=%d wider_pairs=%d faster_pairs=%d pairs=%d", j, exercised, faster, rounds)
		if j == 0 {
			t.Logf("qualifies=%t", exercised == rounds && faster == rounds)
		}
		t.Logf("group=%d gains_ns=%v consecutive_spread_ns=%g grouped_p=%g", j, gains, tensorstats.ConsecutiveSpread(controls[:]), tensorstats.GroupedSignTail(nets[:]))
	}
	t.Logf("total=%v peak_device=%d peak_host_rss=%d", time.Since(start), testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
}
