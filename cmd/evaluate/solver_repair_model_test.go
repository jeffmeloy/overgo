//go:build modeltest

package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

const (
	solverBaseID   = "model:sha256:731de849206bdc40565de1b8f596c0a4f581e92f2e6711eb542dbe97e8336256"
	solverEditorID = "model:sha256:73dc8d6fd4500f7b9bb76b801e4de3c0e8df971c86163e3cd348e64e2bc74ea6"
	// Exhaustion does not
	// provide a malformed example even if the partial text fails to parse.
	solverLimit = 96
)

func openSolverFixture(t *testing.T, path, pin string) *inference.Runner {
	t.Helper()
	start := time.Now()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	defer loaded.Close()
	id := testcheck.Must(loaded.Identity())(t)
	if id.Model.String() != pin {
		t.Fatalf("model %s, want %s", id.Model, pin)
	}
	r := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{DeviceOrdinal: 0}))(t)
	t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
	t.Logf("opened %s recipe=%s residency=%s projections=%+v wall=%s", pin, id.Recipe, r.RealizedResidency(), testcheck.Must(r.Projections())(t), time.Since(start))
	return r
}

type solverReading struct {
	task           solverCase
	prompt, answer []tokenizer.TokenID
	reply, verdict string
	start          string
}

func solverPrompt(t *testing.T, r *inference.Runner, request string, tools ...modelapi.ChatTool) []tokenizer.TokenID {
	t.Helper()
	prompt := testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: request}}, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true}))(t)
	return testcheck.Must(r.TokenizeText(prompt, true, true))(t)
}

// No reusable prefix, draft head, accumulated turns or previous sampler
// state. The request's scales are restored even on cancellation.
func solverAnswer(t *testing.T, r *inference.Runner, c solverCase, arm, hint string, scales []modelapi.LoRAScale) solverReading {
	t.Helper()
	return solverContinuation(t, r, c, arm, hint, "", scales)
}

// Charge a forced assistant prefix against the same completion limit. Only
// the tool signature may supply it. The payload is always generated.
func solverContinuation(t *testing.T, r *inference.Runner, c solverCase, arm, hint, opening string, scales []modelapi.LoRAScale) solverReading {
	t.Helper()
	start := time.Now()
	prompt := solverPrompt(t, r, hint+c.request)
	limit := solverLimit
	if opening != "" {
		prefix := testcheck.Must(r.TokenizeText(opening, false, false))(t)
		if len(prefix) >= limit || testcheck.Must(r.Vocab().Decode(prefix, true))(t) != opening {
			t.Fatal("invalid solver prefix")
		}
		prompt = append(prompt, prefix...)
		limit -= len(prefix)
	}
	var read modelapi.PromptEvaluation
	ids, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{
		PromptTokenIDs: prompt, PlainDecode: true, DeviceGreedy: true, MaxNewTokens: limit,
		LoRAConfigured: true, LoRA: scales, OnPromptEvaluated: func(e modelapi.PromptEvaluation) { read = e },
	})
	t.Logf("%s %s input=%d generated=%d wall=%s", arm, c.family, len(prompt), max(0, len(ids)-len(prompt)), time.Since(start))
	testcheck.NoError(t, err)
	if read.Tokens != len(prompt) || read.Cached != 0 || len(ids) <= len(prompt) || !slices.Equal(prompt, ids[:len(prompt)]) {
		t.Fatalf("bad prompt accounting %+v", read)
	}
	out := ids[len(prompt):]
	result := solverReading{task: c, prompt: prompt, answer: out, verdict: "exhausted", start: opening}
	if r.Vocab().IsEOG(out[len(out)-1]) {
		result.reply = opening + testcheck.Must(r.Vocab().Decode(out[:len(out)-1], true))(t)
		result.verdict = c.score(result.reply)
	} else {
		result.reply = opening + testcheck.Must(r.Vocab().Decode(out, true))(t)
	}
	t.Logf("%s %s %s expected=%q reply=%q", arm, c.family, result.verdict, c.want(), result.reply)
	return result
}

type solverPanel struct {
	dev, held, protected []solverReading
}

func screenSolver(t *testing.T, r *inference.Runner) solverPanel {
	var panel solverPanel
	for _, split := range []struct {
		label string
		held  bool
		need  int
		dst   *[]solverReading
	}{
		{"dev", false, 8, &panel.dev}, {"held", true, 12, &panel.held},
	} {
		counts := map[string]int{}
		covered := map[string]bool{}
		for _, c := range solverPool(split.held) {
			row := solverAnswer(t, r, c, "base/"+split.label, "", nil)
			kind, _, _ := strings.Cut(row.verdict, ":")
			counts[kind]++
			switch kind {
			case "invalid JSON", "invalid call":
				if len(*split.dst) < split.need {
					*split.dst = append(*split.dst, row)
					covered[c.family] = true
				}
			case "correct":
				if split.held && len(panel.protected) < 4 {
					panel.protected = append(panel.protected, row)
				}
			}
			if len(*split.dst) == split.need && (!split.held || len(panel.protected) == 4) {
				break
			}
		}
		t.Logf("%s screened=%v kept=%d families=%v", split.label, counts, len(*split.dst), covered)
		if len(*split.dst) != split.need || len(covered) < 2 || split.held && len(panel.protected) < 4 {
			t.Fatalf("insufficient completed malformed calls, distinct families or successes in %s", split.label)
		}
	}
	for _, c := range solverAnchors {
		row := solverAnswer(t, r, c, "base/anchor", "", nil)
		if row.verdict != "correct" {
			t.Fatalf("failed base anchor %s", c.family)
		}
		panel.protected = append(panel.protected, row)
	}
	return panel
}

func TestSmallSolverRepair(t *testing.T) {
	start := time.Now()
	defer func() {
		t.Logf("total wall including all loads, screening, proposal, controls and rollback=%s", time.Since(start))
	}()
	path := modeltest.Directory(t, "Qwen3.5-4B")
	var panel solverPanel
	if !t.Run("screen", func(t *testing.T) { panel = screenSolver(t, openSolverFixture(t, path, solverBaseID)) }) {
		return
	}
	if len(panel.dev) == 0 {
		t.Fatal("the diagnostic must start with screening")
	}
	t.Run("edit", func(t *testing.T) {
		chosen := proposeSolverEdit(t, panel.dev)
		r := openSolverFixture(t, path, solverBaseID)
		hint := bestSolverPrompt(t, r, panel.dev)
		withSolverEdit(t, r, panel.dev[chosen], func() { compareSolver(t, r, panel, hint) })
	})
}

func proposeSolverEdit(t *testing.T, dev []solverReading) int {
	chosen := -1
	if !t.Run("propose", func(t *testing.T) {
		editor := openSolverFixture(t, modeltest.Directory(t, "Qwen3.8-27B-UD-Q6_K/Qwen3.8-27B-UD-Q6_K.gguf"), solverEditorID)
		chosen = chooseSolverEdit(t, editor, dev)
	}) {
		t.FailNow()
	}
	if chosen < 0 {
		t.Fatal("missing editor proposal")
	}
	return chosen
}

// The prompt only changes tool requests. Select once on development, with
// the shorter directive first to break ties. Neither control sees the
// editor's answer or feeds text into another trial.
func bestSolverPrompt(t *testing.T, r *inference.Runner, dev []solverReading) string {
	best, n := "", -1
	for _, hint := range []string{
		"Reply only with compact valid JSON. Never use Markdown or explanations. ",
		"Emit only a JSON object. Check the requested type of arguments. Escape quotes, control characters and backslashes once per JSON encoding layer. No fences. ",
	} {
		score := 0
		for _, row := range dev {
			if solverAnswer(t, r, row.task, "prompt/dev", hint, nil).verdict == "correct" {
				score++
			}
		}
		t.Logf("prompt %q development=%d/%d", hint, score, len(dev))
		if score > n {
			best, n = hint, score
		}
	}
	return best
}

func compareSolver(t *testing.T, r *inference.Runner, panel solverPanel, hint string) {
	arms := []struct {
		name, hint string
		scale      []modelapi.LoRAScale
	}{
		{"edit", "", solverScale(0)}, {"prompt", hint, nil}, {"random/1", "", solverScale(1)}, {"random/2", "", solverScale(2)},
	}
	var protected, scores, inputs, generated [4]int
	var elapsed [4]time.Duration
	defer func() {
		for j, arm := range arms {
			t.Logf("%s protected=%d rescues=%d input=%d generated=%d wall=%s", arm.name, protected[j], scores[j], inputs[j], generated[j], elapsed[j])
		}
	}()
	run := func(row solverReading, j int) bool {
		arm := arms[j]
		if row.task.key == "" {
			arm.hint = ""
		} // A JSON directive is scoped to tool calls.
		start := time.Now()
		answer := solverAnswer(t, r, row.task, arm.name, arm.hint, arm.scale)
		elapsed[j] += time.Since(start)
		inputs[j] += len(answer.prompt)
		generated[j] += len(answer.answer)
		return answer.verdict == "correct"
	}
	// A futile edit cannot earn credit by avoiding the regression probes.
	for i, row := range panel.protected {
		for j := range arms {
			if run(row, j) {
				protected[j]++
			} else if j == 0 {
				t.Logf("STOP edits and L2 on protected loss %s, checked %d/%d, no held rescues tested", row.task.family, i+1, len(panel.protected))
				return
			}
		}
	}
	for i, row := range panel.held {
		for j := range arms {
			if run(row, j) {
				scores[j]++
			}
		}
		t.Logf("held %d/%d base=0 edit=%d prompt=%d random=%v", i+1, len(panel.held), scores[0], scores[1], scores[2:])
		if scores[0]+len(panel.held)-i-1 <= slices.Max(scores[1:]) {
			t.Logf("STOP edits and L2: cannot strictly beat controls even with every remaining rescue. Unrun failures=%d", len(panel.held)-i-1)
			return
		}
	}
	t.Fatalf("diagnostic contender only (%v, protected %d/%d). Before qualification compare against its own search baseline on spent repairs. Do not use sealed cases", scores, len(panel.protected), len(panel.protected))
}

// Isolate value copying from the format choice that dominated the first
// diagnostic. The editor sees only completed misses from the original dev
// APIs. Freeze one change before any new API is run. No repair panel is read.
func TestSolverArgumentEdit(t *testing.T) {
	start := time.Now()
	defer func() { t.Logf("argument trial wall including screening, proposal and rollback %s", time.Since(start)) }()
	path := modeltest.Directory(t, "Qwen3.5-4B")
	var dev []solverReading
	if !t.Run("development", func(t *testing.T) {
		r := openSolverFixture(t, path, solverBaseID)
		for _, c := range solverPool(false) {
			row := solverContinuation(t, r, c, "signature/dev", "", c.opening(), nil)
			if row.verdict == "correct" || row.verdict == "exhausted" {
				continue
			}
			// A complete reference followed by extra output has no
			// contrasting target token for the rank-one correction.
			if want, i := row.divergence(t, r); i == len(want) || i == len(row.answer) {
				continue
			}
			dev = append(dev, row)
			if len(dev) == 8 {
				break
			}
		}
	}) {
		return
	}
	if len(dev) == 0 {
		t.Fatal("no completed failure after supplying the function signature")
	}
	chosen := proposeSolverEdit(t, dev)
	r := openSolverFixture(t, path, solverBaseID)
	hint := bestSolverPrompt(t, r, dev)
	withSolverEdit(t, r, dev[chosen], func() {
		compareArguments(t, r, hint)
	})
}

func compareArguments(t *testing.T, r *inference.Runner, hint string) {
	// Each baseline reply also supplies its own fence-only control at
	// zero extra model cost. Neither the prompt nor the edit changes per API.
	type score struct {
		label                                string
		scales                               []modelapi.LoRAScale
		attempted, correct, unfenced, tokens int
		wall                                 time.Duration
	}
	arms := []score{{label: "base"}, {label: "prompt"}, {label: "signature"}, {label: "edit", scales: solverScale(0)}, {label: "random1", scales: solverScale(1)}, {label: "random2", scales: solverScale(2)}}
	defer func() {
		for _, a := range arms {
			t.Logf("%s attempted=%d correct=%d fence-only=%d tokens=%d wall=%s", a.label, a.attempted, a.correct, a.unfenced, a.tokens, a.wall)
		}
	}()
	var protected int
	for _, c := range solverAnchors {
		for _, a := range arms[2:] {
			row := solverAnswer(t, r, c, a.label+"/anchor", "", a.scales)
			if row.verdict != "correct" {
				if a.label == "edit" {
					t.Logf("stop on anchor loss %s", c.family)
					return
				}
				if a.label == "signature" {
					t.Fatal("invalid protected anchor")
				}
			}
		}
		protected++
	}
	cases := argumentCases()
	edited := &arms[3]
	for i, c := range cases {
		keep := false
		for j := range arms {
			a := &arms[j]
			prefix, advice := c.opening(), ""
			if a.label == "base" || a.label == "prompt" {
				prefix = ""
			}
			if a.label == "prompt" {
				advice = hint
			}
			begin := time.Now()
			row := solverContinuation(t, r, c, a.label, advice, prefix, a.scales)
			a.attempted++
			a.wall += time.Since(begin)
			a.tokens += len(row.answer) + len(row.prompt)
			if c.unfenced(row.reply, row.verdict) {
				a.unfenced++
			}
			if row.verdict == "correct" {
				a.correct++
				if a.label == "base" || a.label == "signature" {
					keep = true
				}
			} else if a.label == "edit" && keep {
				t.Logf("stop on protected tool loss %s after %d/%d calls, %d earlier protected", c.family, i+1, len(cases), protected)
				return
			}
		}
		if keep {
			protected++
		}
		remaining := len(cases) - i - 1
		for _, a := range arms {
			if a.label != "edit" && edited.correct+remaining <= a.unfenced {
				t.Logf("stop after %d/%d calls: cannot beat %s, protected %d", i+1, len(cases), a.label, protected)
				return
			}
		}
	}
	t.Fatalf("contender only: audit cost and transfer before L2, protected %d", protected)
}
