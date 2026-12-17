package curation

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/pyrepr"
)

// SystemPromptEvidence summarizes prompt attempts without returning fit text.
// combine_sharegpt 6dfb8ff6 rewrite/{select,system_prompt,leakage}.py.
// The system prompt describes answers and must never enter their own
// evaluation context. Only aggregate evidence leaves the fit.
type SystemPromptEvidence struct {
	Variant       string             `json:"variant"`
	Eligible      int                `json:"eligible"`
	Excluded      int                `json:"excluded"`
	Attempts      int                `json:"attempts"`
	Accepted      int                `json:"accepted"`
	Exhausted     int                `json:"exhausted"`
	Failures      map[string]int     `json:"failures"`
	Constructed   JudgeCounts        `json:"constructed"`
	Judged        int                `json:"judged"`
	Limit         string             `json:"limit"`
	Refusal       string             `json:"refusal,omitempty"`
	Binding       CalibrationBinding `json:"binding"`
	AttemptDigest string             `json:"attempt_digest"`
	PromptDigest  string             `json:"prompt_digest"`
	FlagDigest    string             `json:"flag_digest"`
}

// The system-prompt configuration at 6dfb8ff6 is an input to leakage
// calibration. Encode these fields directly in canonical order so the
// request limits and the settings recorded in the binding cannot drift.
type systemPromptSettings struct {
	Budget      int    `json:"budget_chars"`
	First       int    `json:"first"`
	Attempts    int    `json:"max_attempts"`
	MaxChars    int    `json:"max_chars"`
	MaxTokens   int    `json:"max_tokens"`
	MinChars    int    `json:"min_chars"`
	MinIDF      int    `json:"min_idf,string"`
	Temperature string `json:"temperature"`
}

var referencePrompt = systemPromptSettings{
	Budget: 6000, First: 2, Attempts: 3, MaxChars: 1500, MaxTokens: 400, MinChars: 40, MinIDF: 3, Temperature: "0.7",
}

// The fallback bound is deliberately absent from the material used to fit it.
const (
	systemMaxLeakage = "0.5"
	systemStyle      = "I am a calm and careful writer. I answer in short, plain sentences and I keep my facts straight."
	restatesRubric   = "Prompt:\n{a}\n\nAnswer:\n{b}\n\nDoes the Prompt state any fact that appears in the Answer? Answer with exactly one word: yes or no."
	systemTemplate   = `Write a new system prompt for the conversation below: a short description, in the first person, of who answers as "My Response" and how they answer, so that it would guide those answers.
Keep the role, rules and context of the current system prompt. Do not mention a user, an assistant or an AI. Do not use these phrases: {phrases}.
Reply with the new system prompt only.

Current system prompt: {system}
{exchanges}
New system prompt:
`
)

// selectedExchanges spends the character budget on leading pairs, then
// on the earlier midpoint of each remaining span in breadth-first order.
func selectedExchanges(turns []nearTurn, budget int) [][2]int {
	var pairs [][2]int
	for i := 1; i < len(turns); i++ {
		if turns[i-1].role == dataset.RoleUser && turns[i].role == dataset.RoleAssistant {
			pairs = append(pairs, [2]int{i - 1, i})
		}
	}
	selected := [][2]int{}
	take := func(i int) {
		pair := pairs[i]
		size := utf8.RuneCountInString(turns[pair[0]].text) + utf8.RuneCountInString(turns[pair[1]].text)
		if size <= budget {
			budget -= size
			selected = append(selected, pair)
		}
	}
	for i := range min(referencePrompt.First, len(pairs)) {
		take(i)
	}
	queue := [][2]int{{referencePrompt.First, len(pairs)}}
	for len(queue) > 0 && budget > 0 {
		left, right := queue[0][0], queue[0][1]
		queue = queue[1:]
		if left >= right {
			continue
		}
		mid := left + (right-left-1)/2
		take(mid)
		queue = append(queue, [2]int{left, mid}, [2]int{mid + 1, right})
	}
	slices.SortFunc(selected, func(a, b [2]int) int { return cmp.Compare(a[0], b[0]) })
	return selected
}

type systemUnit struct {
	id, answers, first, prompt string
	used                       []int
	under                      []any
}

func (run *nearRun) promptUnit(id string, table *phraseTable, phrases []string) systemUnit {
	conversation := run.conversations[id]
	turns := conversation.turns
	if edits := table.changes[id]; run.systemVariant == "deslop" && len(edits) > 0 {
		turns = slices.Clone(turns)
		for i, text := range edits {
			turns[i].text = text
		}
	}
	var answers []string
	for _, turn := range turns {
		if turn.role == dataset.RoleAssistant {
			answers = append(answers, turn.text)
		}
	}
	u := systemUnit{id: id, answers: strings.Join(answers, "\n"), used: []int{}}
	if len(answers) > 0 {
		u.first = answers[0]
	}
	pairs := selectedExchanges(turns, referencePrompt.Budget)
	var rendered strings.Builder
	selected := []any{}
	for _, pair := range pairs {
		fmt.Fprintf(&rendered, "User Prompt: %s\nMy Response: %s\n", turns[pair[0]].text, turns[pair[1]].text)
		for _, i := range pair {
			u.used = append(u.used, i)
			selected = append(selected, []any{i, turns[i].role, turns[i].text})
		}
	}
	system := "(none)"
	if conversation.system != nil {
		system = cmp.Or(*conversation.system, system)
	}
	avoid := "(none)"
	if len(phrases) > 0 {
		avoid = `"` + strings.Join(phrases, `"; "`) + `"`
	}
	u.prompt = strings.ReplaceAll(systemTemplate, "{phrases}", avoid)
	u.prompt = strings.ReplaceAll(u.prompt, "{system}", system)
	u.prompt = strings.ReplaceAll(u.prompt, "{exchanges}", rendered.String())
	payload := map[string]any{"system": conversation.system, "pairs": pairs, "turns": selected, "answers": u.answers, "first_answer": u.first}
	u.under = []any{payload, artifact.SHA256Hex([]byte(systemTemplate))[:16], run.rewriter, phrases, run.systemVariant}
	return u
}

func (table *phraseTable) promptFailure(output string) string {
	if len(table.textHits(output)) > 0 {
		return "phrase"
	}
	if n := utf8.RuneCountInString(output); n < referencePrompt.MinChars || n > referencePrompt.MaxChars {
		return "length"
	}
	first, role := false, false
	words := appendWords(nil, output)
	for i, word := range words {
		switch word {
		case "i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll":
			first = true
		case "user", "users", "assistant", "assistants", "chatbot", "ai":
			role = true
		case "model":
			role = role || i > 0 && words[i-1] == "language"
		}
	}
	if !first {
		return "not-first-person"
	}
	if role {
		return "role-reference"
	}
	return ""
}

type systemLexicon struct {
	df        map[string]int
	documents int
}

// leakage counts distinct rare terms in sorted order. Unknown terms cannot dilute a copied answer.
func (lex systemLexicon) leakage(prompt, answers string) float64 {
	held := map[string]bool{}
	for _, term := range proseTokens(answers) {
		held[term] = true
	}
	var total, shared float64
	terms := proseTokens(prompt)
	slices.Sort(terms)
	for _, term := range slices.Compact(terms) {
		if lex.df[term] == 0 {
			continue
		}
		weight := math.Log(float64(max(lex.documents, 1)) / float64(lex.df[term]))
		if weight >= float64(referencePrompt.MinIDF) {
			total += weight
			if held[term] {
				shared += weight
			}
		}
	}
	if total == 0 {
		return 0
	}
	return roundDecimals(shared / total)
}

type systemAttempt struct {
	key, output, failure string
	score                float64
}

func (run *nearRun) promptAttempt(u systemUnit, table *phraseTable, lex systemLexicon, attempt int) (systemAttempt, error) {
	seed := artifact.HashUniform("system-seed", u.id+":"+strconv.Itoa(attempt)) % (1 << 31)
	key, response, err := run.calls.recorded(run.rewriter, completionsPath, map[string]any{
		"messages": []any{map[string]any{"role": dataset.RoleUser, "content": u.prompt}},
		"seed":     seed, "max_tokens": referencePrompt.MaxTokens, "temperature": json.Number(referencePrompt.Temperature),
	})
	if err != nil {
		return systemAttempt{}, fmt.Errorf("system prompt %s attempt %d: %w", u.id, attempt, err)
	}
	output, failure, err := completionText(response)
	if err != nil {
		return systemAttempt{}, err
	}
	if failure == "" {
		failure = table.promptFailure(output)
	}
	result := systemAttempt{key: key, output: output, failure: failure}
	if failure == "" {
		result.score = lex.leakage(output, u.answers)
	}
	return result, nil
}

// calibrateLeakage uses a single direction. Reversing the prompt and answer
// would ask a different question. A refusal restores the configured limit.
func (run *nearRun) calibrateLeakage(ctx context.Context, table *phraseTable, lex systemLexicon, sample []systemUnit, roles []string, report *SystemPromptEvidence) (map[string]systemAttempt, error) {
	first := map[string]systemAttempt{}
	var positives []float64
	var judged []JudgedScore
	units := make([][2]string, 0, len(sample))
	counts := &report.Constructed
	for _, u := range sample {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		units = append(units, [2]string{u.id, digestOf(u.under)})
		text := []rune(u.first)
		for _, span := range splitSentences(text) {
			if !span.block {
				text = text[span.start:span.end]
				break
			}
		}
		copied := systemStyle + " " + dataset.PythonStrip(string(text))
		positives = append(positives, lex.leakage(copied, u.answers))
		for i, prompt := range []string{systemStyle, copied} {
			label, ok, err := run.judgePair(restatesRubric, prompt, u.answers)
			if err != nil {
				return nil, err
			}
			if !ok {
				continue
			}
			if i == 0 {
				counts.Negatives++
				if label == "no" {
					counts.TrueNegatives++
				}
			} else {
				counts.Positives++
				if label == "yes" {
					counts.TruePositives++
				}
			}
		}
		reply, err := run.promptAttempt(u, table, lex, 0)
		if err != nil {
			return nil, err
		}
		first[u.id] = reply
		if reply.failure != "" {
			continue
		}
		label, ok, err := run.judgePair(restatesRubric, reply.output, u.answers)
		if err != nil {
			return nil, err
		}
		if ok {
			judged = append(judged, JudgedScore{Score: reply.score, Yes: label == "yes"})
		}
	}
	report.Judged = len(judged)
	const stage = "system-leakage"
	slices.Sort(roles)
	// Both rewrite calibrations use the same sample size, corrected
	// precision target, separation and minimum evidence at this pin.
	cfg := referenceValidity
	settings := map[string]any{"conversations": cfg.cases, "target": cfg.target, "min_youden": cfg.minYouden, "min_sample": cfg.minSample}
	judge, rewriter := run.judge, run.rewriter
	report.Binding = CalibrationBinding{Producer: stage, Config: digestOf(map[string]any{"stage": stage, "keys": settings}),
		Inputs: digestOf(map[string]any{"units": units, "df": lex.df, "documents": lex.documents, "prompt_config": referencePrompt, "models": roles}),
		Roles:  map[string]*string{"judge": &judge, "rewriter": &rewriter}}
	rule := ThresholdRule{Target: fractionFloat(cfg.target), MinYouden: fractionFloat(cfg.minYouden), MinSample: uint64(cfg.minSample)}
	choice, err := rule.Choose(judged, positives, *counts)
	if refusal, ok := errors.AsType[*CalibrationRefusal](err); ok {
		report.Refusal = refusal.Reason
		report.Limit = systemMaxLeakage
	} else if err != nil {
		return nil, err
	} else {
		report.Limit = pyrepr.Float(choice.Value)
	}
	return first, nil
}

// systemPrompts reads only fit data, including for the rare word weights.
// Reuse the first attempt used by calibration. Never insert an improved
// prompt into the conversation that supplied its answers.
func (run *nearRun) systemPrompts(ctx context.Context, table *phraseTable, ids, roles []string) (*SystemPromptEvidence, error) {
	report := &SystemPromptEvidence{Variant: run.systemVariant, Failures: map[string]int{}}
	lex := systemLexicon{documents: len(ids), df: map[string]int{}}
	var eligible []string
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		doc, ok := run.lexical.documents[id]
		if !ok {
			return nil, fmt.Errorf("dataset: missing fit document %s", id)
		}
		for _, term := range doc.terms {
			lex.df[term.term]++
		}
		if slices.ContainsFunc(run.conversations[id].turns, func(turn nearTurn) bool { return turn.kind != dataset.TurnText }) {
			report.Excluded++
			continue
		}
		eligible = append(eligible, id)
	}
	report.Eligible = len(eligible)
	terms := make([]any, 0, len(lex.df))
	for _, term := range slices.Sorted(maps.Keys(lex.df)) {
		terms = append(terms, []any{term, lex.df[term]})
	}
	lexicon := digestOf([]any{lex.documents, terms})
	phrases := make([]string, len(table.accepted))
	for i, pair := range table.accepted {
		phrases[i] = pair[0]
	}
	slices.Sort(phrases)
	slices.SortFunc(eligible, func(a, b string) int { return sampleOrder("system-leakage", a, b) })
	sample := make([]systemUnit, min(len(eligible), referenceValidity.cases))
	for i := range sample {
		sample[i] = run.promptUnit(eligible[i], table, phrases)
	}
	first, err := run.calibrateLeakage(ctx, table, lex, sample, roles, report)
	if err != nil {
		return nil, err
	}
	var attempts, prompts, flags []string
	limit := fraction(report.Limit)
	for i, id := range eligible {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var u systemUnit
		if i < len(sample) {
			u = sample[i]
		} else {
			u = run.promptUnit(id, table, phrases)
		}
		var improved any
		for attempt := range referencePrompt.Attempts {
			reply, ok := first[id]
			if !ok || attempt > 0 {
				reply, err = run.promptAttempt(u, table, lex, attempt)
				if err != nil {
					return nil, err
				}
			}
			var score, failed any
			if reply.failure == "" {
				value := decimals(reply.score)
				score = value
				if fraction(value).Cmp(limit) >= 0 {
					reply.failure = "leakage"
				}
			}
			accepted := 0
			if reply.failure == "" {
				improved = reply.output
				if table.Feedback != nil {
					table.Feedback.improved[id] = reply.output
				}
				accepted = 1
				report.Accepted++
			} else {
				failed = reply.failure
				report.Failures[reply.failure]++
			}
			attempts = append(attempts, dumpRow(map[string]any{"conv_id": id, "attempt": attempt, "call_key": reply.key, "output": reply.output, "failed": failed, "leakage": score, "accepted": accepted}))
			if accepted == 1 {
				break
			}
		}
		if improved == nil {
			flags = append(flags, dumpRow(map[string]any{"conv_id": id, "turn_idx": -1, "stage": "system-prompt", "flag": "system-prompt-exhausted", "detail": ""}))
		}
		input := digestOf(append(u.under, report.Limit, lexicon))
		prompts = append(prompts, dumpRow(map[string]any{"conv_id": id, "turns": string(canonicalJSON(u.used)), "improved": improved, "input_hash": input}))
	}
	report.Attempts, report.Exhausted = len(attempts), len(flags)
	report.PromptDigest, report.AttemptDigest, report.FlagDigest = dumpDigest(prompts), dumpDigest(attempts), dumpDigest(flags)
	return report, nil
}
