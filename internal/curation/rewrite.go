package curation

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math/big"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// combine_sharegpt 6dfb8ff6, rewrite/assemble.py hit_sentences and
// rewrite/deslop.py sentence_units. Identical sentences share attempts
// only when their preceding sentence within the turn also matches.
type rewriteUnit struct{ sentence, context string }
type rewriteUnits map[rewriteUnit]map[string]bool

// Score-only runs need the unique keys but can discard occurrence locations.
type rewriteWork struct {
	units  rewriteUnits
	turns  []rewriteTurn
	totals map[string]int
}

type rewriteTurn struct {
	id    string
	index int
	text  string
	spans []rewriteSpan
}

type rewriteSpan struct {
	unit       rewriteUnit
	start, end int
}

func newRewriteWork(assemble bool) *rewriteWork {
	w := &rewriteWork{units: rewriteUnits{}}
	if assemble {
		w.totals = map[string]int{}
	}
	return w
}

func (w *rewriteWork) sentence(turn *rewriteTurn, text []rune, spans []textSentence, at int) map[string]bool {
	start, end := spans[at].start, spans[at].end
	for start < end && dataset.PythonIsSpace(text[start]) {
		start++
	}
	for end > start && dataset.PythonIsSpace(text[end-1]) {
		end--
	}
	key := rewriteUnit{sentence: string(text[start:end])}
	for i := at - 1; i >= 0; i-- {
		if !spans[i].block {
			key.context = dataset.PythonStrip(string(text[spans[i].start:spans[i].end]))
			break
		}
	}
	if w.totals != nil {
		turn.spans = append(turn.spans, rewriteSpan{key, start, end})
	}
	if w.units[key] == nil {
		w.units[key] = map[string]bool{}
	}
	return w.units[key]
}

// digest hashes the sorted rewrite_unit dump. Only its count and digest
// cross the fit boundary into a development report.
func (units rewriteUnits) digest() (string, error) {
	rows := make([]string, 0, len(units))
	for key, phrases := range units {
		sentence, context, err := key.hashes()
		if err != nil {
			return "", err
		}
		rows = append(rows, dumpRow(map[string]any{
			"sentence_hash": sentence, "context_hash": context,
			"phrases": string(canonicalJSON(slices.Sorted(maps.Keys(phrases)))),
		}))
	}
	return dumpDigest(rows), nil
}

func (u rewriteUnit) hashes() (string, string, error) {
	sentence, err := artifact.RecordTextHash(u.sentence)
	if err != nil {
		return "", "", err
	}
	context, err := artifact.RecordTextHash(u.context)
	return sentence, context, err
}

func dumpDigest(rows []string) string {
	slices.Sort(rows)
	h := sha256.New()
	for _, row := range rows {
		h.Write([]byte(row + "\n"))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// RewriteEvidence summarizes a recorded fit run without exporting its text.
type RewriteEvidence struct {
	Calibration     rewriteCalibration `json:"calibration"`
	Settings        rewriteSettings    `json:"settings"`
	Attempts        int                `json:"attempts"`
	Accepted        int                `json:"accepted"`
	Exhausted       int                `json:"exhausted"`
	Failures        map[string]int     `json:"failures"`
	Digest          string             `json:"digest"`
	Edits           int                `json:"edits"`
	Messages        int                `json:"messages"`
	ExhaustedTurns  int                `json:"exhausted_turns"`
	FullyRewritten  int                `json:"fully_rewritten"`
	EditDigest      string             `json:"edit_digest"`
	MessageDigest   string             `json:"message_digest"`
	FlagDigest      string             `json:"flag_digest"`
	Candidates      int                `json:"candidates"`
	AcceptedPhrases int                `json:"accepted_phrases"`
	CandidateDigest string             `json:"candidate_digest"`
	DecisionDigest  string             `json:"decision_digest"`
}

type rewriteSettings struct {
	MaxAttempts       int    `json:"max_attempts"`
	Temperature       string `json:"temperature"`
	MinRatio          string `json:"min_ratio"`
	MaxRatio          string `json:"max_ratio"`
	Meaning           string `json:"meaning"`
	FluencyMargin     string `json:"fluency_margin"`
	MaxEditedFraction string `json:"max_edited_fraction"`
	MinUnits          int    `json:"min_units"`
}

// combine_sharegpt 6dfb8ff6, rewrite/{deslop,assemble}.py and slop/audit.py config_keys
// with the meaning override from fixtures/golden/stages/config.yaml.
// Stage 020 refused both calibrations. Preserve the configured decimals
// in the evidence, including for a replay with no attempted rewrites.
var referenceRewrite = rewriteSettings{
	MaxAttempts: 3, Temperature: "0.7", MinRatio: "0.5", MaxRatio: "1.5",
	Meaning: "0.8", FluencyMargin: "0.5", MaxEditedFraction: "0.5", MinUnits: 3,
}

const rewriteTemplate = `Rewrite the sentence below so that it says exactly the same thing in plain words, without these phrases: {phrases}.
Keep every number, name and code span exactly as it is. Change nothing else. Reply with the rewritten sentence only.

Sentence before it: {context}
Sentence: {sentence}
`

type rewriteReply struct {
	key, parameters, output, failure string
	seed                             uint64
}

func (run *nearRun) rewriteCall(u rewriteUnit, avoid map[string]bool, id string, attempt int, cfg rewriteSettings) (rewriteReply, error) {
	phrases := slices.Sorted(maps.Keys(avoid))
	for i, p := range phrases {
		phrases[i] = `"` + p + `"`
	}
	prompt := strings.ReplaceAll(rewriteTemplate, "{phrases}", strings.Join(phrases, "; "))
	prompt = strings.ReplaceAll(prompt, "{context}", cmp.Or(u.context, "(none)"))
	prompt = strings.ReplaceAll(prompt, "{sentence}", u.sentence)
	// The reference budgets twice the sentence's words plus 32 tokens.
	limit := 2*len(strings.FieldsFunc(u.sentence, dataset.PythonIsSpace)) + 32
	parameters := string(canonicalJSON(map[string]any{"temperature": cfg.Temperature, "max_tokens": limit}))

	seed := artifact.HashUniform("deslop-seed", id+":"+strconv.Itoa(attempt)) % (1 << 31)
	key, response, err := run.calls.recorded(run.rewriter, completionsPath, map[string]any{
		"messages":   []any{map[string]any{"role": "user", "content": prompt}},
		"max_tokens": limit, "seed": seed, "temperature": json.Number(cfg.Temperature),
	})
	if err != nil {
		return rewriteReply{}, fmt.Errorf("rewrite %.12s: %w", id, err)
	}
	output, failure, err := completionText(response)
	return rewriteReply{key: key, parameters: parameters, output: output, failure: failure, seed: seed}, err
}

func (run *nearRun) replayRewrites(ctx context.Context, table *phraseTable, work *rewriteWork) (*RewriteEvidence, error) {
	report := &RewriteEvidence{Failures: map[string]int{}}
	first, err := run.calibrateRewrites(ctx, table, work.units, report)
	if err != nil {
		return nil, err
	}
	cfg := report.Settings
	units := work.units
	outcomes := make(map[rewriteUnit]rewriteOutcome, len(units))
	var rows []string
	keys := slices.SortedFunc(maps.Keys(units), func(a, b rewriteUnit) int {
		return cmp.Or(strings.Compare(a.sentence, b.sentence), strings.Compare(a.context, b.context))
	})
	version := artifact.SHA256Hex([]byte(rewriteTemplate))[:16]
	for _, u := range keys {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		sentence, previous, err := u.hashes()
		if err != nil {
			return nil, err
		}
		check := rewriteCheck{unit: u, table: table, run: run, settings: cfg}
		result := rewriteOutcome{sentence: sentence, previous: previous, attempt: -1}
		for attempt := range cfg.MaxAttempts {
			reply, ok := first[u]
			if attempt != 0 || !ok {
				reply, err = run.rewriteCall(u, units[u], sentence+":"+previous, attempt, cfg)
				if err != nil {
					return nil, err
				}
			}
			output, failed := reply.output, reply.failure
			scores := map[string]string{}
			if failed == "" {
				failed, err = check.assess(output, scores)
				if err != nil {
					return nil, fmt.Errorf("rewrite %.12s attempt %d: %w", sentence, attempt, err)
				}
			}
			var reason any
			accepted := 0
			if failed != "" {
				reason = failed
				report.Failures[failed]++
			} else {
				accepted = 1
				report.Accepted++
				result.attempt, result.output = attempt, output
			}
			rows = append(rows, dumpRow(map[string]any{
				"sentence_hash": sentence, "context_hash": previous, "attempt": attempt, "call_key": reply.key,
				"model": run.rewriter, "template_version": version, "parameters": reply.parameters,
				"seed": reply.seed, "output": output, "logprobs": nil, "scores": string(canonicalJSON(scores)),
				"failed": reason, "accepted": accepted,
			}))
			if accepted == 1 {
				break
			}
		}
		outcomes[u] = result
	}
	report.Attempts, report.Exhausted, report.Digest = len(rows), len(units)-report.Accepted, dumpDigest(rows)
	if err := work.assemble(ctx, table.Version, outcomes, report); err != nil {
		return nil, err
	}
	if err := work.audit(ctx, table, outcomes, report); err != nil {
		return nil, err
	}
	return report, nil
}

type rewriteOutcome struct {
	sentence, previous string
	attempt            int
	output             string
}

// assemble applies only accepted edits to the cleaned turn. Offsets in
// both texts count Unicode characters. Gaps retain the original spacing.
func (turn rewriteTurn) assemble(version string, outcomes map[rewriteUnit]rewriteOutcome) (string, []string, []string, error) {
	var edits, exhausted []string
	var src, dst []rune
	cursor := 0
	for _, span := range turn.spans {
		result, ok := outcomes[span.unit]
		if !ok {
			return "", nil, nil, errors.New("dataset: missing rewrite outcome")
		}
		if result.attempt < 0 {
			exhausted = append(exhausted, result.sentence)
			continue
		}
		if result.output == span.unit.sentence {
			continue
		}
		if src == nil {
			src = []rune(turn.text)
			dst = make([]rune, 0, len(src))
		}
		dst = append(dst, src[cursor:span.start]...)
		start := len(dst)
		dst = append(dst, []rune(result.output)...)
		cursor = span.end
		edits = append(edits, dumpRow(map[string]any{
			"conv_id": turn.id, "turn_idx": turn.index, "table_version": version,
			"start": span.start, "end": span.end, "new_start": start, "new_end": len(dst),
			"original": span.unit.sentence, "replacement": result.output,
			"sentence_hash": result.sentence, "context_hash": result.previous, "attempt": result.attempt,
		}))
	}
	if len(edits) == 0 {
		return turn.text, nil, exhausted, nil
	}
	return string(append(dst, src[cursor:]...)), edits, exhausted, nil
}

func (w *rewriteWork) assemble(ctx context.Context, version string, outcomes map[rewriteUnit]rewriteOutcome, report *RewriteEvidence) error {
	var messages, edits, flags []string
	flag := func(id string, index int, name, detail string) {
		flags = append(flags, dumpRow(map[string]any{
			"conv_id": id, "turn_idx": index, "stage": "deslop-assemble", "flag": name, "detail": detail,
		}))
	}
	edited := map[string]int{}
	for _, turn := range w.turns {
		if err := ctx.Err(); err != nil {
			return err
		}
		value, changes, exhausted, err := turn.assemble(version, outcomes)
		if err != nil {
			return err
		}
		if len(exhausted) > 0 {
			report.ExhaustedTurns++
			flag(turn.id, turn.index, "deslop-exhausted", strings.Join(exhausted, ","))
		}
		if len(changes) == 0 {
			continue
		}
		hash, err := artifact.RecordTextHash(value)
		if err != nil {
			return err
		}
		messages = append(messages, dumpRow(map[string]any{
			"conv_id": turn.id, "turn_idx": turn.index, "value": value, "text_hash": hash,
		}))
		edited[turn.id] += len(changes)
		edits = append(edits, changes...)
	}
	limit := fraction(report.Settings.MaxEditedFraction)
	for id, count := range edited {
		// Compare before rounding, counting sentences in untouched turns.
		share := new(big.Rat).SetFrac64(int64(count), int64(w.totals[id]))
		if share.Cmp(limit) > 0 {
			report.FullyRewritten++
			value, _ := share.Float64()
			flag(id, -1, "deslop-fully-rewritten", decimals(value))
		}
	}
	report.Edits, report.Messages = len(edits), len(messages)
	report.EditDigest, report.MessageDigest, report.FlagDigest = dumpDigest(edits), dumpDigest(messages), dumpDigest(flags)
	return nil
}

type rewriteCheck struct {
	settings rewriteSettings
	unit     rewriteUnit
	table    *phraseTable
	run      *nearRun
	original []float32
	skip     int
	fluency  *float64
}

func protectedSpans(text string) []string {
	chars := []rune(text)
	var result []string
	for _, s := range segmentText(chars) {
		if s.kind != segmentProse {
			result = append(result, string(chars[s.start:s.end]))
		}
	}
	return result
}

func (c *rewriteCheck) exactFailure(output string, scores map[string]string) string {
	hits := func(text string) []phraseHit {
		return c.table.score(nearConversation{turns: []nearTurn{{kind: dataset.TurnText, role: dataset.RoleAssistant, text: text}}}, nil).hits
	}
	if len(hits(output)) > 0 {
		return "phrase"
	}
	source := c.unit.sentence
	if !slices.Equal(numerals(source), numerals(output)) || !slices.Equal(protectedSpans(source), protectedSpans(output)) {
		return "invariants"
	}
	// Count the union of the original matched spans, including overlaps.
	end, covered := 0, 0
	for _, hit := range hits(source) {
		covered += max(0, hit.end-max(end, hit.start))
		end = max(end, hit.end)
	}
	length, n := len([]rune(source)), float64(len([]rune(output)))
	ratio, kept := n/float64(max(1, length)), n/float64(max(1, length-covered))
	scores["length_ratio"], scores["kept_ratio"] = decimals(ratio), decimals(kept)
	if fraction(scores["kept_ratio"]).Cmp(fraction(c.settings.MinRatio)) < 0 || fraction(scores["length_ratio"]).Cmp(fraction(c.settings.MaxRatio)) > 0 {
		return "length"
	}
	return ""
}

func (c *rewriteCheck) assess(output string, scores map[string]string) (string, error) {
	if failed := c.exactFailure(output, scores); failed != "" {
		return failed, nil
	}
	embed := func(text string) ([]float32, error) {
		rows, err := c.run.embedTexts([]string{text}, c.run.identity.documentTemplate)
		if err != nil {
			return nil, err
		}
		return rows[0], nil
	}
	var err error
	if c.original == nil {
		c.original, err = embed(c.unit.sentence)
		if err != nil {
			return "", err
		}
	}
	row, err := embed(output)
	if err != nil {
		return "", err
	}
	cosine := dot(c.original, row)
	scores["cosine"] = decimals(cosine)
	if fraction(scores["cosine"]).Cmp(fraction(c.settings.Meaning)) < 0 {
		return "meaning", nil
	}
	if c.run.scorer == "" {
		scores["fluency"] = "unmeasured"
		return "", nil
	}
	delta, err := c.fluencyDelta(output)
	if err != nil {
		return "", err
	}
	scores["fluency_delta"] = decimals(delta)
	if fraction(scores["fluency_delta"]).Cmp(fraction("-"+c.settings.FluencyMargin)) < 0 {
		return "fluency", nil
	}
	return "", nil
}

func (c *rewriteCheck) fluencyDelta(output string) (float64, error) {
	var err error
	prefix := c.unit.context
	if prefix != "" {
		prefix += "\n"
	}
	if c.fluency == nil {
		if prefix != "" {
			_, c.skip, err = c.run.fluency(prefix, 0)
			if err != nil {
				return 0, err
			}
		}
		base, _, err := c.run.fluency(prefix+c.unit.sentence, c.skip)
		if err != nil {
			return 0, err
		}
		c.fluency = &base
	}
	value, _, err := c.run.fluency(prefix+output, c.skip)
	if err != nil {
		return 0, err
	}
	return value - *c.fluency, nil
}

func (run *nearRun) fluency(text string, skip int) (float64, int, error) {
	response, err := run.calls.post(run.scorer, "/v1/completions", map[string]any{"prompt": text, "max_tokens": 0, "echo": true, "logprobs": 1})
	if err != nil {
		return 0, 0, err
	}
	var body struct {
		Choices []struct {
			Logprobs struct {
				Tokens []json.RawMessage `json:"tokens"`
				Values []*float64        `json:"token_logprobs"`
			} `json:"logprobs"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(response), &body); err != nil {
		return 0, 0, err
	}
	if len(body.Choices) == 0 {
		return 0, 0, errors.New("dataset: missing fluency scores")
	}
	probs := body.Choices[0].Logprobs
	if len(probs.Tokens) == 0 || len(probs.Tokens) != len(probs.Values) {
		return 0, 0, errors.New("dataset: invalid fluency score shape")
	}
	var total float64
	for i, v := range probs.Values {
		if v == nil || *v > 0 {
			return 0, 0, errors.New("dataset: invalid token log probability")
		}
		if i >= skip {
			total += *v
		}
	}
	return total / float64(max(1, len(probs.Values)-skip)), len(probs.Values), nil
}
