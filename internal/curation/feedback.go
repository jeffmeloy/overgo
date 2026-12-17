package curation

import (
	"context"
	"fmt"
	"maps"
	"math/big"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// FeedbackPolicy supplies label thresholds in reward hits per thousand prose
// words and the additional rollout cost for a failed meaning check.
type FeedbackPolicy struct {
	ImprovedPromptFraction string `json:"improved_prompt_fraction,omitempty"`
	Low                    uint32 `json:"low"`
	High                   uint32 `json:"high"`
	MeaningPenalty         uint32 `json:"meaning_penalty"`
}

// FeedbackEvidence binds all three projections to one reward definition.
// Only counts and digests leave a panel replay.
type FeedbackEvidence struct {
	files         map[string][]byte
	fully         map[string]bool
	improved      map[string]string
	Conversations int               `json:"conversations"`
	Prompts       int               `json:"improved_prompts"`
	Excluded      map[string]int    `json:"sft_excluded,omitempty"`
	Policy        FeedbackPolicy    `json:"policy"`
	Evaluator     string            `json:"evaluator"`
	Turns         int               `json:"turns"`
	Pairs         int               `json:"pairs"`
	Desirable     int               `json:"desirable"`
	Undesirable   int               `json:"undesirable"`
	Between       int               `json:"between"`
	Groups        int               `json:"groups"`
	Rollouts      int               `json:"rollouts"`
	Digests       map[string]string `json:"digests"`
}

// feedbackRows projects one fit membership in conversation order. The
// original system prompt and all preceding deslop messages form one
// context regardless of the answer being scored.
func (run *nearRun) feedbackRows(ctx context.Context, table *phraseTable, work *rewriteWork, outcomes map[rewriteUnit]rewriteOutcome) (*FeedbackEvidence, error) {
	policy := *run.feedback
	evaluator, err := canonicalDigest(map[string]any{"phrase_table_version": table.Version, "reward": map[string]any{
		"formula": dataset.RolloutReward, "phrase_set": phraseReward, "meaning_penalty": strconv.FormatUint(uint64(policy.MeaningPenalty), 10),
	}})
	if err != nil {
		return nil, err
	}
	evidence := &FeedbackEvidence{Policy: policy, files: map[string][]byte{}, fully: work.fully, improved: map[string]string{}, Excluded: map[string]int{}, Evaluator: evaluator, Digests: map[string]string{}}
	spans := map[string][]rewriteSpan{}
	for _, turn := range work.turns {
		spans[turn.id+":"+strconv.Itoa(turn.index)] = turn.spans
	}
	rows := map[string][]string{"pairs": nil, "unpaired": nil, "rollouts": nil}
	for _, record := range run.fitRecords {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		conv, ok := run.conversations[record.ID]
		if !ok {
			return nil, fmt.Errorf("dataset: no conversation for fit record %s", record.ID)
		}
		prompt := dataset.FeedbackContext{System: conv.system, Messages: []dataset.FeedbackMessage{}}
		var pair string
		var rank uint64
		for i, turn := range conv.turns {
			text, changed := table.changes[record.ID][i]
			if !changed {
				text = turn.text
			}
			if turn.kind == dataset.TurnText && turn.role == dataset.RoleAssistant {
				id := record.ID + ":" + strconv.Itoa(i)
				key, err := prompt.Key()
				if err != nil {
					return nil, err
				}
				messages, err := artifact.ParseRecordJSON(canonicalJSON(prompt))
				if err != nil {
					return nil, err
				}
				base := map[string]any{"id": id, "group": record.Group, "context": messages, "context_key": key}
				evidence.Turns++
				if changed {
					// Reference per_conversation=one. Preserve the first turn on a tie.
					if value := artifact.HashUniform("pair-choice", id); pair == "" || value < rank {
						row := maps.Clone(base)
						row["chosen"], row["rejected"], row["m"] = text, turn.text, 1
						pair, rank = dumpRow(row), value
					}
				}
				evidence.completions(table, rows, base, id, turn.text, text, changed, spans[id], outcomes)
			}
			message := dataset.FeedbackMessage{Role: turn.role, Content: text}
			if turn.kind != dataset.TurnText {
				message.Kind, message.ToolName, message.ToolCallID, message.PayloadJSON = turn.kind, turn.toolName, turn.toolCallID, turn.payload
			}
			prompt.Messages = append(prompt.Messages, message)
		}
		if pair != "" {
			rows["pairs"] = append(rows["pairs"], pair)
			evidence.Pairs++
		}
	}
	for name, records := range rows {
		evidence.keep(name, records)
	}
	return evidence, nil
}

// completions scores distinct answers once, choosing the earliest source
// when an attempt duplicates the original or the assembled replacement.
func (evidence *FeedbackEvidence) completions(table *phraseTable, rows map[string][]string, base map[string]any, id, originalText, text string, changed bool, spans []rewriteSpan, outcomes map[rewriteUnit]rewriteOutcome) {
	seen := map[string]bool{}
	var rollouts []any
	add := func(source, answer string, failed, label bool) {
		if seen[answer] {
			return
		}
		seen[answer] = true
		scores := table.score(nearConversation{turns: []nearTurn{{kind: dataset.TurnText, role: dataset.RoleAssistant, text: answer}}}, nil)
		density := decimals(scores.densities[phraseReward].perThousand(scores.words))
		if label {
			value := fractionFloat(density)
			desirable := value <= float64(evidence.Policy.Low)
			if desirable || value >= float64(evidence.Policy.High) {
				row := maps.Clone(base)
				row["id"], row["completion"], row["density"], row["label"] = id+":"+source, answer, density, desirable
				rows["unpaired"] = append(rows["unpaired"], dumpRow(row))
				if desirable {
					evidence.Desirable++
				} else {
					evidence.Undesirable++
				}
			} else {
				evidence.Between++
			}
		}
		cost := fraction(density)
		if failed {
			cost.Add(cost, new(big.Rat).SetInt64(int64(evidence.Policy.MeaningPenalty)))
		}
		rollouts = append(rollouts, map[string]any{"source": source, "completion": answer, "density": density, "meaning_failed": failed, "reward": cost.Neg(cost).FloatString(scoreDecimals)})
	}
	add("original", originalText, false, true)
	if changed {
		add("deslop", text, false, true)
	}
	if len(spans) != 0 {
		original := []rune(originalText)
		for _, span := range spans {
			result := outcomes[span.unit]
			prefix, suffix := string(original[:span.start]), string(original[span.end:])
			for attempt, reply := range result.alternatives {
				failed := attempt < len(result.failed) && result.failed[attempt] == "meaning"
				add("attempt:"+result.sentence+":"+strconv.Itoa(attempt), prefix+reply+suffix, failed, false)
			}
		}
	}
	if len(rollouts) > 1 {
		base["evaluator"], base["rollouts"] = evidence.Evaluator, rollouts
		rows["rollouts"] = append(rows["rollouts"], dumpRow(base))
		evidence.Groups++
		evidence.Rollouts += len(rollouts)
	}
}

func (evidence *FeedbackEvidence) keep(name string, rows []string) {
	var data []byte
	if len(rows) != 0 {
		data = []byte(strings.Join(rows, "\n") + "\n")
	}
	evidence.files[name] = data
	evidence.Digests[name] = artifact.SHA256Hex(data)
}
