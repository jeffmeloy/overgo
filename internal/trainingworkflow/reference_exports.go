package trainingworkflow

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/strictjson"
)

// The pinned dataset reference (combine_sharegpt, docs/SPEC.md §8) writes four training exports: fine-tuning
// conversations (export/sft.py, openai_messages), preference pairs (export/pairs.py), labelled unpaired completions and
// rollout groups (export/feedback.py). Each projects here onto the reader training already has: the conversation reader
// at its render boundary, and the preference, unpaired and rollout readers of data.go at the prompt boundary
// encodeAtPrompt keeps. The exports' canonical messages and completion fields are the source of truth; a record a
// reader cannot read at its boundary is declined with its reason and counted, and a record that is not the export's
// wire is refused.

// exportTemplate is the chat template an export binds (export/template.py): message renders one message through its
// {role} and {content}, generation opens the reply and end closes it. A prompt is the system prompt, when there is one,
// and each context message rendered in turn, then generation; a full text is the prompt, the completion and end.
type exportTemplate struct {
	Message    string `json:"message"`
	Generation string `json:"generation"`
	End        string `json:"end"`
}

// render is one message as the template writes it, {role} replaced before {content} as the reference replaces them.
func (template exportTemplate) render(role, content string) string {
	return strings.ReplaceAll(strings.ReplaceAll(template.Message, "{role}", role), "{content}", content)
}

// prompt renders a context the way the reference's Template.prompt does: a system prompt that is absent or empty
// writes nothing, and a message's kind and tool fields are not rendered, its role and content alone are.
func (template exportTemplate) prompt(context exportContext) string {
	var text strings.Builder
	if context.System != nil && *context.System != "" {
		text.WriteString(template.render("system", *context.System))
	}
	for _, message := range context.Messages {
		text.WriteString(template.render(message.Role, message.Content))
	}
	text.WriteString(template.Generation)
	return text.String()
}

// completion is what a reader appends to the prompt: the completion and the end that closes it.
func (template exportTemplate) completion(text string) string {
	return text + template.End
}

// renderer is the template as the conversation reader's render boundary: every message rendered in turn, and the
// generation that opens a reply after them when generationPrompt is set.
func (template exportTemplate) renderer() ConversationRenderer {
	return func(messages []dataset.ChatMessage, generationPrompt bool) (string, error) {
		var text strings.Builder
		for _, message := range messages {
			text.WriteString(template.render(message.Role, message.Content))
		}
		if generationPrompt {
			text.WriteString(template.Generation)
		}
		return text.String(), nil
	}
}

// exportMessage is one context message of a feedback or pair export (export/context.py messages): role and content,
// and for a tool turn its kind and tool fields, which the template does not render.
type exportMessage struct {
	Role        string  `json:"role"`
	Content     string  `json:"content"`
	Kind        string  `json:"kind,omitempty"`
	ToolName    *string `json:"tool_name,omitempty"`
	ToolCallID  *string `json:"tool_call_id,omitempty"`
	PayloadJSON *string `json:"payload_json,omitempty"`
}

// exportContext is the context every completion of a turn shares: the original system prompt (null when there is
// none) and the turns before it.
type exportContext struct {
	System   *string         `json:"system"`
	Messages []exportMessage `json:"messages"`
}

// exportRecord is what every pair, unpaired and rollout record carries: its id, its split family and its context
// with the context's key.
type exportRecord struct {
	ID         string        `json:"id"`
	Group      string        `json:"group"`
	Context    exportContext `json:"context"`
	ContextKey string        `json:"context_key"`
}

// exportPair is one record of export-pairs' pairs/<partition>.jsonl.
type exportPair struct {
	exportRecord
	Chosen   *string `json:"chosen"`
	Rejected *string `json:"rejected"`
	M        int     `json:"m"`
}

// exportUnpaired is one record of export-unpaired's unpaired/<partition>.jsonl: a completion, its reward-set density
// as the reference's six-place decimal and its label, true for desirable.
type exportUnpaired struct {
	exportRecord
	Completion *string `json:"completion"`
	Density    string  `json:"density"`
	Label      *bool   `json:"label"`
}

// exportRolloutGroup is one record of export-rollouts' rollouts/<partition>.jsonl: a turn's rollouts and the evaluator
// that scored them.
type exportRolloutGroup struct {
	exportRecord
	Evaluator string          `json:"evaluator"`
	Rollouts  []exportRollout `json:"rollouts"`
}

// exportRollout is one rollout of a group: where its completion came from, the completion, its density, whether its
// attempt failed the meaning check, and its reward as the reference's six-place decimal.
type exportRollout struct {
	Source        string  `json:"source"`
	Completion    *string `json:"completion"`
	Density       string  `json:"density"`
	MeaningFailed *bool   `json:"meaning_failed"`
	Reward        string  `json:"reward"`
}

// exportDecimalPlaces is how many places the reference writes a density or reward to (export/feedback.py decimal:
// f"{float(value):.6f}").
const exportDecimalPlaces = 6

// isExportDecimal says text is a decimal as the reference writes one: an optional minus, an integer without a leading
// zero, a point and exactly exportDecimalPlaces digits, so it is finite and has no exponent.
func isExportDecimal(text string) bool {
	integer, places, found := strings.Cut(strings.TrimPrefix(text, "-"), ".")
	return found && isNatural(integer) && len(places) == exportDecimalPlaces && isDigits(places)
}

// isDigits says text is one or more decimal digits.
func isDigits(text string) bool {
	return text != "" && strings.Trim(text, "0123456789") == ""
}

// isNatural says text is a non-negative integer as the reference writes one: digits without a leading zero.
func isNatural(text string) bool {
	return isDigits(text) && (text == "0" || text[0] != '0')
}

// isExportDigest says text is a SHA-256 as the reference writes one: 64 lower-case hex digits.
func isExportDigest(text string) bool {
	return len(text) == sha256.Size*2 && strings.Trim(text, "0123456789abcdef") == ""
}

// isRolloutSource says source is where a rollout came from (export/feedback.py gather): the cleaned turn, the
// de-slopped turn, or an attempt by its sentence hash and number.
func isRolloutSource(source string) bool {
	if source == "original" || source == "deslop" {
		return true
	}
	attempt, found := strings.CutPrefix(source, "attempt:")
	hash, number, cut := strings.Cut(attempt, ":")
	return found && cut && isExportDigest(hash) && isNatural(number)
}

// isExportFraction says text is a fraction as the reference's configuration writes one (config.fraction_value): an
// integer, a decimal or a ratio with a positive denominator.
func isExportFraction(text string) bool {
	if numerator, denominator, ratio := strings.Cut(text, "/"); ratio {
		return isNatural(numerator) && isNatural(denominator) && denominator != "0"
	}
	integer, places, decimal := strings.Cut(text, ".")
	return isNatural(integer) && (!decimal || isDigits(places))
}

// parseExportDecimal reads a density or reward as the reference writes it, a JSON string holding a six-place decimal:
// NaN, an infinity, an exponent or any other spelling is refused, not coerced.
func parseExportDecimal(text string) (float64, error) {
	if !isExportDecimal(text) {
		return 0, fmt.Errorf("training workflow: %q is not a %d-place decimal", text, exportDecimalPlaces)
	}
	return strconv.ParseFloat(text, 64)
}

// check binds the context to the original system prompt and the preceding turns, including tool payloads.
func (record exportRecord) check() error {
	if record.ID == "" || record.Group == "" || record.Context.Messages == nil {
		return fmt.Errorf("training workflow: export record %q lacks its id, group or context", record.ID)
	}
	_, suffix, _ := strings.Cut(record.ID, ":")
	index, _, _ := strings.Cut(suffix, ":")
	if index != strconv.Itoa(len(record.Context.Messages)) {
		return fmt.Errorf("training workflow: turn %q differs from context length", record.ID)
	}
	var system any
	if record.Context.System != nil {
		system = *record.Context.System
	}
	turns := make([]any, len(record.Context.Messages))
	for i, m := range record.Context.Messages {
		kind := m.Kind
		if kind == "" {
			kind = artifact.RecordTurnText
		}
		turn := map[string]any{"kind": kind, "role": m.Role, "text": m.Content}
		for key, value := range map[string]*string{"tool_name": m.ToolName, "tool_call_id": m.ToolCallID, "payload_json": m.PayloadJSON} {
			if value != nil {
				turn[key] = *value
			}
		}
		turns[i] = turn
	}
	canonical, err := artifact.EncodeRecordJSON(map[string]any{"system": system, "turns": turns})
	if err != nil || artifact.SHA256Hex(canonical.Bytes()) != record.ContextKey {
		return fmt.Errorf("training workflow: export record %q has a different context key", record.ID)
	}
	return nil
}

// identity returns the fields shared by the three feedback formats.
func (record exportRecord) identity() exportRecord { return record }

// exportProjection is what projecting one export onto its reader gave: the reader's JSON Lines, how many export
// records were read, and how many of them were declined, by reason; read is what the lines hold plus every decline.
type exportProjection struct {
	lines    []byte
	records  []exportRecord
	read     int
	declined map[declineReason]int
}

// decodeExport reads an export's JSON Lines strictly, a field the record does not declare refused, and hands each
// record to each, which returns the reader documents it projects to, one line each; a decline each returns is
// counted, and any other error ends the projection.
func decodeExport[Record interface{ identity() exportRecord }](export []byte, each func(Record) ([]any, error)) (exportProjection, error) {
	projection := exportProjection{declined: map[declineReason]int{}}
	var lines bytes.Buffer
	encoder := json.NewEncoder(&lines)
	encoder.SetEscapeHTML(false)
	for line := range bytes.Lines(export) {
		var record Record
		if err := strictjson.DecodeBytes(line, &record); err != nil {
			return exportProjection{}, fmt.Errorf("training workflow: export record %d: %w", projection.read+1, err)
		}
		identity := record.identity()
		if err := identity.check(); err != nil {
			return exportProjection{}, fmt.Errorf("training workflow: export record %d: %w", projection.read+1, err)
		}
		identity.Context = exportContext{}
		projection.records = append(projection.records, identity)
		projection.read++
		documents, err := each(record)
		if refused, ok := errors.AsType[declined](err); ok {
			projection.declined[refused.reason]++
			continue
		}
		if err != nil {
			return exportProjection{}, fmt.Errorf("export record %d: %w", projection.read, err)
		}
		for _, document := range documents {
			if err := encoder.Encode(document); err != nil {
				return exportProjection{}, err
			}
		}
	}
	projection.lines = lines.Bytes()
	return projection, nil
}

// projectPairs projects export-pairs records onto the preference reader (preferenceDocument): the context rendered
// once, the shared prompt, and each response's completion as the suffix the reader appends, the reader's own
// encodePreference holding both at the prompt boundary and distinct.
func projectPairs(export, rendered []byte, template exportTemplate, encode func(string) ([]int, error)) (exportProjection, error) {
	check := rendered != nil
	projection, err := decodeExport(export, func(pair exportPair) ([]any, error) {
		if strings.Count(pair.ID, ":") != 1 || pair.Chosen == nil || pair.Rejected == nil || pair.M < 1 {
			return nil, fmt.Errorf("training workflow: pair %q lacks its responses or count", pair.ID)
		}
		if *pair.Chosen == "" || *pair.Rejected == "" {
			return nil, declined{declineEmptyCompletion, fmt.Sprintf("pair %q has an empty response", pair.ID)}
		}
		document := preferenceDocument{ID: pair.ID, Group: pair.Group, Prompt: template.prompt(pair.Context),
			Chosen: template.completion(*pair.Chosen), Rejected: template.completion(*pair.Rejected)}
		if check {
			line, rest, found := bytes.Cut(rendered, []byte("\n"))
			rendered = rest
			var want preferenceDocument
			if !found || strictjson.DecodeBytes(line, &want) != nil || want.ID != pair.ID || want.Group != pair.Group || document.Prompt != want.Prompt || document.Prompt+document.Chosen != want.Chosen || document.Prompt+document.Rejected != want.Rejected {
				return nil, fmt.Errorf("%s: rendered pair differs", pair.ID)
			}
		}
		_, err := encodePreference(encode, document)
		return []any{document}, err
	})
	if err == nil && len(rendered) > 0 {
		return exportProjection{}, errors.New("extra rendered pair")
	}
	return projection, err
}

// projectUnpaired projects export-unpaired records onto the unpaired reader (unpairedDocument): the prompt, the
// completion as the suffix the reader appends, and the label, a JSON boolean, as the reference wrote it.
func projectUnpaired(export []byte, template exportTemplate, encode func(string) ([]int, error)) (exportProjection, error) {
	return decodeExport(export, func(record exportUnpaired) ([]any, error) {
		if record.Completion == nil || record.Label == nil || !strings.HasSuffix(record.ID, ":original") && !strings.HasSuffix(record.ID, ":deslop") {
			return nil, fmt.Errorf("training workflow: unpaired record %q lacks its completion, label or variant", record.ID)
		}
		if _, err := parseExportDecimal(record.Density); err != nil {
			return nil, err
		}
		if *record.Completion == "" {
			return nil, declined{declineEmptyCompletion, fmt.Sprintf("unpaired record %q has an empty completion", record.ID)}
		}
		document := unpairedDocument{ID: record.ID, Group: record.Group, Prompt: template.prompt(record.Context),
			Completion: template.completion(*record.Completion), Label: record.Label}
		_, _, err := encodeAtPrompt(encode, document.Prompt, document.Completion)
		return []any{document}, err
	})
}

// projectRollouts projects export-rollouts groups onto the rollout reader (rolloutDocument): one document per
// rollout, its group the turn's record id, its id that id and the rollout's source, its reward the reference's decimal
// read finitely, and its evaluator the evidence the reward definition declares (rewardDefinition.evidence), which a
// group must name. A group is declined whole when its prompt boundary does not hold.
func projectRollouts(export []byte, template exportTemplate, encode func(string) ([]int, error), definition rewardDefinition) (exportProjection, error) {
	evaluator, declared, err := definition.evidence()
	if err != nil {
		return exportProjection{}, err
	}
	return decodeExport(export, func(group exportRolloutGroup) ([]any, error) {
		if strings.Count(group.ID, ":") != 1 || len(group.Rollouts) < 2 {
			return nil, fmt.Errorf("invalid rollout group %q", group.ID)
		}
		if group.Evaluator != declared {
			return nil, fmt.Errorf("training workflow: rollout group %q names evaluator %q, not the declared reward definition's %s", group.ID, group.Evaluator, declared)
		}
		prompt := template.prompt(group.Context)
		documents := make([]any, len(group.Rollouts))
		completions := make([]string, len(group.Rollouts))
		empty := false
		for index, rollout := range group.Rollouts {
			if rollout.Completion == nil || rollout.MeaningFailed == nil || !isRolloutSource(rollout.Source) {
				return nil, fmt.Errorf("training workflow: rollout %d of group %q lacks its completion or meaning check, or names an unknown source %q", index+1, group.ID, rollout.Source)
			}
			if _, err := parseExportDecimal(rollout.Density); err != nil {
				return nil, err
			}
			reward, err := parseExportDecimal(rollout.Reward)
			if err != nil {
				return nil, err
			}
			empty = empty || *rollout.Completion == ""
			completions[index] = template.completion(*rollout.Completion)
			documents[index] = rolloutDocument{ID: group.ID + ":" + rollout.Source, Group: group.ID, Prompt: prompt,
				Completion: completions[index], Evaluator: evaluator.String(), Reward: reward}
		}
		if empty {
			return nil, declined{declineEmptyCompletion, fmt.Sprintf("rollout group %q has an empty completion", group.ID)}
		}
		_, _, err := encodeAtPrompt(encode, prompt, completions...)
		return documents, err
	})
}

// rolloutReward is the reward the reference scores rollouts by (export/feedback.py REWARD_FORMULA).
const rolloutReward = "reward = -(reward-set hits per 1000 prose words) - meaning_penalty * (attempt failed the meaning check)"

// rewardDefinition is what an export-rollouts manifest declares its evaluator from (ExportRollouts.evaluator): the
// reward's formula, meaning penalty and phrase set, and the phrase table version. Its fields are in the reference's
// canonical key order.
type rewardDefinition struct {
	PhraseTableVersion string `json:"phrase_table_version"`
	Reward             struct {
		Formula        string `json:"formula"`
		MeaningPenalty string `json:"meaning_penalty"`
		PhraseSet      string `json:"phrase_set"`
	} `json:"reward"`
}

// evidence is the evidence artifact that declares the reward definition: its content the definition's canonical JSON
// (sorted keys, no insignificant whitespace, raw text), so its digest is the evaluator id the reference writes, which
// is returned beside it. A definition the reference would not have written is refused: another formula or phrase set,
// a phrase table version that is no digest, a penalty that is not a decimal, or text the canonical form would escape
// differently than encoding/json, so the bytes here are the reference's by construction.
func (definition rewardDefinition) evidence() (artifact.ID, string, error) {
	reward := definition.Reward
	if reward.Formula != rolloutReward || reward.PhraseSet != "reward" || !isExportDigest(definition.PhraseTableVersion) ||
		!isExportFraction(reward.MeaningPenalty) {
		return artifact.ID{}, "", errors.New("training workflow: the rollout reward definition is not the reference's")
	}
	var content bytes.Buffer
	encoder := json.NewEncoder(&content)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(definition); err != nil {
		return artifact.ID{}, "", err
	}
	data := bytes.TrimSuffix(content.Bytes(), []byte("\n"))
	id, err := artifact.IdentifyBytes(artifact.KindEvidence, data)
	if err != nil {
		return artifact.ID{}, "", err
	}
	return id, artifact.SHA256Hex(data), nil
}
