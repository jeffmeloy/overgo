package trainingworkflow

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataset"
)

// The pinned dataset reference (combine_sharegpt, docs/SPEC.md §8) writes four training exports: fine-tuning
// conversations (export/sft.py, openai_messages), preference pairs (export/pairs.py), labelled unpaired completions and
// rollout groups (export/feedback.py). Each projects here onto the reader training already has: the conversation reader
// at its render boundary, and the preference, unpaired and rollout readers of data.go at the prompt boundary
// encodeAtPrompt keeps. The exports' canonical messages and completion fields are the source of truth; a record a
// reader cannot read at its boundary is declined with its reason and counted, and a record that is not the export's
// wire is refused. No command reads an export yet, so the projection lives beside its test; the first production
// caller (rewrite-export/training-readers, which runs admitted views through these readers) moves it out.

// exportTemplate is the chat template an export binds (export/template.py): message renders one message through its
// {role} and {content}, generation opens the reply and end closes it. A prompt is the system prompt, when there is one,
// and each context message rendered in turn, then generation; a full text is the prompt, the completion and end.
type exportTemplate struct {
	Message, Generation, End string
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
	Role        string `json:"role"`
	Content     string `json:"content"`
	Kind        string `json:"kind,omitempty"`
	ToolName    string `json:"tool_name,omitempty"`
	ToolCallID  string `json:"tool_call_id,omitempty"`
	PayloadJSON string `json:"payload_json,omitempty"`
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

// check refuses a record that is not the export's wire: an id, a split family, a context key and a context.
func (record exportRecord) check() error {
	if record.ID == "" || record.Group == "" || !isExportDigest(record.ContextKey) || record.Context.Messages == nil {
		return fmt.Errorf("training workflow: export record %q lacks its id, group, context or context key", record.ID)
	}
	return nil
}

// exportProjection is what projecting one export onto its reader gave: the reader's JSON Lines, how many export
// records were read, and how many of them were declined, by reason; read is what the lines hold plus every decline.
type exportProjection struct {
	lines    []byte
	read     int
	declined map[declineReason]int
}

// decodeExport reads an export's JSON Lines strictly, a field the record does not declare refused, and hands each
// record to each, which returns the reader documents it projects to, one line each; a decline each returns is
// counted, and any other error ends the projection.
func decodeExport[Record any](export []byte, each func(Record) ([]any, error)) (exportProjection, error) {
	projection := exportProjection{declined: map[declineReason]int{}}
	decoder := json.NewDecoder(bytes.NewReader(export))
	decoder.DisallowUnknownFields()
	var lines bytes.Buffer
	encoder := json.NewEncoder(&lines)
	encoder.SetEscapeHTML(false)
	for {
		var record Record
		if err := decoder.Decode(&record); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return exportProjection{}, fmt.Errorf("training workflow: export record %d: %w", projection.read+1, err)
		}
		projection.read++
		documents, err := each(record)
		if refused, ok := errors.AsType[declined](err); ok {
			projection.declined[refused.reason]++
			continue
		}
		if err != nil {
			return exportProjection{}, err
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
func projectPairs(export []byte, template exportTemplate, encode func(string) ([]int, error)) (exportProjection, error) {
	return decodeExport(export, func(pair exportPair) ([]any, error) {
		if err := pair.check(); err != nil {
			return nil, err
		}
		if pair.Chosen == nil || pair.Rejected == nil || pair.M < 1 {
			return nil, fmt.Errorf("training workflow: pair %q lacks its responses or count", pair.ID)
		}
		if *pair.Chosen == "" || *pair.Rejected == "" {
			return nil, declined{declineEmptyCompletion, fmt.Sprintf("pair %q has an empty response", pair.ID)}
		}
		document := preferenceDocument{ID: pair.ID, Group: pair.Group, Prompt: template.prompt(pair.Context),
			Chosen: template.completion(*pair.Chosen), Rejected: template.completion(*pair.Rejected)}
		_, err := encodePreference(encode, document)
		return []any{document}, err
	})
}

// projectUnpaired projects export-unpaired records onto the unpaired reader (unpairedDocument): the prompt, the
// completion as the suffix the reader appends, and the label, a JSON boolean, as the reference wrote it.
func projectUnpaired(export []byte, template exportTemplate, encode func(string) ([]int, error)) (exportProjection, error) {
	return decodeExport(export, func(record exportUnpaired) ([]any, error) {
		if err := record.check(); err != nil {
			return nil, err
		}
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
		if err := group.check(); err != nil {
			return nil, err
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
	sum := sha256.Sum256(data)
	return id, hex.EncodeToString(sum[:]), nil
}

// writeConversationShard writes each line of an openai_messages shard (export/sft.py) into directory as one
// conversation file the conversation reader reads, named by the shard and its line, zero-padded so the reader's file
// order is the shard's line order, and returns how many it wrote. A line that is not a messages record, a field it
// does not declare among them, is refused.
func writeConversationShard(directory, shard string, data []byte) (int, error) {
	lines := bytes.Split(bytes.TrimSuffix(data, []byte("\n")), []byte("\n"))
	width := len(strconv.Itoa(len(lines)))
	for index, line := range lines {
		decoder := json.NewDecoder(bytes.NewReader(line))
		decoder.DisallowUnknownFields()
		var conversation dataset.Conversation
		if err := decoder.Decode(&conversation); err != nil || len(conversation.Messages) == 0 {
			return 0, fmt.Errorf("training workflow: %s line %d is not a messages record: %w", shard, index+1, errors.Join(err, errors.New("no messages")))
		}
		name := fmt.Sprintf("%s-%0*d.json", shard, width, index+1)
		if err := os.WriteFile(filepath.Join(directory, name), line, clioptions.PrivateFileMode); err != nil {
			return 0, err
		}
	}
	return len(lines), nil
}

// conversationRow is one record of a conversation inventory registered as a dataset: the identity the materializer
// reads it by (dataset.RecordID of the dataset, its inventory asset and the record's index), the partition the
// conversation split admits it to, its group, and the conversation files it was rendered from.
type conversationRow struct {
	ID, Partition, Group string
	Sources              []string
}

// conversationRows binds each record of the inventory, registered as source, to its materializer identity and the
// partition conversationSplit, the split a run's objective publishes, admits it to, in inventory order.
func conversationRows(source artifact.ID, inventory conversationInventory) ([]conversationRow, error) {
	groups, err := conversationGroups(inventory.records)
	if err != nil {
		return nil, err
	}
	plan, _, err := conversationSplit(source, groups)
	if err != nil {
		return nil, err
	}
	partitions := map[string]string{}
	for _, membership := range plan.Memberships {
		for _, record := range membership.Records {
			partitions[record.ID] = membership.Partition
		}
	}
	rows := make([]conversationRow, len(inventory.records))
	for index := range rows {
		id := dataset.RecordID(source, dataset.InventoryAssetName, uint64(index))
		rows[index] = conversationRow{ID: id, Partition: partitions[id], Group: groups[index], Sources: inventory.sources[index]}
	}
	return rows, nil
}
