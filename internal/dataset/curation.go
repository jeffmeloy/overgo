package dataset

import (
	_ "embed"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/embedding"
)

// cleanRules is the canonical clean_version JSON from the pinned M1 dump.
// Only this registry runs regular expressions over the supplied records.
//
//go:embed clean_rules.json
var cleanRules []byte

// PanelCuration supplies the exact recorded calls for a development slice.
// Each response is keyed by the canonical hash of model, path and request.
// Embed each distinct cleaned text once in conversation ID and turn order.
// A separate optional query uses the same space and the membership's BM25 fit.
type PanelCuration struct {
	Sources   []PanelSource     `json:"sources"`
	Responses map[string]string `json:"responses"`
	BatchSize int               `json:"batch_size"`
	Query     string            `json:"query,omitempty"`
	K1        float64           `json:"k1,omitempty"`
	B         float64           `json:"b,omitempty"`
}

func (c PanelCuration) admitted(root string, view Membership) (map[string]referenceConversation, error) {
	seen := map[string]bool{}
	for _, source := range c.Sources {
		if !fs.ValidPath(source.Path) || source.Path == "." || !validName(source.Path) || seen[source.Path] ||
			!artifact.ValidHexDigest(source.SHA256) || !validName(source.Terms) || source.Use != "train" && source.Use != sourceUseEval {
			return nil, fmt.Errorf("dataset: invalid or repeated source %q", source.Path)
		}
		seen[source.Path] = true
	}
	ingest, err := readSources(root, "", c.Sources, nil)
	if err != nil {
		return nil, err
	}
	// A dropped evaluation row could let its training copy through.
	if ingest.quarantined != 0 {
		return nil, fmt.Errorf("dataset: %d quarantined source records", ingest.quarantined)
	}
	registry, err := parseCleanRegistry(cleanRules, referenceCleanPasses)
	if err != nil {
		return nil, err
	}
	all, err := ingest.cleanedConversations(registry)
	if err != nil {
		return nil, err
	}
	eligible := exactEligibility(all, nil).trainView()
	if len(eligible) != len(view.Records) {
		return nil, fmt.Errorf("dataset: %d eligible conversations for %d development records", len(eligible), len(view.Records))
	}
	selected := make(map[string]referenceConversation, len(eligible))
	for i, id := range eligible {
		if id != view.Records[i].ID {
			return nil, fmt.Errorf("dataset: %s is outside the development membership", id)
		}
		conversation := all[id]
		if slices.ContainsFunc(conversation.cleanFlags, func(flag cleanFlag) bool { return flag.flag == "rejected" || flag.flag == "clean-not-converged" }) {
			return nil, fmt.Errorf("dataset: cleaning refused %s", id)
		}
		if tools := ingest.primaryTools(id); tools != nil || slices.ContainsFunc(conversation.cleaned, func(turn ReferenceTurn) bool { return turn.Kind == turnToolCall || turn.Kind == turnToolResult }) {
			if flags := validateReferenceTools(conversation.cleaned, tools); len(flags) > 0 {
				return nil, fmt.Errorf("dataset: %s has tool flag %s", id, flags[0].flag)
			}
		}
		selected[id] = conversation
	}
	return selected, nil
}

func (c PanelCuration) replay(root string, view Membership, space embedding.VectorSpace) (map[string]PanelVector, map[string]map[string]float64, error) {
	template := space.Template
	if template == "" {
		template = "{text}"
	}
	if c.BatchSize < 1 || !strings.Contains(template, "{text}") || c.Query != "" && (!validName(c.Query) || !checked.PositiveFinite64(c.K1) || c.B < 0 || c.B > 1) {
		return nil, nil, errors.New("dataset: invalid embedding batch, template or query settings")
	}
	admitted, err := c.admitted(root, view)
	if err != nil {
		return nil, nil, err
	}
	run := nearRun{conversations: map[string]nearConversation{}, vectors: map[string][]float32{}, embedder: space.Model, batchSize: c.BatchSize,
		calls: &nearCalls{responses: c.Responses, asked: map[string]int{}}, identity: nearVectorIdentity{dimension: space.Dimensions, documentTemplate: template}}
	var hashes, texts []string
	for _, record := range view.Records {
		src := admitted[record.ID]
		conv := nearConversation{id: src.id, priority: src.priority, source: src.primarySource}
		for _, turn := range src.cleaned {
			row := nearTurn{kind: turn.Kind, role: turn.Role, text: turn.Text, toolName: turn.ToolName}
			if payload := turn.Payload.Bytes(); payload != nil {
				value := string(payload)
				row.payload = &value
			}
			if turn.Kind == turnText && (turn.Role == roleUser || turn.Role == roleAssistant) {
				hash, err := artifact.RecordTextHash(turn.Text)
				if err != nil {
					return nil, nil, err
				}
				row.textHash = hash
				if _, ok := run.vectors[hash]; !ok {
					run.vectors[hash] = nil
					hashes = append(hashes, hash)
					texts = append(texts, turn.Text)
				}
			}
			conv.turns = append(conv.turns, row)
		}
		run.conversations[src.id] = conv
	}
	values, err := run.embedTexts(texts, template)
	if err != nil {
		return nil, nil, err
	}
	for i, hash := range hashes {
		run.vectors[hash] = values[i]
	}
	vectors := run.conversationVectors()
	rows := make(map[string]PanelVector, len(vectors.ids))
	for i, id := range vectors.ids {
		rows[id] = PanelVector{Question: vectors.question[i], Answer: vectors.answer[i]}
	}
	var scores map[string]map[string]float64
	if c.Query != "" {
		query, err := run.embedTexts([]string{c.Query}, template)
		if err != nil {
			return nil, nil, err
		}
		index, err := run.retrievalView(view)
		if err != nil {
			return nil, nil, err
		}
		scores = index.scores(c.Query, query[0], lexicalSettings{k1: c.K1, b: c.B})
	}
	if len(run.calls.asked) != len(c.Responses) {
		return nil, nil, errors.New("dataset: curation includes unused model calls")
	}
	return rows, scores, nil
}
