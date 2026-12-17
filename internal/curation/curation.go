// Package curation derives evaluation panels from recorded sources, model responses and family assignments.
package curation

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataset"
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
	Feedback *FeedbackPolicy `json:"feedback,omitempty"`
	// Memory requests a read-only address study on the confirmed fit and development text.
	Memory *dataset.MemoryLayout `json:"memory,omitempty"`
	// FitMembership pins the derived fit selection before any phrase, rewrite or prompt replay.
	// Omit it for read-only discovery of the selection.
	FitMembership *artifact.ID `json:"fit_membership,omitempty"`
	// FitPhrases scores only the fit families of a full source replay.
	FitPhrases bool `json:"fit_phrases,omitempty"`
	// Rewriter requests the recorded M4 replay on the fit slice. Without
	// a FluencyScorer the reference records fluency as unmeasured.
	Rewriter      string `json:"rewriter,omitempty"`
	FluencyScorer string `json:"fluency_scorer,omitempty"`
	// SystemVariant requests M5 on original or deslop turns after a settled M4 replay.
	SystemVariant string `json:"system_prompt_variant,omitempty"`
	// FamilyJudge names the recorded judge for whole-population replay.
	// Without it, Sources must be the already released development slice.
	FamilyJudge string            `json:"family_judge,omitempty"`
	Images      *PanelImages      `json:"images,omitempty"`
	Sources     []PanelSource     `json:"sources"`
	Responses   map[string]string `json:"responses"`
	BatchSize   int               `json:"batch_size"`
	Query       string            `json:"query,omitempty"`
	K1          float64           `json:"k1,omitempty"`
	B           float64           `json:"b,omitempty"`
}

type panelAdmission struct {
	records     map[string]referenceConversation
	imageGroups map[string]string
	media       *MediaEvidence
}

// readPanelSources verifies and cleans the entire population before any selection.
func readPanelSources(root string, sources []PanelSource) (referenceIngest, map[string]referenceConversation, error) {
	seen := map[string]bool{}
	for _, source := range sources {
		if !fs.ValidPath(source.Path) || source.Path == "." || !dataset.ValidName(source.Path) || seen[source.Path] ||
			!artifact.ValidHexDigest(source.SHA256) || !dataset.ValidName(source.Terms) || source.Use != "train" && source.Use != sourceUseEval {
			return referenceIngest{}, nil, fmt.Errorf("dataset: invalid or repeated source %q", source.Path)
		}
		seen[source.Path] = true
	}
	ingest, err := readSources(root, "", sources, nil)
	if err != nil {
		return referenceIngest{}, nil, err
	}
	// A dropped evaluation row could let its training copy through.
	if ingest.quarantined != 0 {
		return referenceIngest{}, nil, fmt.Errorf("dataset: %d quarantined source records", ingest.quarantined)
	}
	registry, err := parseCleanRegistry(cleanRules, referenceCleanPasses)
	if err != nil {
		return referenceIngest{}, nil, err
	}
	all, err := ingest.cleanedConversations(registry)
	if err != nil {
		return referenceIngest{}, nil, err
	}

	return ingest, all, nil
}

// validatePanelRecord rejects unclean turns and tools without a matching declaration.
func (ingest referenceIngest) validatePanelRecord(conversation referenceConversation) error {
	id := conversation.id
	if slices.ContainsFunc(conversation.cleanFlags, func(flag cleanFlag) bool { return flag.flag == "rejected" || flag.flag == "clean-not-converged" }) {
		return fmt.Errorf("dataset: cleaning refused %s", id)
	}
	if tools := ingest.primaryTools(id); tools != nil || slices.ContainsFunc(conversation.cleaned, func(turn dataset.ReferenceTurn) bool {
		return turn.Kind == dataset.TurnToolCall || turn.Kind == dataset.TurnToolResult
	}) {
		if flags := validateReferenceTools(conversation.cleaned, tools); len(flags) > 0 {
			return fmt.Errorf("dataset: %s has tool flag %s", id, flags[0].flag)
		}
	}

	return nil
}

func (c PanelCuration) admitted(ctx context.Context, root string, view dataset.Membership, space embedding.VectorSpace) (*panelAdmission, error) {
	if c.Memory != nil && c.FitMembership == nil {
		return nil, errors.New("dataset: memory requires a confirmed fit membership")
	}
	if c.Feedback != nil && (c.FitMembership == nil || c.SystemVariant != "deslop" || c.FluencyScorer == "" || c.Feedback.Low >= c.Feedback.High) {
		return nil, errors.New("dataset: feedback needs verified fit membership, deslop turns, fluency scoring and ordered density thresholds")
	}
	if c.Feedback != nil {
		if _, err := c.Feedback.promptFraction(); err != nil {
			return nil, err
		}
	}
	if c.SystemVariant != "" && (c.Rewriter == "" || c.SystemVariant != "original" && c.SystemVariant != "deslop") {
		return nil, errors.New("dataset: system prompt replay needs a rewriter and original or deslop turns")
	}
	if c.Rewriter != "" && (!c.FitPhrases || !dataset.ValidName(c.Rewriter)) ||
		c.FluencyScorer != "" && (c.Rewriter == "" || !dataset.ValidName(c.FluencyScorer)) {
		return nil, errors.New("dataset: rewrite replay requires fitted phrases and valid model roles")
	}
	if (c.FitPhrases || c.FitMembership != nil) && c.FamilyJudge == "" {
		return nil, errors.New("dataset: fit membership needs full family replay")
	}
	if c.Images != nil && c.FamilyJudge == "" {
		return nil, errors.New("dataset: images require full family replay")
	}
	ingest, all, err := readPanelSources(root, c.Sources)
	if err != nil {
		return nil, err
	}
	groups, media, err := c.Images.imageFamilies(ctx, all, space)
	if err != nil {
		return nil, err
	}
	exact := exactEligibility(all, nil)
	eligible := exact.trainView()
	if media != nil {
		protected := map[string]bool{}
		for id, group := range groups {
			if all[id].evalHeld() || len(exact.flags[id]) > 0 {
				protected[group] = true
			}
		}
		eligible = slices.DeleteFunc(eligible, func(id string) bool { return protected[groups[id]] })
	}
	if c.FamilyJudge == "" && len(eligible) != len(view.Records) {
		return nil, fmt.Errorf("dataset: %d eligible conversations for %d development records", len(eligible), len(view.Records))
	}
	selected := make(map[string]referenceConversation, len(eligible))
	for i, id := range eligible {
		if c.FamilyJudge == "" && id != view.Records[i].ID {
			return nil, fmt.Errorf("dataset: %s is outside the development membership", id)
		}
		conversation := all[id]
		if err := ingest.validatePanelRecord(conversation); err != nil {
			return nil, err
		}
		selected[id] = conversation
	}
	return &panelAdmission{records: selected, imageGroups: groups, media: media}, nil
}

func (c PanelCuration) replay(ctx context.Context, root string, view dataset.Membership, space embedding.VectorSpace) (map[string]PanelVector, map[string]map[string]float64, *FamilyEvidence, error) {
	template := space.Template
	if template == "" {
		template = "{text}"
	}
	if c.FamilyJudge != "" && !dataset.ValidName(c.FamilyJudge) || c.BatchSize < 1 || !strings.Contains(template, "{text}") || c.Query != "" && (!dataset.ValidName(c.Query) || !checked.PositiveFinite64(c.K1) || c.B < 0 || c.B > 1) {
		return nil, nil, nil, errors.New("dataset: invalid embedding batch, template or query settings")
	}
	admission, err := c.admitted(ctx, root, view, space)
	if err != nil {
		return nil, nil, nil, err
	}
	admitted := admission.records
	run := nearRun{imageGroups: admission.imageGroups, conversations: map[string]nearConversation{}, vectors: map[string][]float32{}, embedder: space.Model, batchSize: c.BatchSize,
		calls: &nearCalls{responses: c.Responses, asked: map[string]int{}}, judge: c.FamilyJudge, identity: nearVectorIdentity{model: space.Model, form: space.Processor, precision: space.Numerics, dimension: space.Dimensions, documentTemplate: template, queryTemplate: template}}
	var hashes, texts []string
	for _, id := range slices.Sorted(maps.Keys(admitted)) {
		src := admitted[id]
		conv := nearConversation{id: src.id, system: src.system, priority: src.priority, source: src.primarySource}
		for _, turn := range src.cleaned {
			row := nearTurn{kind: turn.Kind, role: turn.Role, text: turn.Text, toolName: turn.ToolName, toolCallID: turn.ToolCallID}
			if payload := turn.Payload.Bytes(); payload != nil {
				value := string(payload)
				row.payload = &value
			}
			if turn.Kind == dataset.TurnText && (turn.Role == dataset.RoleUser || turn.Role == dataset.RoleAssistant) {
				hash, err := artifact.RecordTextHash(turn.Text)
				if err != nil {
					return nil, nil, nil, err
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
		return nil, nil, nil, err
	}
	for i, hash := range hashes {
		run.vectors[hash] = values[i]
	}
	vectors := run.conversationVectors()
	for i, id := range vectors.ids {
		if !checked.AllFinite32(vectors.question[i]) || !checked.AllFinite32(vectors.answer[i]) {
			return nil, nil, nil, fmt.Errorf("dataset: undefined mean direction for %s", id)
		}
	}
	if len(vectors.ids) != len(admitted) {
		return nil, nil, nil, errors.New("dataset: source lacks user or assistant text")
	}
	var families *FamilyEvidence
	var representatives map[string]string
	if c.FamilyJudge != "" {
		run.lexical = newLexicalIndex()
		for _, id := range vectors.ids {
			run.lexical.apply(conversationLexicalUnit(admitted[id]))
		}
		if c.FitPhrases {
			run.phraseVectors = &vectors
			run.feedback = c.Feedback
			run.rewriter, run.scorer, run.systemVariant = c.Rewriter, c.FluencyScorer, c.SystemVariant
		}
		families, representatives, err = run.developmentFamilies(ctx, view, c.FitMembership, c.Memory)
		if err != nil {
			return nil, nil, nil, err
		}
		if admission.media != nil {
			if err := run.captionEvidence(*c.Images, admission.media); err != nil {
				return nil, nil, nil, err
			}
			families.Media = admission.media
		}
		// Source digests, roles and terms remain part of the evidence even
		// where the records and their selected families are unchanged.
		families.Binding = digestOf([]any{view.ID, families, c.Sources, artifact.SHA256Hex(cleanRules), space, c.FamilyJudge, c.Rewriter, c.FluencyScorer})
	}
	rows := make(map[string]PanelVector, len(view.Records))
	for _, record := range view.Records {
		id := record.ID
		i := vectors.position[id]
		rows[id] = PanelVector{Question: vectors.question[i], Answer: vectors.answer[i], Representative: representatives[id]}
	}
	var scores map[string]map[string]float64
	if c.Query != "" {
		query, err := run.embedTexts([]string{c.Query}, template)
		if err != nil {
			return nil, nil, nil, err
		}
		index, err := run.retrievalView(view)
		if err != nil {
			return nil, nil, nil, err
		}
		scores = index.scores(c.Query, query[0], lexicalSettings{k1: c.K1, b: c.B})
	}
	if len(run.calls.asked) != len(c.Responses) {
		return nil, nil, nil, errors.New("dataset: curation includes unused model calls")
	}
	return rows, scores, families, nil
}

// FamilyEvidence identifies the pairing and calibration that produced a
// development membership. Counts summarize exclusions without returning
// the conversations or vectors of other partitions.
type FamilyEvidence struct {
	Memory        *dataset.MemoryReport `json:"memory,omitempty"`
	FitMembership artifact.ID           `json:"fit_membership"`
	Phrases       *PhraseEvidence       `json:"phrases,omitempty"`
	Media         *MediaEvidence        `json:"media,omitempty"`
	Binding       string                `json:"binding"`
	Candidates    int                   `json:"candidates"`
	Verified      int                   `json:"verified"`
	Duplicates    int                   `json:"duplicates"`
	Flagged       int                   `json:"flagged"`
	Withheld      int                   `json:"withheld"`
	Excluded      map[string]int        `json:"excluded,omitempty"`
	Refusal       string                `json:"refusal,omitempty"`
	Question      string                `json:"min_question"`
	Answer        string                `json:"min_answer"`
	Related       string                `json:"related_threshold"`
}

// These are the recording's settings in combine_sharegpt 6dfb8ff6, SPEC
// sections 16 and 17. A change to them requires a new reference recording.
var (
	referenceCandidates = nearCandidateSettings{neighbours: 10, embeddingFloor: "0.75", questionFloor: "0.9", lexical: lexicalSettings{k1: 1.2, b: 0.75, floor: 0.3, queryTerms: 8, neighbours: 10}}
	referenceLimits     = nearLimits{minJaccard: "0.6", minQuestion: "0.9", minAnswer: "0.9"}
)

func (run *nearRun) developmentFamilies(ctx context.Context, view dataset.Membership, expectedFit *artifact.ID, memory *dataset.MemoryLayout) (*FamilyEvidence, map[string]string, error) {
	candidates, err := run.candidates(ctx, referenceCandidates)
	if err != nil {
		return nil, nil, err
	}
	cfg := referenceLimits
	cal, err := run.calibrate(candidates, cfg.minJaccard, cfg.minQuestion, cfg.minAnswer, referenceCalibrateSettings)
	if err != nil {
		return nil, nil, err
	}
	evidence := ThresholdEvidence{}
	evidence.Record(minQuestionLimit, cal.binding, cal.outcome)
	evidence.Record(minAnswerLimit, cal.binding, cal.outcome)
	limits := resolvedLimits(evidence, cal.binding, cfg)
	verdicts := run.verify(candidates, limits)
	related, err := run.related(ctx, verdicts, referenceRelatedSettings)
	if err != nil {
		return nil, nil, err
	}
	var train, pool []string
	for _, id := range run.keptIDs() {
		if related.withheld[id] {
			continue
		}
		partition, err := dataset.FamilyView(related.family[id])
		if err != nil {
			return nil, nil, err
		}
		switch partition {
		case dataset.SliceViewFit:
			train = append(train, id)
		case dataset.SliceViewDevelopment:
			pool = append(pool, id)
		}
	}
	eligible, excluded := admittedPanel(run, train, pool, related.family, related.edges)
	if len(eligible) != len(view.Records) {
		return nil, nil, fmt.Errorf("dataset: derived %d development records, membership holds %d", len(eligible), len(view.Records))
	}
	for i, id := range eligible {
		if record := view.Records[i]; record.ID != id || record.Group != related.family[id] {
			return nil, nil, errors.New("dataset: derived families differ from development membership")
		}
	}
	records := make([]dataset.Record, len(train))
	for index, id := range train {
		records[index] = dataset.Record{ID: id, Group: related.family[id]}
	}
	fit, err := dataset.NewMembership(view.Source, view.Seed, dataset.SliceViewFit, records)
	if err != nil {
		return nil, nil, err
	}
	if expectedFit != nil && fit.ID != *expectedFit {
		return nil, nil, errors.New("dataset: derived families differ from fit membership")
	}
	clusters := run.cluster(verdicts, limits)
	summary := &FamilyEvidence{FitMembership: fit.ID, Flagged: len(clusters.flags), Candidates: len(candidates), Withheld: len(related.withheld), Excluded: excluded, Refusal: cal.refused,
		Question: limits.minQuestion, Answer: limits.minAnswer, Related: related.threshold,
		Binding: digestOf(append(slices.Clone(cal.rows), related.thresholdRow))}
	if memory != nil {
		summary.Memory, err = memory.Measure(ctx, fit, view, func(id string) []dataset.ReferenceTurn {
			var turns []dataset.ReferenceTurn
			for _, turn := range run.conversations[id].turns {
				turns = append(turns, dataset.ReferenceTurn{Role: turn.role, Kind: turn.kind, Text: turn.text})
			}
			return turns
		})
		if err != nil {
			return nil, nil, err
		}
	}
	for id, leader := range clusters.representative {
		if id != leader {
			summary.Duplicates++
		}
	}
	for _, v := range verdicts {
		if v.reason == "" {
			summary.Verified++
		}
	}
	if run.phraseVectors != nil {
		run.fitRecords = fit.Records
		table, err := run.phraseTable(ctx, train, clusters.representative, *run.phraseVectors)
		if err != nil {
			return nil, nil, err
		}
		if run.systemVariant != "" {
			if !table.Rewrites.Settled {
				return nil, nil, errors.New("dataset: system prompts require a settled rewrite audit")
			}
			roles := []string{"embedder=" + run.embedder, "judge=" + run.judge, "rewriter=" + run.rewriter}
			if run.scorer != "" {
				roles = append(roles, "fluency_scorer="+run.scorer)
			}
			table.SystemPrompts, err = run.systemPrompts(ctx, table, train, roles)
			if err != nil {
				return nil, nil, err
			}
		}
		if table.Feedback != nil {
			if err := run.sftRows(ctx, table); err != nil {
				return nil, nil, err
			}
		}
		// Keep the projection for explicit fit output. The trie and entries
		// are unreachable once the panel is built.
		stats := table.PhraseEvidence
		summary.Phrases = &stats
	}
	return summary, related.representative, nil
}
