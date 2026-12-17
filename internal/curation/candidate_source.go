package curation

import (
	"fmt"
	"io/fs"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// CandidateSources binds the declared text files and evaluation exclusions before any model call.
type CandidateSources struct {
	Sources         []PanelSource     `json:"sources"`
	References      map[string]string `json:"eval_references"`
	Explored        []string          `json:"explored,omitempty"`
	ContextProtocol string            `json:"context_protocol,omitempty"`
}

// CandidatePanel retains text for the two open roles and reports only identities and counts.
type CandidatePanel struct {
	dataset.CandidateRelease
	Source    artifact.ID `json:"source"`
	Contexts  int         `json:"contexts"`
	ControlID artifact.ID `json:"context_controls,omitzero"`
	controls  ContextPanel
	text      map[string]dataset.Conversation
}

// Text returns the original cleaned messages of one admitted conversation, without synthetic controls.
func (panel CandidatePanel) Text(role string, membership artifact.ID, id string) (dataset.Conversation, error) {
	view, err := panel.View(role, membership)
	if err != nil {
		return dataset.Conversation{}, err
	}
	c, ok := panel.text[id]
	if !ok || !slices.ContainsFunc(view.Records, func(row dataset.Record) bool { return row.ID == id }) {
		return dataset.Conversation{}, fmt.Errorf("dataset: record outside %s", role)
	}
	return dataset.Conversation{Messages: slices.Clone(c.Messages)}, nil
}

// Seal verifies each source before assigning roles. Sealed payloads stay out of the result.
func (c CandidateSources) Seal(root string) (CandidatePanel, error) {
	if c.ContextProtocol != "" && c.ContextProtocol != caseNumberProtocol {
		return CandidatePanel{}, fmt.Errorf("dataset: unknown context protocol %q", c.ContextProtocol)
	}
	for _, src := range c.Sources {
		if strings.Contains(src.Path, "#") {
			return CandidatePanel{}, fmt.Errorf("dataset: ambiguous evaluation source %q", src.Path)
		}
	}
	c.Sources = slices.SortedFunc(slices.Values(c.Sources), func(a, b PanelSource) int { return strings.Compare(a.Path, b.Path) })
	c.Explored = slices.Compact(slices.Sorted(slices.Values(c.Explored)))
	ingest, all, err := readPanelSources(root, c.Sources)
	if err != nil {
		return CandidatePanel{}, err
	}
	dir, err := os.OpenRoot(root)
	if err != nil {
		return CandidatePanel{}, err
	}
	defer dir.Close()
	var refs []evalReference
	for _, path := range slices.Sorted(maps.Keys(c.References)) {
		if !fs.ValidPath(path) || path == "." || strings.Contains(path, "#") || slices.ContainsFunc(c.Sources, func(s PanelSource) bool { return s.Path == path }) {
			return CandidatePanel{}, fmt.Errorf("dataset: invalid evaluation reference %q", path)
		}
		data, err := dir.ReadFile(path)
		if err != nil {
			return CandidatePanel{}, err
		}
		if artifact.SHA256Hex(data) != c.References[path] || len(data) == 0 {
			return CandidatePanel{}, fmt.Errorf("dataset: missing or changed reference %q", path)
		}
		refs = append(refs, evalReference{path, data})
	}
	present := map[string]bool{}
	for _, occurrences := range ingest.conversations {
		for _, occ := range occurrences {
			present[occ.source.Use] = true
			if len(occ.record.Media) > 0 {
				return CandidatePanel{}, fmt.Errorf("dataset: undeclared media in %s", occ.source.Path)
			}
		}
	}
	if !present["train"] || !present[sourceUseEval] {
		return CandidatePanel{}, fmt.Errorf("dataset: candidate needs training and evaluation sources")
	}
	settings, err := artifact.JSONID(artifact.KindFile, struct {
		Inputs  CandidateSources
		Cleaner string
		Limits  dataset.RecordLimits
	}{c, artifact.SHA256Hex(cleanRules), dataset.DefaultRecordLimits})
	if err != nil {
		return CandidatePanel{}, err
	}
	assets := []dataset.Asset{{Name: "selection", Artifact: settings, Records: uint64(len(all))}}
	for _, file := range c.Sources {
		id, err := artifact.ParseID("file:sha256:" + file.SHA256)
		if err != nil {
			return CandidatePanel{}, err
		}
		assets = append(assets, dataset.Asset{Name: "source/" + file.Path, Artifact: id})
	}
	for _, ref := range refs {
		id, err := artifact.IdentifyBytes(artifact.KindFile, ref.data)
		if err != nil {
			return CandidatePanel{}, err
		}
		assets = append(assets, dataset.Asset{Name: "reference/" + ref.path, Artifact: id})
	}
	source, err := dataset.NewVersion(assets)
	if err != nil {
		return CandidatePanel{}, err
	}
	rows, held := exactEligibility(all, refs).relations()
	// Bind near copies by the same runs used by the overlap check. Include
	// short user prompts, but never join unrelated records by a short answer.
	for i, row := range rows {
		for _, turn := range all[row.ID].cleaned {
			if turn.Kind != dataset.TurnText {
				continue
			}
			tokens := proseTokens(turn.Text)
			for _, run := range tokenRuns(tokens) {
				rows[i].Keys = append(rows[i].Keys, "passage:"+run)
			}
			if turn.Role == dataset.RoleUser && len(tokens) >= evalShortTokensAt && len(tokens) < evalOverlapRun {
				rows[i].Keys = append(rows[i].Keys, "prompt:"+tokenKey(tokens))
			}
		}
	}
	release, err := dataset.SealCandidate(source.ID, rows, held, c.Explored)
	if err != nil {
		return CandidatePanel{}, err
	}
	panel := CandidatePanel{CandidateRelease: release, Source: source.ID, text: map[string]dataset.Conversation{}}
	for _, role := range []string{dataset.SliceViewFit, dataset.SliceViewDevelopment} {
		view, err := release.View(role, release.Views[role].Membership)
		if err != nil {
			return CandidatePanel{}, err
		}
		for _, row := range view.Records {
			if err := ingest.validatePanelRecord(all[row.ID]); err != nil {
				return CandidatePanel{}, err
			}
			record := all[row.ID]
			var messages []dataset.ChatMessage
			if record.system != nil {
				messages = append(messages, dataset.ChatMessage{Role: "system", Content: *record.system})
			}
			for _, turn := range record.cleaned {
				if turn.Kind != dataset.TurnText {
					messages = nil
					break
				}
				messages = append(messages, dataset.ChatMessage{Role: turn.Role, Content: turn.Text})
			}
			if len(messages) > 0 {
				panel.text[row.ID] = dataset.Conversation{Messages: messages}
			}
			occurrences := ingest.conversations[row.ID]
			first := occurrences[0].record.System
			if slices.ContainsFunc(occurrences[1:], func(other referenceOccurrence) bool {
				next := other.record.System
				return (first == nil) != (next == nil) || first != nil && *first != *next
			}) {
				panel.Contexts++
			}
		}
		if c.ContextProtocol != "" && role == dataset.SliceViewDevelopment {
			panel.controls, err = caseNumberControls(view, all, panel.Source, panel.Split)
			if err != nil {
				return CandidatePanel{}, err
			}
			panel.ControlID, err = artifact.JSONID(artifact.KindProfile, panel.controls)
			if err != nil {
				return CandidatePanel{}, err
			}
		}
	}
	return panel, nil
}

// relations joins duplicates, prefixes and evaluation overlaps before assigning any family to a role.
func (exact referenceExact) relations() ([]dataset.RelatedRecord, []string) {
	evalRelated := map[string]bool{}
	var related []dataset.RelatedRecord
	for _, id := range slices.Sorted(maps.Keys(exact.conversations)) {
		keys := []string{id}
		for _, target := range []string{exact.dupOf[id], exact.prefixOf[id]} {
			if target != "" {
				keys = append(keys, target)
			}
		}
		for _, flag := range exact.flags[id] {
			switch flag.flag {
			case flagOverlapsEval:
				evalRelated[id] = true
				if _, held, found := strings.Cut(flag.detail, "#"); found {
					keys = append(keys, held)
				} else {
					keys = append(keys, flag.detail)
				}
			case flagContainsEval:
				evalRelated[id] = true
				keys = append(keys, strings.Split(flag.detail, ",")...)
			}
		}
		if exact.conversations[id].evalHeld() {
			evalRelated[id] = true
		}
		related = append(related, dataset.RelatedRecord{ID: id, Keys: keys})
	}

	return related, slices.Sorted(maps.Keys(evalRelated))
}
