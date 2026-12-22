package pilot

import (
	"errors"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
)

// TIFASample identifies one ordered set of questions without printing
// prompts or answers during preparation.
type TIFASample struct {
	Source     artifact.ID           `json:"source"`
	Control    artifact.ID           `json:"control"`
	Population int                   `json:"usable_captions"`
	Eligible   int                   `json:"eligible_families"`
	Seed       uint64                `json:"seed"`
	Cases      int                   `json:"cases"`
	Questions  int                   `json:"questions"`
	Selection  artifact.ID           `json:"selection"`
	Items      []evaluation.TIFAItem `json:"-"`
	remaining  []evaluation.TIFAItem
	families   tifaFamilies
	native     artifact.ID
}

// HeldoutTIFA reconstructs the historical sample and the control exclusions
// from the pinned input. Only fresh source questions reach the renderer.
func HeldoutTIFA(path string, roots dataroot.Roots, count int, seed uint64) (TIFASample, error) {
	var v TIFASample
	if count <= 0 {
		return v, errors.New("evaluation: a held-out TIFA sample needs a positive family count")
	}
	in, rows, err := approvedTIFA(path, roots)
	if err != nil {
		return v, err
	}
	panel, err := pairMOSSDevelopment(in, rows)
	if err != nil {
		return v, err
	}
	items := evaluation.UsableTIFA(rows)
	// The Krea, SenseNova and MOSS preset suites all used the same 64
	// source captions with seed 17. The digest covers the sorted union
	// of their source IDs, one per line. Composed cases are never drawn.
	const priorCount, priorSeed = 64, 17
	previous, err := evaluation.SelectTIFA(items, path, priorCount, priorSeed)
	if err != nil {
		return v, err
	}
	ids := make([]string, len(previous))
	for i, item := range previous {
		ids[i] = item.ID
	}
	slices.Sort(ids)
	if artifact.SHA256Hex([]byte(strings.Join(ids, "\n")+"\n")) != "d9fd3893e796b1f20ab813a66ca0c7dff2e9c39867b5bc0051769c3c8be61abd" {
		return v, errors.New("evaluation: previous TIFA exposure changed")
	}
	families, err := panel.heldoutFamilies(items, append(ids, in.Sources[0].Excluded...))
	if err != nil {
		return v, err
	}
	fresh := families.fresh
	selected, err := evaluation.SelectTIFA(fresh, "unexposed TIFA families", count, seed)
	if err != nil {
		return v, err
	}
	v = TIFASample{Source: in.Sources[0].Content, Control: panel.ID, Population: len(items), Eligible: len(fresh), Seed: seed, Cases: len(selected)}
	v.families = families
	v.Items, v.remaining, v.native = slices.Clip(selected), fresh[count:], panel.Native.Recipe
	for _, item := range selected {
		v.Questions += len(item.Questions)
	}
	v.Selection, err = v.identity()
	return v, err
}

func (s TIFASample) identity() (artifact.ID, error) {
	return artifact.JSONID(artifact.KindProfile, struct {
		Control artifact.ID
		Seed    uint64
		Items   []evaluation.TIFAItem
	}{s.Control, s.Seed, s.Items})
}

func familyKeys(item evaluation.TIFAItem) []string {
	keys := []string{promptKey(item.Caption)}
	if objects := paintSkillPair(item.ID, item.Caption); objects != "" {
		keys = append(keys, "objects:"+objects)
	}
	return keys
}

type tifaFamilies struct {
	fresh    []evaluation.TIFAItem
	byItem   map[string]string
	byPrompt map[string]string
	controls map[string]string
}

// heldoutFamilies excludes entire connected components before sampling.
// GroupRelated emits IDs in order, so the first usable caption represents
// each remaining family regardless of input order.
func (p MOSSDevelopment) heldoutFamilies(items []evaluation.TIFAItem, previous []string) (tifaFamilies, error) {
	var result tifaFamilies
	byID := make(map[string]evaluation.TIFAItem, len(items))
	related := make([]dataset.RelatedRecord, len(items))
	for i, item := range items {
		byID[item.ID] = item
		related[i] = dataset.RelatedRecord{ID: item.ID, Keys: familyKeys(item)}
	}
	groups, err := dataset.GroupRelated(related)
	if err != nil {
		return result, err
	}
	reserved := map[string]bool{}
	for _, id := range previous {
		if _, ok := byID[id]; !ok {
			return result, errors.New("evaluation: missing prior TIFA caption")
		}
		reserved[id] = true
	}
	for _, c := range p.inputs.Cases {
		if byID[c.Item].Caption != c.Prompt {
			return result, errors.New("evaluation: missing or changed TIFA control")
		}
		reserved[c.Item] = true
	}
	result.byItem = map[string]string{}
	result.byPrompt = map[string]string{}
	used := map[string]bool{}
	for _, g := range groups {
		result.byItem[g.ID] = g.Group
		result.byPrompt[promptKey(byID[g.ID].Caption)] = g.Group
		if reserved[g.ID] {
			used[g.Group] = true
		}
	}
	controls, err := groupCases(p.inputs.Cases)
	if err != nil {
		return result, err
	}
	result.controls = map[string]string{}
	for id, pair := range controls {
		result.controls[id] = result.byItem[pair[0].Item]
	}
	for _, g := range groups {
		if !used[g.Group] {
			result.fresh = append(result.fresh, byID[g.ID])
			used[g.Group] = true
		}
	}
	return result, nil
}
