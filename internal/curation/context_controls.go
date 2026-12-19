package curation

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// caseNumberProtocol is a local lookup test on the numbered questions of the admitted combine_sharegpt source.
// Only the subject and original number come from the corpus. The page and edits are synthetic.
const caseNumberProtocol = "case-number/v1"

// ContextPanel carries one matched triple per development family. The unedited
// source remains the only input to ordinary corpus statistics or fit export.
type ContextPanel struct {
	ID               artifact.ID   `json:"id,omitzero"`
	Source           artifact.ID   `json:"source"`
	Split            artifact.ID   `json:"split"`
	Membership       artifact.ID   `json:"membership"`
	Protocol         string        `json:"protocol"`
	TrainingExposure string        `json:"training_exposure"`
	Cases            []ContextCase `json:"cases"`
}

// ContextCase holds one question fixed while changing either the queried fact or a distractor.
type ContextCase struct {
	Conversation string         `json:"conversation"`
	Family       string         `json:"family"`
	Question     string         `json:"question"`
	Original     ContextVariant `json:"original"`
	Relevant     ContextVariant `json:"relevant"`
	Irrelevant   ContextVariant `json:"irrelevant"`
}

// ContextVariant records the changed field, supplied context and exact expected continuation.
type ContextVariant struct {
	Field   string `json:"field,omitempty"`
	Context string `json:"context"`
	Answer  string `json:"answer"`
}

// DevelopmentControls opens only the exact development membership that supplied these controls.
func (panel CandidatePanel) DevelopmentControls(membership artifact.ID) (ContextPanel, error) {
	p := panel.controls
	id, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || id != panel.ControlID || membership != p.Membership || p.Source != panel.Source || p.Split != panel.Split {
		return ContextPanel{}, errors.Join(err, errors.New("dataset: stale or sealed control membership"))
	}
	if _, err := panel.View(dataset.SliceViewDevelopment, membership); err != nil {
		return ContextPanel{}, err
	}
	p.ID = panel.ControlID
	p.Cases = slices.Clone(p.Cases)
	return p, nil
}

// caseNumberControls takes the first admitted question of each family in membership order.
// Both edits rotate one decimal digit at the same position, preserving field width.
// The page differs from the case at the leading digit even after either edit.
func caseNumberControls(view dataset.Membership, all map[string]referenceConversation, source, split artifact.ID) (ContextPanel, error) {
	p := ContextPanel{Source: source, Split: split, Membership: view.ID, Protocol: caseNumberProtocol, TrainingExposure: "unknown"}
	seen := map[string]bool{}
	for _, row := range view.Records {
		if seen[row.Group] {
			continue
		}
		seen[row.Group] = true
		var words []string
		for _, turn := range all[row.ID].cleaned {
			if turn.Kind == dataset.TurnText && turn.Role == dataset.RoleUser {
				words = proseTokens(turn.Text)
				break
			}
		}
		if len(words) != 8 || strings.Join(words[:3], " ") != "how does the" || words[4] != "in" || words[5] != "case" || words[7] != "work" || len(words[6]) < 2 || strings.Trim(words[6], "0123456789") != "" || words[6][0] == '0' {
			return ContextPanel{}, fmt.Errorf("dataset: %s has no supported numbered question", row.ID)
		}
		subject, number := words[3], words[6]
		next := func(n string) string {
			i := len(n) - 1
			return n[:i] + string('0'+(n[i]-'0'+1)%10)
		}
		page := string('1'+(number[0]-'1'+1)%9) + number[1:]
		variant := func(field, number, page string) ContextVariant {
			first, second := "Case number: "+number, "Page number: "+page
			if artifact.HashUniform(caseNumberProtocol, row.Group)%2 == 1 {
				first, second = second, first
			}
			return ContextVariant{Field: field, Context: "Index entry for " + subject + ".\n" + first + "\n" + second, Answer: number}
		}
		p.Cases = append(p.Cases, ContextCase{Family: row.Group, Conversation: row.ID,
			Question: "What is the case number for " + subject + "? Reply with the number only.",
			Original: variant("", number, page), Relevant: variant("case", next(number), page), Irrelevant: variant("page", number, next(page))})
	}
	return p, nil
}
