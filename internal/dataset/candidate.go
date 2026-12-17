package dataset

import (
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
)

// CandidateRelease keeps only fit and development records available before qualification.
// Comparison, audit and evaluation material contribute identities and counts alone.
type CandidateRelease struct {
	Split artifact.ID              `json:"split"`
	Views map[string]CandidateView `json:"views"`
	open  map[string]Membership
}

// CandidateView describes one sealed membership without disclosing its contents.
type CandidateView struct {
	Membership artifact.ID `json:"membership"`
	Families   int         `json:"families"`
	Records    int         `json:"records"`
}

// SealCandidate binds the whole source before opening either development role.
// Evaluation takes precedence across a connected component. A family used in
// exploration cannot later supply independent comparison or audit evidence.
func SealCandidate(source artifact.ID, rows []RelatedRecord, evaluation, explored []string) (CandidateRelease, error) {
	grouped, err := GroupRelated(rows)
	if err != nil {
		return CandidateRelease{}, err
	}
	families := make(map[string]string, len(grouped))
	for _, row := range grouped {
		families[row.ID] = row.Group
	}
	held := map[string]bool{}
	for _, id := range evaluation {
		if families[id] == "" {
			return CandidateRelease{}, fmt.Errorf("dataset: unknown evaluation record %q", id)
		}
		held[families[id]] = true
	}
	for _, id := range explored {
		group := families[id]
		role, err := FamilyView(group)
		if err != nil || held[group] || role != SliceViewFit && role != SliceViewDevelopment {
			return CandidateRelease{}, fmt.Errorf("dataset: exploratory record %q outside fit or development", id)
		}
	}
	byRole := map[string][]Record{}
	for _, row := range grouped {
		role, err := FamilyView(row.Group)
		if err != nil {
			return CandidateRelease{}, err
		}
		if held[row.Group] {
			role = "eval"
		}
		byRole[role] = append(byRole[role], row)
	}
	var parts []PartitionRecords
	for _, role := range []string{SliceViewFit, SliceViewDevelopment, SliceViewComparison, SliceViewAudit, "eval"} {
		if len(byRole[role]) == 0 {
			return CandidateRelease{}, fmt.Errorf("dataset: no %s families", role)
		}
		parts = append(parts, PartitionRecords{Name: role, Records: byRole[role]})
	}
	plan, err := SplitOf(source, 0, parts)
	if err != nil {
		return CandidateRelease{}, err
	}
	result := CandidateRelease{plan.Split.ID, map[string]CandidateView{}, map[string]Membership{}}
	for _, m := range plan.Memberships {
		groups := map[string]bool{}
		for _, row := range m.Records {
			groups[row.Group] = true
		}
		result.Views[m.Partition] = CandidateView{m.ID, len(groups), len(m.Records)}
		if m.Partition == SliceViewFit || m.Partition == SliceViewDevelopment {
			result.open[m.Partition] = m
		}
	}
	return result, nil
}

// View returns a private copy of a role with the expected membership.
func (release CandidateRelease) View(role string, expected artifact.ID) (Membership, error) {
	m, ok := release.open[role]
	if !ok || m.ID != expected {
		return Membership{}, errors.New("dataset: sealed or stale candidate membership")
	}
	m.Records = slices.Clone(m.Records)
	return m, nil
}
