package overgodb

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
)

type CausalityQuery struct {
	Execution    *artifact.ID
	Root         *artifact.ID
	DescendantOf *artifact.ID
	Evidence     *artifact.ID
	Trigger      string
	MaxDepth     uint32
	MaxResults   int
}

type CausalityResult struct {
	Head              artifact.CommitID     `json:"head"`
	Sequence          uint64                `json:"sequence"`
	ProjectionVersion uint16                `json:"projection_version"`
	Matched           int                   `json:"matched"`
	Links             []artifact.CausalLink `json:"links,omitempty"`
	Truncated         bool                  `json:"truncated,omitzero"`
}

func (s *Store) QueryCausality(ctx context.Context, query CausalityQuery) (CausalityResult, error) {
	if err := validateCausalityQuery(query); err != nil {
		return CausalityResult{}, err
	}
	if err := contextError(ctx); err != nil {
		return CausalityResult{}, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return CausalityResult{}, err
	}
	ids := s.state.causality.selectIDs(query)
	result := CausalityResult{
		Head: s.head, Sequence: s.sequence, ProjectionVersion: CausalityProjectionVersion,
		Matched: len(ids), Truncated: query.MaxResults < len(ids),
	}
	ids = ids[:min(len(ids), query.MaxResults)]
	for _, id := range ids {
		result.Links = append(result.Links, s.state.causality.records[id].Clone())
	}
	return result, nil
}

func validateCausalityQuery(query CausalityQuery) error {
	if query.MaxResults < 0 {
		return errors.New("overgodb: causal query result bound is invalid")
	}
	for _, id := range []*artifact.ID{query.Execution, query.Root, query.DescendantOf, query.Evidence} {
		if id != nil && id.Kind() != artifact.KindEvidence {
			return errors.New("overgodb: causal query requires evidence identities")
		}
	}
	if query.Trigger != "" && (strings.TrimSpace(query.Trigger) != query.Trigger || strings.ContainsAny(query.Trigger, " /\x00\r\n\t")) {
		return errors.New("overgodb: causal query trigger is invalid")
	}
	if query.DescendantOf != nil && query.MaxDepth == 0 {
		return errors.New("overgodb: causal descendant depth is invalid")
	}
	return nil
}

func (f causalityFacet) selectIDs(query CausalityQuery) []artifact.ID {
	var candidates []artifact.ID
	switch {
	case query.Execution != nil:
		if _, found := f.records[*query.Execution]; found {
			candidates = []artifact.ID{*query.Execution}
		}
	case query.DescendantOf != nil:
		candidates = f.descendants(*query.DescendantOf, query.MaxDepth)
	case query.Root != nil:
		candidates = slices.Clone(f.byRoot[*query.Root])
	case query.Evidence != nil:
		candidates = slices.Clone(f.byEvidence[*query.Evidence])
	case query.Trigger != "":
		candidates = slices.Clone(f.byTrigger[query.Trigger])
	default:
		candidates = slices.SortedFunc(maps.Keys(f.records), artifact.CompareID)
		switch {
		case candidates == nil:
			candidates = []artifact.ID{}
		}
	}
	return slices.DeleteFunc(candidates, func(id artifact.ID) bool {
		link := f.records[id]
		return query.Root != nil && link.Root != *query.Root ||
			query.Evidence != nil && !slices.Contains(causalEvidence(link), *query.Evidence) ||
			query.Trigger != "" && link.Trigger != query.Trigger
	})
}

func (f causalityFacet) descendants(root artifact.ID, maxDepth uint32) []artifact.ID {
	seen := map[artifact.ID]bool{root: true}
	frontier := []artifact.ID{root}
	var result []artifact.ID
	for depth := uint32(0); depth < maxDepth && len(frontier) != 0; depth++ {
		var next []artifact.ID
		for _, parent := range frontier {
			for _, child := range f.children[parent] {
				if !seen[child] {
					seen[child] = true
					result, next = append(result, child), append(next, child)
				}
			}
		}
		frontier = next
	}
	slices.SortFunc(result, artifact.CompareID)
	return result
}
