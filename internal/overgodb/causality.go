package overgodb

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
)

// CausalityProjectionVersion identifies the indexed causal query contract.
const CausalityProjectionVersion = initialProjectionVersion

type causalityFacet struct {
	records    map[artifact.ID]artifact.CausalLink
	byRoot     map[artifact.ID][]artifact.ID
	children   map[artifact.ID][]artifact.ID
	byEvidence map[artifact.ID][]artifact.ID
	byTrigger  map[string][]artifact.ID
}

func newCausalityFacet() causalityFacet {
	return causalityFacet{
		records: map[artifact.ID]artifact.CausalLink{}, byRoot: map[artifact.ID][]artifact.ID{},
		children: map[artifact.ID][]artifact.ID{}, byEvidence: map[artifact.ID][]artifact.ID{},
		byTrigger: map[string][]artifact.ID{},
	}
}

func (f causalityFacet) validate(batch artifact.Batch, hasArtifact func(artifact.ID) bool) error {
	pending := make(map[artifact.ID]artifact.CausalLink, len(batch.Causality))
	for _, link := range batch.Causality {
		if err := link.Validate(); err != nil {
			return err
		}
		if current, found := f.records[link.Execution]; found && !current.Equal(link) {
			return fmt.Errorf("overgodb: causal execution conflicts: %s", link.Execution)
		}
		if current, found := pending[link.Execution]; found && !current.Equal(link) {
			return fmt.Errorf("overgodb: duplicate causal execution: %s", link.Execution)
		}
		for _, required := range causalEvidence(link) {
			if !hasArtifact(required) {
				return fmt.Errorf("overgodb: causal evidence is unknown: %s", required)
			}
		}
		pending[link.Execution] = link
	}
	lookup := func(id artifact.ID) (artifact.CausalLink, bool) {
		if link, found := pending[id]; found {
			return link, true
		}
		link, found := f.records[id]
		return link, found
	}
	for _, link := range pending {
		if !link.Subject.Valid() {
			continue
		}
		if parent, found := lookup(link.Subject); found && parent.Root != link.Root {
			return errors.New("overgodb: causal descendant changes root")
		}
		seen := map[artifact.ID]bool{link.Execution: true}
		for current := link.Subject; current.Valid(); {
			if seen[current] {
				return errors.New("overgodb: causal cycle")
			}
			seen[current] = true
			parent, found := lookup(current)
			if !found {
				break
			}
			current = parent.Subject
		}
	}
	return nil
}

func (f *causalityFacet) add(link artifact.CausalLink) {
	if _, found := f.records[link.Execution]; found {
		return
	}
	link = link.Clone()
	f.records[link.Execution] = link
	insertCausalIndex(f.byRoot, link.Root, link.Execution)
	insertCausalIndex(f.byTrigger, link.Trigger, link.Execution)
	if link.Subject.Valid() {
		insertCausalIndex(f.children, link.Subject, link.Execution)
	}
	for _, evidence := range causalEvidence(link) {
		insertCausalIndex(f.byEvidence, evidence, link.Execution)
	}
}

func (f *causalityFacet) accept(batch artifact.Batch, _ map[artifact.ID]contentLocator, sequence uint64) error {
	if len(batch.Causality) != 0 && sequence == 0 {
		return errors.New("overgodb: causal projection requires a commit sequence")
	}
	return nil
}

func (f *causalityFacet) applyCommit(batch artifact.Batch, _ map[artifact.ID]contentLocator, _ uint64) {
	for _, link := range batch.Causality {
		f.add(link)
	}
}

func (f causalityFacet) delta(batch artifact.Batch, delta *artifact.Batch) {
	for _, link := range batch.Causality {
		if current, found := f.records[link.Execution]; !found || !current.Equal(link) {
			delta.Causality = append(delta.Causality, link.Clone())
		}
	}
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *causalityFacet) jsonCheckpoint() ([]byte, error) {
	links := make([]artifact.CausalLink, 0, len(f.records))
	for _, link := range f.records {
		links = append(links, link.Clone())
	}
	slices.SortFunc(links, func(left, right artifact.CausalLink) int { return artifact.CompareID(left.Execution, right.Execution) })
	return json.Marshal(links)
}

// restoreJSON restores causality's JSON body, which a store written before binary checkpoints holds.
func (f *causalityFacet) restoreJSON(data []byte) error {
	var links []artifact.CausalLink
	if err := json.Unmarshal(data, &links); err != nil {
		return fmt.Errorf("causality checkpoint: %w", err)
	}
	return f.restoreLinks(links)
}

// restoreLinks makes the facet the links a checkpoint holds, in execution order, each valid.
func (f *causalityFacet) restoreLinks(links []artifact.CausalLink) error {
	*f = newCausalityFacet()
	for index, link := range links {
		if err := link.Validate(); err != nil || index > 0 && artifact.CompareID(links[index-1].Execution, link.Execution) >= 0 {
			return errors.Join(err, errors.New("causality checkpoint: invalid link order"))
		}
		f.add(link)
	}
	return nil
}

func causalEvidence(link artifact.CausalLink) []artifact.ID {
	result := []artifact.ID{link.Root}
	if link.Subject.Valid() {
		result = append(result, link.Subject)
	}
	result = append(result, link.Motivation...)
	slices.SortFunc(result, artifact.CompareID)
	return slices.Compact(result)
}

func insertCausalIndex[K comparable](index map[K][]artifact.ID, key K, id artifact.ID) {
	values := index[key]
	at, found := slices.BinarySearchFunc(values, id, artifact.CompareID)
	if !found {
		index[key] = slices.Insert(values, at, id)
	}
}
