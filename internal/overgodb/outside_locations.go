package overgodb

import (
	"context"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/pathidentity"
)

// LocalLocations returns every local registration at the current head in
// artifact ID and recorded location order. Missing files still count.
func (s *Store) LocalLocations(ctx context.Context) ([]artifact.Location, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return nil, err
	}
	roots, err := s.dataRoots()
	if err != nil {
		return nil, err
	}
	// Every registration belongs to a committed artifact (locationFacet.validate).
	// Walk the sparse index once rather than paging over the entire catalog.
	byID := s.state.locations.byArtifact
	local := make([]artifact.Location, 0, len(byID))
	for _, id := range slices.SortedFunc(maps.Keys(byID), artifact.CompareID) {
		if err := contextError(ctx); err != nil {
			return nil, err
		}
		for _, location := range byID[id] {
			if location.Kind != artifact.LocationRemote {
				local = append(local, location)
			}
		}
	}
	return artifact.ResolveLocationsFor(roots, local)
}

// OutsideArtifact is an artifact the store records a local location of outside a set of roots with no live copy inside
// them and no content of its own: its outside locations that exist (Live), which removing those folders would lose, and
// those that do not (Gone).
type OutsideArtifact struct {
	Artifact artifact.ID
	Live     []string
	Gone     []string
}

// Lost says no copy of the artifact is left: none of its recorded locations exists and the store holds no content.
func (a OutsideArtifact) Lost() bool {
	return len(a.Live) == 0
}

// OutsideLocations lists the artifacts the store records a local file or directory of outside roots (the repository
// and the data root), with no live copy inside them and no content the store holds: each whose live copies lie only
// outside, and each with none left. Listed by their first location.
func (s *Store) OutsideLocations(ctx context.Context, roots []string) ([]OutsideArtifact, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return nil, err
	}
	dataRoots, err := s.dataRoots()
	if err != nil {
		return nil, err
	}
	var listed []OutsideArtifact
	for id, locations := range s.state.locations.byArtifact {
		resolved, resolveErr := artifact.ResolveLocationsFor(dataRoots, locations)
		if resolveErr != nil {
			return nil, resolveErr
		}
		entry, outside, kept := OutsideArtifact{Artifact: id}, false, s.state.contents.has(id)
		for _, location := range resolved {
			if location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory {
				continue
			}
			_, err := os.Stat(location.Value)
			inside := withinRoots(roots, location.Value)
			switch {
			case err == nil && inside:
				kept = true
			case err == nil:
				entry.Live = append(entry.Live, location.Value)
			case !inside:
				entry.Gone = append(entry.Gone, location.Value)
			}
			outside = outside || !inside
		}
		if outside && !kept {
			listed = append(listed, entry)
		}
	}
	slices.SortFunc(listed, func(a, b OutsideArtifact) int {
		return strings.Compare(slices.Concat(a.Live, a.Gone)[0], slices.Concat(b.Live, b.Gone)[0])
	})
	return listed, nil
}

// refuseAbsoluteLocations refuses a batch that adds any file or directory
// location not encoded as managed:<role>/<relative> (SQA-622). Removals and
// remote locations pass unchanged.
func refuseAbsoluteLocations(batch artifact.Batch) error {
	for _, event := range batch.Locations {
		location := event.Location
		if event.Action != artifact.LocationAdd || (location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory) {
			continue
		}
		if _, managed := artifact.ParseManagedLocation(location.Value); !managed {
			return fmt.Errorf("overgodb: location %s must be a managed:<role>/<relative> path; absolute and host paths are refused", location.Value)
		}
	}
	return nil
}

// withinRoots says path lies in one of roots (pathidentity.Within: a Windows-era root holds no Linux path), or is a
// portable managed location anchored to a managed data root.
func withinRoots(roots []string, path string) bool {
	if _, managed := artifact.ParseManagedLocation(path); managed {
		return true
	}
	return slices.ContainsFunc(roots, func(root string) bool { return pathidentity.Within(root, path) })
}
