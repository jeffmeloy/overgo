package overgodb

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// The JSON checkpoint encoders the writer used before binary checkpoints, kept for the tests that build an old store:
// the compatibility reader and writer must agree with this original format.

func (f *artifactFacet) legacyJSON() ([]byte, error) {
	entries := make([]artifactCheckpointEntry, 0, len(f.bySequence))
	for _, id := range f.bySequence {
		record := f.records[id]
		entry := artifactCheckpointEntry{Descriptor: record.descriptor, Sequence: record.sequence}
		if record.hasManifest {
			manifest := record.manifest.Clone()
			entry.Manifest = &manifest
		}
		entries = append(entries, entry)
	}
	return json.Marshal(entries)
}

func (f *contentFacet) legacyJSON() ([]byte, error) {
	entries := make([]contentCheckpointEntry, 0, len(f.locators))
	for id, locator := range f.locators {
		entries = append(entries, contentCheckpointEntry{
			Artifact: id, Offset: locator.offset, Size: locator.size, Sequence: locator.sequence, Blob: locator.blob,
			Released: locator.released, Segment: locator.segment,
		})
	}
	slices.SortFunc(entries, func(left, right contentCheckpointEntry) int { return artifact.CompareID(left.Artifact, right.Artifact) })
	return json.Marshal(entries)
}

func (f *lineageFacet) legacyJSON() ([]byte, error) {
	children := slices.SortedFunc(maps.Keys(f.parents), artifact.CompareID)
	identities, relations := map[artifact.ID]uint32{}, map[artifact.Relation]uint32{}
	for _, child := range children {
		for _, key := range f.parents[child] {
			identities[key.child], identities[key.parent], relations[key.relation] = 0, 0, 0
		}
	}
	body := lineageCheckpointBody{
		IDs: slices.SortedFunc(maps.Keys(identities), artifact.CompareID), Relations: slices.Sorted(maps.Keys(relations)),
		Edges: make([]uint32, 0, lineageEdgeIndexes*f.edges),
	}
	for at, id := range body.IDs {
		identities[id] = uint32(at)
	}
	for at, relation := range body.Relations {
		relations[relation] = uint32(at)
	}
	for _, child := range children {
		for _, key := range f.parents[child] {
			body.Edges = append(body.Edges, identities[key.child], identities[key.parent], relations[key.relation])
		}
	}
	return json.Marshal(body)
}

func (f *locationFacet) legacyJSON() ([]byte, error) {
	locations := make([]artifact.Location, 0, len(f.byArtifact))
	ids := slices.SortedFunc(maps.Keys(f.byArtifact), artifact.CompareID)
	for _, id := range ids {
		locations = append(locations, f.byArtifact[id]...)
	}
	return json.Marshal(locations)
}

func (f *aliasFacet) legacyJSON() ([]byte, error) {
	names := slices.Sorted(maps.Keys(f.bindings))
	entries := make([]snapshotAlias, 0, len(names))
	for _, name := range names {
		entries = append(entries, snapshotAlias{Name: name, Target: f.bindings[name]})
	}
	return json.Marshal(entries)
}

func (f *commitFacet) legacyJSON() ([]byte, error) {
	entries := make([]commitCheckpointEntry, 0, len(f.ordered))
	for _, commit := range f.ordered {
		entries = append(entries, commitCheckpointEntry{
			Key: commit.key, ID: commit.id, Payload: hex.EncodeToString(commit.payload[:]), Sequence: commit.sequence,
			Segment: commit.coordinate.segment, Offset: commit.coordinate.offset, PayloadSize: commit.coordinate.size,
		})
	}
	return json.Marshal(entries)
}

func (f *causalityFacet) legacyJSON() ([]byte, error) {
	links := make([]artifact.CausalLink, 0, len(f.records))
	for _, link := range f.records {
		links = append(links, link.Clone())
	}
	slices.SortFunc(links, func(left, right artifact.CausalLink) int { return artifact.CompareID(left.Execution, right.Execution) })
	return json.Marshal(links)
}

// jsonCheckpointVersions is, by projection, the version of the last JSON body it wrote, which the checkpoints of a store
// written before binary ones carry.
var jsonCheckpointVersions = map[string]uint16{
	"artifacts": 1, "contents": 3, "lineage": 2, "causality": 1, "locations": 1, "aliases": 1, "commits": 2,
}

// legacyJSON is a facet's JSON body, as the writer before binary checkpoints wrote it.
func legacyJSON(view projection) ([]byte, error) {
	switch facet := view.(type) {
	case *artifactFacet:
		return facet.legacyJSON()
	case *contentFacet:
		return facet.legacyJSON()
	case *lineageFacet:
		return facet.legacyJSON()
	case *causalityFacet:
		return facet.legacyJSON()
	case *locationFacet:
		return facet.legacyJSON()
	case *aliasFacet:
		return facet.legacyJSON()
	case *commitFacet:
		return facet.legacyJSON()
	}
	panic("no JSON checkpoint for this projection")
}

// writeJSONCheckpoints writes state as a generation of JSON members, a header line then the body, each projection at
// its last JSON version: the generation a store written before binary checkpoints holds. The flat set is the
// generation "".
func writeJSONCheckpoints(t *testing.T, root, generation string, state *catalogState, anchor replayAnchor) {
	t.Helper()
	directory := filepath.Join(root, checkpointDirectory, generation)
	testcheck.NoError(t, os.MkdirAll(directory, storeDirectoryMode))
	for _, registered := range projections(state) {
		payload := testcheck.Must(legacyJSON(registered.view))(t)
		version := jsonCheckpointVersions[registered.name]
		digest := sha256.Sum256(payload)
		header := testcheck.Must(json.Marshal(checkpointHeader{
			Name: registered.name, Version: version, Sequence: anchor.sequence, Head: anchor.head, LogOffset: anchor.offset,
			LogAnchor: hex.EncodeToString(anchor.digest[:]), PayloadDigest: hex.EncodeToString(digest[:]),
		}))(t)
		document := append(append(header, '\n'), payload...)
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, registered.name+checkpointExtension), document, storeFileMode))
	}
}
