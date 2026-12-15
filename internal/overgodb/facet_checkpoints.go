package overgodb

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/corepool"
)

// Per-facet canonical checkpoint bodies. Every serialization is sorted, so
// serializing a restored checkpoint reproduces it byte for byte. The writer
// proves that once, which also refuses a body with unknown or repeated
// fields; an open trusts the digest and version it checks, so a restore
// decodes without proving strictness again.

type artifactCheckpointEntry struct {
	Descriptor artifact.Descriptor `json:"descriptor"`
	Sequence   uint64              `json:"sequence"`
	Manifest   *artifact.Manifest  `json:"manifest,omitempty"`
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *artifactFacet) jsonCheckpoint() ([]byte, error) {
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

// restoreJSON restores the artifacts' JSON body, which a store written before binary checkpoints holds.
func (f *artifactFacet) restoreJSON(data []byte) error {
	entries, err := decodeCheckpointEntries[artifactCheckpointEntry](data)
	if err != nil {
		return fmt.Errorf("artifacts checkpoint: %w", err)
	}
	block := make([]artifactRecord, len(entries))
	for position, entry := range entries {
		block[position] = artifactRecord{descriptor: entry.Descriptor, sequence: entry.Sequence, position: position}
		if entry.Manifest != nil {
			block[position].manifest, block[position].hasManifest = *entry.Manifest, true
		}
	}
	return f.fileBlock(block)
}

type contentCheckpointEntry struct {
	Artifact artifact.ID `json:"artifact"`
	Offset   int64       `json:"offset"`
	Size     int64       `json:"size"`
	Sequence uint64      `json:"sequence"`
	Blob     bool        `json:"blob,omitzero"`
	Released uint64      `json:"released,omitzero"`
	Segment  uint64      `json:"segment,omitzero"`
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *contentFacet) jsonCheckpoint() ([]byte, error) {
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

// restoreJSON restores the contents' JSON body, which a store written before binary checkpoints holds.
func (f *contentFacet) restoreJSON(data []byte) error {
	entries, err := decodeCheckpointEntries[contentCheckpointEntry](data)
	if err != nil {
		return fmt.Errorf("contents checkpoint: %w", err)
	}
	*f = newContentFacet(len(entries))
	for _, entry := range entries {
		locator := contentLocator{offset: entry.Offset, size: entry.Size, blob: entry.Blob, released: entry.Released, segment: entry.Segment}
		if err := f.restoreLocator(entry.Artifact, locator, entry.Sequence); err != nil {
			return err
		}
	}
	return nil
}

// lineageCheckpointBody is lineage's checkpoint: each identity once, in identity order, the relations by name in theirs,
// and each edge three indexes into them, its child, parent and relation, in the facet's order (by child, then parent,
// then relation). The version-1 body named both identities of every edge: at 479,694 edges it took 99,302,259 bytes and
// 625 ms to restore, against 19,810,075 bytes and 138 ms.
type lineageCheckpointBody struct {
	IDs       []artifact.ID       `json:"ids"`
	Relations []artifact.Relation `json:"relations"`
	Edges     []uint32            `json:"edges"`
}

// lineageEdgeIndexes is the indexes an edge takes in lineageCheckpointBody.Edges: child, parent and relation, at
// these offsets from its first.
const (
	lineageEdgeIndexes  = 3
	lineageEdgeParent   = 1
	lineageEdgeRelation = 2
)

// compactBody is the facet as lineage checkpoints it: each identity once, each relation once, and each edge three
// indexes into them, in the facet's order.
func (f *lineageFacet) compactBody() lineageCheckpointBody {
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
	return body
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *lineageFacet) jsonCheckpoint() ([]byte, error) {
	return json.Marshal(f.compactBody())
}

// restoreJSON restores lineage's version-2 JSON body, which a store written before binary checkpoints holds.
func (f *lineageFacet) restoreJSON(data []byte) error {
	body, err := decodeLineageBody(data)
	if err != nil {
		return fmt.Errorf("lineage checkpoint: %w", err)
	}
	return f.restoreBody(body)
}

// restoreBody files each edge at the end of its child's parents and its parent's children: the body holds the edges in
// the facet's order, so both lists come out in it.
func (f *lineageFacet) restoreBody(body lineageCheckpointBody) error {
	if len(body.Edges)%lineageEdgeIndexes != 0 {
		return errors.New("lineage checkpoint: an edge is cut short")
	}
	parentCounts, childCounts := make([]int, len(body.IDs)), make([]int, len(body.IDs))
	// withParents and withChildren count the identities that key each adjacency, which are sized to them.
	withParents, withChildren := 0, 0
	for at := 0; at < len(body.Edges); at += lineageEdgeIndexes {
		child, parent, relation := body.Edges[at], body.Edges[at+lineageEdgeParent], body.Edges[at+lineageEdgeRelation]
		if int64(child) >= int64(len(body.IDs)) || int64(parent) >= int64(len(body.IDs)) || int64(relation) >= int64(len(body.Relations)) {
			return errors.New("lineage checkpoint: an edge names no identity or relation the body holds")
		}
		if parentCounts[child] == 0 {
			withParents++
		}
		if childCounts[parent] == 0 {
			withChildren++
		}
		parentCounts[child]++
		childCounts[parent]++
	}
	// The two adjacencies are filed at once, on the core pool.
	*f = lineageFacet{edges: len(body.Edges) / lineageEdgeIndexes}
	var filing corepool.Group
	filing.Go(func() { f.parents = lineageAdjacency(body, 0, parentCounts, withParents) })
	filing.Go(func() { f.children = lineageAdjacency(body, lineageEdgeParent, childCounts, withChildren) })
	filing.Wait()
	return nil
}

// lineageAdjacency files every edge of body under the identity at offset among its indexes: its child for the
// parents, its parent for the children. Each identity's list is cut from one block to its exact length (counts), so a
// later edge filed into one moves it out, and the map is sized to the keyed identities that have any.
func lineageAdjacency(body lineageCheckpointBody, offset int, counts []int, keyed int) map[artifact.ID][]relationKey {
	block := make([]relationKey, len(body.Edges)/lineageEdgeIndexes)
	lists := make([][]relationKey, len(body.IDs))
	for id, count := range counts {
		lists[id], block = block[:0:count], block[count:]
	}
	for at := 0; at < len(body.Edges); at += lineageEdgeIndexes {
		key := relationKey{
			child: body.IDs[body.Edges[at]], parent: body.IDs[body.Edges[at+lineageEdgeParent]],
			relation: body.Relations[body.Edges[at+lineageEdgeRelation]],
		}
		filed := body.Edges[at+offset]
		lists[filed] = append(lists[filed], key)
	}
	adjacency := make(map[artifact.ID][]relationKey, keyed)
	for id, list := range lists {
		if len(list) != 0 {
			adjacency[body.IDs[id]] = list
		}
	}
	return adjacency
}

// decodeLineageBody decodes lineage's body, its three arrays at once and its identities in parts, on the core pool
// (decodeCheckpointEntries). The canonical encoding writes the fields in their order, and the bytes that end one array
// and name the next field, their quotes raw, fall within none of the arrays. A body that is not cut into the three that
// way, or whose parts do not decode, is decoded whole, which also names its error.
func decodeLineageBody(data []byte) (lineageCheckpointBody, error) {
	var body lineageCheckpointBody
	inner, opened := bytes.CutPrefix(data, []byte(`{"ids":`))
	inner, closed := bytes.CutSuffix(inner, []byte("}"))
	ids, rest, named := bytes.Cut(inner, []byte(`,"relations":`))
	relations, edges, ordered := bytes.Cut(rest, []byte(`,"edges":`))
	// A body the split reading cannot decode is read whole, which says why where it cannot either.
	var split error
	if opened && closed && named && ordered {
		var idsErr, relationsErr, edgesErr error
		var decoding corepool.Group
		decoding.Go(func() { body.IDs, idsErr = decodeCheckpointEntries[artifact.ID](ids) })
		decoding.Go(func() { relationsErr = json.Unmarshal(relations, &body.Relations) })
		decoding.Go(func() { edgesErr = json.Unmarshal(edges, &body.Edges) })
		decoding.Wait()
		if split = errors.Join(idsErr, relationsErr, edgesErr); split == nil {
			return body, nil
		}
		body = lineageCheckpointBody{}
	}
	if err := json.Unmarshal(data, &body); err != nil {
		return body, errors.Join(err, split)
	}
	return body, nil
}

// restoreEarlier restores the version-1 body, every edge named by both its identities, which a store keeps until its
// next snapshot writes the compact one.
func (f *lineageFacet) restoreEarlier(data []byte) error {
	var edges []artifact.Lineage
	if err := json.Unmarshal(data, &edges); err != nil {
		return fmt.Errorf("lineage checkpoint: %w", err)
	}
	*f = newLineageFacet()
	for _, edge := range edges {
		f.add(relationKey{child: edge.Child, parent: edge.Parent, relation: edge.Relation})
	}
	return nil
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *locationFacet) jsonCheckpoint() ([]byte, error) {
	locations := make([]artifact.Location, 0, len(f.byArtifact))
	ids := slices.SortedFunc(maps.Keys(f.byArtifact), artifact.CompareID)
	for _, id := range ids {
		locations = append(locations, f.byArtifact[id]...)
	}
	return json.Marshal(locations)
}

// restoreJSON restores the locations' JSON body, which a store written before binary checkpoints holds.
func (f *locationFacet) restoreJSON(data []byte) error {
	locations, err := decodeCheckpointEntries[artifact.Location](data)
	if err != nil {
		return fmt.Errorf("locations checkpoint: %w", err)
	}
	*f = newLocationFacet()
	for _, location := range locations {
		f.apply(artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	return nil
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *aliasFacet) jsonCheckpoint() ([]byte, error) {
	names := slices.Sorted(maps.Keys(f.bindings))
	entries := make([]snapshotAlias, 0, len(names))
	for _, name := range names {
		entries = append(entries, snapshotAlias{Name: name, Target: f.bindings[name]})
	}
	return json.Marshal(entries)
}

// restoreJSON restores the aliases' JSON body, which a store written before binary checkpoints holds.
func (f *aliasFacet) restoreJSON(data []byte) error {
	entries, err := decodeCheckpointEntries[snapshotAlias](data)
	if err != nil {
		return fmt.Errorf("aliases checkpoint: %w", err)
	}
	*f = newAliasFacet(len(entries))
	for _, entry := range entries {
		f.apply(artifact.AliasBinding{Name: entry.Name, Target: entry.Target})
	}
	return nil
}

type commitCheckpointEntry struct {
	Key         string            `json:"key"`
	ID          artifact.CommitID `json:"id"`
	Payload     string            `json:"payload"`
	Sequence    uint64            `json:"sequence"`
	Segment     uint64            `json:"segment,omitzero"`
	Offset      int64             `json:"offset"`
	PayloadSize uint32            `json:"payload_size"`
}

// jsonCheckpoint is the facet's JSON body, the one a store written before binary checkpoints holds: the writer writes
// it beside the binary one while the store holds such a generation (writeProjectionCheckpoints).
func (f *commitFacet) jsonCheckpoint() ([]byte, error) {
	entries := make([]commitCheckpointEntry, 0, len(f.ordered))
	for _, commit := range f.ordered {
		entries = append(entries, commitCheckpointEntry{
			Key: commit.key, ID: commit.id, Payload: hex.EncodeToString(commit.payload[:]), Sequence: commit.sequence,
			Segment: commit.coordinate.segment, Offset: commit.coordinate.offset, PayloadSize: commit.coordinate.size,
		})
	}
	return json.Marshal(entries)
}

// restoreJSON restores the commits' JSON body, which a store written before binary checkpoints holds.
func (f *commitFacet) restoreJSON(data []byte) error {
	entries, err := decodeCheckpointEntries[commitCheckpointEntry](data)
	if err != nil {
		return fmt.Errorf("commits checkpoint: %w", err)
	}
	// With room in its order for the tail an open replays onto it, as an artifacts restore has.
	*f = newCommitFacet(len(entries), checkpointTail)
	for _, entry := range entries {
		coordinate := commitCoordinate{segment: entry.Segment, offset: entry.Offset, size: entry.PayloadSize}
		if !coordinate.valid() {
			return errors.New("commits checkpoint: invalid journal coordinate")
		}
		decoded, err := hex.DecodeString(entry.Payload)
		if err != nil || len(decoded) != sha256.Size {
			return fmt.Errorf("commits checkpoint payload digest: %w", err)
		}
		var payload [sha256.Size]byte
		copy(payload[:], decoded)
		f.add(committedBatch{
			key: entry.Key, id: entry.ID, payload: payload, sequence: entry.Sequence, coordinate: coordinate,
		})
	}
	return nil
}
