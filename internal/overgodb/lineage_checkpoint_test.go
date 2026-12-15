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

// TestLineageRestoresFromItsCompactBody holds lineage's checkpoint to its compact body: a facet of several children,
// parents and relations checkpoints each identity once and each edge as three indexes, restores from its binary body
// and from its version-2 JSON one to the same lists, and files a later edge as the facet does; and a set that holds
// lineage's version-1 JSON body, as a store written before the compact body does, still loads to the same facet.
func TestLineageRestoresFromItsCompactBody(t *testing.T) {
	t.Parallel()
	ids := make([]artifact.ID, 6)
	for index := range ids {
		var err error
		if ids[index], err = artifact.IdentifyBytes(artifact.KindEvidence, []byte{byte(index)}); err != nil {
			t.Fatal(err)
		}
	}
	facet := newLineageFacet()
	for _, edge := range [][3]int{{0, 1, 1}, {0, 2, 2}, {3, 1, 1}, {4, 0, 2}, {4, 3, 1}, {2, 1, 2}, {0, 1, 2}} {
		facet.add(relationKey{child: ids[edge[0]], parent: ids[edge[1]], relation: artifact.Relation(edge[2])})
	}
	payload := testcheck.Must(facet.checkpoint())(t)
	var body lineageCheckpointBody
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(facet.legacyJSON())(t), &body))
	if len(body.IDs) != 5 || len(body.Relations) != 2 || len(body.Edges) != lineageEdgeIndexes*facet.edges {
		t.Fatalf("the body holds %d identities, %d relations and %d indexes for %d edges", len(body.IDs), len(body.Relations), len(body.Edges), facet.edges)
	}
	same := func(left, right lineageFacet) bool {
		equal := func(a, b map[artifact.ID][]relationKey) bool { return maps.EqualFunc(a, b, slices.Equal) }
		return left.edges == right.edges && equal(left.parents, right.parents) && equal(left.children, right.children)
	}
	var restored lineageFacet
	testcheck.NoError(t, restored.restore(payload))
	if !same(restored, facet) {
		t.Fatal("the binary body restores other lists than the facet's")
	}
	for _, key := range []relationKey{{child: ids[0], parent: ids[5], relation: 1}, {child: ids[3], parent: ids[0], relation: 2}} {
		facet.add(key)
		restored.add(key)
	}
	if !same(restored, facet) {
		t.Fatal("a restored facet files a later edge otherwise than the facet")
	}

	// The same facet in a JSON generation, its compact body and then its version-1 body, each loads to the same lists.
	state := newCatalogState()
	state.lineage = facet
	root := t.TempDir()
	anchor := replayAnchor{sequence: 1, offset: storeHeaderBytes}
	writeJSONCheckpoints(t, root, checkpointGeneration(1), &state, anchor)
	if loaded, _, ok, reason := loadProjectionCheckpoints(root); !ok || !same(loaded.lineage, facet) {
		t.Fatalf("lineage's compact JSON body loads other lists than the facet's: %s", reason)
	}
	member := filepath.Join(root, checkpointDirectory, checkpointGeneration(1), "lineage"+checkpointExtension)
	var edges []artifact.Lineage
	for _, child := range slices.SortedFunc(maps.Keys(facet.parents), artifact.CompareID) {
		for _, key := range facet.parents[child] {
			edges = append(edges, artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation})
		}
	}
	earlier := testcheck.Must(json.Marshal(edges))(t)
	digest := sha256.Sum256(earlier)
	header := checkpointHeader{
		Name: "lineage", Version: initialProjectionVersion, Sequence: anchor.sequence, LogOffset: anchor.offset,
		LogAnchor: hex.EncodeToString(anchor.digest[:]), PayloadDigest: hex.EncodeToString(digest[:]),
	}
	line := testcheck.Must(json.Marshal(header))(t)
	testcheck.NoError(t, os.WriteFile(member, append(append(line, '\n'), earlier...), storeFileMode))
	loaded, _, ok, reason := loadProjectionCheckpoints(root)
	if !ok {
		t.Fatalf("a set holding lineage's version-1 body is refused: %s", reason)
	}
	if !same(loaded.lineage, facet) {
		t.Fatal("lineage's version-1 body loads other lists than the facet's")
	}
}
