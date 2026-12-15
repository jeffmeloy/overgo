package overgodb

import (
	"crypto/sha256"
	"fmt"
	"io"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestCheckpointCanonicalAtTheWriter holds the proof of canonical form to
// the one place a set is written: a state whose checkpoint would not restore
// is refused before any member of it is published, and a state that does is
// published as a set an open loads.
func TestCheckpointCanonicalAtTheWriter(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	copyScaleCorpus(t, root)
	sound, anchor, loaded, reason := loadProjectionCheckpoints(root)
	if !loaded {
		t.Fatalf("corpus set refused: %s", reason)
	}
	publish := func(state *catalogState) (string, error) {
		target := t.TempDir()
		digest := fmt.Sprintf("%x", anchor.digest)
		return target, writeProjectionCheckpoints(target, state, anchor.sequence, anchor.head, anchor.offset, digest)
	}

	target, err := publish(&sound)
	testcheck.NoError(t, err)
	if republished, _, loaded, reason := loadProjectionCheckpoints(target); !loaded || catalogDigest(t, republished) != catalogDigest(t, sound) {
		t.Fatalf("a proved set does not load as the state it was written from: %s", reason)
	}

	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, []byte("never durable")))(t)
	sound.contents.set(id, contentLocator{size: 1, blob: true}, 0)
	target, err = publish(&sound)
	if err == nil || !strings.Contains(err.Error(), "contents") {
		t.Fatalf("publish = %v, want the contents member refused", err)
	}
	if published, _ := filepath.Glob(filepath.Join(target, checkpointDirectory, "*", "contents"+checkpointExtension)); len(published) != 0 {
		t.Fatalf("the refused member was published: %v", published)
	}
}

// TestDescriptorIndexesAppend holds the media and schema indexes to filing a
// record once, at the end, whatever its identity: a restore files every
// record a checkpoint holds, and a sorted index moved itself once per record.
// A query orders what it selects, so its results stay in identity order,
// whole or bounded.
func TestDescriptorIndexesAppend(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	var committed []artifact.ID
	for index := range 40 {
		content := retentionContent(t, artifact.KindEvidence, fmt.Sprint(index))
		if _, err := store.Commit(t.Context(), artifact.Batch{Key: fmt.Sprintf("index/%d", index), Contents: []artifact.Content{content}}); err != nil {
			t.Fatal(err)
		}
		committed = append(committed, content.Descriptor.ID)
	}
	schema := "test/retention/v1"
	if filed := store.state.artifacts.bySchema[schema]; !slices.Equal(filed, committed) {
		t.Fatalf("schema index filed %d records out of commit order", len(filed))
	}
	sorted := slices.SortedFunc(slices.Values(committed), artifact.CompareID)
	for _, limit := range []int{len(committed), 5} {
		result := testcheck.Must(store.Query(t.Context(), Query{Schema: schema, MaxResults: limit, Projection: ProjectCatalog}))(t)
		var ids []artifact.ID
		for _, descriptor := range result.Artifacts {
			ids = append(ids, descriptor.ID)
		}
		if !slices.Equal(ids, sorted[:limit]) {
			t.Fatalf("a query of %d returned %d identities out of order", limit, len(ids))
		}
	}
}

// checkpointShapes records, per projection, its last JSON version and a
// digest of the shape of the entries in that body, which the loader still
// reads: a store written before binary checkpoints holds them, so they do not
// change.
var checkpointShapes = map[string]struct {
	entry reflect.Type
	shape string
}{
	"artifacts": {reflect.TypeFor[artifactCheckpointEntry](), "v1 bf6f310aa20dc28e1c29ad0d327594b4"},
	"contents":  {reflect.TypeFor[contentCheckpointEntry](), "v3 04c2b1e6800c213840721b55884bca71"},
	"lineage":   {reflect.TypeFor[lineageCheckpointBody](), "v2 aad8d0453ad83b314b2b4de7b50885ab"},
	"causality": {reflect.TypeFor[artifact.CausalLink](), "v1 d3718a8aa40b7c4dff90a8d637a24dce"},
	"locations": {reflect.TypeFor[artifact.Location](), "v1 bbd2efbaa82a9c37bcd510cd0952a375"},
	"aliases":   {reflect.TypeFor[snapshotAlias](), "v1 bf35d137cdaaaaf5d6306bd114ce4881"},
	"commits":   {reflect.TypeFor[commitCheckpointEntry](), "v2 cec808afb26ddee44c2517732f405dc8"},
}

// binaryShapes records, per projection, the version its binary body is
// written under and a digest of the body of shapeFixture. An open trusts a
// member whose header names the version this reader speaks, so a changed
// encoding has to advance that version: when this table disagrees, advance the
// projection's version constant and record the new pair.
var binaryShapes = map[string]string{
	"artifacts": "v2 881a691cdea3016d18a1d3047638b9ce",
	"contents":  "v4 06d6bed4401f01af7cd429bafc38b770",
	"lineage":   "v3 e3da6a0144e5d224a0748cc7b04df46e",
	"causality": "v2 d90ef90cc65da7cc2d71a9363f1b1e69",
	"locations": "v2 635041199c87950e527e6c0815b97fc3",
	"aliases":   "v2 77c4d7365e8cbc77fed4a2ede8ed1f7f",
	"commits":   "v3 26fd7e0165aaa8ccbf61e0ce6cccf446",
}

// TestCheckpointShapeIsVersioned holds each projection's JSON body, which the loader reads still, to the shape it had
// at its last JSON version, and its binary body to the version it is written under: a body of every kind of record the
// projection holds digests as recorded.
func TestCheckpointShapeIsVersioned(t *testing.T) {
	t.Parallel()
	state := shapeFixture(t)
	for _, registered := range projections(&state) {
		recorded, ok := checkpointShapes[registered.name]
		if !ok {
			t.Errorf("projection %s records no checkpoint shape", registered.name)
			continue
		}
		hash := sha256.New()
		describeShape(hash, recorded.entry, map[reflect.Type]bool{})
		jsonVersion := jsonCheckpointVersions[registered.name]
		if shape := fmt.Sprintf("v%d %.16x", jsonVersion, hash.Sum(nil)); shape != recorded.shape {
			t.Errorf("projection %s's JSON body has the shape %q, recorded %q: the loader reads JSON bodies as they were written", registered.name, shape, recorded.shape)
		}
		body := testcheck.Must(registered.view.checkpoint())(t)
		if shape := fmt.Sprintf("v%d %.16x", registered.version, sha256.Sum256(body)); shape != binaryShapes[registered.name] {
			t.Errorf("projection %s checkpoints its fixture as %q, recorded %q: a changed encoding advances the projection's version", registered.name, shape, binaryShapes[registered.name])
		}
	}
}

// shapeFixture is a state holding every kind of record each projection checkpoints: an artifact with a manifest and one
// without, contents in a blob and inline, released and not, lineage edges of two relations, a causal link with a
// subject and motivation and one without, locations, aliases and commits.
func shapeFixture(t *testing.T) catalogState {
	t.Helper()
	id := func(kind artifact.Kind, text string) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(kind, []byte(text)))(t)
	}
	file, model, run := id(artifact.KindFile, "weights"), id(artifact.KindModel, "model"), id(artifact.KindRun, "run")
	state := newCatalogState()
	for _, record := range []*artifactRecord{
		{descriptor: artifact.Descriptor{ID: file, Size: 7, MediaType: "application/octet-stream"}, sequence: 1},
		{descriptor: artifact.Descriptor{ID: model, Size: 9, Schema: "overgo.model.v1"}, sequence: 2, hasManifest: true, position: 1,
			manifest: artifact.Manifest{Version: 1, ID: model, Components: []artifact.Component{{Role: artifact.ComponentWeights, Ordinal: 3, Name: "weights", Artifact: file}}}},
		{descriptor: artifact.Descriptor{ID: run, Size: 11, MediaType: "application/json", Schema: "overgo.run.v1"}, sequence: 3, position: 2},
	} {
		state.artifacts.file(record)
	}
	state.contents.set(file, contentLocator{size: 7, blob: true}, 1)
	state.contents.set(run, contentLocator{offset: storeHeaderBytes, size: 11, released: 5, segment: 2}, 3)
	state.lineage.add(relationKey{child: model, parent: file, relation: artifact.RelationContains})
	state.lineage.add(relationKey{child: run, parent: model, relation: artifact.RelationDerivedFrom})
	state.causality.add(artifact.CausalLink{Execution: run, Root: model, Trigger: "fixture", Subject: file, Motivation: []artifact.ID{file, model}})
	state.causality.add(artifact.CausalLink{Execution: model, Root: model, Trigger: "bare"})
	state.locations.apply(artifact.LocationEvent{Location: artifact.Location{Artifact: model, Kind: artifact.LocationDirectory, Value: "managed:models/fixture"}, Action: artifact.LocationAdd})
	state.locations.apply(artifact.LocationEvent{Location: artifact.Location{Artifact: file, Kind: artifact.LocationFile, Value: "managed:models/fixture/w"}, Action: artifact.LocationAdd})
	state.aliases.apply(artifact.AliasBinding{Name: "fixture/model", Target: model})
	state.aliases.apply(artifact.AliasBinding{Name: "fixture/run", Target: run})
	state.commits.add(committedBatch{key: "fixture/one", id: artifact.CommitID{1}, payload: [sha256.Size]byte{2}, sequence: 1,
		coordinate: commitCoordinate{offset: storeHeaderBytes, size: 64}})
	state.commits.add(committedBatch{key: "fixture/two", id: artifact.CommitID{3}, payload: [sha256.Size]byte{4}, sequence: 3,
		coordinate: commitCoordinate{segment: 1, offset: storeHeaderBytes + 64, size: 128}})
	return state
}

// describeShape writes what decides how a value of the type is encoded: its
// kind, and for a struct every field's name, tag and type in turn.
func describeShape(out io.Writer, shape reflect.Type, seen map[reflect.Type]bool) {
	fmt.Fprintf(out, "%s %s;", shape.Kind(), shape.String())
	switch shape.Kind() {
	case reflect.Struct:
		if seen[shape] {
			return
		}
		seen[shape] = true
		for field := range shape.Fields() {
			fmt.Fprintf(out, "%s `%s` ", field.Name, field.Tag)
			describeShape(out, field.Type, seen)
		}
	case reflect.Map:
		describeShape(out, shape.Key(), seen)
		describeShape(out, shape.Elem(), seen)
	case reflect.Slice, reflect.Array, reflect.Pointer:
		describeShape(out, shape.Elem(), seen)
	}
}
