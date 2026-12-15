package overgodb

import (
	"fmt"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestARebuildCommitsAsMuchAsAFrameAdmits holds a rebuild's batches to the frame's capacity (store-checkpoints): it
// commits one run of the source's registration order as one batch, and then its lineage and its aliases each as one
// batch where a frame admits them, as a release commits its releases, where it had cut lineage at 2048 edges and
// aliases at 512 to a batch, sizes chosen by hand. The rebuilt store holds every artifact, edge and alias.
func TestARebuildCommitsAsMuchAsAFrameAdmits(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := t.TempDir()
	source := testcheck.Must(Create(filepath.Join(root, "source")))(t)
	defer source.Close()
	const artifacts, aliases = 70, 600
	batch := artifact.Batch{Key: "frame/fixture"}
	for index := range artifacts {
		batch.Artifacts = append(batch.Artifacts, fixtureDescriptor(t, artifact.KindEvidence, fmt.Sprint("frame artifact ", index)))
	}
	// Each artifact depends on every one listed before it: 2415 edges, and no cycle.
	for child := range batch.Artifacts {
		for parent := range child {
			batch.Lineage = append(batch.Lineage, artifact.Lineage{Child: batch.Artifacts[child].ID, Parent: batch.Artifacts[parent].ID, Relation: artifact.RelationDependsOn})
		}
	}
	for index := range aliases {
		batch.Aliases = append(batch.Aliases, artifact.AliasBinding{Name: fmt.Sprintf("frame/alias/%03d", index), Target: batch.Artifacts[index%artifacts].ID})
	}
	testcheck.Must(source.Commit(ctx, batch))(t)

	destination := filepath.Join(root, "rebuilt")
	report := testcheck.Must(Rebuild(ctx, source, destination, nil, nil, false))(t)
	if report.Artifacts != artifacts || report.LineageEdges != len(batch.Lineage) || report.Aliases != aliases {
		t.Fatalf("the rebuild carried %d artifacts, %d edges and %d aliases; want %d, %d and %d",
			report.Artifacts, report.LineageEdges, report.Aliases, artifacts, len(batch.Lineage), aliases)
	}
	if report.Batches != 3 {
		t.Fatalf("the rebuild committed %d batches; want 3, the artifacts, the lineage and the aliases each as one", report.Batches)
	}
	rebuilt := testcheck.Must(OpenReadOnly(destination))(t)
	defer rebuilt.Close()
	last := batch.Artifacts[artifacts-1].ID
	if parents := testcheck.Must(rebuilt.Parents(ctx, last))(t); len(parents) != artifacts-1 {
		t.Fatalf("the rebuilt store gives the last artifact %d parents; want %d", len(parents), artifacts-1)
	}
	for _, binding := range batch.Aliases {
		if target, found, err := artifact.ResolveAlias(ctx, rebuilt, binding.Name); err != nil || !found || target != binding.Target {
			t.Fatalf("the rebuilt store resolves %s to %s (found %t, %v); want %s", binding.Name, target, found, err, binding.Target)
		}
	}
}
