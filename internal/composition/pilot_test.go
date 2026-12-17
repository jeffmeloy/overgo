package composition

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotsBindQualifiedHandoffAndNativeMOSSBaseline checks replay against a fixed pilot identity.
func TestPilotsBindQualifiedHandoffAndNativeMOSSBaseline(t *testing.T) {
	t.Parallel()
	id := func(k artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, k, label) }
	h := dataset.Handoff{Release: id(artifact.KindDataset, "mixed"), Retrieval: id(artifact.KindRun, "retrieval"), Continuation: id(artifact.KindRun, "continuation"), Greedy: id(artifact.KindRun, "greedy"), MOSS: id(artifact.KindRun, "native")}
	h.Receipt = testcheck.Must(h.Content())(t).Descriptor.ID
	p := PilotBaseline{Handoff: h.Receipt, Slice: id(artifact.KindProfile, "protocol"), Kernels: id(artifact.KindFile, "manifest"), Native: id(artifact.KindEvidence, "judged"), Generator: id(artifact.KindRecipe, "generator"), Donor: id(artifact.KindRecipe, "donor"), DonorPolicy: id(artifact.KindProfile, "execution"), Source: id(artifact.KindProfile, "source"), Target: id(artifact.KindProfile, "target"), Site: modelrecipe.ConditioningSite{Name: "proj.weight", Inputs: 3, Outputs: 2, Weight: id(artifact.KindTensorSet, "matrix")}}
	first := testcheck.Must(p.Freeze(h.Receipt, artifact.ID{}))(t).Descriptor.ID
	testcheck.Must(p.Freeze(h.Receipt, first))(t)
	if _, err := p.Freeze(artifact.ID{}, artifact.ID{}); err == nil {
		t.Fatal("unpublished handoff")
	}
	for _, field := range []*artifact.ID{&h.Release, &h.MOSS, &h.Greedy, &h.Retrieval, &h.Continuation} {
		old := *field
		*field = id(old.Kind(), "replaced")
		changed := testcheck.Must(h.Content())(t).Descriptor.ID
		if _, err := p.Freeze(changed, artifact.ID{}); err == nil {
			t.Fatal("foreign handoff")
		}
		*field = old
	}
	for _, field := range []*artifact.ID{&p.Slice, &p.Kernels, &p.Native, &p.Generator, &p.Donor, &p.DonorPolicy, &p.Source, &p.Target, &p.Site.Weight} {
		old := *field
		*field = artifact.ID{}
		if _, err := p.Freeze(h.Receipt, artifact.ID{}); err == nil {
			t.Fatalf("missing %s", old)
		}
		*field = id(old.Kind(), "new")
		if _, err := p.Freeze(h.Receipt, first); err == nil {
			t.Fatalf("stale %s", old)
		}
		*field = old
	}
	p.Site.Name = "other.weight"
	if _, err := p.Freeze(h.Receipt, first); err == nil {
		t.Fatal("changed edit site")
	}
}
