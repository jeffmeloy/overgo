package composition

import (
	"encoding/json"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func pilotBinding(t *testing.T) (PilotBaseline, dataset.Handoff) {
	t.Helper()
	id := func(k artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, k, label) }
	h := dataset.Handoff{Release: id(artifact.KindDataset, "mixed"), Retrieval: id(artifact.KindRun, "retrieval"), Continuation: id(artifact.KindRun, "continuation"), Greedy: id(artifact.KindRun, "greedy"), MOSS: id(artifact.KindRun, "native")}
	h.Receipt = testcheck.Must(h.Content())(t).Descriptor.ID
	p := PilotBaseline{Handoff: h.Receipt, Slice: id(artifact.KindProfile, "protocol"), Kernels: id(artifact.KindFile, "manifest"), Native: id(artifact.KindEvidence, "judged"), Generator: id(artifact.KindRecipe, "generator"), Donor: id(artifact.KindRecipe, "donor"), DonorPolicy: id(artifact.KindProfile, "execution"), Source: id(artifact.KindProfile, "source"), Target: id(artifact.KindProfile, "target"), Site: modelrecipe.ConditioningSite{Name: "proj.weight", Inputs: 3, Outputs: 2, Weight: id(artifact.KindTensorSet, "matrix")}}
	return p, h
}

// TestPilotsBindQualifiedHandoffAndNativeMOSSBaseline checks replay against a fixed pilot identity.
func TestPilotsBindQualifiedHandoffAndNativeMOSSBaseline(t *testing.T) {
	t.Parallel()
	p, h := pilotBinding(t)
	id := func(k artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, k, label) }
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

// TestFoldedBridgeSealsRepresentationFallbackAndCost keeps a rejected bridge off the audit and serving paths.
func TestFoldedBridgeSealsRepresentationFallbackAndCost(t *testing.T) {
	t.Parallel()
	p, h := pilotBinding(t)
	type sealer interface {
		SealFallback(current, baseline, search, pass artifact.ID, limit, used time.Duration, fitness []CompositeFitnessVerdict) (artifact.Content, error)
	}
	seal, ok := any(p).(sealer)
	if !ok {
		t.Fatal("no costed native fallback for an unsuccessful development pass")
	}
	baseline := testcheck.Must(p.Freeze(h.Receipt, artifact.ID{}))(t).Descriptor.ID
	search := testutil.ArtifactID(t, artifact.KindEvidence, "search")
	pass := testutil.ArtifactID(t, artifact.KindEvidence, "pass")
	v := CompositeFitnessVerdict{Evaluation: pass, Composite: testutil.ArtifactID(t, artifact.KindModel, "candidate"), Regressed: []string{"spatial"}}
	freeze := func(used time.Duration, results ...CompositeFitnessVerdict) (artifact.Content, error) {
		return seal.SealFallback(h.Receipt, baseline, search, pass, time.Second, used, results)
	}
	got := testcheck.Must(freeze(time.Second, v))(t)
	again := testcheck.Must(freeze(time.Second, v))(t)
	var body struct {
		Representation string        `json:"representation"`
		Fallback       artifact.ID   `json:"fallback"`
		Search         artifact.ID   `json:"search"`
		Limit          time.Duration `json:"limit_ns"`
		Used           time.Duration `json:"used_ns"`
	}
	testcheck.NoError(t, json.Unmarshal(got.Data, &body))
	if got.Descriptor.ID != again.Descriptor.ID || body.Representation != "native" || body.Fallback != p.Generator || body.Search != search || body.Limit != time.Second || body.Used != time.Second {
		t.Fatal("changed representation, native fallback or cap", body)
	}
	for _, used := range []time.Duration{0, time.Second - 1, time.Second + 1} {
		if _, err := freeze(used, v); err == nil {
			t.Fatal("accepted incomplete or over-budget pass")
		}
	}
	winner := v
	winner.Fit, winner.Improved, winner.Regressed = true, []string{"joint"}, nil
	foreign := v
	foreign.Evaluation = search
	for _, results := range [][]CompositeFitnessVerdict{nil, {v, v}, {winner}, {foreign}} {
		if _, err := freeze(time.Second, results...); err == nil {
			t.Fatal("accepted absent, duplicate, winning or foreign evidence", results)
		}
	}
	h.Receipt = search
	if _, err := freeze(time.Second, v); err == nil {
		t.Fatal("changed qualified release")
	}
}
