package pilot

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWeightInputsBindNativeTeacherAndPatch reopens a complete package
// without a panel, a renderer or a solver. A valid ID alone is insufficient.
func TestWeightInputsBindNativeTeacherAndPatch(t *testing.T) {
	t.Parallel()
	type reader interface {
		WeightInputs(context.Context, artifact.Reader, artifact.ID) (PilotWeight, artifact.Content, PilotDraw, error)
	}
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	q := QualifiedRelease{}
	q.binding.Generator = testutil.ArtifactID(t, artifact.KindRecipe, "base")
	q.native.Panel = testutil.ArtifactID(t, artifact.KindProfile, "open")
	q.native.Judge = evaluation.MediaRuntime{Model: testutil.ArtifactID(t, artifact.KindModel, "judge"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "judge"), Projection: testutil.ArtifactID(t, artifact.KindRecipe, "vision")}
	inputs, ok := any(q).(reader)
	if !ok {
		t.Fatal("no way to verify the adapter pair before opening an audit")
	}
	patch := testcheck.Must(weightPatchContract.ContentBytes([]byte("patch")))(t)
	witness := PilotDraw{Arm: "native", Request: testutil.ArtifactID(t, artifact.KindFile, "request"), Image: testutil.ArtifactID(t, artifact.KindOutput, "source"),
		Case: testutil.ArtifactID(t, artifact.KindEvidence, "case"), Run: testutil.ArtifactID(t, artifact.KindRun, "native")}
	search := testutil.ArtifactID(t, artifact.KindEvidence, "search")
	probe := testcheck.Must(artifact.JSONContent(probeResultContract, ProbeResult{Panel: q.native.Panel, Search: search,
		Draws: PilotDraws{Projection: search, Witness: witness}, Judged: PilotJudgments{Projection: search, Judge: q.native.Judge}}))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "weight/input", Contents: []artifact.Content{patch, probe}}))(t)
	fit := PilotWeight{Base: q.binding.Generator, Probe: probe.Descriptor.ID, Teacher: testutil.ArtifactID(t, artifact.KindFile, "teacher"), Site: "projection", TeacherRank: 2, Rank: 1, Patch: patch.Descriptor.ID, Bytes: len(patch.Data),
		Input: testutil.ArtifactID(t, artifact.KindEvidence, "input"), Capture: testutil.ArtifactID(t, artifact.KindEvidence, "capture")}
	pkg := WeightPackage{Adapter: testutil.ArtifactID(t, artifact.KindFile, "candidate"), Unchanged: 1, Graph: testutil.ArtifactID(t, artifact.KindProfile, "graph"), Channels: 2, Build: planTestCommit, Environment: testutil.ArtifactID(t, artifact.KindEvidence, "env")}
	save := func(f PilotWeight, p WeightPackage) artifact.ID {
		record := testcheck.Must(artifact.JSONContent(pilotWeightContract, f))(t)
		p.Fit = record.Descriptor.ID
		part := testcheck.Must(artifact.JSONContent(weightPackageContract, p))(t)
		id := part.Descriptor.ID
		testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "weight/" + id.DigestHex(), Contents: []artifact.Content{record, part}}))(t)
		return id
	}
	id := save(fit, pkg)
	got, data, draw, err := inputs.WeightInputs(ctx, store, id)
	if err != nil || got.Package == nil || got.Package.Receipt != id || got.Receipt != got.Package.Fit || got.Teacher != fit.Teacher || !slices.Equal(data.Data, patch.Data) || draw != witness {
		t.Fatal("lost a bound weight input", got, draw, err)
	}
	for _, edit := range []func(*PilotWeight, *WeightPackage){
		func(f *PilotWeight, p *WeightPackage) { f.Base = testutil.ArtifactID(t, artifact.KindRecipe, "other") },
		func(f *PilotWeight, p *WeightPackage) { f.Rank = f.TeacherRank },
		func(f *PilotWeight, p *WeightPackage) { f.Bytes++ },
		func(f *PilotWeight, p *WeightPackage) { f.Patch = testutil.ArtifactID(t, artifact.KindFile, "missing") },
		func(f *PilotWeight, p *WeightPackage) { p.Adapter = f.Teacher },
		func(f *PilotWeight, p *WeightPackage) { p.Adapter = f.Patch },
		func(f *PilotWeight, p *WeightPackage) { p.Graph = f.Patch },
		func(f *PilotWeight, p *WeightPackage) { p.Unchanged = 0 },
	} {
		f, p := fit, pkg
		edit(&f, &p)
		if _, _, _, err := inputs.WeightInputs(ctx, store, save(f, p)); err == nil {
			t.Fatal("accepted incompatible package", f, p)
		}
	}
}

// TestWeightPanelReservesFreshFamiliesBeforeDrawing checks the order of the
// two panels, shared depth prompts and separate source noise.
func TestWeightPanelReservesFreshFamiliesBeforeDrawing(t *testing.T) {
	t.Parallel()
	type trial interface {
		weightDraws([]evaluation.TIFAItem) ([]DevelopmentDraw, []DevelopmentDraw, []uint64, error)
	}
	n := evaluation.GroupedGainRule().FewestFamilies
	items := make([]evaluation.TIFAItem, 2*n+1)
	for i := range items {
		id := fmt.Sprintf("caption_%d", i)
		items[i] = evaluation.TIFAItem{ID: id, Caption: "fresh " + id, Questions: []evaluation.TIFAQuestion{{Question: "visible?", Choices: []string{"yes", "no"}, Answer: "yes"}}}
	}
	sample := TIFASample{Items: items[:1], Cases: 1, Eligible: len(items)}
	plan, ok := any(sample).(trial)
	if !ok {
		t.Fatal("the held-out sample reserves no independent depth and retention families")
	}
	fresh := items[1:]
	depth, retained, sources, err := plan.weightDraws(fresh)
	if err != nil || len(depth) != n || len(retained) != n || len(sources) != n {
		t.Fatal("wrong family allocation", err)
	}
	seen := map[uint64]bool{}
	for i, draw := range slices.Concat(depth, retained) {
		if !reflect.DeepEqual(draw.Item, fresh[i]) || draw.Family != fresh[i].ID || seen[draw.Seed] {
			t.Fatal("changed order, family, question or repeated noise", i)
		}
		seen[draw.Seed] = true
	}
	for _, seed := range sources {
		if seen[seed] {
			t.Fatal("a depth source reused trial noise")
		}
		seen[seed] = true
	}
	d, r, s, err := plan.weightDraws(fresh)
	if err != nil || !reflect.DeepEqual(d, depth) || !reflect.DeepEqual(r, retained) || !slices.Equal(s, sources) {
		t.Fatal("changed replay", err)
	}
	if _, _, _, err := plan.weightDraws(fresh[1:]); err == nil {
		t.Fatal("allowed an incomplete trial")
	}
	for _, replacement := range []evaluation.TIFAItem{items[0], fresh[0], {ID: "alias", Caption: items[0].Caption, Questions: items[0].Questions}, {}} {
		bad := slices.Clone(fresh)
		bad[n] = replacement
		if _, _, _, err := plan.weightDraws(bad); err == nil {
			t.Fatal("allowed reused or absent family", replacement.ID)
		}
	}
}
