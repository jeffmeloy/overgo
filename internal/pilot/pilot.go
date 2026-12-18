// Package pilot runs controlled studies using the shared evaluation protocols.
package pilot

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// QualifiedRelease retains the exact declaration checked by both consumers without reopening any cases.
type QualifiedRelease struct {
	gallery                 qualifiedRetrieval
	Handoff                 dataset.Handoff
	slice                   ControlSlice
	donor                   artifact.ID
	native                  MOSSReceipt
	binding                 composition.PilotBaseline
	baseline                artifact.ID
	requests                artifact.ID
	donorWidth, nativeWidth int
}

// BindPilots freezes the local text donor and generator against the verified release.
// Neither the binding nor a successful replay permits training or activation.
func (q *QualifiedRelease) BindPilots(ctx context.Context, store *overgodb.Store, local recipe.Definition, site modelrecipe.ConditioningSite, tokens uint64, prior artifact.ID) (artifact.ID, error) {
	q.baseline, q.requests = artifact.ID{}, artifact.ID{}
	d := q.slice.Declaration
	slice, err := controlSliceCodec().Content(d)
	if err != nil {
		return artifact.ID{}, err
	}
	generator, err := recipe.RequireDefinition(ctx, store, d.Native.Recipe)
	if err != nil {
		return artifact.ID{}, err
	}
	same, err := local.SameComputation(generator)
	if err != nil || !same || generator.Model != d.Native.Model {
		return artifact.ID{}, errors.Join(err, errors.New("evaluation: local generator differs from the native baseline"))
	}
	donor, err := recipe.RequireDefinition(ctx, store, d.Control.Recipe)
	if err != nil {
		return artifact.ID{}, err
	}
	for _, r := range []recipe.Definition{donor, generator} {
		if c := modelrecipe.ValidateStoredCandidateRecipe(ctx, store, r); !c.Runnable {
			return artifact.ID{}, fmt.Errorf("evaluation: incomplete local recipe %s: %v", r.ID, c.Refusals)
		}
	}
	policy, err := modelrecipe.ResolveRuntimePolicy(ctx, store, donor)
	if err != nil {
		return artifact.ID{}, err
	}
	resolved, err := modelrecipe.ResolveModelDefinition(ctx, store, q.donor)
	if err != nil || resolved.Document.Model != d.Control.Model || donor.Model != d.Control.Model {
		return artifact.ID{}, errors.Join(err, errors.New("evaluation: incompatible donor"))
	}
	// The renderer and judge load different libraries. The native receipt
	// binds the renderer, and the evaluation plan binds the judge.
	evidence, err := evaluation.RequireEvaluationEvidence(ctx, store, q.native.Evidence)
	if err != nil {
		return artifact.ID{}, err
	}
	if evidence.Run != q.Handoff.MOSS || evidence.Evaluation != d.Protocol.NativeDevelopment || evidence.Recipe != generator.ID || evidence.CodeCommit != q.native.Build {
		return artifact.ID{}, errors.New("evaluation: stale native run or build")
	}
	if err := modelrecipe.RequireModelDefinitionBinding(ctx, store, evidence.ModelDefinition, generator.Model, generator.ID); err != nil {
		return artifact.ID{}, err
	}
	source, err := modelrecipe.ConditioningContract(donor, q.donor, uint64(resolved.Spec.EmbeddingLength), tokens)
	if err != nil {
		return artifact.ID{}, err
	}
	target, err := modelrecipe.ConditioningContract(generator, evidence.ModelDefinition, site.Inputs, tokens)
	if err != nil {
		return artifact.ID{}, err
	}
	if err := site.Admit(donor, generator, source, target); err != nil {
		return artifact.ID{}, err
	}
	p := composition.PilotBaseline{Handoff: q.Handoff.Receipt, Slice: d.ID, Kernels: d.Kernels, Native: d.Protocol.NativeReceipt, Generator: generator.ID, Donor: donor.ID, DonorPolicy: policy.ID, Source: source.ID, Target: target.ID, Site: site}
	current, err := dataset.CurrentHandoff(ctx, store)
	if err != nil {
		return artifact.ID{}, err
	}
	if current == nil || *current != q.Handoff {
		return artifact.ID{}, errors.New("evaluation: stale or unpublished handoff")
	}
	content, err := p.Freeze(current.Receipt, prior)
	if err != nil {
		return artifact.ID{}, err
	}
	id := content.Descriptor.ID
	sourceDoc, err := source.Content()
	if err != nil {
		return artifact.ID{}, err
	}
	targetDoc, err := target.Content()
	if err != nil {
		return artifact.ID{}, err
	}
	batch := artifact.Batch{Key: "evaluation/conditioning/" + id.String(), Contents: []artifact.Content{slice, sourceDoc, targetDoc, content}}
	batch.Lineage = append(source.Lineage(), target.Lineage()...)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(d.ID, p.Native, p.Generator, p.Donor)...)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(id, p.Handoff, p.Slice, p.Source, p.Target)...)
	_, err = artifact.Publish(ctx, store, batch)
	if err == nil {
		q.baseline, q.binding = id, p
		q.donorWidth, q.nativeWidth = int(resolved.Spec.EmbeddingLength), int(site.Inputs)
	}
	return id, err
}
