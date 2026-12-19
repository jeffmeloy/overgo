package pilot

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// MixedReleaseRequest names the original sources and both consumers. Only a named predecessor may be replaced.
type MixedReleaseRequest struct {
	Sources      curation.CandidateSources `json:"sources"`
	Development  artifact.ID               `json:"development"`
	Continuation artifact.ID               `json:"continuation"`
	Greedy       artifact.ID               `json:"greedy"`
	Retrieval    artifact.ID               `json:"retrieval"`
	Rewriter     artifact.ID               `json:"rewriter"`
	Previous     artifact.ID               `json:"previous,omitzero"`
}

// mixedShard contains no held-out conversations or audit prompts. Native cases are reconstructed by digest.
type mixedShard struct {
	Sources       curation.CandidateSources       `json:"sources"`
	Text          dataset.CandidateRelease        `json:"text"`
	Records       map[string][]dataset.Record     `json:"records"`
	Conversations map[string]dataset.Conversation `json:"conversations"`
	Controls      curation.ContextPanel           `json:"development_controls"`
	Slice         artifact.ID                     `json:"slice"`
	Native        artifact.ID                     `json:"native_receipt"`
	Continuation  artifact.ID                     `json:"continuation_evidence"`
	Greedy        artifact.ID                     `json:"greedy_evidence"`
	Retrieval     artifact.ID                     `json:"retrieval_run"`
	Rewriter      artifact.ID                     `json:"rewriter_recipe"`
	Exclusions    []string                        `json:"exclusions"`
}

var mixedContract = artifact.DocumentContract{Kind: artifact.KindDatasetShard, MediaType: artifact.JSONMediaType, Schema: "overgo/composition-cases/v1"}

func (s mixedShard) open() (dataset.CandidateRelease, error) {
	release, err := s.Text.RestoreOpen(s.Controls.Source, s.Records)
	if err != nil {
		return dataset.CandidateRelease{}, err
	}
	if s.Controls.Split != release.Split || s.Controls.Membership != release.Views[dataset.SliceViewDevelopment].Membership {
		return dataset.CandidateRelease{}, errors.New("evaluation: controls outside released development view")
	}
	if _, err := ContextSuite(s.Controls, "retrieval"); err != nil {
		return dataset.CandidateRelease{}, err
	}
	seen := map[string]string{}
	for _, records := range s.Records {
		for _, row := range records {
			if len(s.Conversations[row.ID].Messages) == 0 {
				return dataset.CandidateRelease{}, errors.New("evaluation: missing released conversation")
			}
			seen[row.ID] = row.Group
		}
	}
	if len(seen) != len(s.Conversations) {
		return dataset.CandidateRelease{}, errors.New("evaluation: undeclared conversation")
	}
	for _, c := range s.Controls.Cases {
		role, err := dataset.FamilyView(c.Family)
		if err != nil || role != dataset.SliceViewDevelopment || seen[c.Conversation] != c.Family {
			return dataset.CandidateRelease{}, errors.Join(err, errors.New("evaluation: protected context family"))
		}
	}
	return release, nil
}

// QualifyMixedRelease rebuilds both consumers before emitting the first release alias.
// A dry run does every read and compiles the identical batch without committing it.
func QualifyMixedRelease(ctx context.Context, store *overgodb.Store, roots dataroot.Roots, root string, request MixedReleaseRequest, publish bool) (QualifiedRelease, error) {
	panel, err := request.Sources.Seal(root)
	if err != nil {
		return QualifiedRelease{}, err
	}
	controls, err := panel.DevelopmentControls(request.Development)
	if err != nil {
		return QualifiedRelease{}, err
	}
	frozen, text, images, err := ReleaseGalleries(ctx, store, roots, controls)
	if err != nil {
		return QualifiedRelease{}, err
	}
	d := frozen.Declaration
	control := d.Control
	native, err := artifact.RequireJSON[MOSSReceipt](ctx, store, mossReceiptContract, d.Protocol.NativeReceipt)
	if err != nil {
		return QualifiedRelease{}, err
	}
	moss, err := runrecord.RequireEvaluation(ctx, store, native.Evaluation)
	if err != nil {
		return QualifiedRelease{}, err
	}
	rewriter, err := recipe.RequireDefinition(ctx, store, request.Rewriter)
	if err != nil || rewriter.Task != recipe.TaskInference || rewriter.Model == native.Judge.Model {
		return QualifiedRelease{}, errors.Join(err, errors.New("evaluation: an independent rewriter is required"))
	}
	for _, role := range []struct{ model, recipe artifact.ID }{{control.Model, control.Recipe}, {rewriter.Model, rewriter.ID}} {
		selected, state, err := modelrecipe.ReadModelState(ctx, store, role.model, recipe.TaskInference)
		if err != nil || state.Verification != modelrecipe.StateVerified || selected.Definition.ID != role.recipe {
			return QualifiedRelease{}, errors.Join(err, fmt.Errorf("evaluation: text role %s has active recipe %s, %s (%s)", role.recipe, selected.Definition.ID, state.Verification, state.Reason))
		}
	}
	scored, err := mixedTextProof(ctx, store, controls, control, "continuation", request.Continuation)
	if err != nil {
		return QualifiedRelease{}, err
	}
	generated, err := mixedTextProof(ctx, store, controls, control, "greedy", request.Greedy)
	if err != nil {
		return QualifiedRelease{}, err
	}
	if scored.CodeCommit != generated.CodeCommit || scored.Environment != generated.Environment || scored.ModelDefinition != generated.ModelDefinition {
		return QualifiedRelease{}, errors.New("evaluation: incompatible text consumers")
	}
	report, err := releasedRetrieval(ctx, store, request.Retrieval, controls, d, text, images)
	if err != nil {
		return QualifiedRelease{}, err
	}
	if report.environment != scored.Environment {
		return QualifiedRelease{}, errors.New("evaluation: retrieval environment differs from text")
	}
	shard := mixedShard{
		Sources: request.Sources, Text: panel.CandidateRelease, Controls: controls, Slice: d.ID, Native: d.Protocol.NativeReceipt,
		Continuation: scored.ID, Greedy: generated.ID, Retrieval: request.Retrieval, Rewriter: rewriter.ID,
		Records: map[string][]dataset.Record{}, Conversations: map[string]dataset.Conversation{},
		Exclusions: []string{"images.parquet and part-c.jsonl lack confirmed terms", "No natural matched system contexts. Lookup edits are synthetic development controls with unknown prior exposure.", "No rewritten exports or fluency calibration. The reserved rewriter contributes no scored outputs.", "Local MOSS evaluation only. No model activation or training authorization."},
	}
	for _, role := range []string{dataset.SliceViewFit, dataset.SliceViewDevelopment} {
		m, err := panel.View(role, panel.Views[role].Membership)
		if err != nil {
			return QualifiedRelease{}, err
		}
		shard.Records[role] = m.Records
		for _, row := range m.Records {
			conversation, err := panel.Text(role, m.ID, row.ID)
			if err != nil {
				return QualifiedRelease{}, err
			}
			shard.Conversations[row.ID] = conversation
		}
	}
	proof := dataset.Handoff{Continuation: scored.Run, Greedy: generated.Run, MOSS: moss.Run, Retrieval: request.Retrieval}
	proof, err = shard.publish(ctx, store, proof, request.Previous, publish)
	if err != nil {
		return QualifiedRelease{}, err
	}
	return QualifiedRelease{Handoff: proof, slice: frozen, donor: scored.ModelDefinition, native: native, gallery: report}, nil
}

func (s mixedShard) publish(ctx context.Context, store artifact.Repository, proof dataset.Handoff, previous artifact.ID, publish bool) (dataset.Handoff, error) {
	if s.Native.Kind() != artifact.KindEvidence || s.Continuation.Kind() != artifact.KindEvidence || s.Greedy.Kind() != artifact.KindEvidence || s.Retrieval != proof.Retrieval || s.Continuation == s.Greedy {
		return dataset.Handoff{}, errors.New("evaluation: missing or incompatible consumer evidence")
	}
	if _, err := s.open(); err != nil {
		return dataset.Handoff{}, err
	}
	content, err := artifact.JSONContent(mixedContract, s)
	if err != nil {
		return dataset.Handoff{}, err
	}
	version, err := dataset.NewVersion([]dataset.Asset{{Name: "composition", Artifact: content.Descriptor.ID, Records: uint64(len(s.Conversations))}})
	if err != nil {
		return dataset.Handoff{}, err
	}
	proof.Release = version.ID
	receipt, err := proof.Content()
	if err != nil {
		return dataset.Handoff{}, err
	}
	proof.Receipt = receipt.Descriptor.ID
	current, err := dataset.CurrentHandoff(ctx, store)
	if err != nil {
		return dataset.Handoff{}, err
	}
	var prior dataset.Handoff
	if current != nil {
		prior = *current
	}
	if prior == proof {
		return proof, nil
	}
	if prior.Receipt != previous {
		return dataset.Handoff{}, errors.New("evaluation: stale handoff predecessor")
	}
	key := "evaluation/composition/" + proof.Receipt.String()
	if previous.Valid() {
		key += "/from/" + previous.DigestHex()
	}
	batch, err := dataset.PublicationBatch(key, []dataset.Document{version}, []artifact.AliasBinding{artifact.AliasMove(dataset.MixedReleaseAlias, version.ID, prior.Release)})
	if err != nil {
		return dataset.Handoff{}, err
	}
	batch.Contents = append(batch.Contents, content, receipt)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(content.Descriptor.ID, s.Native, s.Continuation, s.Greedy, s.Retrieval, s.Rewriter)...)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(proof.Receipt, proof.Release, proof.Continuation, proof.Greedy, proof.MOSS, proof.Retrieval)...)
	batch.Aliases = append(batch.Aliases, artifact.AliasMove(dataset.HandoffAlias, proof.Receipt, prior.Receipt))
	if err := batch.Validate(); err != nil {
		return dataset.Handoff{}, err
	}
	if publish {
		if _, err := artifact.Publish(ctx, store, batch); err != nil {
			return dataset.Handoff{}, err
		}
	}
	return proof, nil
}

func releasedShard(ctx context.Context, store artifact.Reader, release artifact.ID) (mixedShard, error) {
	version, found, err := dataset.Load(ctx, store, release)
	if err != nil || !found || version.Type != dataset.TypeVersion || len(version.Assets) != 1 || version.Assets[0].Name != "composition" {
		return mixedShard{}, errors.Join(err, errors.New("evaluation: unknown composition release"))
	}
	return artifact.RequireJSON[mixedShard](ctx, store, mixedContract, version.Assets[0].Artifact)
}

// ReleasedText resolves an open role by immutable release and membership. It never reads a protected payload.
func ReleasedText(ctx context.Context, store artifact.Reader, release artifact.ID, role string, membership artifact.ID) (map[string]dataset.Conversation, error) {
	s, err := releasedShard(ctx, store, release)
	if err != nil {
		return nil, err
	}
	open, err := s.open()
	if err != nil {
		return nil, err
	}
	member, err := open.View(role, membership)
	if err != nil {
		return nil, err
	}
	result := map[string]dataset.Conversation{}
	for _, record := range member.Records {
		result[record.ID] = s.Conversations[record.ID]
	}
	return result, nil
}

// MeasureReleasedMemory applies the original address study to the two open
// memberships of the current release. Only aggregate counts and digests leave it.
func (q QualifiedRelease) MeasureReleasedMemory(ctx context.Context, store artifact.Repository, build string, layout dataset.MemoryLayout) (artifact.Content, error) {
	current, err := dataset.CurrentHandoff(ctx, store)
	if err != nil || current == nil || *current != q.Handoff || build == "" {
		return artifact.Content{}, errors.Join(err, errors.New("evaluation: memory requires the current handoff and build"))
	}
	s, err := releasedShard(ctx, store, current.Release)
	if err != nil {
		return artifact.Content{}, err
	}
	open, err := s.open()
	if err != nil {
		return artifact.Content{}, err
	}
	fit, err := open.View(dataset.SliceViewFit, open.Views[dataset.SliceViewFit].Membership)
	if err != nil {
		return artifact.Content{}, err
	}
	dev, err := open.View(dataset.SliceViewDevelopment, s.Controls.Membership)
	if err != nil {
		return artifact.Content{}, err
	}
	report, err := layout.MeasureSupport(ctx, fit, dev, func(id string) []dataset.ReferenceTurn {
		var turns []dataset.ReferenceTurn
		for _, msg := range s.Conversations[id].Messages {
			turns = append(turns, dataset.ReferenceTurn{Role: msg.Role, Kind: dataset.TurnText, Text: msg.Content})
		}
		return turns
	})
	if err != nil {
		return artifact.Content{}, err
	}
	content, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/released-memory/v2"), struct {
		Handoff     artifact.ID           `json:"handoff"`
		Release     artifact.ID           `json:"release"`
		Source      artifact.ID           `json:"source"`
		Split       artifact.ID           `json:"split"`
		Fit         artifact.ID           `json:"fit"`
		Development artifact.ID           `json:"development"`
		Build       string                `json:"build"`
		Report      *dataset.MemoryReport `json:"report"`
	}{current.Receipt, current.Release, fit.Source, open.Split, fit.ID, dev.ID, build, report})
	if err != nil {
		return artifact.Content{}, err
	}
	id := content.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/released-memory/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, current.Receipt, current.Release)})
	return content, err
}
