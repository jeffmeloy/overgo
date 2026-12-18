package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

var weightPanelContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-weight-panel/v1"}

// DrawWeights reopens the reserved panel for the checked adapter package.
// A nil renderer only reads previous attempts, including failed requests.
func (q QualifiedRelease) DrawWeights(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, panel, pack, estimator artifact.ID, draw pilotRenderer) (PilotDraws, error) {
	trial, err := q.weightTrial(ctx, store, panel, pack, env)
	if err != nil {
		return PilotDraws{}, err
	}
	return trial.draw(ctx, store, q.slice.Declaration.Protocol.NativeReceipt, estimator, build, env, draw)
}

type weightTrial struct {
	weightPanel
	fit   PilotWeight
	probe ProbeResult
	limit time.Duration
}

func (q QualifiedRelease) weightTrial(ctx context.Context, store artifact.Reader, panel, pack artifact.ID, env runrecord.Environment) (weightTrial, error) {
	p, err := artifact.RequireJSON[weightPanel](ctx, store, weightPanelContract, panel)
	if err != nil || p.Package != pack || p.Control != q.native.Panel || p.Base != q.binding.Generator || p.Judge != q.native.Judge ||
		p.Scorecard.Kind() != artifact.KindProfile || p.Build == "" || env.ID != q.native.Environment {
		return weightTrial{}, errors.Join(err, errors.New("evaluation: changed weight panel, package or renderer"))
	}
	fit, probe, err := readWeightPackage(ctx, store, pack, p.Base, p.Control)
	if err != nil || p.Teacher != fit.Teacher || p.Adapter != fit.Package.Adapter || p.Graph != fit.Package.Graph || p.Template != probe.Draws.Witness.Request || p.Judge != probe.Judged.Judge {
		return weightTrial{}, errors.Join(err, errors.New("evaluation: changed weight controls"))
	}
	search, err := artifact.RequireJSON[PilotSearch](ctx, store, searchContract, probe.Search)
	if err != nil || search.Receipt.Valid() || search.Cap <= 0 {
		return weightTrial{}, errors.Join(err, errors.New("evaluation: missing weight budget"))
	}
	return weightTrial{p, fit, probe, search.Cap}, nil
}

func (t weightTrial) draw(ctx context.Context, store artifact.Repository, op, estimator artifact.ID, build string, env runrecord.Environment, draw pilotRenderer) (PilotDraws, error) {
	out, err := t.renderWeights(ctx, store, op, estimator, build, env, t.limit, draw)
	out.Witness = t.probe.Draws.Witness
	return out, err
}

// bindWeightStage commits one package, estimator, device, build and budget
// before the first draw and separately before the first judgment.
func (p weightPanel) bindWeightStage(ctx context.Context, store artifact.Repository, node recipe.NodeID, op, estimator artifact.ID, build string, env runrecord.Environment, limit time.Duration, write bool) (artifact.ID, artifact.ID, error) {
	var zero artifact.ID
	panel, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || build == "" || limit <= 0 || estimator.Kind() != artifact.KindFile || env.ValidateIdentity() != nil ||
		env.Backend == "cuda" && (env.Libraries.Partial() || env.Libraries.CuDNN == 0) {
		return zero, zero, errors.Join(err, errors.New("evaluation: missing weight draw inputs"))
	}
	binding, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-weight-renderer/v1"), struct {
		Panel       artifact.ID   `json:"panel"`
		Estimator   artifact.ID   `json:"estimator"`
		Environment artifact.ID   `json:"environment"`
		Build       string        `json:"build"`
		Cap         time.Duration `json:"cap_ns"`
	}{panel, estimator, env.ID, build, limit})
	if err != nil {
		return zero, zero, err
	}

	stage := runrecord.StageReceipt{Operation: op, Node: node, Attempt: 1, Recipe: p.Base, State: runrecord.StageCompleted,
		Inputs:  []runrecord.StageBinding{{Port: "inputs", Artifacts: []artifact.ID{panel, p.Package, p.Template, env.ID}}},
		Outputs: []runrecord.StageBinding{{Port: "renderer", Artifacts: []artifact.ID{binding.Descriptor.ID}}}}
	saved, found, err := runrecord.ResolveStageReceipt(ctx, store, op, node)
	if err != nil {
		return zero, zero, err
	}
	if found {
		expected, err := runrecord.NewStageReceipt(stage)
		if err != nil || saved.ID != expected.ID {
			return zero, zero, errors.Join(err, errors.New("evaluation: weight trial already bound to another renderer"))
		}
		_, err = artifact.RequireTypedContent(ctx, store, binding.Descriptor.ID)
		return panel, saved.ID, err
	}
	if !write {
		return zero, zero, errors.New("evaluation: no bound weight renderer")
	}
	if err := env.Publish(ctx, store, string(node)); err != nil {
		return zero, zero, err
	}
	saved, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{binding}, nil)
	return panel, saved.ID, err
}

func (p weightPanel) renderWeights(ctx context.Context, store artifact.Repository, op, estimator artifact.ID, build string, env runrecord.Environment, limit time.Duration, draw pilotRenderer) (PilotDraws, error) {
	var out PilotDraws
	n := evaluation.GroupedGainRule().FewestFamilies
	if len(p.Depth) != n || len(p.Retention) != n || len(p.SourceSeeds) != n {
		return out, errors.New("evaluation: incomplete weight groups")
	}
	pairs := slices.Concat(p.Depth, p.Retention)
	items := make([]evaluation.TIFAItem, len(pairs))
	for i, d := range pairs {
		items[i] = d.Item
	}
	depth, keep, seeds, err := weightFamilies(nil, items)
	if err != nil || !reflect.DeepEqual(depth, p.Depth) || !reflect.DeepEqual(keep, p.Retention) || !slices.Equal(seeds, p.SourceSeeds) {
		return out, errors.Join(err, errors.New("evaluation: changed weight groups or seeds"))
	}
	template, err := artifact.RequireTypedContent(ctx, store, p.Template)
	if err != nil {
		return out, err
	}
	fields, err := weightTemplate(template)
	if err != nil {
		return out, err
	}
	panel, stage, err := p.bindWeightStage(ctx, store, "pilot-weight-renderer", op, estimator, build, env, limit, draw != nil)
	if err != nil {
		return out, err
	}
	out.Projection = panel
	var cost pilotCost
	total := n + 2*len(pairs)
	next := func(d DevelopmentDraw, seed uint64, arm string, source PilotDraw) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if cost.Device >= limit {
			return errors.New("evaluation: weight device budget exhausted")
		}
		id, err := artifact.JSONID(artifact.KindEvidence, d)
		if err != nil {
			return err
		}
		fields["prompt"], err = json.Marshal(d.Item.Caption)
		if err != nil {
			return err
		}
		fields["seed"], err = json.Marshal(seed)
		if err != nil {
			return err
		}
		if arm != "native" {
			fields["adapter"], err = json.Marshal(arm)
			if err != nil {
				return err
			}
		}
		parent := p.Package
		if source.Image.Valid() {
			// Record the exact producing run. A perfect copy can have the
			// source PNG's identity without being its own ancestor.
			parent = source.Run
			fields["control"], err = json.Marshal(map[string]artifact.ID{"picture": source.Image})
			if err != nil {
				return err
			}
		} else {
			delete(fields, "control")
		}
		request, err := artifact.JSONContent(artifact.JSONContract(artifact.KindFile, template.Descriptor.Schema), fields)
		if err != nil {
			return err
		}
		reading := PilotDraw{Arm: arm, Case: id, Seed: seed, Request: request.Descriptor.ID}
		binding := drawSource{stage, parent, id, reading.Request, build, env.ID}
		picture := PilotPicture{Request: request.Data, Index: len(out.Draws) + 1, Total: total}
		run, err := reading.attempt(ctx, store, p.Base, binding, request, picture, env, draw)
		if err != nil {
			return err
		}
		out.Draws = append(out.Draws, run)
		return cost.add(run.pilotExpense)
	}
	for i, d := range depth {
		if err := next(d, seeds[i], "native", PilotDraw{}); err != nil {
			return out, err
		}
	}
	// Alternate first position over the complete pair list so neither arm
	// owns the warm prompt in more families. A failed source has no pair.
	for i, d := range pairs {
		var source PilotDraw
		if i < n {
			source = out.Draws[i]
			if !source.Image.Valid() {
				total -= 2
				continue
			}
		}
		arms := [...]string{"moss-control", "compiled"}
		for j := range arms {
			if err := next(d, d.Seed, arms[(i+j)%len(arms)], source); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}
