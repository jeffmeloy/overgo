package pilot

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

const comparisonNode = "pilot-comparison"

var comparisonBuild = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-comparison-build/v1"}

// comparisonData binds the sole comparison to the original native receipt
// before requesting a capture. A different search, build or device cannot
// spend those same families again.
func (c *PilotComparison) comparisonData(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, donor, native captureEncoder, write bool) (pilotData, error) {
	var data pilotData
	q := c.release
	d := q.slice.Declaration
	if !c.Input.Valid() || !c.witness.Run.Valid() || build == "" || env.ID != q.native.Environment || env.ValidateIdentity() != nil || len(c.input.Pairs) == 0 || len(c.pool.Pool) == 0 {
		return data, errors.New("evaluation: incomplete comparison or changed renderer")
	}
	binding, err := artifact.JSONContent(comparisonBuild, struct {
		Profile     artifact.ID `json:"profile"`
		Build       string      `json:"build"`
		Environment artifact.ID `json:"environment"`
	}{c.Input, build, env.ID})
	if err != nil {
		return data, err
	}
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, d.Protocol.NativeReceipt, comparisonNode)
	if err != nil {
		return data, err
	}
	inputs := []runrecord.StageBinding{{Port: "comparison", Artifacts: []artifact.ID{c.Input, c.Search, binding.Descriptor.ID, env.ID}}}
	if found {
		if stage.Node != comparisonNode || stage.Operation != d.Protocol.NativeReceipt || stage.Recipe != d.Native.Recipe || !reflect.DeepEqual(stage.Inputs, inputs) || stage.State != runrecord.StageCompleted && stage.State != runrecord.StageRunning {
			return data, errors.New("evaluation: comparison already bound to different inputs")
		}
	} else {
		if !write {
			return data, errors.New("evaluation: no comparison captures")
		}
		stage = runrecord.StageReceipt{Node: comparisonNode, Operation: d.Protocol.NativeReceipt, Recipe: d.Native.Recipe, Attempt: 1, State: runrecord.StageRunning, Inputs: inputs}
		if _, err := runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{binding}, nil); err != nil {
			return data, err
		}
	}
	if stage.State == runrecord.StageCompleted || !write {
		donor, native = nil, nil
	}
	data.requests = pilotRequests{Baseline: q.baseline, Negative: c.input.Negative, Development: c.input.Pairs}
	data.report = c.pool
	var captured []artifact.ID
	for _, side := range []struct {
		recipe artifact.ID
		width  int
		encode captureEncoder
		out    *captureRows
	}{{d.Control.Recipe, q.donorWidth, donor, &data.donor}, {d.Native.Recipe, q.nativeWidth, native, &data.native}} {
		isDonor := side.out == &data.donor
		if isDonor && len(c.pool.Pool) == 1 {
			continue
		}
		source := captureSource{Requests: c.Input, Recipe: side.recipe, Kernels: d.Kernels, Environment: env.ID, Build: build, Width: side.width, Comparison: true}
		seq, fit := data.requests.sequences(isDonor)
		cost, err := source.capture(ctx, store, env, seq, fit, side.encode)
		if err != nil {
			return data, err
		}
		_, rows, err := source.readStage(ctx, store, cost.Stage, seq, fit)
		if err != nil {
			return data, err
		}
		*side.out = rows
		cost.Reused = false
		data.report.Captures = append(data.report.Captures, cost)
		captured = append(captured, cost.Stage)
	}
	if stage.State == runrecord.StageCompleted {
		if len(stage.Outputs) != 1 || stage.Outputs[0].Port != "captures" || !slices.Equal(stage.Outputs[0].Artifacts, captured) {
			return data, errors.New("evaluation: comparison captures changed")
		}
	} else {
		if !write {
			return data, errors.New("evaluation: incomplete comparison captures")
		}
		stage.State = runrecord.StageCompleted
		stage.Outputs = []runrecord.StageBinding{{Port: "captures", Artifacts: captured}}
		stage, err = runrecord.PublishStageReceipt(ctx, store, stage, nil, nil)
		if err != nil {
			return data, err
		}
	}
	data.stage = stage.ID
	return data, nil
}

func (c *PilotComparison) comparisonPanel(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, check projectionCheck, donor, native captureEncoder, write bool) (drawPanel, []drawRequest, error) {
	var panel drawPanel
	data, err := c.comparisonData(ctx, store, build, env, donor, native, write)
	if err != nil {
		return panel, nil, err
	}
	q := c.release
	q.requests = c.Input
	before, ok, err := processmeasure.ReadUse()
	if err != nil || !ok {
		return panel, nil, errors.Join(err, errors.New("evaluation: missing comparison CPU reading"))
	}
	start := time.Now()
	// Bind preparation to the capture process, including its decoder libraries.
	source := projectionSource{data.stage, build, env.ID}
	input, err := artifact.JSONContent(projectionInput, source)
	if err != nil {
		return panel, nil, err
	}
	report, err := q.projectPanel(ctx, store, data, source, input, check, start, before, write)
	if err != nil {
		return panel, nil, err
	}
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, report.Input, projectionNode)
	if err != nil || !found {
		return panel, nil, errors.Join(err, errors.New("evaluation: missing comparison stage"))
	}
	panel, err = q.loadPanel(ctx, store, data, source, report.Input, stage, check)
	if err != nil {
		return panel, nil, err
	}
	panel.held = c.witness
	template, err := artifact.RequireTypedContent(ctx, store, c.input.Template)
	if err != nil {
		return panel, nil, err
	}
	var requests []drawRequest
	for i, raw := range c.input.Requests {
		content, err := artifact.JSONContract(artifact.KindFile, template.Descriptor.Schema).ContentBytes(raw)
		if err != nil {
			return panel, nil, err
		}
		requests = append(requests, drawRequest{search: content, searchSeed: c.input.Draws[i].Seed})
	}
	return panel, requests, nil
}

// Draw renders the frozen choices once, reusing the verified parity witness.
func (c *PilotComparison) Draw(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, check projectionCheck, donor, native captureEncoder, draw pilotRenderer) (PilotDraws, error) {
	p, requests, err := c.comparisonPanel(ctx, store, build, env, check, donor, native, true)
	if err != nil {
		return PilotDraws{}, err
	}
	return p.render(ctx, store, build, env, requests, draw)
}

// ComparisonResult keeps the fresh panel separate from the one-pass search cap.
type ComparisonResult struct {
	Receipt    artifact.ID              `json:"receipt,omitzero"`
	Search     PilotSearch              `json:"search"`
	Draws      PilotDraws               `json:"draws"`
	Judged     PilotJudgments           `json:"judged"`
	Comparison pilotCost                `json:"comparison_cost"`
	Fixed      PilotReading             `json:"fixed"`
	Combined   PilotReading             `json:"combined"`
	Joint      evaluation.PresetVerdict `json:"combined_against_fixed"`
	Protected  evaluation.PresetVerdict `json:"protected_joint"`
	Swaps      evaluation.PresetVerdict `json:"swap_spatial"`
	Saved      time.Duration            `json:"search_device_difference_ns"`
	Decision   string                   `json:"decision"`
}

var comparisonResultContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-comparison-result/v1"}

// ReplayComparison rebuilds the choices, panel, questions and charges behind
// a stored verdict. Neither a missing answer nor a missing draw may run here.
func (q QualifiedRelease) ReplayComparison(ctx context.Context, store artifact.Repository, roots dataroot.Roots, receipt artifact.ID, replay pilotReplay, check projectionCheck, native, donor pilotEncoder) (ComparisonResult, error) {
	var zero ComparisonResult
	claim, err := artifact.RequireJSON[ComparisonResult](ctx, store, comparisonResultContract, receipt)
	if err != nil || claim.Receipt.Valid() || claim.Draws.Projection.Kind() != artifact.KindProfile || len(claim.Draws.Draws) == 0 || claim.Judged.Judge != q.native.Judge {
		return zero, errors.Join(err, errors.New("evaluation: invalid comparison receipt"))
	}
	panel, err := q.PreparePilotComparison(ctx, store, roots, "", claim.Draws.Projection, replay, check, native, donor)
	if err != nil {
		return zero, err
	}
	// The original development judge supplies the answerer's definition.
	// Only the comparison build replaces the development build.
	run, err := runrecord.RequireExactRun(ctx, store, claim.Draws.Draws[0].Run)
	if err != nil {
		return zero, err
	}
	campaign, err := panel.development.replayCampaign(ctx, store, replay(claim.Draws, q.native.Judge), q.native.Judge, run.CodeCommit)
	if err != nil {
		return zero, err
	}
	result, err := panel.Judge(ctx, campaign, claim.Draws, check, nil)
	if err != nil || result.Receipt != receipt {
		return zero, errors.Join(err, errors.New("evaluation: comparison replay differs from stored result"))
	}
	return result, nil
}

// Judge rechecks the exact comparison before taking a judge turn. An
// already spent comparison can only replay that same instrument and build.
func (c *PilotComparison) Judge(ctx context.Context, campaign *evaluation.Campaign, drawn PilotDraws, check projectionCheck, meter judgeMeter) (ComparisonResult, error) {
	var result ComparisonResult
	q := c.release
	store := campaign.Repository()
	if drawn.Projection != c.Input || len(drawn.Draws) == 0 || drawn.Witness != c.witness {
		return result, errors.New("evaluation: wrong comparison panel")
	}
	env, err := runrecord.RequireEnvironment(ctx, store, q.native.Environment)
	if err != nil {
		return result, err
	}
	p, requests, err := c.comparisonPanel(ctx, store, campaign.Authorities().CodeCommit, env, check, nil, nil, false)
	if err != nil {
		return result, err
	}
	if err := p.confirmDraws(ctx, store, requests, drawn); err != nil {
		return result, err
	}
	baseline, err := q.nativeJudgePlan(ctx, store)
	if err != nil {
		return result, err
	}
	judged, err := p.judgeArms(ctx, campaign, drawn, MOSSDevelopment{Draws: c.input.Draws}, baseline.Bindings(), PilotJudgments{Projection: c.Input, Judge: q.native.Judge}, meter)
	if err != nil {
		return result, err
	}
	cost, err := p.preparation(ctx, store)
	if err != nil {
		return result, err
	}
	result, err = c.result(drawn, judged, cost)
	if err != nil {
		return result, err
	}
	content, err := artifact.JSONContent(comparisonResultContract, result)
	if err != nil {
		return result, err
	}
	result.Receipt = content.Descriptor.ID
	if meter == nil {
		return result, nil
	}
	err = publishPanelResult(ctx, store, "pilot-comparison-result", content, drawn, judged, c.Input, c.Search, p.stage)
	return result, err
}

func publishPanelResult(ctx context.Context, store artifact.Repository, name string, content artifact.Content, drawn PilotDraws, judged PilotJudgments, parents ...artifact.ID) error {
	id := content.Descriptor.ID
	for _, d := range drawn.Draws {
		parents = append(parents, d.Run)
	}
	for _, r := range judged.Arms {
		if r.Report.Valid() {
			parents = append(parents, r.Plan, r.Report)
		}
	}
	_, err := artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/" + name + "/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, evaluation.UniqueArtifactIDs(parents)...)})
	return err
}

func (c *PilotComparison) result(drawn PilotDraws, judged PilotJudgments, cost pilotCost) (ComparisonResult, error) {
	out := ComparisonResult{Search: c.search, Draws: drawn, Judged: judged, Decision: "keep fixed"}
	paid := pilotCharges{}
	cases := c.release.slice.Cases(composition.ComparisonView)
	rows := drawn.Draws
	if drawn.Projection != c.Input || judged.Projection != c.Input || len(judged.Arms) != len(c.input.Arms) || len(rows) != len(judged.Arms)*len(cases) || len(c.input.Draws) != len(cases) {
		return out, errors.New("evaluation: mismatched comparison panels")
	}
	for i, r := range judged.Arms {
		if r.Arm != c.input.Arms[i] {
			return out, errors.New("evaluation: changed comparison order")
		}
		if err := paid.panel(&cost, cases, &rows, r); err != nil {
			return out, err
		}
		for j, v := range r.Cases {
			if v.Family != c.input.Draws[j].Family {
				return out, errors.New("evaluation: changed comparison family")
			}
		}
		if r.Arm == c.search.Fixed.Arm {
			out.Fixed = r
		}
		if r.Arm == c.search.Combined.Arm {
			out.Combined = r
		}
	}
	if out.Fixed.Arm == "" || out.Combined.Arm == "" || len(cases) == 0 || c.search.Combined.Device > c.search.Cap || c.search.Fixed.Device != c.search.Cap {
		return out, errors.New("evaluation: missing comparison choice or invalid budget")
	}
	out.Comparison = cost
	out.Saved = c.search.Fixed.Device - c.search.Combined.Device
	var err error
	a, b := out.Fixed, out.Combined
	out.Joint, err = pairedPilotVerdict(cases, a, b, "joint")
	if err != nil {
		return out, err
	}
	out.Protected, err = pairedPilotVerdict(cases, a, b, "protected")
	if err != nil {
		return out, err
	}
	out.Swaps, err = pairedPilotVerdict(cases, a, b, "swaps")
	if err != nil {
		return out, err
	}
	// Exact reuse is equality. An inconclusive difference between
	// distinct arms does not establish that the cheaper one matched.
	if out.Saved > 0 && a.Failed == 0 && b.Failed == 0 && out.Protected.Admitted && out.Swaps.Admitted &&
		b.Photo >= a.Photo && b.Spatial >= a.Spatial && (a.Arm == b.Arm || out.Joint.Gained()) {
		out.Decision = "earlier stop matched or exceeded fixed quality on this panel"
	}
	return out, nil
}
