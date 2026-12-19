package pilot

import (
	"cmp"
	"context"
	"errors"
	"math"
	"reflect"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/runrecord"
)

// pilotPass retains all development attempts, including diagnostic arms and
// failed witnesses. Both searches use this same pass and pay for the full fit.
type pilotPass struct {
	Draws  PilotDraws     `json:"draws"`
	Judged PilotJudgments `json:"judged"`
	Setup  pilotCost      `json:"setup"`
}

type pilotCost struct {
	Wall     time.Duration `json:"summed_wall_ns"`
	CPU      time.Duration `json:"cpu_ns"`
	Device   time.Duration `json:"device_ns"`
	Peak     uint64        `json:"peak_upper_bytes"`
	Failures int           `json:"failures"`
}

func (c *pilotCost) add(e pilotExpense) error {
	if e.Wall <= 0 || e.CPU < 0 || e.Device < 0 || e.Device > e.Wall || e.Wall > math.MaxInt64-c.Wall || e.CPU > math.MaxInt64-c.CPU {
		return errors.New("evaluation: invalid or overflowing search charge")
	}
	c.Wall += e.Wall
	c.CPU += e.CPU
	c.Device += e.Device
	c.Peak = max(c.Peak, e.Peak)
	if e.Failure != "" {
		c.Failures++
	}
	return nil
}

type pilotChoice struct {
	Arm     string `json:"arm"`
	Through int    `json:"through_arm"`
	Joint   int    `json:"joint"`
	pilotCost
}

type pilotScreen struct {
	Arm       string                   `json:"arm"`
	Protected evaluation.PresetVerdict `json:"protected_joint"`
	Swaps     evaluation.PresetVerdict `json:"swap_spatial"`
}

// PilotSearch freezes two choices from development alone. The first hit of
// the full pass target is retrospective. Only the comparison can judge it.
type PilotSearch struct {
	Receipt  artifact.ID                           `json:"receipt,omitzero"`
	Build    string                                `json:"build"`
	Pass     artifact.ID                           `json:"pass"`
	Slice    artifact.ID                           `json:"slice"`
	Cap      time.Duration                         `json:"cap_ns"`
	Fixed    pilotChoice                           `json:"fixed"`
	Combined pilotChoice                           `json:"combined"`
	Screens  []pilotScreen                         `json:"retention"`
	Fitness  []composition.CompositeFitnessVerdict `json:"fitness"`
}

var (
	passContract   = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-development-pass/v1"}
	searchContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-search/v1"}
)

// SearchPilots recompiles the original judge plan in replay-only mode. A
// missing stage refuses the search before any model can be loaded.
func (q QualifiedRelease) SearchPilots(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, replay evaluation.Runtime, drawn PilotDraws, claimed PilotJudgments, check projectionCheck) (PilotSearch, error) {
	p, err := q.openDraws(ctx, store, drawn.Projection, check)
	if err != nil {
		return PilotSearch{}, err
	}
	return q.frozenSearch(ctx, store, roots, build, replay, drawn, claimed, p, artifact.ID{})
}

func (q QualifiedRelease) frozenSearch(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, replay evaluation.Runtime, drawn PilotDraws, claimed PilotJudgments, p drawPanel, expected artifact.ID) (PilotSearch, error) {
	var out PilotSearch
	if build == "" || drawn.Projection != claimed.Projection {
		return out, errors.New("evaluation: changed pilot judge or projection")
	}
	campaign, err := claimed.replayCampaign(ctx, store, replay, q.native.Judge, "")
	if err != nil {
		return out, err
	}
	judged, err := q.judgePanel(ctx, roots, campaign, drawn, p, nil)
	if err != nil || !reflect.DeepEqual(judged, claimed) {
		return out, errors.Join(err, errors.New("evaluation: recorded pilot judgments changed"))
	}
	setup, err := p.preparation(ctx, store)
	if err != nil {
		return out, err
	}
	pass, err := artifact.JSONContent(passContract, pilotPass{drawn, judged, setup})
	if err != nil {
		return out, err
	}
	out, err = q.slice.choosePilots(pass.Descriptor.ID, setup, p.pool.Pool, drawn, judged)
	if err != nil {
		return out, err
	}
	out.Build = build
	frozen, err := artifact.JSONContent(searchContract, out)
	if err != nil {
		return out, err
	}
	out.Receipt = frozen.Descriptor.ID
	if expected.Valid() {
		if expected != out.Receipt {
			return PilotSearch{}, errors.New("evaluation: changed frozen search choices or charges")
		}
		return out, nil
	}
	parents := []artifact.ID{q.baseline, p.stage, drawn.Witness.Run}
	for _, d := range drawn.Draws {
		parents = append(parents, d.Run)
	}
	for key := range judged.PriorFailures {
		id, err := artifact.ParseID(key)
		if err != nil {
			return out, err
		}
		parents = append(parents, id)
	}
	for _, r := range judged.Arms {
		if r.Report.Valid() {
			parents = append(parents, r.Plan, r.Report)
		}
	}
	edges := artifact.DependencyLineage(out.Pass, evaluation.UniqueArtifactIDs(parents)...)
	edges = append(edges, artifact.DependencyLineage(out.Receipt, out.Pass, out.Slice)...)
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-search/" + out.Receipt.String(), Contents: []artifact.Content{pass, frozen}, Lineage: edges})
	return out, err
}

// replayPlan uses the independent judge's native arm even when every fresh
// image failed. The original MOSS evidence plan identifies the generator.
func (j PilotJudgments) replayPlan(judge evaluation.MediaRuntime) (artifact.ID, error) {
	if j.Judge != judge || len(j.Arms) == 0 || j.Arms[0].Arm != "native" || j.Arms[0].Plan.Kind() != artifact.KindProfile || j.Arms[0].Report.Kind() != artifact.KindEvaluation {
		return artifact.ID{}, errors.New("evaluation: missing or changed native pilot judge")
	}
	return j.Arms[0].Plan, nil
}

func (j PilotJudgments) replayCampaign(ctx context.Context, store artifact.Repository, replay evaluation.Runtime, judge evaluation.MediaRuntime, build string) (*evaluation.Campaign, error) {
	planID, err := j.replayPlan(judge)
	if err != nil {
		return nil, err
	}
	plan, err := evaluation.LoadEvidencePlan(ctx, store, planID)
	if err != nil || plan.Bindings().RuntimeRecipe != judge.Projection {
		return nil, errors.Join(err, errors.New("evaluation: changed pilot judge projection"))
	}
	if err := modelrecipe.RequireModelDefinitionBinding(ctx, store, plan.Bindings().ModelDefinition, judge.Model, judge.Recipe); err != nil {
		return nil, err
	}
	env, err := runrecord.RequireEnvironment(ctx, store, plan.Bindings().Environment)
	if err != nil {
		return nil, err
	}
	identity := modelrecipe.ProgramIdentity{Model: judge.Model, Definition: plan.Bindings().ModelDefinition, Recipe: judge.Projection}
	campaign, err := evaluation.NewIsolatedCampaign(store, replay, identity, env, cmp.Or(build, plan.Bindings().CodeCommit))
	if err != nil {
		return nil, err
	}
	return campaign.WithPrompting(evaluation.PromptingChatTemplate), nil
}

// preparation follows both capture chains. Only the last attempt supplies
// rows but all attempts consumed resources.
func (p drawPanel) preparation(ctx context.Context, store artifact.Reader) (pilotCost, error) {
	var sum pilotCost
	steps := []pilotExpense{{Wall: p.report.Wall, CPU: p.report.CPU}}
	if !p.held.Run.Valid() {
		steps = append(steps, pilotExpense{Wall: p.pool.Wall, CPU: p.pool.CPU})
	}
	for _, step := range steps {
		if err := sum.add(step); err != nil {
			return pilotCost{}, err
		}
	}
	for _, capture := range p.pool.Captures {
		id := capture.Stage
		left := capture.Attempts
		var op artifact.ID
		for left > 0 {
			body, err := artifact.RequireTypedContent(ctx, store, id)
			if err != nil {
				return pilotCost{}, err
			}
			stage, err := runrecord.ParseStageReceipt(body.Data)
			if err != nil || stage.ID != id || stage.Node != conditioningNode || op.Valid() && op != stage.Operation {
				return pilotCost{}, errors.Join(err, errors.New("evaluation: broken capture history"))
			}
			op, id = stage.Operation, stage.Previous
			if stage.State == runrecord.StageAdmitted || stage.State == runrecord.StageRunning {
				continue
			}
			if stage.Attempt != left || len(stage.Outputs) != 1 || len(stage.Outputs[0].Artifacts) != 1 || left != capture.Attempts && stage.State != runrecord.StageFailed {
				return pilotCost{}, errors.New("evaluation: unmeasured capture attempt")
			}
			c := capture
			if left != capture.Attempts {
				record, err := artifact.RequireJSON[captureRows](ctx, store, captureOutput, stage.Outputs[0].Artifacts[0])
				if err != nil || record.Operation != op || record.Cost.Attempts != left {
					return pilotCost{}, errors.Join(err, errors.New("evaluation: stale capture charge"))
				}
				c = record.Cost
			}
			if err := sum.add(pilotExpense{Failure: stage.Failure, Wall: c.Wall, CPU: c.CPU, Device: c.Device, Peak: c.Peak}); err != nil {
				return pilotCost{}, err
			}
			left--
		}
	}
	return sum, nil
}

// pairedPilotVerdict keeps the two opposite directions in one sign flip.
// The protected subset tests both questions jointly, and all swaps test
// the spatial question even if the judge did not consider the image a photo.
func pairedPilotVerdict(cases []SliceCase, native, arm PilotReading, metric string) (evaluation.PresetVerdict, error) {
	var wins, losses, ties uint64
	nets := map[string]int64{}
	for i, c := range cases {
		a, b := native.Cases[i], arm.Cases[i]
		if a.Family == "" || a.Family != b.Family || c.Swaps == "" || a.Case != b.Case {
			return evaluation.PresetVerdict{}, errors.New("evaluation: unpaired pilot verdict")
		}
		if (metric == "protected" || metric == "protected-spatial") && !c.Protected {
			continue
		}
		before, after := a.Spatial, b.Spatial
		switch metric {
		case "photo":
			before, after = a.Photo, b.Photo
		case "joint", "protected":
			before, after = before && a.Photo, after && b.Photo
		case "swaps", "protected-spatial":
		default:
			return evaluation.PresetVerdict{}, errors.New("evaluation: unknown paired pilot metric")
		}
		net := nets[a.Family]
		switch {
		case before == after:
			ties++
		case after:
			wins++
			net++
		default:
			losses++
			net--
		}
		nets[a.Family] = net
	}
	if len(nets) == 0 {
		return evaluation.PresetVerdict{}, errors.New("evaluation: missing retention families")
	}
	return evaluation.GroupedPresetVerdict(arm.Arm, wins, losses, ties, nets), nil
}

type pilotCharges map[artifact.ID]pilotExpense

func (paid pilotCharges) charge(cost *pilotCost, id artifact.ID, e pilotExpense) error {
	if was, ok := paid[id]; ok {
		if was != e {
			return errors.New("evaluation: shared attempt changed charge")
		}
		return nil
	}
	paid[id] = e
	return cost.add(e)
}

// panel consumes one complete arm. Both searches and the comparison count
// from the ordered answers, including failed draws, before using any totals.
func (paid pilotCharges) panel(cost *pilotCost, cases []SliceCase, rows *[]PilotDraw, r PilotReading) error {
	if len(cases) == 0 || len(*rows) < len(cases) || len(r.Cases) != len(cases) || r.Failure != "" {
		return errors.New("evaluation: incomplete pilot panel")
	}
	for i, c := range cases {
		d, v := (*rows)[i], r.Cases[i]
		id, err := artifact.JSONID(artifact.KindEvidence, c)
		if err != nil || d.Case != id || v.Case != id || d.Arm != r.Arm || d.Seed != c.Seed || d.Run.Kind() != artifact.KindRun || d.Run != v.Run || d.Failure != v.Failure ||
			v.Family == "" || v.Failure != "" && (v.Photo || v.Spatial) {
			return errors.Join(err, errors.New("evaluation: different pilot case, seed, run or failure"))
		}
		if err := paid.charge(cost, d.Run, d.pilotExpense); err != nil {
			return err
		}
	}
	counted := PilotReading{Cases: r.Cases}
	counted.countAnswers()
	if counted.Photo != r.Photo || counted.Spatial != r.Spatial || counted.Joint != r.Joint || counted.Failed != r.Failed {
		return errors.New("evaluation: pilot totals differ from the recorded answers")
	}
	*rows = (*rows)[len(cases):]
	e := pilotExpense{Wall: r.Wall, CPU: r.CPU, Device: r.Device, Peak: r.Peak}
	if r.Failed == len(cases) && !r.Plan.Valid() && !r.Report.Valid() && e == (pilotExpense{}) {
		return nil
	}
	if r.Plan.Kind() != artifact.KindProfile || r.Report.Kind() != artifact.KindEvaluation || r.Failed == len(cases) {
		return errors.New("evaluation: missing or unexpected pilot answers")
	}
	return paid.charge(cost, r.Plan, e)
}

// choosePilots walks the whole ordered pass once. A prefix pays for every
// preceding control and failure, and each shared draw and judge plan once.
func (slice ControlSlice) choosePilots(pass artifact.ID, setup pilotCost, pool []PilotArm, drawn PilotDraws, judged PilotJudgments) (PilotSearch, error) {
	out := PilotSearch{Pass: pass, Slice: slice.Declaration.ID}
	cases, protocol := slice.Cases(composition.DevelopmentView), slice.Declaration.Protocol
	if len(cases) == 0 || len(protocol.Progression) != 1 || protocol.Progression[0].Name != "combined constraints" || len(pool) == 0 || len(pool) != len(protocol.Pool) || len(pool) != len(judged.Arms) ||
		drawn.Projection != judged.Projection || pool[0].Name != "native" || len(judged.Arms[0].Cases) != len(cases) {
		return out, errors.New("evaluation: incomplete single-level pilot pass")
	}
	cost := pilotCost{Failures: setup.Failures}
	paid := pilotCharges{}
	if err := cost.add(pilotExpense{Wall: setup.Wall, CPU: setup.CPU, Device: setup.Device, Peak: setup.Peak}); err != nil {
		return out, err
	}
	if err := paid.charge(&cost, drawn.Witness.Run, drawn.Witness.pilotExpense); err != nil {
		return out, err
	}
	for key, e := range judged.PriorFailures {
		id, err := artifact.ParseID(key)
		if err != nil || id.Kind() != artifact.KindRun || e.Failure == "" {
			return out, errors.Join(err, errors.New("evaluation: invalid failed attempt"))
		}
		if err := paid.charge(&cost, id, e); err != nil {
			return out, err
		}
	}
	base := judged.Arms[0]
	rows := drawn.Draws
	choices := map[artifact.ID]pilotChoice{}
	var scores []composition.CompositeScore
	for i, fit := range pool {
		r := judged.Arms[i]
		if fit.Name != protocol.Pool[i] || r.Arm != fit.Name || fit.Failure != r.Failure {
			return out, errors.New("evaluation: changed pilot order or fit")
		}
		if r.Failure != "" {
			cost.Failures++
			continue
		}
		if err := paid.panel(&cost, cases, &rows, r); err != nil {
			return out, err
		}
		if i == 0 || !fit.Eligible || composition.BridgeControl(fit.Name) {
			continue
		}
		protected, err := pairedPilotVerdict(cases, base, r, "protected")
		if err != nil {
			return out, err
		}
		swaps, err := pairedPilotVerdict(cases, base, r, "swaps")
		if err != nil {
			return out, err
		}
		out.Screens = append(out.Screens, pilotScreen{fit.Name, protected, swaps})
		if !protected.Admitted || !swaps.Admitted || r.Failed == len(cases) {
			continue
		}
		model, err := artifact.JSONID(artifact.KindModel, struct {
			Slice, Factors artifact.ID
			Penalty        float64
		}{slice.Declaration.ID, fit.Factors, fit.Trials[fit.Best].Penalty})
		if err != nil {
			return out, err
		}
		if _, seen := choices[model]; seen {
			continue
		}
		choices[model] = pilotChoice{r.Arm, i + 1, r.Joint, cost}
		scores = append(scores, composition.CompositeScore{Composite: model, Evaluation: pass, Dimensions: map[string]composition.CompositeDimension{
			"joint":   {Baseline: float64(base.Joint), Candidate: float64(r.Joint), Direction: runrecord.DirectionMaximize},
			"photo":   {Baseline: float64(base.Photo), Candidate: float64(r.Photo), Direction: runrecord.DirectionMaximize},
			"spatial": {Baseline: float64(base.Spatial), Candidate: float64(r.Spatial), Direction: runrecord.DirectionMaximize},
			"failed":  {Baseline: float64(base.Failed), Candidate: float64(r.Failed), Direction: runrecord.DirectionMinimize},
		}})
	}
	if len(rows) != 0 {
		return out, errors.New("evaluation: extra pilot attempts")
	}
	fitness, err := runrecord.NewResourceFitness(runrecord.ResourceFitness{Scope: runrecord.ResourceScope{Surface: runrecord.SurfaceEvaluation, Workload: out.Slice, Attempt: pass}, Measures: []runrecord.ResourceMeasure{
		{Metric: runrecord.ResourceGPUNS, Value: uint64(cost.Device)}, {Metric: runrecord.ResourceWallNS, Value: uint64(cost.Wall)},
	}})
	if err != nil {
		return out, err
	}
	out.Cap, err = slice.SearchCap(fitness)
	if err != nil {
		return out, err
	}
	out.Fixed = pilotChoice{base.Arm, len(pool), base.Joint, cost}
	out.Combined = out.Fixed
	if len(scores) == 0 {
		return out, nil
	}
	out.Fitness, err = composition.ScoreCompositeSelection(scores)
	if err != nil {
		return out, err
	}
	// Fitness breaks joint ties deterministically. The prefix stops at
	// the first eligible hit. Without a fit both exhaust the pass.
	for _, v := range out.Fitness {
		c := choices[v.Composite]
		if v.Fit && (c.Joint > out.Fixed.Joint || out.Fixed.Arm == base.Arm) {
			out.Fixed.Arm, out.Fixed.Joint = c.Arm, c.Joint
			out.Combined = c
		}
	}
	for _, v := range out.Fitness {
		c := choices[v.Composite]
		if v.Fit && c.Joint == out.Fixed.Joint && c.Through < out.Combined.Through {
			out.Combined = c
		}
	}
	return out, nil
}
