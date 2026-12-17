package evaluation

import (
	"context"
	"errors"
	"math"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/composition"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

// RidgeScore measures row errors about the fit mean. The denominator is
// the native centered energy over the same positions.
type RidgeScore struct {
	Rows     int     `json:"rows"`
	Cosine   float64 `json:"centered_cosine"`
	Residual float64 `json:"relative_l2"`
}

type ridgeTrial struct {
	Alpha   float64 `json:"alpha"`
	Penalty float64 `json:"penalty"`
	Score   float64 `json:"score"`
	RidgeScore
}

// PilotArm binds one named member of the frozen pool, including failures.
type PilotArm struct {
	Name     string                `json:"name"`
	Eligible bool                  `json:"eligible"`
	Failure  string                `json:"failure,omitempty"`
	Factors  artifact.ID           `json:"factors,omitzero"`
	Rank     int                   `json:"rank,omitempty"`
	Scale    float64               `json:"scale,omitempty"`
	Trials   []ridgeTrial          `json:"trials,omitempty"`
	Best     int                   `json:"best"`
	Families map[string]RidgeScore `json:"families,omitempty"`
}

type ridgeTotals struct {
	count                   int
	cosine, squared, energy float64
}

func (a *ridgeTotals) add(b ridgeTotals) {
	a.count += b.count
	a.cosine += b.cosine
	a.squared += b.squared
	a.energy += b.energy
}

func (a ridgeTotals) score() (RidgeScore, error) {
	if a.count == 0 || !checked.PositiveFinite64(a.energy) || !checked.NonNegativeFinite64(a.squared) || !checked.Finite64(a.cosine) {
		return RidgeScore{}, errors.New("evaluation: undefined development residual")
	}
	return RidgeScore{a.count, a.cosine / float64(a.count), math.Sqrt(a.squared / a.energy)}, nil
}

// measure applies ComfyUI-PlatoKeys 0749065bca41213d0a3c54b3ce8b887e346cf029,
// plato_keys/math.py fit_ridge. The reference grid scales the penalty by
// the mean over all source channels, including null directions. Its 0.1
// loss weight penalizes relative squared error alongside centered cosine,
// with 1e-12 as the reference norm floor. Ties keep the earlier penalty.
// Fixed maps have one zero-penalty trial. Compare all arms about the
// same native fit mean, including the map with reweighted centers.
func (rows pilotInputs) measure(f composition.ThinMap, origin, alphas []float64) (PilotArm, error) {
	const floor = 1e-12
	var report PilotArm
	for _, alpha := range alphas {
		penalty := alpha * max(f.Mean, floor)
		var total ridgeTotals
		families := map[string]ridgeTotals{}
		for i, x := range rows.source {
			pred, err := f.Predict(x, penalty)
			if err != nil {
				return report, err
			}
			var inner, norm float64
			row := ridgeTotals{count: 1}
			for j, center := range origin {
				p, y := pred[j]-center, rows.target[i][j]-center
				inner += p * y
				norm += p * p
				row.energy += y * y
				row.squared += (p - y) * (p - y)
			}
			row.cosine = inner / (max(math.Sqrt(norm), floor) * max(math.Sqrt(row.energy), floor))
			total.add(row)
			name := rows.families[i]
			group := families[name]
			group.add(row)
			families[name] = group
		}
		score, err := total.score()
		if err != nil {
			return report, err
		}
		trial := ridgeTrial{alpha, penalty, score.Cosine - 0.1*total.squared/max(total.energy, floor), score}
		report.Trials = append(report.Trials, trial)
		if len(report.Trials) > 1 && trial.Score <= report.Trials[report.Best].Score {
			continue
		}
		report.Best = len(report.Trials) - 1
		report.Families = make(map[string]RidgeScore, len(families))
		for name, group := range families {
			report.Families[name], err = group.score()
			if err != nil {
				return report, err
			}
		}
	}
	return report, nil
}

type pilotFitInput struct {
	Requests    artifact.ID `json:"requests"`
	Donor       artifact.ID `json:"donor_stage"`
	Native      artifact.ID `json:"native_stage"`
	Build       string      `json:"build"`
	Environment artifact.ID `json:"environment"`
}

// PilotSolve records the two original capture charges once and the ordered development results.
type PilotSolve struct {
	Input    artifact.ID    `json:"input"`
	Wall     time.Duration  `json:"wall_ns"`
	CPU      time.Duration  `json:"cpu_ns"`
	Captures []PilotCapture `json:"captures"`
	FitRows  int            `json:"fit_rows"`
	Shuffle  []int          `json:"shuffled_targets"`
	Pool     []PilotArm     `json:"pool"`
}

var (
	poolInput   = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-pool-input/v1"}
	poolReport  = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-pool/v1"}
	poolFactors = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/conditioning-factors/v1"}
)

// SolvePilot evaluates the stored final rows without calling a model or opening sealed cases.
func (q QualifiedRelease) SolvePilot(ctx context.Context, store artifact.Repository, build string, captures []PilotCapture) (PilotSolve, error) {
	var result PilotSolve
	started := time.Now()
	before, measured, err := processmeasure.ReadUse()
	if err != nil || !measured {
		return result, errors.Join(err, errors.New("evaluation: missing CPU cost"))
	}
	if build == "" || len(captures) != 2 || captures[0].Stage == captures[1].Stage || !q.requests.Valid() {
		return result, errors.New("evaluation: incomplete solve binding")
	}
	donor, native := captures[0].Stage, captures[1].Stage
	env, err := runrecord.CurrentEnvironment("cpu", "go-host")
	if err != nil {
		return result, err
	}
	if err := env.Publish(ctx, store, "pilot-pool"); err != nil {
		return result, err
	}
	source := pilotFitInput{q.requests, donor, native, build, env.ID}
	input, err := artifact.JSONContent(poolInput, source)
	if err != nil {
		return result, err
	}
	result.Input = input.Descriptor.ID
	data, err := q.readPilot(ctx, store, result.Input, source)
	if err != nil {
		return result, err
	}
	result = data.report
	for i, claim := range captures {
		claim.Reused = false
		if result.Captures[i] != claim {
			return PilotSolve{}, errors.New("evaluation: capture cost differs from stored rows")
		}
	}
	if data.stage.Valid() {
		return result, nil
	}
	d := q.slice.Declaration
	factors, err := result.fitPool(ctx, store, d.Protocol.Pool, data.fit, data.dev)
	if err != nil {
		return result, err
	}
	after, measured, err := processmeasure.ReadUse()
	if err != nil || !measured {
		return result, errors.Join(err, errors.New("evaluation: missing final CPU cost"))
	}
	result.CPU, result.Wall = after.CPU-before.CPU, time.Since(started)
	report, err := artifact.JSONContent(poolReport, result)
	if err != nil {
		return result, err
	}
	outputs := append([]artifact.ID{report.Descriptor.ID}, factors...)
	stage := runrecord.StageReceipt{Recipe: d.Native.Recipe, Node: pilotPoolNode, Operation: result.Input, Attempt: 1, State: runrecord.StageCompleted,
		Inputs:  []runrecord.StageBinding{{Port: "captures", Artifacts: data.inputs}},
		Outputs: []runrecord.StageBinding{{Port: "fit", Artifacts: outputs}}}
	_, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{input, report}, nil)
	return result, err
}

const pilotPoolNode = "pilot-pool"

type pilotData struct {
	requests      pilotRequests
	donor, native captureRows
	report        PilotSolve
	fit, dev      pilotInputs
	stage         artifact.ID
	inputs        []artifact.ID
}

// readPilot resolves the original stages before either fitting or replaying the maps.
func (q QualifiedRelease) readPilot(ctx context.Context, store artifact.Reader, id artifact.ID, source pilotFitInput) (pilotData, error) {
	var data pilotData
	if source.Requests != q.requests || source.Build == "" || source.Donor == source.Native || !q.requests.Valid() {
		return data, errors.New("evaluation: incompatible pilot input")
	}
	if _, err := runrecord.RequireEnvironment(ctx, store, source.Environment); err != nil {
		return data, err
	}
	result := &data.report
	result.Input = id
	donor, native := source.Donor, source.Native
	r, err := artifact.RequireJSON[pilotRequests](ctx, store, requestContract, q.requests)
	if err != nil || r.Baseline != q.baseline {
		return data, errors.Join(err, errors.New("evaluation: stale fit baseline"))
	}
	d := q.slice.Declaration
	s := captureSource{Requests: q.requests, Recipe: d.Control.Recipe, Width: q.donorWidth, Kernels: d.Kernels}
	seq, n := r.sequences(true)
	s, x, err := s.readStage(ctx, store, donor, seq, n)
	if err != nil {
		return data, err
	}
	s.Recipe, s.Width = d.Native.Recipe, q.nativeWidth
	seq, n = r.sequences(false)
	_, y, err := s.readStage(ctx, store, native, seq, n)
	if err != nil {
		return data, err
	}
	data.requests, data.donor, data.native = r, x, y
	result.Captures = []PilotCapture{x.Cost, y.Cost}
	result.Captures[0].Stage, result.Captures[1].Stage = donor, native
	fit, dev, err := q.splitRows(r, x, y)
	if err != nil {
		return data, err
	}
	data.fit, data.dev = fit, dev
	result.FitRows = len(fit.source)
	inputs := []artifact.ID{donor, native, q.requests, source.Environment}
	data.inputs = inputs
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, result.Input, pilotPoolNode)
	if err != nil {
		return data, err
	}
	if found {
		if prior.Recipe != s.Recipe || prior.Operation != result.Input || prior.Node != pilotPoolNode || prior.State != runrecord.StageCompleted ||
			len(prior.Inputs) != 1 || prior.Inputs[0].Port != "captures" || !slices.Equal(prior.Inputs[0].Artifacts, inputs) ||
			len(prior.Outputs) != 1 || prior.Outputs[0].Port != "fit" || len(prior.Outputs[0].Artifacts) == 0 {
			return data, errors.New("evaluation: invalid pool stage")
		}
		ids := prior.Outputs[0].Artifacts
		saved, err := artifact.RequireJSON[PilotSolve](ctx, store, poolReport, ids[0])
		if err != nil || saved.Input != result.Input || !slices.Equal(saved.Captures, result.Captures) || saved.FitRows != result.FitRows {
			return data, errors.Join(err, errors.New("evaluation: stale pool report"))
		}
		data.report, data.stage = saved, prior.ID
		return data, saved.checkPool(ctx, store, d.Protocol.Pool, fit, dev, ids[1:])
	}

	return data, nil
}

func (q QualifiedRelease) completedPool(ctx context.Context, store artifact.Reader, pool artifact.ID) (pilotData, error) {
	source, err := artifact.RequireJSON[pilotFitInput](ctx, store, poolInput, pool)
	if err != nil {
		return pilotData{}, err
	}
	data, err := q.readPilot(ctx, store, pool, source)
	if err != nil || !data.stage.Valid() {
		return data, errors.Join(err, errors.New("evaluation: need a completed pool"))
	}
	return data, nil
}
