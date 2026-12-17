package evaluation

import (
	"context"
	"errors"
	"math"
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

// PilotRidge records selection on development rows and the exact factors used to make predictions.
type PilotRidge struct {
	Factors  artifact.ID           `json:"factors"`
	Rank     int                   `json:"rank"`
	FitRows  int                   `json:"fit_rows"`
	Trials   []ridgeTrial          `json:"trials"`
	Best     int                   `json:"best"`
	Families map[string]RidgeScore `json:"families"`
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

// selectRidge applies ComfyUI-PlatoKeys 0749065bca41213d0a3c54b3ce8b887e346cf029,
// plato_keys/math.py fit_ridge. The reference grid scales the penalty by
// the mean over all source channels, including null directions. Its 0.1
// loss weight penalizes relative squared error alongside centered cosine,
// with 1e-12 as the reference norm floor. Ties keep the earlier penalty.
func (dev pilotInputs) selectRidge(f composition.ThinRidge) (PilotRidge, error) {
	const floor = 1e-12
	var report PilotRidge
	for _, alpha := range []float64{1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3} {
		penalty := alpha * max(f.Mean, floor)
		var total ridgeTotals
		families := map[string]ridgeTotals{}
		for i, x := range dev.source {
			pred, err := f.Predict(x, penalty)
			if err != nil {
				return report, err
			}
			var inner, norm float64
			row := ridgeTotals{count: 1}
			for j, center := range f.TargetCenter {
				p, y := pred[j]-center, dev.target[i][j]-center
				inner += p * y
				norm += p * p
				row.energy += y * y
				row.squared += (p - y) * (p - y)
			}
			row.cosine = inner / (max(math.Sqrt(norm), floor) * max(math.Sqrt(row.energy), floor))
			total.add(row)
			name := dev.families[i]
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

type ridgeInput struct {
	Requests    artifact.ID `json:"requests"`
	Donor       artifact.ID `json:"donor_stage"`
	Native      artifact.ID `json:"native_stage"`
	Build       string      `json:"build"`
	Environment artifact.ID `json:"environment"`
}

// PilotSolve reports the original cost and selection for the two captured towers.
type PilotSolve struct {
	Input artifact.ID   `json:"input"`
	Wall  time.Duration `json:"wall_ns"`
	CPU   time.Duration `json:"cpu_ns"`
	PilotRidge
}

var ridgeReport = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-ridge/v1"}

// SolvePilot evaluates the stored final rows without calling a model or opening sealed cases.
func (q QualifiedRelease) SolvePilot(ctx context.Context, store artifact.Repository, build string, donor, native artifact.ID) (PilotSolve, error) {
	var result PilotSolve
	started := time.Now()
	before, measured, err := processmeasure.ReadUse()
	if err != nil || !measured {
		return result, errors.Join(err, errors.New("evaluation: missing CPU cost"))
	}
	if build == "" || donor == native || !q.requests.Valid() {
		return result, errors.New("evaluation: incomplete solve binding")
	}
	env, err := runrecord.CurrentEnvironment("cpu", "go-host")
	if err != nil {
		return result, err
	}
	if err := env.Publish(ctx, store, "pilot-ridge"); err != nil {
		return result, err
	}
	input, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-ridge-input/v1"), ridgeInput{q.requests, donor, native, build, env.ID})
	if err != nil {
		return result, err
	}
	result.Input = input.Descriptor.ID
	r, err := artifact.RequireJSON[pilotRequests](ctx, store, requestContract, q.requests)
	if err != nil || r.Baseline != q.baseline {
		return result, errors.Join(err, errors.New("evaluation: stale fit baseline"))
	}
	d := q.slice.Declaration
	s := captureSource{Requests: q.requests, Recipe: d.Control.Recipe, Width: q.donorWidth, Kernels: d.Kernels}
	seq, n := r.sequences(true)
	s, x, err := s.readStage(ctx, store, donor, seq, n)
	if err != nil {
		return result, err
	}
	s.Recipe, s.Width = d.Native.Recipe, q.nativeWidth
	seq, n = r.sequences(false)
	_, y, err := s.readStage(ctx, store, native, seq, n)
	if err != nil {
		return result, err
	}
	fit, dev, err := q.splitRows(r, x, y)
	if err != nil {
		return result, err
	}
	const node = "ridge"
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, result.Input, node)
	if err != nil {
		return result, err
	}
	if found {
		if prior.Recipe != s.Recipe || prior.Operation != result.Input || prior.Node != node || prior.State != runrecord.StageCompleted ||
			len(prior.Outputs) != 1 || prior.Outputs[0].Port != "fit" || len(prior.Outputs[0].Artifacts) != 2 {
			return result, errors.New("evaluation: invalid ridge stage")
		}
		ids := prior.Outputs[0].Artifacts
		saved, err := artifact.RequireJSON[PilotSolve](ctx, store, ridgeReport, ids[0])
		if err != nil || saved.Input != result.Input || saved.Factors != ids[1] || saved.FitRows != len(fit.source) || saved.Best < 0 || saved.Best >= len(saved.Trials) {
			return result, errors.Join(err, errors.New("evaluation: stale ridge report"))
		}
		factors, err := artifact.RequireTypedContent(ctx, store, saved.Factors)
		if err != nil {
			return result, err
		}
		return saved, ridgeFactors.ValidateContent(factors, saved.Factors)
	}
	f, err := composition.FitThinRidge(fit.source, fit.target)
	if err != nil {
		return result, err
	}
	result.PilotRidge, err = dev.selectRidge(f)
	if err != nil {
		return result, err
	}
	factors, err := artifact.JSONContent(ridgeFactors, f)
	if err != nil {
		return result, err
	}
	result.Factors, result.Rank, result.FitRows = factors.Descriptor.ID, len(f.Values), len(fit.source)
	after, measured, err := processmeasure.ReadUse()
	if err != nil || !measured {
		return result, errors.Join(err, errors.New("evaluation: missing final CPU cost"))
	}
	result.CPU, result.Wall = after.CPU-before.CPU, time.Since(started)
	report, err := artifact.JSONContent(ridgeReport, result)
	if err != nil {
		return result, err
	}
	stage := runrecord.StageReceipt{Recipe: s.Recipe, Node: node, Operation: result.Input, Attempt: 1, State: runrecord.StageCompleted,
		Inputs:  []runrecord.StageBinding{{Port: "captures", Artifacts: []artifact.ID{donor, native, q.requests, env.ID}}},
		Outputs: []runrecord.StageBinding{{Port: "fit", Artifacts: []artifact.ID{report.Descriptor.ID, result.Factors}}}}
	_, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{input, report, factors}, nil)
	return result, err
}

var ridgeFactors = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/row-gram-ridge/v1"}
