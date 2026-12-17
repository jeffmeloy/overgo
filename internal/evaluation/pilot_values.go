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

// valueCurve keeps rank zero (the native fit mean) at index zero.
// All three series use the same native development energy denominator.
type valueCurve struct {
	Rows     int       `json:"rows"`
	Full     float64   `json:"full_ridge_l2"`
	Native   []float64 `json:"native_l2"`
	Matched  []float64 `json:"matched_l2"`
	Shuffled []float64 `json:"shuffled_l2"`
}

func (v *valueCurve) add(native, matched, shuffled []float64) {
	if v.Rows == 0 {
		v.Native, v.Matched, v.Shuffled = make([]float64, len(native)), make([]float64, len(native)), make([]float64, len(native))
	}
	v.Rows++
	for i := range native {
		v.Native[i] += native[i]
		v.Matched[i] += matched[i]
		v.Shuffled[i] += shuffled[i]
	}
}

func (v *valueCurve) normalize(full RidgeScore) error {
	energy := v.Native[0]
	if !checked.PositiveFinite64(energy) || v.Rows != full.Rows || !checked.NonNegativeFinite64(full.Residual) {
		return errors.New("evaluation: missing or inconsistent value denominator")
	}
	v.Full = full.Residual
	for _, curve := range [][]float64{v.Native, v.Matched, v.Shuffled} {
		for i, squared := range curve {
			curve[i] = math.Sqrt(squared / energy)
			if !checked.Finite64(curve[i]) {
				return errors.New("evaluation: nonfinite value error")
			}
		}
	}
	return nil
}

// PilotValues reports hidden-state diagnostics on the original open positions alone.
type PilotValues struct {
	Receipt   artifact.ID            `json:"receipt,omitzero"`
	Input     artifact.ID            `json:"input"`
	Pool      artifact.ID            `json:"pool_input"`
	Fit       int                    `json:"fit_rows"`
	Rank      int                    `json:"ridge_rank"`
	Overall   valueCurve             `json:"overall"`
	Families  map[string]*valueCurve `json:"families"`
	Retained  []int                  `json:"native_retained"`
	Recovered []int                  `json:"donor_recovered"`
	Candidate int                    `json:"diagnostic_rank,omitempty"`
	Decline   string                 `json:"decline,omitempty"`
	Wall      time.Duration          `json:"wall_ns"`
	CPU       time.Duration          `json:"cpu_ns"`
}

// selectRanks requires every family and the full panel to meet the same
// predeclared bound. A retained native axis need not be predictable.
func (v *PilotValues) selectRanks() {
	for rank := 1; rank < len(v.Overall.Native); rank++ {
		retained, recovered := true, true
		check := func(c *valueCurve) {
			retained = retained && c.Native[rank] <= c.Full
			recovered = recovered && c.Matched[rank] <= c.Full && c.Matched[rank] < 1 && c.Matched[rank] < c.Shuffled[rank]
		}
		check(&v.Overall)
		for _, family := range v.Families {
			check(family)
		}
		if retained {
			v.Retained = append(v.Retained, rank)
		}
		if recovered {
			v.Recovered = append(v.Recovered, rank)
		}
		if retained && recovered && rank < v.Rank && v.Candidate == 0 {
			v.Candidate = rank
		}
	}
	if v.Candidate == 0 {
		v.Decline = "no rank below full ridge retained native values and recovered them across all development families"
	}
}

func (data pilotData) valueCurves(ctx context.Context, store artifact.Reader) (PilotValues, error) {
	v := PilotValues{Pool: data.report.Input, Fit: data.report.FitRows, Families: map[string]*valueCurve{}}
	var ridge, shuffle PilotArm
	for _, arm := range data.report.Pool {
		switch arm.Name {
		case "ridge":
			ridge = arm
		case "shuffled-match":
			shuffle = arm
		}
	}
	if !ridge.Factors.Valid() || !shuffle.Factors.Valid() || ridge.Trials[ridge.Best].Penalty != shuffle.Trials[shuffle.Best].Penalty {
		return v, errors.New("evaluation: value diagnostic requires matched and shuffled ridge at one penalty")
	}
	full := ridge.Trials[ridge.Best]
	v.Rank = ridge.Rank
	match, err := data.factors(ctx, store, ridge)
	if err != nil {
		return v, err
	}
	control, err := data.factors(ctx, store, shuffle)
	if err != nil {
		return v, err
	}
	basis, err := composition.FitThinRidge(data.fit.target, data.fit.target, nil)
	if err != nil || !slices.Equal(basis.SourceCenter, match.TargetCenter) {
		return v, errors.Join(err, errors.New("evaluation: unsupported or changed native fit mean"))
	}
	for i, target := range data.dev.target {
		predicted := func(f composition.ThinMap) ([]float64, error) {
			row, err := f.Predict(data.dev.source[i], full.Penalty)
			if err != nil {
				return nil, err
			}
			return basis.ValueErrors(target, row)
		}
		native, err := basis.ValueErrors(target, target)
		if err != nil {
			return v, err
		}
		matched, err := predicted(match)
		if err != nil {
			return v, err
		}
		shuffled, err := predicted(control)
		if err != nil {
			return v, err
		}
		name := data.dev.families[i]
		if v.Families[name] == nil {
			v.Families[name] = &valueCurve{}
		}
		v.Overall.add(native, matched, shuffled)
		v.Families[name].add(native, matched, shuffled)
	}
	if err := v.Overall.normalize(full.RidgeScore); err != nil {
		return v, err
	}
	for name, group := range v.Families {
		if err := group.normalize(ridge.Families[name]); err != nil {
			return v, err
		}
	}
	v.selectRanks()
	return v, nil
}

// MeasurePilotValues binds the diagnostic to the original pool stage.
// Replay rebuilds every rank with the recorded cost, without running a model.
func (q QualifiedRelease) MeasurePilotValues(ctx context.Context, store artifact.Repository, build string, pool artifact.ID) (PilotValues, error) {
	var v PilotValues
	started := time.Now()
	before, measured, err := processmeasure.ReadUse()
	if err != nil || !measured || build == "" {
		return v, errors.Join(err, errors.New("evaluation: missing value diagnostic build or CPU reading"))
	}
	data, err := q.completedPool(ctx, store, pool)
	if err != nil {
		return v, err
	}
	env, err := runrecord.CurrentEnvironment("cpu", "go-host")
	if err != nil {
		return v, err
	}
	const node = "pilot-values"
	if err := env.Publish(ctx, store, node); err != nil {
		return v, err
	}
	input, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-values-input/v1"), struct {
		Pool        artifact.ID `json:"value_pool_stage"`
		Build       string      `json:"build"`
		Environment artifact.ID `json:"environment"`
	}{data.stage, build, env.ID})
	if err != nil {
		return v, err
	}
	v, err = data.valueCurves(ctx, store)
	if err != nil {
		return v, err
	}
	v.Input = input.Descriptor.ID
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, v.Input, node)
	if err != nil {
		return v, err
	}
	contract := artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-values/v1")
	if found {
		if len(prior.Outputs) != 1 || len(prior.Outputs[0].Artifacts) != 1 {
			return v, errors.New("evaluation: missing value report")
		}
		saved, err := artifact.RequireJSON[PilotValues](ctx, store, contract, prior.Outputs[0].Artifacts[0])
		if err != nil || saved.Wall <= 0 || saved.CPU < 0 {
			return v, errors.Join(err, errors.New("evaluation: missing value measurement"))
		}
		v.Wall, v.CPU = saved.Wall, saved.CPU
	} else {
		after, ok, err := processmeasure.ReadUse()
		if err != nil || !ok {
			return v, errors.Join(err, errors.New("evaluation: missing final CPU reading"))
		}
		v.Wall, v.CPU = time.Since(started), after.CPU-before.CPU
	}
	report, err := artifact.JSONContent(contract, v)
	if err != nil {
		return v, err
	}
	v.Receipt = report.Descriptor.ID
	stage := runrecord.StageReceipt{Node: node, Recipe: q.slice.Declaration.Native.Recipe, Operation: v.Input, Attempt: 1, State: runrecord.StageCompleted,
		Inputs:  []runrecord.StageBinding{{Port: "pool", Artifacts: []artifact.ID{data.stage, q.requests, env.ID}}},
		Outputs: []runrecord.StageBinding{{Port: "values", Artifacts: []artifact.ID{v.Receipt}}}}
	if found {
		expected, err := runrecord.NewStageReceipt(stage)
		if err != nil || expected.ID != prior.ID {
			return v, errors.Join(err, errors.New("evaluation: changed value diagnostic or stage"))
		}
		return v, nil
	}
	_, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{input, report}, nil)
	return v, err
}
