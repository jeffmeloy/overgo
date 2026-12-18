package evaluation

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

const projectionNode = "pilot-projection"

var (
	projectionInput  = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-projection-input/v1"}
	projectionReport = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-projection/v1"}
	projectionOutput = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-matrices/v1"}
)

type projectionSource struct {
	Pool        artifact.ID `json:"pool_stage"`
	Build       string      `json:"build"`
	Environment artifact.ID `json:"environment"`
}

type projectionArm struct {
	probe   *probeBinding
	Name    string      `json:"name"`
	Failure string      `json:"failure,omitempty"`
	Rows    artifact.ID `json:"rows,omitzero"`
}

// PilotConditioning records the complete projection inputs in pool order.
// Pool binds the original capture and fit charges. Wall and CPU cover preparation alone.
type PilotConditioning struct {
	Input       artifact.ID     `json:"input"`
	Pool        artifact.ID     `json:"pool_input"`
	Requests    artifact.ID     `json:"requests"`
	Width       int             `json:"width"`
	Development int             `json:"development"`
	Positions   int             `json:"positions_per_arm"`
	Arms        []projectionArm `json:"arms"`
	Wall        time.Duration   `json:"wall_ns"`
	CPU         time.Duration   `json:"cpu_ns"`
}

type projectionCheck func(index int, ids []int, hidden []float32) error

// projections visits only the negative and development requests, retaining
// the original indices for the native tokenizer and both captured towers.
func (r pilotRequests) projections(visit func(int, pilotPair) error) error {
	if err := visit(0, r.Negative); err != nil {
		return err
	}
	for i, pair := range r.Development {
		if err := visit(1+len(r.Fit)+i, pair); err != nil {
			return err
		}
	}
	return nil
}

func (data pilotData) factors(ctx context.Context, store artifact.Reader, arm PilotArm) (composition.ThinMap, error) {
	f, err := artifact.RequireJSON[composition.ThinMap](ctx, store, poolFactors, arm.Factors)
	if err != nil || len(f.SourceCenter) != data.donor.Cost.Width || len(f.TargetCenter) != data.native.Cost.Width || len(f.Values) != arm.Rank || f.Scale != arm.Scale {
		return f, errors.Join(err, errors.New("evaluation: incompatible projection factors"))
	}
	return f, nil
}

func (data pilotData) project(ctx context.Context, store artifact.Reader, arm PilotArm) ([][]byte, error) {
	var f composition.ThinMap
	var penalty float64
	if arm.Name != "native" {
		var err error
		f, err = data.factors(ctx, store, arm)
		if err != nil {
			return nil, err
		}
		penalty = arm.Trials[arm.Best].Penalty
	}
	return data.applyMap(f, penalty, arm.Name == "native")
}

func (data pilotData) applyMap(f composition.ThinMap, penalty float64, native bool) ([][]byte, error) {
	x, y := data.donor.Cost.Width, data.native.Cost.Width
	var out [][]byte
	err := data.requests.projections(func(index int, pair pilotPair) error {
		if native {
			out = append(out, data.native.Matrices[index])
			return nil
		}
		values := make([]float32, 0, len(pair.Native.IDs)*y)
		for _, positions := range pair.Pairs {
			row := capturedValues[float64](data.donor.Matrices[index], x, positions[0])
			prediction, err := f.Predict(row, penalty)
			if err != nil {
				return err
			}
			for _, v := range prediction {
				values = append(values, float32(v))
			}
		}
		out = append(out, binaryschema.LittleEndian.Float32s(values))
		return nil
	})
	return out, err
}

func (data pilotData) checkMatrices(native bool, matrices [][]byte, check projectionCheck) error {
	if len(matrices) != 1+len(data.requests.Development) {
		return errors.New("evaluation: incomplete development matrices")
	}
	return data.requests.projections(func(index int, pair pilotPair) error {
		b := matrices[0]
		matrices = matrices[1:]
		size := len(pair.Native.IDs) * data.native.Cost.Width
		if len(b) != size*binaryschema.Uint32Bytes || native && !bytes.Equal(b, data.native.Matrices[index]) {
			return errors.New("evaluation: changed native projection input")
		}
		return check(index, pair.Native.IDs, capturedValues[float32](b, size, 0))
	})
}

// ConditionPilots binds every arm to the same freshly checked serving inputs.
// Replaying a pool never refits or captures, even when a stage is incomplete.
func (q QualifiedRelease) ConditionPilots(ctx context.Context, store artifact.Repository, build string, pool artifact.ID, check projectionCheck) (PilotConditioning, error) {
	var result PilotConditioning
	started := time.Now()
	before, measured, err := processmeasure.ReadUse()
	if err != nil || !measured || build == "" || check == nil {
		return result, errors.Join(err, errors.New("evaluation: incomplete projection binding or CPU cost"))
	}
	data, err := q.completedPool(ctx, store, pool)
	if err != nil {
		return result, err
	}
	env, err := runrecord.CurrentEnvironment("cpu", "go-host")
	if err != nil {
		return result, err
	}
	if err := env.Publish(ctx, store, projectionNode); err != nil {
		return result, err
	}
	binding := projectionSource{data.stage, build, env.ID}
	input, err := artifact.JSONContent(projectionInput, binding)
	if err != nil {
		return result, err
	}
	return q.projectPanel(ctx, store, data, binding, input, check, started, before, true)
}

func (q QualifiedRelease) projectPanel(ctx context.Context, store artifact.Repository, data pilotData, binding projectionSource, input artifact.Content, check projectionCheck, started time.Time, before processmeasure.Use, write bool) (PilotConditioning, error) {
	var result PilotConditioning
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, input.Descriptor.ID, projectionNode)
	if err != nil {
		return result, err
	}

	if found {
		return q.replayProjection(ctx, store, data, binding, input.Descriptor.ID, prior, check)
	}
	if !write {
		return result, errors.New("evaluation: missing comparison projection")
	}
	result, stage := q.projection(data, input.Descriptor.ID, binding)
	var ids []artifact.ID
	for i, arm := range data.report.Pool {
		row := projectionArm{Name: arm.Name, Failure: arm.Failure}
		if arm.Failure == "" {
			matrices, err := data.project(ctx, store, arm)
			if err != nil {
				return result, err
			}
			if err := data.checkMatrices(i == 0, matrices, check); err != nil {
				return result, err
			}
			content, err := artifact.JSONContent(projectionOutput, matrices)
			if err != nil {
				return result, err
			}
			row.Rows = content.Descriptor.ID
			if !slices.Contains(ids, row.Rows) {
				if _, err := artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-rows/" + row.Rows.String(), Contents: []artifact.Content{content}}); err != nil {
					return result, err
				}
				ids = append(ids, row.Rows)
			}
		}
		result.Arms = append(result.Arms, row)
	}
	after, measured, err := processmeasure.ReadUse()
	if err != nil || !measured {
		return result, errors.Join(err, errors.New("evaluation: missing projection CPU cost"))
	}
	result.CPU, result.Wall = after.CPU-before.CPU, time.Since(started)
	report, err := artifact.JSONContent(projectionReport, result)
	if err != nil {
		return result, err
	}
	stage.Outputs = []runrecord.StageBinding{{Port: "matrices", Artifacts: append([]artifact.ID{report.Descriptor.ID}, ids...)}}
	_, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{input, report}, nil)
	return result, err
}

func (q QualifiedRelease) projection(data pilotData, id artifact.ID, source projectionSource) (PilotConditioning, runrecord.StageReceipt) {
	result := PilotConditioning{Input: id, Pool: data.report.Input, Requests: q.requests, Width: q.nativeWidth, Development: len(data.requests.Development)}
	result.Positions = len(data.requests.Negative.Native.IDs)
	for _, pair := range data.requests.Development {
		result.Positions += len(pair.Native.IDs)
	}
	stage := runrecord.StageReceipt{Recipe: q.slice.Declaration.Native.Recipe, Node: projectionNode, Operation: result.Input, Attempt: 1, State: runrecord.StageCompleted,
		Inputs: []runrecord.StageBinding{{Port: "pool", Artifacts: []artifact.ID{data.stage, q.requests, source.Environment}}}}

	return result, stage
}

func (q QualifiedRelease) replayProjection(ctx context.Context, store artifact.Reader, data pilotData, source projectionSource, id artifact.ID, prior runrecord.StageReceipt, check projectionCheck) (PilotConditioning, error) {
	result, stage := q.projection(data, id, source)

	if prior.State != stage.State || prior.Node != stage.Node || prior.Recipe != stage.Recipe || prior.Operation != stage.Operation ||
		len(prior.Inputs) != 1 || prior.Inputs[0].Port != "pool" || !slices.Equal(prior.Inputs[0].Artifacts, stage.Inputs[0].Artifacts) ||
		len(prior.Outputs) != 1 || prior.Outputs[0].Port != "matrices" || len(prior.Outputs[0].Artifacts) == 0 {
		return result, errors.New("evaluation: incompatible projection stage")
	}
	saved, err := artifact.RequireJSON[PilotConditioning](ctx, store, projectionReport, prior.Outputs[0].Artifacts[0])
	if err != nil || saved.Input != result.Input || saved.Pool != result.Pool || saved.Requests != q.requests || saved.Width != result.Width ||
		saved.Development != result.Development || saved.Positions != result.Positions || len(saved.Arms) != len(data.report.Pool) || saved.Wall <= 0 || saved.CPU < 0 {
		return result, errors.Join(err, errors.New("evaluation: stale projection report"))
	}
	result = saved
	var ids []artifact.ID
	for i, arm := range data.report.Pool {
		row := result.Arms[i]
		if row.Name != arm.Name || row.Failure != arm.Failure || row.Rows.Valid() != (arm.Failure == "") {
			return result, errors.New("evaluation: changed projection arm")
		}
		if arm.Failure != "" {
			continue
		}
		matrices, err := artifact.RequireJSON[[][]byte](ctx, store, projectionOutput, row.Rows)
		if err != nil {
			return result, err
		}
		if err := data.checkMatrices(i == 0, matrices, check); err != nil {
			return result, err
		}
		if !slices.Contains(ids, row.Rows) {
			ids = append(ids, row.Rows)
		}
	}
	if !slices.Equal(ids, prior.Outputs[0].Artifacts[1:]) {
		return result, errors.New("evaluation: missing or reordered projection outputs")
	}
	return result, nil
}
