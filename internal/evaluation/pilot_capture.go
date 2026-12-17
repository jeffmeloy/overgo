package evaluation

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

type captureEncoder func(context.Context, [][]int) ([][]float32, uint64, time.Duration, error)

type captureSource struct {
	Requests    artifact.ID `json:"requests"`
	Recipe      artifact.ID `json:"recipe"`
	Kernels     artifact.ID `json:"kernels"`
	Environment artifact.ID `json:"environment"`
	Build       string      `json:"build"`
	Width       int         `json:"width"`
	Comparison  bool        `json:"comparison,omitempty"`
}

// PilotCapture reports the original cost even on replay. Stage binds the attempt and its predecessors.
type PilotCapture struct {
	Stage        artifact.ID   `json:"stage,omitzero"`
	Reused       bool          `json:"reused,omitempty"`
	Attempts     uint32        `json:"attempts"`
	Positions    int           `json:"positions"`
	FitPositions int           `json:"fit_positions"`
	Width        int           `json:"width"`
	Peak         uint64        `json:"peak_device_bytes"`
	Device       time.Duration `json:"device_ns"`
	Wall         time.Duration `json:"wall_ns"`
	CPU          time.Duration `json:"cpu_ns"`
}

// captureRows keeps one little-endian F32 matrix per request, in the order
// negative, fit, development. Requests binds the case, family, role and token
// mask of every matrix. Only fit content enters the solver.
type captureRows struct {
	Operation artifact.ID  `json:"operation"`
	Cost      PilotCapture `json:"cost"`
	Matrices  [][]byte     `json:"matrices,omitempty"`
}

var (
	captureInput  = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/conditioning-capture/v1"}
	captureOutput = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/conditioning-rows/v1"}
)

func (r pilotRequests) sequences(donor bool) ([][]int, int) {
	var sequences [][]int
	var positions int
	for _, pair := range r.Fit {
		for _, content := range pair.Content {
			if content {
				positions++
			}
		}
	}
	for _, pairs := range [][]pilotPair{{r.Negative}, r.Fit, r.Development} {
		for _, pair := range pairs {
			seq := pair.Native
			if donor {
				seq = pair.Donor
			}
			sequences = append(sequences, seq.IDs)
		}
	}
	return sequences, positions
}

func (r captureRows) check(op artifact.ID, ids [][]int, expected PilotCapture, comparison bool) error {
	c := r.Cost
	if r.Operation != op || c.Attempts != expected.Attempts || c.Width != expected.Width || c.Width <= 0 ||
		c.Positions != expected.Positions || c.FitPositions != expected.FitPositions || c.FitPositions < 0 || (c.FitPositions == 0) != comparison ||
		c.Peak == 0 || c.Device <= 0 || c.Device > c.Wall || c.CPU < 0 || len(r.Matrices) != len(ids) {
		return errors.New("evaluation: stale or incomplete conditioning capture")
	}
	for i, b := range r.Matrices {
		if len(ids[i]) == 0 || len(b) != len(ids[i])*c.Width*binaryschema.Uint32Bytes {
			return fmt.Errorf("evaluation: incomplete hidden rows at request %d", i)
		}
		for len(b) != 0 {
			if !checked.Finite32(binaryschema.LittleEndian.Float32(b)) {
				return fmt.Errorf("evaluation: nonfinite hidden row at request %d", i)
			}
			b = b[binaryschema.Uint32Bytes:]
		}
	}
	return nil
}

func (s captureSource) expected(ids [][]int, fit int, attempt uint32) PilotCapture {
	cost := PilotCapture{Width: s.Width, FitPositions: fit, Attempts: attempt}
	for _, seq := range ids {
		cost.Positions += len(seq)
	}
	return cost
}

const conditioningNode = "conditioning"

func (s captureSource) completed(ctx context.Context, store artifact.Reader, previous runrecord.StageReceipt, op artifact.ID, ids [][]int, fit int) (captureRows, error) {
	if previous.State != runrecord.StageCompleted || previous.Operation != op || previous.Node != conditioningNode || previous.Recipe != s.Recipe ||
		len(previous.Inputs) != 1 || previous.Inputs[0].Port != "source" || !slices.Equal(previous.Inputs[0].Artifacts, []artifact.ID{s.Requests, s.Kernels, s.Environment}) ||
		len(previous.Outputs) != 1 || previous.Outputs[0].Port != "rows" || len(previous.Outputs[0].Artifacts) != 1 {
		return captureRows{}, errors.New("evaluation: incompatible conditioning stage")
	}
	saved, err := artifact.RequireJSON[captureSource](ctx, store, captureInput, op)
	if err != nil || saved != s {
		return captureRows{}, errors.Join(err, errors.New("evaluation: changed capture source"))
	}
	result, err := artifact.RequireJSON[captureRows](ctx, store, captureOutput, previous.Outputs[0].Artifacts[0])
	if err != nil {
		return captureRows{}, err
	}
	return result, result.check(op, ids, s.expected(ids, fit, previous.Attempt), s.Comparison)
}

// capture reuses only a complete matching tower. The stage chain retains a failed
// attempt's charge even when a later attempt succeeds.
func (s captureSource) capture(ctx context.Context, store artifact.Repository, env runrecord.Environment, ids [][]int, fit int, encode captureEncoder) (PilotCapture, error) {
	var cost PilotCapture
	input, err := artifact.JSONContent(captureInput, s)
	if err != nil {
		return cost, err
	}
	op := input.Descriptor.ID
	previous, found, err := runrecord.ResolveStageReceipt(ctx, store, op, conditioningNode)
	if err != nil {
		return cost, err
	}
	if found && previous.State == runrecord.StageCompleted {
		result, err := s.completed(ctx, store, previous, op, ids, fit)
		if err != nil {
			return cost, err
		}
		cost = result.Cost
		cost.Stage, cost.Reused = previous.ID, true
		return cost, nil
	}
	if encode == nil {
		return cost, errors.New("evaluation: missing captured conditioning")
	}
	cost = s.expected(ids, fit, previous.Attempt+1)
	stage := runrecord.StageReceipt{Operation: op, Recipe: s.Recipe, Node: conditioningNode, State: runrecord.StageAdmitted, Attempt: cost.Attempts,
		Inputs: []runrecord.StageBinding{{Port: "source", Artifacts: []artifact.ID{s.Requests, s.Kernels, s.Environment}}}}
	// The kernel manifest is a checkout file verified by loadMOSSDevelopment.
	// Its digest, unlike the stored requests, may be new to this store.
	if _, err := runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{input}, []artifact.Descriptor{{ID: s.Kernels}}); err != nil {
		return cost, err
	}
	stage.State = runrecord.StageRunning
	if _, err := runrecord.PublishStageReceipt(ctx, store, stage, nil, nil); err != nil {
		return cost, err
	}
	began := time.Now()
	before, measured, err := processmeasure.ReadUse()
	var matrices [][]float32
	if err == nil && measured {
		matrices, cost.Peak, cost.Device, err = encode(ctx, ids)
	}
	after, read, readErr := processmeasure.ReadUse()
	cost.Wall = time.Since(began)
	cost.CPU = after.CPU - before.CPU
	err = errors.Join(err, readErr)
	if !measured || !read {
		err = errors.Join(err, errors.New("evaluation: missing conditioning CPU measurement"))
	}
	if actual, checkErr := env.Ran(); checkErr != nil || actual.ID != s.Environment {
		err = errors.Join(err, checkErr, errors.New("evaluation: changed capture runtime libraries"))
	}
	result := captureRows{Operation: op, Cost: cost}
	if err == nil {
		for _, row := range matrices {
			result.Matrices = append(result.Matrices, binaryschema.LittleEndian.Float32s(row))
		}
		err = result.check(op, ids, cost, s.Comparison)
	}
	stage.State = runrecord.StageCompleted
	if err != nil {
		stage.State, stage.Failure = runrecord.StageFailed, err.Error()
		result.Matrices = nil
	}
	out, writeErr := artifact.JSONContent(captureOutput, result)
	if writeErr != nil {
		return cost, errors.Join(err, writeErr)
	}
	stage.Outputs = []runrecord.StageBinding{{Port: "rows", Artifacts: []artifact.ID{out.Descriptor.ID}}}
	saved, writeErr := runrecord.PublishStageReceipt(context.WithoutCancel(ctx), store, stage, []artifact.Content{out}, nil)
	cost.Stage = saved.ID
	return cost, errors.Join(err, writeErr)
}

// CapturePilots runs the smaller donor first and preserves both roles and the negative control.
func (q QualifiedRelease) CapturePilots(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, donor, native captureEncoder) ([]PilotCapture, error) {
	requests, err := artifact.RequireJSON[pilotRequests](ctx, store, requestContract, q.requests)
	if err != nil || requests.Baseline != q.baseline || !q.baseline.Valid() || build == "" || env.ValidateIdentity() != nil {
		return nil, errors.Join(err, errors.New("evaluation: unbound conditioning requests"))
	}
	d := q.slice.Declaration
	source := captureSource{Requests: q.requests, Kernels: d.Kernels, Environment: env.ID, Build: build}
	var captures []PilotCapture
	for _, side := range []struct {
		recipe artifact.ID
		width  int
		run    captureEncoder
	}{{d.Control.Recipe, q.donorWidth, donor}, {d.Native.Recipe, q.nativeWidth, native}} {
		source.Recipe, source.Width = side.recipe, side.width
		seq, fit := requests.sequences(side.recipe == d.Control.Recipe)
		cost, err := source.capture(ctx, store, env, seq, fit, side.run)
		captures = append(captures, cost)
		if err != nil {
			return captures, fmt.Errorf("evaluation: capture %s stage %s: %w", side.recipe, cost.Stage, err)
		}
	}
	return captures, nil
}
