package evaluation

import (
	"context"
	"errors"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/processmeasure"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
)

// PilotWeight records the single-site fit and both errors against the original
// additive teacher signal. It gives no credit for a served task or retention.
type PilotWeight struct {
	Package     *WeightPackage `json:"package,omitempty"`
	Receipt     artifact.ID    `json:"receipt,omitzero"`
	Input       artifact.ID    `json:"input"`
	Base        artifact.ID    `json:"base"`
	Probe       artifact.ID    `json:"probe"`
	Teacher     artifact.ID    `json:"teacher"`
	Site        string         `json:"site"`
	Capture     artifact.ID    `json:"capture"`
	Patch       artifact.ID    `json:"patch"`
	Rows        int            `json:"positions"`
	TeacherRank int            `json:"teacher_rank"`
	Rank        int            `json:"rank"`
	Bytes       int            `json:"patch_bytes"`
	Explicit    float64        `json:"explicit_relative_l2"`
	Reloaded    float64        `json:"bf16_relative_l2"`
	Wall        time.Duration  `json:"wall_ns"`
	CPU         time.Duration  `json:"cpu_ns"`
}

// replayProbe uses the original development judge identity with the build
// that rendered the interventions. No live model participates in replay.
func (q QualifiedRelease) replayProbe(ctx context.Context, store artifact.Repository, roots dataroot.Roots, id artifact.ID, sites [2]string, replay pilotReplay, check projectionCheck) (ProbeResult, error) {
	var zero ProbeResult
	claim, err := artifact.RequireJSON[ProbeResult](ctx, store, probeResultContract, id)
	if err != nil || claim.Receipt.Valid() || len(claim.Draws.Draws) == 0 || claim.Search != claim.Draws.Projection || claim.Judged.Judge != q.native.Judge {
		return zero, errors.Join(err, errors.New("evaluation: invalid probe receipt"))
	}
	search, err := artifact.RequireJSON[PilotSearch](ctx, store, searchContract, claim.Search)
	if err != nil {
		return zero, err
	}
	pass, err := artifact.RequireJSON[pilotPass](ctx, store, passContract, search.Pass)
	if err != nil {
		return zero, err
	}
	run, err := runrecord.RequireExactRun(ctx, store, claim.Draws.Draws[0].Run)
	if err != nil {
		return zero, err
	}
	campaign, err := pass.Judged.replayCampaign(ctx, store, replay(claim.Draws, q.native.Judge), q.native.Judge, run.CodeCommit)
	if err != nil {
		return zero, err
	}
	result, err := q.JudgeProbes(ctx, roots, campaign, claim.Draws, sites, replay, check, nil)
	if err != nil || result.Receipt != id {
		return zero, errors.Join(err, errors.New("evaluation: probe replay changed"))
	}
	return result, nil
}

// nativeOperands checks that both interventions saw the same pre-edit
// operands. Use the native pair once, even though two draws observed it.
func (p ProbeResult) nativeOperands(ctx context.Context, store artifact.Reader, site string) ([]representation.ProjectionReading, error) {
	var rows []representation.ProjectionReading
	for _, arm := range []string{"ridge", "shuffled-match"} {
		count := 0
		for _, d := range p.Draws.Draws {
			if d.Arm != site+"/"+arm {
				continue
			}
			if count >= len(p.Native) || d.Case != p.Native[count].Case || d.Request != p.Native[count].Request || d.Failure != "" {
				return nil, errors.New("evaluation: wrong development pair")
			}
			r, err := artifact.RequireJSON[representation.ProjectionReading](ctx, store, probeReading, d.Reading)
			if err != nil || r.Site != site {
				return nil, errors.Join(err, errors.New("evaluation: wrong teacher site"))
			}
			if arm == "ridge" {
				r.NativeOutput, r.DonorInput, r.DonorOutput, r.Output = nil, nil, nil, nil
				rows = append(rows, r)
			} else if a := rows[count]; a.Program != r.Program || a.Rows != r.Rows || a.Inputs != r.Inputs || a.Outputs != r.Outputs || !slices.Equal(a.Input, r.Input) || !slices.Equal(a.WeightBF16, r.WeightBF16) {
				return nil, errors.New("evaluation: native operands changed between controls")
			}
			count++
		}
		if count != 2 || len(p.Native) != count {
			return nil, errors.New("evaluation: missing paired probe inputs")
		}
	}
	return rows, nil
}

type weightInput struct {
	Probe       artifact.ID `json:"probe"`
	Base        artifact.ID `json:"base"`
	Teacher     artifact.ID `json:"teacher"`
	Factors     artifact.ID `json:"factors"`
	Environment artifact.ID `json:"environment"`
	Site        string      `json:"site"`
	Build       string      `json:"build"`
}

var weightInputContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-weight-input/v1"}
var pilotWeightContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-weight/v1"}
var weightPatchContract = artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "application/vnd.safetensors", Schema: "overgo/pilot-weight-patch/v1"}

// WeightTeacher pairs a file's factors with a checked export at the same site.
type WeightTeacher struct {
	ID       artifact.ID
	Factors  composition.ThinMap
	Export   func(composition.ThinMap) ([]byte, composition.ThinMap, error)
	Assemble func(artifact.Content) (WeightPackage, error)
}

// CompilePilotWeight compresses just the teacher's attention projection using
// development inputs. With a frozen fit instead of a probe, it requires
// exact replay of the prior stage before assembling the complete adapter.
func (q QualifiedRelease) CompilePilotWeight(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, probe, frozen artifact.ID, sites [2]string, replay pilotReplay, check projectionCheck, load func(string) (WeightTeacher, error)) (PilotWeight, error) {
	const node = "pilot-weight"
	v := PilotWeight{Base: q.binding.Generator, Probe: probe, Site: sites[1]}
	packagingBuild := build
	if frozen.Valid() {
		fit, err := artifact.RequireJSON[PilotWeight](ctx, store, pilotWeightContract, frozen)
		if err != nil || probe.Valid() || fit.Base != v.Base || fit.Site != v.Site || fit.Receipt.Valid() || fit.Package != nil || build == "" {
			return v, errors.Join(err, errors.New("evaluation: incompatible frozen weight fit"))
		}
		in, err := artifact.RequireJSON[weightInput](ctx, store, weightInputContract, fit.Input)
		if err != nil {
			return v, err
		}
		v.Probe, probe, build = fit.Probe, fit.Probe, in.Build
	}

	started := time.Now()
	before, ok, err := processmeasure.ReadUse()
	if err != nil || !ok || build == "" || load == nil {
		return v, errors.Join(err, errors.New("evaluation: incomplete teacher fit"))
	}
	source, err := load(v.Site)
	if err != nil || source.ID.Kind() != artifact.KindFile || source.Export == nil {
		return v, errors.Join(err, errors.New("evaluation: missing projection teacher"))
	}
	teacher, f := source.ID, source.Factors
	v.Teacher, v.TeacherRank = teacher, len(f.Values)
	panel, err := q.replayProbe(ctx, store, roots, probe, sites, replay, check)
	if err != nil {
		return v, err
	}
	env, err := runrecord.CurrentEnvironment("cpu", "go-host")
	if err != nil {
		return v, err
	}
	if err = env.Publish(ctx, store, node); err != nil {
		return v, err
	}
	factors, err := artifact.JSONID(artifact.KindProfile, f)
	if err != nil {
		return v, err
	}
	input, err := artifact.JSONContent(weightInputContract, weightInput{probe, v.Base, teacher, factors, env.ID, v.Site, build})
	if err != nil {
		return v, err
	}
	v.Input = input.Descriptor.ID
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, v.Input, node)
	if err != nil {
		return v, err
	}
	if frozen.Valid() && (!found || source.Assemble == nil) {
		return v, errors.New("evaluation: missing frozen teacher stage or assembler")
	}

	var capture artifact.Content
	if found {
		if len(prior.Outputs) != 1 || len(prior.Outputs[0].Artifacts) != 3 {
			return v, errors.New("evaluation: incomplete weight export")
		}
		saved, err := artifact.RequireJSON[PilotWeight](ctx, store, pilotWeightContract, prior.Outputs[0].Artifacts[0])
		if err != nil || saved.Wall <= 0 || saved.CPU < 0 || saved.Rows <= 0 {
			return v, errors.Join(err, errors.New("evaluation: missing weight fit charges"))
		}
		v.Wall, v.CPU, v.Rows = saved.Wall, saved.CPU, saved.Rows
		capture, err = artifact.RequireTypedContent(ctx, store, saved.Capture)
		if err != nil {
			return v, err
		}
	} else {
		rows, err := panel.nativeOperands(ctx, store, v.Site)
		if err != nil {
			return v, err
		}
		for _, r := range rows {
			v.Rows += r.Rows
		}
		capture, err = f.CaptureResidual(v.Base, teacher, rows)
		if err != nil {
			return v, err
		}
	}
	v.Capture = capture.Descriptor.ID
	candidate, err := f.CompileResidual(capture)
	if err != nil {
		return v, err
	}
	v.Rank = len(candidate.Values)
	v.Explicit, err = candidate.ResidualError(capture)
	if err != nil {
		return v, err
	}
	data, loaded, err := source.Export(candidate)
	if err != nil {
		return v, err
	}
	v.Reloaded, err = loaded.ResidualError(capture)
	if err != nil {
		return v, err
	}
	patch, err := weightPatchContract.ContentBytes(data)
	if err != nil {
		return v, err
	}
	v.Patch, v.Bytes = patch.Descriptor.ID, len(data)
	if !found {
		after, ok, err := processmeasure.ReadUse()
		if err != nil || !ok {
			return v, errors.Join(err, errors.New("evaluation: missing weight fit cost"))
		}
		v.Wall, v.CPU = time.Since(started), after.CPU-before.CPU
	}
	report, err := artifact.JSONContent(pilotWeightContract, v)
	if err != nil {
		return v, err
	}
	v.Receipt = report.Descriptor.ID
	stage := runrecord.StageReceipt{Node: node, Recipe: v.Base, Operation: v.Input, Attempt: 1, State: runrecord.StageCompleted,
		Inputs:  []runrecord.StageBinding{{Port: "sources", Artifacts: []artifact.ID{probe, teacher, env.ID}}},
		Outputs: []runrecord.StageBinding{{Port: "fit", Artifacts: []artifact.ID{v.Receipt, v.Capture, v.Patch}}}}
	if found {
		expected, err := runrecord.NewStageReceipt(stage)
		if err != nil || expected.ID != prior.ID || frozen.Valid() && frozen != v.Receipt {
			return v, errors.Join(err, errors.New("evaluation: weight export changed"))
		}
		held, err := artifact.RequireTypedContent(ctx, store, v.Patch)
		if err != nil || weightPatchContract.ValidateContent(held, v.Patch) != nil || !slices.Equal(held.Data, data) {
			return v, errors.Join(err, errors.New("evaluation: missing exported bytes"))
		}
		if frozen.Valid() {
			p, err := v.assemble(ctx, store, source, loaded, held, env.ID, packagingBuild)
			if err != nil {
				return v, err
			}
			v.Package = &p
		}
		return v, nil
	}
	_, batch, err := runrecord.PrepareStageReceipt(ctx, store, stage, []artifact.Content{input, capture, patch, report}, nil)
	if err != nil {
		return v, err
	}
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(v.Capture, v.Base, teacher, probe)...)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(v.Patch, v.Capture)...)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(v.Receipt, v.Input, v.Patch, v.Capture)...)
	_, err = artifact.CommitBatch(ctx, store, batch)
	return v, err
}

// WeightPackage identifies a reproducible full adapter without storing
// another copy of the untouched teacher weights.
type WeightPackage struct {
	Receipt         artifact.ID `json:"receipt,omitzero"`
	Fit             artifact.ID `json:"fit"`
	Adapter         artifact.ID `json:"adapter"`
	Unchanged       int         `json:"unchanged_tensors"`
	Graph           artifact.ID `json:"shared_graph"`
	Channels        int         `json:"control_channels"`
	ProjectionError float64     `json:"bf16_projection_relative_frobenius"`
	Build           string      `json:"build"`
	Environment     artifact.ID `json:"environment"`
}

func (v PilotWeight) assemble(ctx context.Context, store artifact.Repository, source WeightTeacher, loaded composition.ThinMap, patch artifact.Content, env artifact.ID, build string) (WeightPackage, error) {
	p, err := source.Assemble(patch)
	if err != nil || p.Receipt.Valid() || p.Adapter.Kind() != artifact.KindFile || p.Adapter == v.Teacher || p.Adapter == v.Patch || p.Unchanged <= 0 || p.Graph.Kind() != artifact.KindProfile || p.Channels <= 0 {
		return p, errors.Join(err, errors.New("evaluation: incomplete control adapter"))
	}
	p.ProjectionError, err = loaded.AdapterError(source.Factors)
	if err != nil {
		return p, err
	}
	p.Fit, p.Build, p.Environment = v.Receipt, build, env
	report, err := artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "overgo/pilot-weight-package/v3"), p)
	if err != nil {
		return p, err
	}
	p.Receipt = report.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-weight-package/" + p.Receipt.String(), Contents: []artifact.Content{report}, Lineage: artifact.DependencyLineage(p.Receipt, v.Receipt, v.Teacher, v.Patch, env)})
	return p, err
}
