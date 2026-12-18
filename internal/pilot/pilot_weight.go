package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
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
	run, err := runrecord.RequireExactRun(ctx, store, claim.Draws.Draws[0].Run)
	if err != nil {
		return zero, err
	}
	campaign, err := q.replaySearchJudge(ctx, store, claim.Search, claim.Draws, replay, run.CodeCommit)
	if err != nil {
		return zero, err
	}
	result, err := q.JudgeProbes(ctx, roots, campaign, claim.Draws, sites, replay, check, nil)
	if err != nil || result.Receipt != id {
		return zero, errors.Join(err, errors.New("evaluation: probe replay changed"))
	}
	return result, nil
}

// replaySearchJudge takes the answerer's definition from its original
// development pass. The native generator's evidence names a different model.
func (q QualifiedRelease) replaySearchJudge(ctx context.Context, store artifact.Repository, id artifact.ID, draws PilotDraws, replay pilotReplay, build string) (*evaluation.Campaign, error) {
	search, err := artifact.RequireJSON[PilotSearch](ctx, store, searchContract, id)
	if err != nil || search.Slice != q.slice.Declaration.ID || search.Receipt.Valid() {
		return nil, errors.Join(err, errors.New("evaluation: changed development search"))
	}
	pass, err := artifact.RequireJSON[pilotPass](ctx, store, passContract, search.Pass)
	if err != nil {
		return nil, err
	}
	return pass.Judged.replayCampaign(ctx, store, replay(draws, q.native.Judge), q.native.Judge, build)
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

var weightPackageContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-weight-package/v3"}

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
	report, err := artifact.JSONContent(weightPackageContract, p)
	if err != nil {
		return p, err
	}
	p.Receipt = report.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-weight-package/" + p.Receipt.String(), Contents: []artifact.Content{report}, Lineage: artifact.DependencyLineage(p.Receipt, v.Receipt, v.Teacher, v.Patch, env)})
	return p, err
}

// weightDraws assigns the next two blocks of the original shuffle without
// resampling. Each block has the minimum independent families for a grouped
// gain to be detectable. A source seed is never an arm's generation seed.
func (s TIFASample) weightDraws(fresh []evaluation.TIFAItem) (depth, retained []DevelopmentDraw, sources []uint64, err error) {
	n := evaluation.GroupedGainRule().FewestFamilies
	if s.Cases == 0 || len(s.Items) != s.Cases || len(fresh) < 2*n || s.Eligible != len(fresh)+s.Cases {
		return nil, nil, nil, errors.New("evaluation: insufficient independent weight families")
	}
	return weightFamilies(s.Items, fresh[:2*n])
}

func weightFamilies(prior, items []evaluation.TIFAItem) (depth, retained []DevelopmentDraw, sources []uint64, err error) {
	n := evaluation.GroupedGainRule().FewestFamilies
	seen := map[string]bool{}
	for _, item := range slices.Concat(prior, items) {
		if item.ID == "" || item.Caption == "" || len(item.Questions) == 0 {
			return nil, nil, nil, errors.New("evaluation: missing weight question")
		}
		for _, key := range append(familyKeys(item), "id:"+item.ID) {
			if seen[key] {
				return nil, nil, nil, errors.New("evaluation: overlapping weight families")
			}
			seen[key] = true
		}
	}
	seeds := map[uint64]bool{}
	seed := func(role, id string) uint64 {
		// The request JSON round trip preserves the same uint32 range as
		// the original MOSS draws.
		v := uint64(uint32(artifact.HashUniform(role, id)))
		if seeds[v] {
			err = errors.New("evaluation: repeated weight draw seed")
		}
		seeds[v] = true
		return v
	}
	for i, item := range items {
		draw := DevelopmentDraw{Family: item.ID, Seed: seed("paired weight draw", item.ID), Item: item}
		if i < n {
			depth = append(depth, draw)
			sources = append(sources, seed("native depth source", item.ID))
		} else {
			retained = append(retained, draw)
		}
	}
	return depth, retained, sources, err
}

// weightPanel uses the unchanged native request for both arms, with only
// the prompt and seed replaced. For depth, first draw each prompt natively
// at SourceSeeds and give both arms the same resulting control picture.
type weightPanel struct {
	Package     artifact.ID             `json:"package"`
	Scorecard   artifact.ID             `json:"scorecard"`
	Control     artifact.ID             `json:"control"`
	Base        artifact.ID             `json:"base"`
	Teacher     artifact.ID             `json:"teacher"`
	Adapter     artifact.ID             `json:"adapter"`
	Graph       artifact.ID             `json:"graph"`
	Template    artifact.ID             `json:"template"`
	Judge       evaluation.MediaRuntime `json:"judge"`
	Build       string                  `json:"build"`
	Depth       []DevelopmentDraw       `json:"depth"`
	Retention   []DevelopmentDraw       `json:"retention"`
	SourceSeeds []uint64                `json:"source_seeds"`
}

func readWeightPackage(ctx context.Context, store artifact.Reader, id, base, control artifact.ID) (PilotWeight, ProbeResult, error) {
	p, err := artifact.RequireJSON[WeightPackage](ctx, store, weightPackageContract, id)
	if err != nil || p.Receipt.Valid() || p.Graph.Kind() != artifact.KindProfile || p.Adapter.Kind() != artifact.KindFile || p.Unchanged <= 0 || p.Channels <= 0 || p.Build == "" || p.Environment.Kind() != artifact.KindEvidence {
		return PilotWeight{}, ProbeResult{}, errors.Join(err, errors.New("evaluation: missing assembled package"))
	}
	fit, err := artifact.RequireJSON[PilotWeight](ctx, store, pilotWeightContract, p.Fit)
	if err != nil || fit.Receipt.Valid() || fit.Package != nil || base.Kind() != artifact.KindRecipe || fit.Base != base || fit.Teacher.Kind() != artifact.KindFile ||
		fit.Patch.Kind() != artifact.KindFile || fit.Teacher == fit.Patch || fit.Teacher == p.Adapter || fit.Patch == p.Adapter || fit.Rank <= 0 || fit.Rank >= fit.TeacherRank || fit.Site == "" {
		return PilotWeight{}, ProbeResult{}, errors.Join(err, errors.New("evaluation: incompatible weight fit"))
	}
	probe, err := artifact.RequireJSON[ProbeResult](ctx, store, probeResultContract, fit.Probe)
	w := probe.Draws.Witness
	if err != nil || !control.Valid() || probe.Panel != control || probe.Receipt.Valid() || w.Arm != "native" || w.Failure != "" || w.Request.Kind() != artifact.KindFile || w.Image.Kind() != artifact.KindOutput ||
		probe.Judged.Judge.Model.Kind() != artifact.KindModel || probe.Judged.Judge.Recipe.Kind() != artifact.KindRecipe || probe.Judged.Judge.Projection.Kind() != artifact.KindRecipe {
		return PilotWeight{}, ProbeResult{}, errors.Join(err, errors.New("evaluation: changed weight control panel"))
	}
	fit.Receipt, p.Receipt, fit.Package = p.Fit, id, &p
	return fit, probe, nil
}

// WeightInputs reopens the frozen patch and its native development witness
// without reading the audit panel, solving again or publishing new weights.
func (q QualifiedRelease) WeightInputs(ctx context.Context, store artifact.Reader, id artifact.ID) (PilotWeight, artifact.Content, PilotDraw, error) {
	fit, probe, err := readWeightPackage(ctx, store, id, q.binding.Generator, q.native.Panel)
	if err != nil || probe.Judged.Judge != q.native.Judge {
		return PilotWeight{}, artifact.Content{}, PilotDraw{}, errors.Join(err, errors.New("evaluation: unbound weight development control"))
	}
	patch, err := artifact.RequireTypedContent(ctx, store, fit.Patch)
	if err != nil || weightPatchContract.ValidateContent(patch, fit.Patch) != nil || len(patch.Data) != fit.Bytes {
		return PilotWeight{}, artifact.Content{}, PilotDraw{}, errors.Join(err, errors.New("evaluation: changed weight patch"))
	}
	return fit, patch, probe.Draws.Witness, nil
}

func weightTemplate(template artifact.Content) (map[string]json.RawMessage, error) {
	var settings map[string]json.RawMessage
	if json.Unmarshal(template.Data, &settings) != nil || settings["prompt"] == nil || settings["seed"] == nil ||
		settings["control"] != nil || settings["adapter"] != nil || settings["adapters"] != nil {
		return nil, errors.New("evaluation: expected unedited native weight template")
	}
	return settings, nil
}

// FreezeWeightPanel binds a previously assembled package to the native
// generator and judge of its probe without rendering or opening an audit.
func (s TIFASample) FreezeWeightPanel(ctx context.Context, store artifact.Repository, id artifact.ID, build string) (artifact.ID, error) {
	var zero artifact.ID
	selected, err := s.identity()
	if err != nil || selected != s.Selection || build == "" {
		return zero, errors.Join(err, errors.New("evaluation: changed scorecard sample or missing build"))
	}
	fit, probe, err := readWeightPackage(ctx, store, id, s.native, s.Control)
	if err != nil {
		return zero, err
	}
	p := fit.Package
	template, err := artifact.RequireTypedContent(ctx, store, probe.Draws.Witness.Request)
	if err != nil {
		return zero, err
	}
	if _, err = weightTemplate(template); err != nil {
		return zero, err
	}
	v := weightPanel{Package: id, Scorecard: s.Selection, Control: s.Control, Base: fit.Base, Teacher: fit.Teacher, Adapter: p.Adapter, Graph: p.Graph, Template: template.Descriptor.ID, Judge: probe.Judged.Judge, Build: build}
	v.Depth, v.Retention, v.SourceSeeds, err = s.weightDraws(s.remaining)
	if err != nil {
		return zero, err
	}
	content, err := artifact.JSONContent(weightPanelContract, v)
	if err != nil {
		return zero, err
	}
	key := content.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-weight-panel/" + key.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(key, id, p.Fit, fit.Probe, v.Template)})
	return key, err
}
