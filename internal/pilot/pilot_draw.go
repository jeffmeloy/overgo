package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
)

// PilotPrompt holds a native token sequence and its full projection matrix.
type PilotPrompt struct {
	IDs    []int
	Hidden []float32
}

// PilotPicture carries one replayed native request with its experimental inputs.
type PilotPicture struct {
	Request            []byte
	Positive, Negative PilotPrompt
	Index, Total       int
	probe              *pilotIntervention
}

type pilotRenderer func(context.Context, PilotPicture) (artifact.Content, uint64, time.Duration, error)

type drawPanel struct {
	stage, recipe artifact.ID
	report        PilotConditioning
	pool          PilotSolve
	requests      pilotRequests
	branches      map[artifact.ID][]PilotPrompt
	held          PilotDraw
	// budget limits additional device work after capture, including replayed attempts.
	budget time.Duration
}

// openDraws checks the entire projection, including failed arms, before any GPU work.
func (q QualifiedRelease) openDraws(ctx context.Context, store artifact.Reader, id artifact.ID, check projectionCheck) (drawPanel, error) {
	var panel drawPanel
	source, err := artifact.RequireJSON[projectionSource](ctx, store, projectionInput, id)
	if err != nil || source.Build == "" || check == nil {
		return panel, errors.Join(err, errors.New("evaluation: missing projection source"))
	}
	if _, err := runrecord.RequireEnvironment(ctx, store, source.Environment); err != nil {
		return panel, err
	}
	content, err := artifact.RequireTypedContent(ctx, store, source.Pool)
	if err != nil {
		return panel, err
	}
	pool, err := runrecord.ParseStageReceipt(content.Data)
	if err != nil || pool.ID != source.Pool {
		return panel, errors.Join(err, errors.New("evaluation: missing pilot pool stage"))
	}
	data, err := q.completedPool(ctx, store, pool.Operation)
	if err != nil || data.stage != source.Pool {
		return panel, errors.Join(err, errors.New("evaluation: stale projection pool"))
	}
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, id, projectionNode)
	if err != nil || !found {
		return panel, errors.Join(err, errors.New("evaluation: missing projection stage"))
	}
	return q.loadPanel(ctx, store, data, source, id, stage, check)
}

// collect appends each prompt only after its token and state checks pass.
func (check projectionCheck) collect(prompts *[]PilotPrompt) projectionCheck {
	return func(index int, ids []int, hidden []float32) error {
		if err := check(index, ids, hidden); err != nil {
			return err
		}
		*prompts = append(*prompts, PilotPrompt{ids, hidden})
		return nil
	}
}

func (q QualifiedRelease) loadPanel(ctx context.Context, store artifact.Reader, data pilotData, source projectionSource, id artifact.ID, stage runrecord.StageReceipt, check projectionCheck) (drawPanel, error) {
	var panel drawPanel
	var prompts []PilotPrompt
	report, err := q.replayProjection(ctx, store, data, source, id, stage, check.collect(&prompts))
	if err != nil {
		return panel, err
	}
	panel = drawPanel{stage: stage.ID, recipe: stage.Recipe, report: report, pool: data.report, requests: data.requests, branches: map[artifact.ID][]PilotPrompt{}}
	for _, arm := range report.Arms {
		if arm.Failure == "" {
			n := report.Development + 1
			panel.branches[arm.Rows] = prompts[:n:n]
			prompts = prompts[n:]
		}
	}
	return panel, nil
}

// PilotDraw records one attempt, including a failed rendering or parity check.
type PilotDraw struct {
	Arm      string      `json:"arm"`
	Case     artifact.ID `json:"case"`
	Seed     uint64      `json:"seed"`
	Request  artifact.ID `json:"request"`
	Run      artifact.ID `json:"run"`
	Image    artifact.ID `json:"image,omitzero"`
	Reading  artifact.ID `json:"reading,omitzero"`
	Selected int         `json:"selected_rows,omitempty"`
	Changed  int         `json:"changed_activations,omitempty"`
	pilotExpense
}

type pilotExpense struct {
	Failure string        `json:"failure,omitempty"`
	Wall    time.Duration `json:"wall_ns"`
	CPU     time.Duration `json:"cpu_ns"`
	Device  time.Duration `json:"device_ns"`
	Peak    uint64        `json:"peak_device_bytes"`
}

// PilotDraws keeps the parity witness separate from the development search.
type PilotDraws struct {
	Projection artifact.ID `json:"projection"`
	Witness    PilotDraw   `json:"witness"`
	Draws      []PilotDraw `json:"draws"`
}

type drawRequest struct {
	original, search artifact.Content
	witness          artifact.ID
	seed, searchSeed uint64
}

func (p drawPanel) requestsForDraws(ctx context.Context, store artifact.Reader, cases []SliceCase, judged []evaluation.MediaInput) ([]drawRequest, error) {
	if len(cases) != p.report.Development || len(judged) != 2*len(cases) || len(cases) == 0 {
		return nil, errors.New("evaluation: incomplete development panel")
	}
	requests := make([]drawRequest, len(cases))
	for i, c := range cases {
		pair := p.requests.Development[i]
		id, err := artifact.JSONID(artifact.KindEvidence, c)
		if err != nil || id != pair.Case || judged[2*i] != judged[2*i+1] {
			return nil, errors.Join(err, errors.New("evaluation: changed development membership"))
		}
		original, err := artifact.RequireTypedContent(ctx, store, judged[2*i].Request)
		if err != nil {
			return nil, err
		}
		var fields map[string]json.RawMessage
		var prompt string
		var seed uint64
		if json.Unmarshal(original.Data, &fields) != nil || json.Unmarshal(fields["prompt"], &prompt) != nil || prompt != c.Prompt || json.Unmarshal(fields["seed"], &seed) != nil || seed == c.Seed || judged[2*i].Content.Kind() != artifact.KindOutput {
			return nil, errors.New("evaluation: changed native prompt, seed or image")
		}
		// Copy every other field from the exact request of the judged image.
		fields["seed"], err = json.Marshal(c.Seed)
		if err != nil {
			return nil, err
		}
		search, err := artifact.JSONContent(artifact.JSONContract(artifact.KindFile, original.Descriptor.Schema), fields)
		if err != nil {
			return nil, err
		}
		requests[i] = drawRequest{original, search, judged[2*i].Content, seed, c.Seed}
	}
	return requests, nil
}

// DrawPilots requires native PNG parity before spending a search draw.
// The same fixed-order pass supplies the outcomes of all shared attempts.
func (q QualifiedRelease) DrawPilots(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, id artifact.ID, check projectionCheck, draw pilotRenderer) (PilotDraws, error) {
	p, err := q.openDraws(ctx, store, id, check)
	if err != nil {
		return PilotDraws{}, err
	}
	judged, _, err := evaluation.JudgedMedia(ctx, store, q.native.Evaluation)
	if err != nil {
		return PilotDraws{}, err
	}
	requests, err := p.requestsForDraws(ctx, store, q.slice.Cases(composition.DevelopmentView), judged)
	if err != nil {
		return PilotDraws{}, err
	}
	return p.render(ctx, store, build, env, requests, draw)
}

func (p drawPanel) render(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, requests []drawRequest, draw pilotRenderer) (PilotDraws, error) {
	var cost pilotCost
	var charges pilotCharges
	if p.budget > 0 {
		charges = pilotCharges{}
	}
	out := PilotDraws{Projection: p.report.Input}
	if env.Backend == "cuda" && (env.Libraries.Partial() || env.Libraries.CuDNN == 0) {
		return out, errors.New("evaluation: missing decoder environment")
	}
	if build == "" || env.ValidateIdentity() != nil || len(requests) != p.report.Development || len(requests) == 0 {
		return out, errors.New("evaluation: incomplete pilot rendering")
	}
	if draw != nil {
		if err := env.Publish(ctx, store, drawNode); err != nil {
			return out, err
		}
	}
	witnessCount := 1
	if p.held.Run.Valid() {
		witnessCount = 0
		out.Witness = p.held
		out.Projection = p.report.Requests
	}
	total := witnessCount
	for _, arm := range p.report.Arms {
		if arm.Failure == "" {
			total += len(requests)
		}
	}
	one := func(i int, arm projectionArm, witness bool) (PilotDraw, error) {
		if err := ctx.Err(); err != nil {
			return PilotDraw{}, err
		}
		r := requests[i]
		request, seed := r.search, r.searchSeed
		index := len(out.Draws) + 1 + witnessCount
		if witness {
			request, seed, index = r.original, r.seed, 1
		}
		branches := p.branches[arm.Rows]
		picture := PilotPicture{Request: request.Data, Positive: branches[i+1], Negative: branches[0], Index: index, Total: total}
		result := PilotDraw{Arm: arm.Name, Case: p.requests.Development[i].Case, Seed: seed, Request: request.Descriptor.ID}
		source := drawSource{p.stage, arm.Rows, result.Case, result.Request, build, env.ID}
		if b := arm.probe; b != nil {
			// Probe costs belong to this binding. Attaching runs to the development
			// stage would change its prior-failure count on later search replay.
			source.Projection = b.id
			base := p.branches[b.Native]
			picture.Positive, picture.Negative = base[i+1], base[0]
			if b.Site != "" {
				picture.probe = &pilotIntervention{site: b.Site, positions: b.Positions[i], donor: branches[i+1]}
			}
		}
		return result.attempt(ctx, store, p.recipe, source, request, picture, env, draw)
	}
	if witnessCount != 0 {
		var err error
		out.Witness, err = one(0, p.report.Arms[0], true)
		if err != nil || out.Witness.Image != requests[0].witness || out.Witness.Failure != "" {
			return out, errors.Join(err, fmt.Errorf("evaluation: native witness %s differs from %s: %s", out.Witness.Image, requests[0].witness, out.Witness.Failure))
		}
	}
	for _, arm := range p.report.Arms {
		if arm.Failure != "" {
			continue
		}
		for i := range requests {
			if p.budget > 0 && cost.Device >= p.budget {
				return out, errors.New("evaluation: calibration device budget exhausted")
			}
			result, err := one(i, arm, false)
			if err != nil {
				return out, err
			}
			if charges != nil {
				if err := charges.charge(&cost, result.Run, result.pilotExpense); err != nil {
					return out, err
				}
			}
			out.Draws = append(out.Draws, result)
			if arm.probe != nil && arm.probe.Site == "" && (result.Failure != "" || result.Image != requests[i].witness) {
				return out, errors.New("evaluation: native image did not recover after probe")
			}
		}
	}
	return out, nil
}

const drawNode = "pilot-draw"

var (
	drawInput   = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-draw-input/v1"}
	drawExpense = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-draw-expense/v1"}
)

// drawSource identifies the computation, so identical rows in two arms
// share the same attempt. Neither an ordinary draw nor another seed can match.
type drawSource struct {
	Projection  artifact.ID `json:"projection_stage"`
	Rows        artifact.ID `json:"rows"`
	Case        artifact.ID `json:"case"`
	Request     artifact.ID `json:"request"`
	Build       string      `json:"build"`
	Environment artifact.ID `json:"environment"`
}

func (d PilotDraw) attempt(ctx context.Context, store artifact.Repository, recipe artifact.ID, source drawSource, request artifact.Content, picture PilotPicture, env runrecord.Environment, draw pilotRenderer) (PilotDraw, error) {
	op, err := artifact.JSONContent(drawInput, source)
	if err != nil {
		return d, err
	}
	id := op.Descriptor.ID
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, id, drawNode)
	if err != nil {
		return d, err
	}
	inputs := evaluation.UniqueArtifactIDs([]artifact.ID{id, source.Projection, source.Rows, d.Request})
	if found {
		if stage.State == runrecord.StageRunning && stage.Recipe == recipe && stage.Operation == id && stage.Node == drawNode {
			return d, &pendingDraw{stage.ID, d, picture.Index, picture.Total}
		}
		if stage.Operation != id || stage.Recipe != recipe || stage.Node != drawNode || len(stage.Outputs) != 1 || stage.Outputs[0].Port != "run" || len(stage.Outputs[0].Artifacts) != 2 {
			return d, errors.New("evaluation: incomplete pilot draw stage")
		}
		refs := stage.Outputs[0].Artifacts
		d.Run = refs[0]
		run, err := runrecord.RequireExactRun(ctx, store, d.Run)
		if err != nil || run.Recipe != recipe || run.Environment != env.ID || run.CodeCommit != source.Build || !slices.Equal(run.Inputs, inputs) || !slices.Contains(run.Outputs, refs[1]) {
			return d, errors.Join(err, errors.New("evaluation: stale pilot image run"))
		}
		d.pilotExpense, err = artifact.RequireJSON[pilotExpense](ctx, store, drawExpense, refs[1])
		if err != nil || d.Wall <= 0 || uint64(d.Wall) != run.MeasuredNS || d.Device < 0 || d.Device > d.Wall || d.CPU < 0 || stage.Failure != d.Failure {
			return d, errors.Join(err, errors.New("evaluation: stale draw charge"))
		}
		if stage.State == runrecord.StageFailed && run.Outcome == runrecord.OutcomeFailed && len(run.Outputs) == 1 && d.Failure != "" {
			return d, nil
		}
		want := 2
		if picture.probe != nil {
			want++
		}
		if stage.State != runrecord.StageCompleted || run.Outcome != runrecord.OutcomeSucceeded || len(run.Outputs) != want || d.Device <= 0 || d.Peak == 0 {
			return d, errors.New("evaluation: no measured pilot output")
		}
		for _, output := range run.Outputs {
			if output == refs[1] {
				continue
			}
			if output.Kind() == artifact.KindEvidence && picture.probe != nil {
				d.Reading = output
			} else {
				d.Image = output
			}
		}
		if picture.probe != nil {
			r, err := artifact.RequireJSON[representation.ProjectionReading](ctx, store, probeReading, d.Reading)
			if err != nil {
				return d, err
			}
			if err = d.checkProjection(picture.probe, r); err != nil {
				return d, err
			}
		}
		image, err := artifact.RequireTypedContent(ctx, store, d.Image)
		if err != nil || d.Image.Kind() != artifact.KindOutput || image.Descriptor.MediaType != media.PNGMediaType {
			return d, errors.Join(err, errors.New("evaluation: missing pilot PNG"))
		}
		return d, nil
	}
	if draw == nil {
		return d, errors.New("evaluation: missing recorded draw")
	}
	stage = runrecord.StageReceipt{Recipe: recipe, Node: drawNode, Operation: id, State: runrecord.StageRunning, Attempt: 1}
	if _, err := runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{request, op}, nil); err != nil {
		return d, err
	}
	began := time.Now()
	before, measured, err := processmeasure.ReadUse()
	var image artifact.Content
	if err == nil && measured {
		image, d.Peak, d.Device, err = draw(ctx, picture)
	}
	after, read, readErr := processmeasure.ReadUse()
	d.Wall, d.CPU = time.Since(began), after.CPU-before.CPU
	err = errors.Join(err, readErr)
	if !read || !measured || d.Device < 0 || d.Device > d.Wall || d.CPU < 0 {
		err = errors.Join(err, errors.New("evaluation: unmeasured draw"))
	}
	if actual, readErr := env.Ran(); readErr != nil || actual.ID != source.Environment {
		err = errors.Join(err, readErr, errors.New("evaluation: changed draw environment"))
	}
	if err == nil {
		err = image.Validate()
		if d.Peak == 0 || d.Device <= 0 || image.Descriptor.ID.Kind() != artifact.KindOutput || image.Descriptor.MediaType != media.PNGMediaType {
			err = errors.Join(err, errors.New("evaluation: unmeasured or invalid image"))
		}
	}
	var trace artifact.Content
	if v := picture.probe; v != nil && err == nil {
		if err = d.checkProjection(v, v.reading); err == nil {
			trace, err = artifact.JSONContent(probeReading, v.reading)
		}
	}
	return d.finish(ctx, store, stage, source, inputs, image, trace, err)
}

func (d PilotDraw) finish(ctx context.Context, store artifact.Repository, stage runrecord.StageReceipt, source drawSource, inputs []artifact.ID, image, trace artifact.Content, err error) (PilotDraw, error) {
	var contents []artifact.Content
	var outputs []artifact.ID
	outcome, code := runrecord.OutcomeSucceeded, ""
	stage.State = runrecord.StageCompleted
	if err != nil {
		d.Failure = err.Error()
		stage.State, stage.Failure = runrecord.StageFailed, d.Failure
		outcome, code = runrecord.OutcomeFailed, "pilot-draw"
	} else {
		d.Image = image.Descriptor.ID
		contents = append(contents, image)
		outputs = append(outputs, d.Image)
		if trace.Descriptor.ID.Valid() {
			d.Reading = trace.Descriptor.ID
			contents = append(contents, trace)
			outputs = append(outputs, d.Reading)
		}
	}
	charge, err := artifact.JSONContent(drawExpense, d.pilotExpense)
	if err != nil {
		return d, err
	}
	run, err := runrecord.NewBoundRun(stage.Recipe, outcome, inputs, append(outputs, charge.Descriptor.ID), code, source.Build, source.Environment, uint64(d.Wall), nil)
	if err != nil {
		return d, err
	}
	body, err := run.Content()
	if err != nil {
		return d, err
	}
	d.Run = run.ID
	stage.Outputs = []runrecord.StageBinding{{Port: "run", Artifacts: []artifact.ID{d.Run, charge.Descriptor.ID}}}
	ctx = context.WithoutCancel(ctx)
	_, batch, err := runrecord.PrepareStageReceipt(ctx, store, stage, append(contents, charge, body), nil)
	if err != nil {
		return d, err
	}
	batch.Lineage = append(batch.Lineage, run.Lineage()...)
	_, err = artifact.Publish(ctx, store, batch)
	return d, err
}
