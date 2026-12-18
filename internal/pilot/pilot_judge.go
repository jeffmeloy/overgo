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
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
)

// PilotVerdict keeps the two answers for each image, including a rendering failure.
type PilotVerdict struct {
	Case    artifact.ID `json:"case"`
	Family  string      `json:"family"`
	Run     artifact.ID `json:"run"`
	Photo   bool        `json:"photo"`
	Spatial bool        `json:"spatial"`
	Failure string      `json:"failure,omitempty"`
}

// PilotReading separates the independent judge's cost from the original rendering expense.
type PilotReading struct {
	Arm     string         `json:"arm"`
	Report  artifact.ID    `json:"report,omitzero"`
	Plan    artifact.ID    `json:"plan,omitzero"`
	Failure string         `json:"failure,omitempty"`
	Cases   []PilotVerdict `json:"cases,omitempty"`
	Photo   int            `json:"photo"`
	Spatial int            `json:"spatial"`
	Joint   int            `json:"joint"`
	Failed  int            `json:"failed"`
	Wall    time.Duration  `json:"judge_wall_ns"`
	CPU     time.Duration  `json:"judge_cpu_ns"`
	Device  time.Duration  `json:"judge_device_ns"`
	Peak    uint64         `json:"judge_peak_upper_bytes"`
}

// questions leaves a failed draw in its case slot without asking about an absent picture.
func (p MOSSDevelopment) questions(draws []PilotDraw, judge evaluation.MediaRuntime) (PilotReading, evaluation.GeneratedAnswerSuite, error) {
	var result PilotReading
	var suite evaluation.GeneratedAnswerSuite
	if len(draws) != len(p.Draws) || len(draws) == 0 {
		return result, suite, errors.New("evaluation: incomplete pilot answer panel")
	}
	result.Arm = draws[0].Arm
	var items []evaluation.TIFAItem
	refs := map[string]string{}
	for i, draw := range draws {
		d := p.Draws[i]
		if draw.Arm != result.Arm || draw.Run.Kind() != artifact.KindRun || draw.Request.Kind() != artifact.KindFile || draw.Case.Kind() != artifact.KindEvidence || len(d.Item.Questions) != 2 || (draw.Failure == "") != (draw.Image.Kind() == artifact.KindOutput) {
			return result, suite, errors.New("evaluation: incomplete or foreign pilot draw")
		}
		result.Cases = append(result.Cases, PilotVerdict{Case: draw.Case, Family: d.Family, Run: draw.Run, Failure: draw.Failure})
		if draw.Failure != "" {
			result.Failed++
			continue
		}
		items = append(items, d.Item)
		refs[d.Item.ID] = draw.Run.DigestHex()
	}
	if len(items) == 0 {
		return result, suite, nil
	}
	label, err := artifact.JSONID(artifact.KindProfile, judge)
	if err != nil {
		return result, suite, err
	}
	suite, err = evaluation.BuildTIFAQuestions(items, refs, label.String())
	return result, suite, err
}

func (r *PilotReading) score(cases []evaluation.GeneratedAnswerCase, observations []evaluation.GeneratedAnswerObservation) error {
	if len(cases) != 2*(len(r.Cases)-r.Failed) || len(cases) != len(observations) {
		return errors.New("evaluation: incomplete judged pilot questions")
	}
	at := 0
	for i, c := range r.Cases {
		if c.Failure != "" {
			continue
		}
		if cases[at].Name != observations[at].Name || cases[at+1].Name != observations[at+1].Name {
			return errors.New("evaluation: changed pilot question order")
		}
		c.Photo, c.Spatial = observations[at].Accepted, observations[at+1].Accepted
		r.Cases[i] = c
		at += 2
	}
	r.countAnswers()
	return nil
}

func (r *PilotReading) countAnswers() {
	r.Photo, r.Spatial, r.Joint, r.Failed = 0, 0, 0, 0
	for _, c := range r.Cases {
		if c.Failure != "" {
			r.Failed++
			continue
		}
		if c.Photo {
			r.Photo++
		}
		if c.Spatial {
			r.Spatial++
		}
		if c.Photo && c.Spatial {
			r.Joint++
		}
	}
}

// PilotJudgments binds independent readings to the exact original draw panel.
// Earlier failed attempts on the projection remain separate from search quality.
type PilotJudgments struct {
	Projection    artifact.ID             `json:"projection"`
	Judge         evaluation.MediaRuntime `json:"judge"`
	Arms          []PilotReading          `json:"arms"`
	PriorFailures map[string]pilotExpense `json:"prior_failures,omitempty"`
}

func (p drawPanel) confirmDraws(ctx context.Context, store artifact.Repository, requests []drawRequest, claimed PilotDraws) error {
	run := claimed.Witness.Run
	if p.held.Run.Valid() {
		if len(claimed.Draws) == 0 || claimed.Witness != p.held {
			return errors.New("evaluation: changed comparison witness")
		}
		run = claimed.Draws[0].Run
	}
	witness, err := runrecord.RequireExactRun(ctx, store, run)
	if err != nil {
		return err
	}
	env, err := runrecord.RequireEnvironment(ctx, store, witness.Environment)
	if err != nil {
		return err
	}
	verified, err := p.render(ctx, store, witness.CodeCommit, env, requests, nil)
	if err != nil || verified.Projection != claimed.Projection || verified.Witness != claimed.Witness || !slices.Equal(verified.Draws, claimed.Draws) {
		return errors.Join(err, errors.New("evaluation: changed draw receipts, costs or seed"))
	}
	return nil
}

func (p drawPanel) earlierFailures(ctx context.Context, store artifact.Reader, drawn PilotDraws) (map[string]pilotExpense, error) {
	charged := map[artifact.ID]bool{drawn.Witness.Run: true}
	for _, d := range drawn.Draws {
		charged[d.Run] = true
	}
	edges, err := store.Children(ctx, p.stage)
	if err != nil {
		return nil, err
	}
	var prior map[string]pilotExpense
	for _, edge := range edges {
		if edge.Child.Kind() != artifact.KindRun || edge.Relation != artifact.RelationDependsOn || charged[edge.Child] {
			continue
		}
		run, err := runrecord.RequireExactRun(ctx, store, edge.Child)
		if err != nil {
			return nil, err
		}
		if run.Outcome != runrecord.OutcomeFailed || run.Recipe != p.recipe || run.Failure != drawNode {
			continue
		}
		if len(run.Outputs) != 1 {
			return nil, errors.New("evaluation: missing prior failure charge")
		}
		cost, err := artifact.RequireJSON[pilotExpense](ctx, store, drawExpense, run.Outputs[0])
		if err != nil || cost.Failure == "" || cost.Wall <= 0 || cost.CPU < 0 || cost.Device < 0 || cost.Device > cost.Wall || uint64(cost.Wall) != run.MeasuredNS {
			return nil, errors.Join(err, errors.New("evaluation: invalid prior failure charge"))
		}
		if prior == nil {
			prior = map[string]pilotExpense{}
		}
		prior[run.ID.String()] = cost
	}
	return prior, nil
}

type judgeMeter func(context.Context, func() error) (time.Duration, uint64, error)

// JudgePilots replays the stored draws without a renderer and uses the pinned
// questions, judge and scorer. The reports are development observations only.
func (q QualifiedRelease) JudgePilots(ctx context.Context, roots dataroot.Roots, campaign *evaluation.Campaign, claimed PilotDraws, check projectionCheck, meter judgeMeter) (PilotJudgments, error) {
	p, err := q.openDraws(ctx, campaign.Repository(), claimed.Projection, check)
	if err != nil {
		return PilotJudgments{}, err
	}
	return q.judgePanel(ctx, roots, campaign, claimed, p, meter)
}

func (q QualifiedRelease) nativeJudgePlan(ctx context.Context, store artifact.Reader) (evaluation.Plan, error) {
	evidence, err := evaluation.RequireEvaluationEvidence(ctx, store, q.native.Evidence)
	if err != nil || evidence.Evaluation != q.native.Evaluation {
		return evaluation.Plan{}, errors.Join(err, errors.New("evaluation: missing native judgment evidence"))
	}
	baseline, err := evaluation.LoadEvidencePlan(ctx, store, evidence.Plan)
	if err != nil || baseline.Bindings().Media == nil {
		return evaluation.Plan{}, errors.Join(err, errors.New("evaluation: missing native judgment plan"))
	}
	return baseline, nil
}

func (q QualifiedRelease) judgePanel(ctx context.Context, roots dataroot.Roots, campaign *evaluation.Campaign, claimed PilotDraws, p drawPanel, meter judgeMeter) (PilotJudgments, error) {
	out := PilotJudgments{Projection: claimed.Projection, Judge: q.native.Judge}
	store := campaign.Repository()
	panel, err := nativeDevelopment(roots)
	if err != nil || panel.ID != q.native.Panel || len(panel.Draws) != p.report.Development {
		return out, errors.Join(err, errors.New("evaluation: native panel changed"))
	}
	baseline, err := q.nativeJudgePlan(ctx, store)
	if err != nil {
		return out, err
	}
	requests, err := p.requestsForDraws(ctx, store, q.slice.Cases(composition.DevelopmentView), baseline.Bindings().Media)
	if err != nil {
		return out, err
	}
	if err := p.confirmDraws(ctx, store, requests, claimed); err != nil {
		return out, err
	}
	out.PriorFailures, err = p.earlierFailures(ctx, store, claimed)
	if err != nil {
		return out, err
	}
	return p.judgeArms(ctx, campaign, claimed, panel, baseline.Bindings(), out, meter)
}

func (p drawPanel) judgeArms(ctx context.Context, campaign *evaluation.Campaign, claimed PilotDraws, panel MOSSDevelopment, baseline evaluation.PlanBindings, out PilotJudgments, meter judgeMeter) (PilotJudgments, error) {
	draws := claimed.Draws
	var cost pilotCost
	var paid pilotCharges
	if p.budget > 0 {
		paid = pilotCharges{}
		for _, d := range draws {
			if err := paid.charge(&cost, d.Run, d.pilotExpense); err != nil {
				return out, err
			}
		}
		for _, e := range out.PriorFailures {
			if err := cost.add(e); err != nil {
				return out, err
			}
		}
	}
	for _, arm := range p.report.Arms {
		if arm.Failure != "" {
			out.Arms = append(out.Arms, PilotReading{Arm: arm.Name, Failure: arm.Failure})
			continue
		}
		rows := draws[:p.report.Development]
		draws = draws[p.report.Development:]
		result, suite, err := panel.questions(rows, out.Judge)
		if err != nil {
			return out, err
		}
		if len(suite.Cases) > 0 {
			if paid != nil && cost.Device >= p.budget {
				return out, errors.New("evaluation: calibration device budget exhausted before judgment")
			}
			if err := result.judge(ctx, campaign, suite, rows, out.Judge, baseline, meter); err != nil {
				out.Arms = append(out.Arms, result)
				return out, fmt.Errorf("evaluation: arm %s: %w", arm.Name, err)
			}
			if paid != nil {
				if err := paid.charge(&cost, result.Plan, pilotExpense{Wall: result.Wall, CPU: result.CPU, Device: result.Device, Peak: result.Peak}); err != nil {
					return out, err
				}
			}
		}
		out.Arms = append(out.Arms, result)
	}
	return out, nil
}

const judgeNode = "pilot-judge"

var judgeInput = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-judge-input/v1"}

// bindQuestions checks every occurrence against the ordered draw before
// execution. A repeated picture shares answers but never switches producers.
func bindQuestions(inputs []evaluation.MediaInput, draws []PilotDraw, counts []int, judge evaluation.MediaRuntime) error {
	if len(counts) != len(draws) {
		return errors.New("evaluation: missing question counts")
	}
	for i, d := range draws {
		if d.Failure != "" {
			continue
		}
		want := evaluation.MediaInput{Runtime: judge, Request: d.Request, Content: d.Image, Producer: d.Run, Decode: evaluation.MediaDecode{Format: "image"}}
		if counts[i] <= 0 || len(inputs) < counts[i] {
			return errors.New("evaluation: incomplete pilot question group")
		}
		for _, got := range inputs[:counts[i]] {
			if got != want {
				return errors.New("evaluation: changed pilot producer, request, image or judge")
			}
		}
		inputs = inputs[counts[i]:]
	}
	if len(inputs) != 0 {
		return errors.New("evaluation: extra pilot questions")
	}
	return nil
}

// judge runs the same generated-answer scorer as the native baseline.
// It publishes the observation and charge together without crediting a
// development score to an ordinary served recipe.
func (r *PilotReading) judge(ctx context.Context, c *evaluation.Campaign, suite evaluation.GeneratedAnswerSuite, draws []PilotDraw, judge evaluation.MediaRuntime, baseline evaluation.PlanBindings, meter judgeMeter) error {
	return r.judgeQuestions(ctx, c, suite, draws, slices.Repeat([]int{2}, len(draws)), judge, baseline, meter, r.score)
}

func (r *PilotReading) judgeQuestions(ctx context.Context, c *evaluation.Campaign, suite evaluation.GeneratedAnswerSuite, draws []PilotDraw, counts []int, judge evaluation.MediaRuntime, baseline evaluation.PlanBindings, meter judgeMeter, score func([]evaluation.GeneratedAnswerCase, []evaluation.GeneratedAnswerObservation) error) error {
	data, err := json.Marshal(suite)
	if err != nil {
		return err
	}
	compiled, err := c.CompileSuite(ctx, data)
	if err != nil {
		return err
	}
	plan := compiled.Plan()
	a, b := c.Authorities(), plan.Bindings()
	if b.Media == nil || b.Scorer != baseline.Scorer || b.Execution != baseline.Execution ||
		b.Environment != baseline.Environment || a.Execution.Prompting != evaluation.PromptingChatTemplate || c.Model() != judge.Model || a.RuntimeRecipe != judge.Projection {
		return errors.New("evaluation: changed pilot judge, scorer, execution or environment")
	}
	if err := bindQuestions(b.Media, draws, counts, judge); err != nil {
		return err
	}
	r.Plan = plan.Identity()
	op, err := artifact.JSONContent(judgeInput, struct {
		Plan artifact.ID `json:"plan"`
	}{r.Plan})
	if err != nil {
		return err
	}
	store := c.Repository()
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, op.Descriptor.ID, judgeNode)
	if err != nil {
		return err
	}
	var cost pilotExpense
	if found {
		if stage.Operation != op.Descriptor.ID || stage.Node != judgeNode || stage.Recipe != a.RuntimeRecipe ||
			len(stage.Inputs) != 1 || stage.Inputs[0].Port != "plan" || !slices.Equal(stage.Inputs[0].Artifacts, []artifact.ID{r.Plan}) ||
			len(stage.Outputs) != 1 || stage.Outputs[0].Port != "answers" {
			return errors.New("evaluation: changed or unfinished judgment stage")
		}
		ids := stage.Outputs[0].Artifacts
		if stage.State == runrecord.StageCompleted && len(ids) == 2 {
			r.Report = ids[1]
		} else if stage.State != runrecord.StageFailed || len(ids) != 1 {
			return errors.New("evaluation: incomplete judgment charge")
		}
		cost, err = artifact.RequireJSON[pilotExpense](ctx, store, drawExpense, ids[0])
		if err != nil || cost.Failure != stage.Failure {
			return errors.Join(err, errors.New("evaluation: changed judgment failure"))
		}
	} else {
		if meter == nil {
			return errors.New("evaluation: no recorded pilot judgment")
		}
		if err := c.PublishPlan(ctx, compiled); err != nil {
			return err
		}
		before, ok, err := processmeasure.ReadUse()
		if err != nil || !ok {
			return errors.Join(err, errors.New("evaluation: missing judge CPU reading"))
		}
		stage = runrecord.StageReceipt{Recipe: a.RuntimeRecipe, Node: judgeNode, Operation: op.Descriptor.ID, Attempt: 1, State: runrecord.StageRunning,
			Inputs: []runrecord.StageBinding{{Port: "plan", Artifacts: []artifact.ID{r.Plan}}}}
		started := time.Now()
		if _, err := runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{op}, nil); err != nil {
			return err
		}
		cost.Device, cost.Peak, err = meter(ctx, func() error {
			result, err := c.JudgeMedia(ctx, compiled)
			r.Report = result
			return err
		})
		after, read, readErr := processmeasure.ReadUse()
		cost.Wall, cost.CPU = time.Since(started), after.CPU-before.CPU
		err = errors.Join(err, readErr)
		if !read {
			err = errors.Join(err, errors.New("evaluation: incomplete judgment measurement"))
		}
		if actual, readErr := a.Environment.Ran(); readErr != nil || actual.ID != a.Environment.ID {
			err = errors.Join(err, readErr, errors.New("evaluation: changed judge environment"))
		}
		if err != nil {
			cost.Failure = err.Error()
			r.Report = artifact.ID{}
		}
	}
	r.Wall, r.CPU, r.Device, r.Peak, r.Failure = cost.Wall, cost.CPU, cost.Device, cost.Peak, cost.Failure
	if cost.Wall <= 0 || cost.Device < 0 || cost.Device > cost.Wall || cost.CPU < 0 {
		err = errors.New("evaluation: invalid judgment charge")
	} else if r.Failure != "" {
		err = errors.New(r.Failure)
	} else {
		report, loadErr := evaluation.RequireGeneratedAnswerReport(ctx, store, r.Report)
		if loadErr != nil || report.Plan != r.Plan || report.Dataset != b.Dataset {
			err = errors.Join(loadErr, errors.New("evaluation: stale judgment"))
		} else {
			err = score(suite.Cases, report.Observations)
		}
	}
	if found {
		return err
	}
	if err != nil {
		r.Failure, cost.Failure = err.Error(), err.Error()
		stage.State, stage.Failure = runrecord.StageFailed, r.Failure
		r.Report = artifact.ID{}
	} else {
		stage.State = runrecord.StageCompleted
	}
	measured, encodeErr := artifact.JSONContent(drawExpense, cost)
	if encodeErr != nil {
		return errors.Join(err, encodeErr)
	}
	outputs := []artifact.ID{measured.Descriptor.ID}
	if r.Report.Valid() {
		outputs = append(outputs, r.Report)
	}
	stage.Outputs = []runrecord.StageBinding{{Port: "answers", Artifacts: outputs}}
	_, publishErr := runrecord.PublishStageReceipt(context.WithoutCancel(ctx), store, stage, []artifact.Content{measured}, nil)
	return errors.Join(err, publishErr)
}
