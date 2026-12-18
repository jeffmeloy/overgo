package pilot

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/png"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/runrecord"
	"overgo/internal/tensorstats"
)

// weightPairs charges the entire interrupted or resumed render once, then
// restores teacher first within each pair. A failed source remains a family.
func (p weightPanel) weightPairs(batch PilotDraws) ([][2]PilotDraw, pilotCost, error) {
	n := evaluation.GroupedGainRule().FewestFamilies
	var cost pilotCost
	if len(p.Depth) != n || len(p.SourceSeeds) != n || len(p.Retention) != n || len(batch.Draws) < n {
		return nil, cost, errors.New("evaluation: missing weight families")
	}
	rows := batch.Draws
	paid := pilotCharges{}
	take := func(family DevelopmentDraw, seed uint64, arm string) (PilotDraw, error) {
		var zero PilotDraw
		id, err := artifact.JSONID(artifact.KindEvidence, family)
		if err != nil || len(rows) == 0 {
			return zero, errors.Join(err, errors.New("evaluation: missing weight draw"))
		}
		d := rows[0]
		rows = rows[1:]
		if _, seen := paid[d.Run]; seen || d.Run.Kind() != artifact.KindRun || d.Case != id || d.Seed != seed || d.Arm != arm ||
			d.Request.Kind() != artifact.KindFile || (d.Failure == "") != (d.Image.Kind() == artifact.KindOutput) ||
			d.Failure == "" && (d.Device <= 0 || d.Peak == 0) {
			return zero, errors.New("evaluation: invalid or repeated weight draw")
		}
		return d, paid.charge(&cost, d.Run, d.pilotExpense)
	}
	for i, d := range p.Depth {
		if _, err := take(d, p.SourceSeeds[i], "native"); err != nil {
			return nil, cost, err
		}
	}
	families := slices.Concat(p.Depth, p.Retention)
	pairs := make([][2]PilotDraw, len(families))
	arms := [...]string{"moss-control", "compiled"}
	for i, d := range families {
		if i < n && batch.Draws[i].Failure != "" {
			continue
		}
		for j := range arms {
			k := (i + j) % len(arms)
			row, err := take(d, d.Seed, arms[k])
			if err != nil {
				return nil, cost, err
			}
			pairs[i][k] = row
		}
	}
	if len(rows) != 0 {
		return nil, cost, errors.New("evaluation: extra weight attempt")
	}
	return pairs, cost, nil
}

// WeightAudit retains the frozen candidate, all input and output identities,
// the complete paired observations and separate shared and serving costs.
type WeightAudit struct {
	Receipt     artifact.ID      `json:"receipt,omitzero"`
	Build       string           `json:"judge_build"`
	Renderer    string           `json:"render_build"`
	Environment artifact.ID      `json:"preview_environment"`
	Package     artifact.ID      `json:"package"`
	Estimator   artifact.ID      `json:"estimator"`
	Ranks       [2]int           `json:"ranks"`
	Draws       PilotDraws       `json:"draws"`
	Previews    []PilotDraw      `json:"previews"`
	Depth       []depthPair      `json:"depth"`
	Retention   []retainedPair   `json:"retention"`
	Judged      [2]weightReading `json:"judgments"`
	Capture     pilotCost        `json:"shared_probe_capture"`
	Fit         pilotCost        `json:"fit"`
	Serving     [2]pilotCost     `json:"paired_serving"`
	Cost        pilotCost        `json:"audit"`
	Cap         time.Duration    `json:"cap_ns"`
	Order       weightTest       `json:"depth_signs"`
	Answers     weightTest       `json:"retention_answers"`
	Decision    string           `json:"decision"`
}

type depthPair struct {
	Family  string     `json:"family"`
	Pixels  int        `json:"pixels"`
	Tau     [2]float64 `json:"tau_b"`
	Missing string     `json:"missing,omitempty"`
}

type retainedPair struct {
	Family   string    `json:"family"`
	Count    int       `json:"questions"`
	Accepted [2][]bool `json:"accepted"`
}

type weightReading struct {
	Plan   artifact.ID `json:"plan,omitzero"`
	Report artifact.ID `json:"report,omitzero"`
	pilotExpense
}

// weightTest only counts comparable pairs. Missing observations remain in
// the denominator and block a gain even if all the other signs agree.
type weightTest struct {
	Wins     int     `json:"wins"`
	Losses   int     `json:"losses"`
	Ties     int     `json:"ties"`
	Missing  int     `json:"missing"`
	Families int     `json:"families"`
	Tail     float64 `json:"one_sided_tail"`
}

// Summary keeps harm and cost visible even when the first failed condition
// determines the verdict. Each arm has the full question denominator.
func (a WeightAudit) Summary() string {
	report := evaluation.WeightComparison{Ranks: a.Ranks}
	for arm, cost := range a.Serving {
		report.Device[arm], report.Peak[arm] = cost.Device, cost.Peak
	}
	for _, family := range a.Retention {
		report.AddFamily(family.Count, family.Accepted)
	}
	t := a.Order
	return fmt.Sprintf("%s Depth over %d families had %d wins, %d losses, %d ties, %d missing (one-sided tail %g). "+
		"Audit used %s of %s on device, failed attempts %d. Shared capture took %s on device and fitting took %s on the host. Verdict was %s.",
		report, t.Families, t.Wins, t.Losses, t.Ties, t.Missing, t.Tail,
		a.Cost.Device, a.Cap, a.Cost.Failures, a.Capture.Device, a.Fit.Wall, a.Decision)
}

func (t *weightTest) compare(sign int) int64 {
	switch {
	case sign > 0:
		t.Wins++
	case sign < 0:
		t.Losses++
	default:
		t.Ties++
	}
	return int64(sign)
}

func (a *WeightAudit) verdict() {
	a.Order = weightTest{Families: len(a.Depth)}
	a.Answers = weightTest{Families: len(a.Retention)}
	signs := map[string]int64{}
	for _, d := range a.Depth {
		if d.Missing != "" {
			a.Order.Missing++
			continue
		}
		signs[d.Family] = a.Order.compare(cmp.Compare(d.Tau[1], d.Tau[0]))
	}
	depth := evaluation.GroupedPresetVerdict("compiled", uint64(a.Order.Wins), uint64(a.Order.Losses), uint64(a.Order.Ties), signs)
	a.Order.Tail = depth.Tail
	nets := map[string]int64{}
	lost := false
	for _, r := range a.Retention {
		if len(r.Accepted[0]) != r.Count || len(r.Accepted[1]) != r.Count {
			a.Answers.Missing += r.Count
			continue
		}
		var net int64
		for i, ok := range r.Accepted[0] {
			sign := 0
			if ok != r.Accepted[1][i] {
				sign = 1
				if ok {
					sign = -1
				}
			}
			net += a.Answers.compare(sign)
		}
		lost = lost || net < 0
		nets[r.Family] = net
	}
	a.Answers.Tail = evaluation.GroupedPresetVerdict("compiled", uint64(a.Answers.Wins), uint64(a.Answers.Losses), uint64(a.Answers.Ties), nets).Tail
	n := evaluation.GroupedGainRule().FewestFamilies
	switch {
	case a.Cost.Device > a.Cap:
		a.Decision = "device budget exceeded"
	case a.Cost.Failures != 0 || a.Order.Missing != 0 || a.Answers.Missing != 0 || len(nets) != n || len(signs) != n:
		a.Decision = "incomplete paired evidence"
	case lost:
		a.Decision = "retention loss"
	case !depth.Admitted:
		a.Decision = "depth loss"
	case !depth.Gained():
		a.Decision = "inconclusive depth change"
	case a.Serving[1].Device > a.Serving[0].Device || a.Serving[1].Peak > a.Serving[0].Peak:
		a.Decision = "serving cost increased"
	default:
		a.Decision = "paired gain within measured limits"
	}
}

// rankPreview compares every pixel, including ties at the original 8-bit
// levels. Only the family contributes a sign to the trial.
func rankPreview(family string, levels [3][]float64) (depthPair, error) {
	d := depthPair{Family: family, Pixels: len(levels[0])}
	for i, other := range levels[1:] {
		if len(other) != d.Pixels || d.Pixels == 0 {
			return d, errors.New("evaluation: unequal depth canvases")
		}
		score, defined := tensorstats.KendallTauB(levels[0], other)
		if !defined {
			d.Missing = "undefined rank on constant depth"
			continue
		}
		d.Tau[i] = score.Tau
	}
	return d, nil
}

// markRetention keeps every question in source order. The report must
// contain precisely the questions attached to successful draws.
func (a *WeightAudit) markRetention(arm int, draws []PilotDraw, cases []evaluation.GeneratedAnswerCase, obs []evaluation.GeneratedAnswerObservation) error {
	if len(cases) != len(obs) || len(draws) != len(a.Retention) {
		return errors.New("evaluation: changed weight retention counts")
	}
	at := 0
	for i, d := range draws {
		if d.Failure != "" {
			continue
		}
		r := &a.Retention[i]
		for range r.Count {
			if at >= len(cases) || cases[at].Group != r.Family || cases[at].Name != obs[at].Name {
				return errors.New("evaluation: reordered weight questions")
			}
			r.Accepted[arm] = append(r.Accepted[arm], obs[at].Accepted)
			at++
		}
	}
	if at != len(cases) {
		return errors.New("evaluation: extra weight judgment")
	}
	return nil
}

func (a *WeightAudit) judgeRetention(ctx context.Context, c *evaluation.Campaign, baseline evaluation.PlanBindings, p weightPanel, rows [][2]PilotDraw, meter judgeMeter) error {
	label, err := artifact.JSONID(artifact.KindProfile, p.Judge)
	if err != nil {
		return err
	}
	counts := make([]int, len(p.Retention))
	for i, d := range p.Retention {
		counts[i] = len(d.Item.Questions)
		a.Retention = append(a.Retention, retainedPair{Family: d.Family, Count: counts[i]})
	}
	for k := range a.Judged {
		draws := make([]PilotDraw, len(rows))
		var items []evaluation.TIFAItem
		refs := map[string]string{}
		for i, pair := range rows {
			d := pair[k]
			draws[i] = d
			if d.Failure == "" {
				item := p.Retention[i].Item
				items = append(items, item)
				refs[item.ID] = d.Run.DigestHex()
			}
		}
		if len(items) == 0 {
			continue
		}
		if a.Cost.Device >= a.Cap {
			return errors.New("evaluation: weight budget exhausted before judgment")
		}
		suite, err := evaluation.BuildTIFAQuestions(items, refs, label.String())
		if err != nil {
			return err
		}
		var r PilotReading
		err = r.judgeQuestions(ctx, c, suite, draws, counts, p.Judge, baseline, meter, func(cases []evaluation.GeneratedAnswerCase, obs []evaluation.GeneratedAnswerObservation) error {
			return a.markRetention(k, draws, cases, obs)
		})
		if err != nil {
			return err
		}
		a.Judged[k] = weightReading{r.Plan, r.Report, pilotExpense{Wall: r.Wall, CPU: r.CPU, Device: r.Device, Peak: r.Peak}}
		if err = a.Cost.add(a.Judged[k].pilotExpense); err != nil {
			return err
		}
	}
	return nil
}

// weightLevel reads grayscale bytes directly so no RGB transform, threshold
// or resize can change the ranks of the served preview.
func weightLevel(ctx context.Context, store artifact.Reader, id artifact.ID, width, height int) ([]float64, error) {
	content, err := artifact.RequireTypedContent(ctx, store, id)
	if err != nil {
		return nil, err
	}
	frame, err := png.Decode(bytes.NewReader(content.Data))
	gray, ok := frame.(*image.Gray)
	if err != nil || !ok || gray.Bounds() != image.Rect(0, 0, width, height) || gray.Stride != width {
		return nil, errors.Join(err, errors.New("evaluation: expected a full grayscale preview"))
	}
	levels := make([]float64, len(gray.Pix))
	for i, v := range gray.Pix {
		levels[i] = float64(v)
	}
	return levels, nil
}

func (a *WeightAudit) judgeDepth(ctx context.Context, store artifact.Repository, p weightPanel, stage artifact.ID, pairs [][2]PilotDraw, env runrecord.Environment, preview pilotRenderer) error {
	template, err := artifact.RequireTypedContent(ctx, store, p.Template)
	if err != nil {
		return err
	}
	var canvas struct{ Width, Height int }
	if json.Unmarshal(template.Data, &canvas) != nil || canvas.Width <= 0 || canvas.Height <= 0 {
		return errors.New("evaluation: missing depth canvas")
	}
	total := 0
	for i, pair := range pairs {
		if a.Draws.Draws[i].Failure != "" {
			continue
		}
		total++
		for _, d := range pair {
			if d.Failure == "" {
				total++
			}
		}
	}
	for i, pair := range pairs {
		source := a.Draws.Draws[i]
		row := depthPair{Family: p.Depth[i].Family}
		if source.Failure != "" {
			row.Missing = "failed source"
		} else {
			var levels [3][]float64
			for k, draw := range [...]PilotDraw{source, pair[0], pair[1]} {
				if draw.Failure != "" {
					row.Missing = "failed render"
					continue
				}
				if a.Cost.Device >= a.Cap {
					return errors.New("evaluation: weight budget exhausted before preview")
				}
				request, err := artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo/pilot-depth-input/v1"), map[string]any{
					"width": canvas.Width, "height": canvas.Height, "control": map[string]artifact.ID{"picture": draw.Image}})
				if err != nil {
					return err
				}
				d := PilotDraw{Arm: draw.Arm, Case: draw.Case, Seed: draw.Seed, Request: request.Descriptor.ID}
				binding := drawSource{stage, draw.Run, d.Case, d.Request, a.Build, env.ID}
				picture := PilotPicture{Request: request.Data, Index: len(a.Previews) + 1, Total: total}
				run, err := d.attempt(ctx, store, p.Base, binding, request, picture, env, preview)
				if err != nil {
					return err
				}
				a.Previews = append(a.Previews, run)
				if err = a.Cost.add(run.pilotExpense); err != nil {
					return err
				}
				if run.Failure != "" {
					row.Missing = "failed preview"
					continue
				}
				levels[k], err = weightLevel(ctx, store, run.Image, canvas.Width, canvas.Height)
				if err != nil {
					return err
				}
			}
			if row.Missing == "" {
				row, err = rankPreview(row.Family, levels)
				if err != nil {
					return err
				}
			}
		}
		a.Depth = append(a.Depth, row)
	}
	return nil
}

var weightAuditContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-weight-audit/v1"}

// JudgeWeights authenticates all renders with the frozen producer before
// opening any question. A different build independently scores both arms.
func (q QualifiedRelease) JudgeWeights(ctx context.Context, c *evaluation.Campaign, drawn PilotDraws, pack, estimator artifact.ID, preview pilotRenderer, meter judgeMeter) (WeightAudit, error) {
	store := c.Repository()
	build := c.Authorities().CodeCommit
	a := WeightAudit{Build: build, Package: pack, Estimator: estimator, Draws: drawn, Environment: q.native.Environment}
	if len(drawn.Draws) == 0 || (preview == nil) != (meter == nil) {
		return a, errors.New("evaluation: incomplete weight judgment")
	}
	first, err := runrecord.RequireExactRun(ctx, store, drawn.Draws[0].Run)
	if err != nil || first.Environment != a.Environment || first.CodeCommit == build {
		return a, errors.Join(err, errors.New("evaluation: missing independent weight producer"))
	}
	a.Renderer = first.CodeCommit
	env, err := runrecord.RequireEnvironment(ctx, store, a.Environment)
	if err != nil {
		return a, err
	}
	t, err := q.weightTrial(ctx, store, drawn.Projection, pack, env)
	if err != nil {
		return a, err
	}
	op := q.slice.Declaration.Protocol.NativeReceipt
	original, err := t.draw(ctx, store, op, estimator, first.CodeCommit, env, nil)
	if err != nil || original.Witness != drawn.Witness || original.Projection != drawn.Projection || !slices.Equal(original.Draws, drawn.Draws) {
		return a, errors.Join(err, errors.New("evaluation: changed weight renders"))
	}
	pairs, cost, err := t.weightPairs(original)
	if err != nil {
		return a, err
	}
	a.Cost, a.Cap = cost, t.limit
	a.Ranks = [2]int{t.fit.TeacherRank, t.fit.Rank}
	// The original native operands came from both controls at the fitted
	// site. Neither the rank experiment nor its replay re-renders them.
	for _, d := range t.probe.Draws.Draws {
		if d.Arm != t.fit.Site+"/ridge" && d.Arm != t.fit.Site+"/shuffled-match" {
			continue
		}
		if err = a.Capture.add(d.pilotExpense); err != nil {
			return a, err
		}
	}
	if a.Capture.Device == 0 {
		return a, errors.New("evaluation: missing weight capture charge")
	}
	if err = a.Fit.add(pilotExpense{Wall: t.fit.Wall, CPU: t.fit.CPU}); err != nil {
		return a, err
	}
	for _, pair := range pairs {
		for k, d := range pair {
			if d.Run.Valid() {
				if err = a.Serving[k].add(d.pilotExpense); err != nil {
					return a, err
				}
			}
		}
	}
	baseline, err := q.nativeJudgePlan(ctx, store)
	if err != nil {
		return a, err
	}
	bindings := baseline.Bindings()
	if c.Model() != t.Judge.Model || c.Authorities().RuntimeRecipe != t.Judge.Projection || c.Authorities().Environment.ID != bindings.Environment {
		return a, errors.New("evaluation: different choice judge or environment")
	}
	_, stage, err := t.bindWeightStage(ctx, store, "pilot-weight-judge", op, estimator, build, env, t.limit, preview != nil)
	if err != nil {
		return a, err
	}
	// Finish the answerer before the depth estimator loads its convolution
	// library. It belongs to the preview environment only.
	n := len(t.Depth)
	if err = a.judgeRetention(ctx, c, bindings, t.weightPanel, pairs[n:], meter); err != nil {
		return a, err
	}
	if err = a.judgeDepth(ctx, store, t.weightPanel, stage, pairs[:n], env, preview); err != nil {
		return a, err
	}
	a.verdict()
	report, err := artifact.JSONContent(weightAuditContract, a)
	if err != nil {
		return a, err
	}
	a.Receipt = report.Descriptor.ID
	if preview == nil {
		return a, nil
	}
	parents := []artifact.ID{stage, pack, t.fit.Receipt, t.fit.Probe}
	for _, d := range slices.Concat(a.Draws.Draws, a.Previews) {
		parents = append(parents, d.Run)
	}
	for _, j := range a.Judged {
		if j.Report.Valid() {
			parents = append(parents, j.Plan, j.Report)
		}
	}
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-weight-audit/" + a.Receipt.String(), Contents: []artifact.Content{report},
		Lineage: artifact.DependencyLineage(a.Receipt, evaluation.UniqueArtifactIDs(parents)...)})
	return a, err
}

// ReplayWeightAudit reconstructs both panels without permitting any new
// answers, previews or pictures. The receipt binds every original charge.
func (q QualifiedRelease) ReplayWeightAudit(ctx context.Context, store artifact.Repository, id, pack, estimator artifact.ID, replay pilotReplay) (WeightAudit, error) {
	held, err := artifact.RequireJSON[WeightAudit](ctx, store, weightAuditContract, id)
	if err != nil || held.Receipt.Valid() || held.Package != pack || held.Estimator != estimator || held.Build == "" {
		return WeightAudit{}, errors.Join(err, errors.New("evaluation: invalid weight audit"))
	}
	_, probe, err := readWeightPackage(ctx, store, pack, q.binding.Generator, q.native.Panel)
	if err != nil {
		return WeightAudit{}, err
	}
	campaign, err := q.replaySearchJudge(ctx, store, probe.Search, held.Draws, replay, held.Build)
	if err != nil {
		return WeightAudit{}, err
	}
	got, err := q.JudgeWeights(ctx, campaign, held.Draws, pack, estimator, nil, nil)
	if err != nil || got.Receipt != id {
		return WeightAudit{}, errors.Join(err, errors.New("evaluation: weight audit changed"))
	}
	return got, nil
}
