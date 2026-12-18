package pilot

import (
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCalibrationReceiptRequiresBothCaptures reopens the ordered host report
// through the real stage reader and rejects a missing or changed binding.
func TestCalibrationReceiptRequiresBothCaptures(t *testing.T) {
	t.Parallel()
	q, r := pilotFixture(t)
	store, env := pilotStore(t, &q, r)
	ctx := t.Context()
	captures := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
	ids, fit := r.templateSequences(true)
	if fit != 0 || len(ids) != 1+len(r.Development) {
		t.Fatal("the released key saw fit rows")
	}
	ids, fit = r.templateSequences(false)
	if fit == 0 || len(ids) != 1+len(r.Development)+len(r.Fit) {
		t.Fatal("4B capture lost a role")
	}
	info := TemplateCalibration{CacheBytes: 212992, Search: testutil.ArtifactID(t, artifact.KindEvidence, "search"), Build: planTestCommit, Requests: q.requests, Environment: env.ID, Captures: captures, Wall: time.Second, Cap: time.Minute, PublishedKey: publishedRidgeDigest}
	extra := []artifact.Descriptor{{ID: info.Search}}
	for i, name := range templateOrder {
		a := templateArm{Name: name}
		if i != 2 && i != 3 {
			a.Rows = testutil.ArtifactID(t, artifact.KindOutput, name)
			extra = append(extra, artifact.Descriptor{ID: a.Rows})
		}
		info.Arms = append(info.Arms, a)
	}
	body := testcheck.Must(artifact.JSONContent(templateReport, info))(t)
	info.Receipt = body.Descriptor.ID
	rows := testcheck.Must(info.rows())(t)
	if len(rows) != 5 {
		t.Fatal("unexpected number of image arms", len(rows))
	}
	saved := testcheck.Must(runrecord.PublishStageReceipt(ctx, store, info.stage(q.slice.Declaration.Native.Recipe, rows), []artifact.Content{body}, extra))(t)
	stage, ok, err := runrecord.ResolveStageReceipt(ctx, store, info.Search, templateNode)
	if err != nil || !ok || stage.ID != saved.ID {
		t.Fatal("missing calibration stage", err)
	}
	got := testcheck.Must(q.loadTemplate(ctx, store, stage, info.Search, info.Build, info.Cap))(t)
	if got.Receipt != info.Receipt || got.Captures[0] != captures[0] || got.Captures[1] != captures[1] {
		t.Fatal("changed captures")
	}
	if _, err := q.loadTemplate(ctx, store, stage, info.Search, info.Build, info.Cap+1); err == nil {
		t.Fatal("changed cap")
	}
	wrong := testcheck.Must(runrecord.NewStageReceipt(info.stage(q.slice.Declaration.Control.Recipe, rows)))(t)
	if _, err := q.loadTemplate(ctx, store, wrong, info.Search, info.Build, info.Cap); err == nil {
		t.Fatal("resumed the native panel under the donor recipe")
	}
	stage.Outputs = nil
	if _, err := q.loadTemplate(ctx, store, stage, info.Search, info.Build, info.Cap); err == nil {
		t.Fatal("missing receipt")
	}
	changed := info
	changed.CacheBytes = 0
	if _, err := changed.rows(); err == nil {
		t.Fatal("allowed a zero-cost native cache")
	}
	info.Arms[6].Errors.Negative.Relative = 0.04
	if _, err := info.rows(); err == nil {
		t.Fatal("nonzero residual on cached empty rows")
	}
	info.Arms[6].Errors.Negative.Relative = 0
	info.Arms[5], info.Arms[6] = info.Arms[6], info.Arms[5]
	if _, err := info.rows(); err == nil {
		t.Fatal("allowed cache before published donor")
	}
}

// TestPilotSearchFreezesOnePassAndChargesSharedAttempts exercises the one
// paired seed per family, including a lost fit and an identical later arm.
func TestPilotSearchFreezesOnePassAndChargesSharedAttempts(t *testing.T) {
	t.Parallel()
	id := func(kind artifact.Kind, name string) artifact.ID { return testutil.ArtifactID(t, kind, name) }
	names := []string{"native", "donor-control", "shuffled-match", "scaled-procrustes", "ridge", "robust"}
	var cases []SliceCase
	for _, family := range []string{"rare", "common"} {
		a, b := family+"1", family+"2"
		for _, pair := range [][2]string{{a, b}, {b, a}} {
			cases = append(cases, SliceCase{Name: pair[0], Swaps: pair[1], Protected: family == "rare", Seed: uint64(len(cases)/2 + 1)})
		}
	}
	charge := pilotExpense{Device: time.Second, CPU: time.Second, Wall: 2 * time.Second, Peak: 5}
	receipt := id(artifact.KindEvidence, "pass")
	projection := id(artifact.KindEvidence, "projection")
	draws := PilotDraws{Projection: projection, Witness: PilotDraw{Run: id(artifact.KindRun, "parity"), pilotExpense: charge}}
	old := charge
	old.Failure = "failed parity"
	judged := PilotJudgments{Projection: projection, PriorFailures: map[string]pilotExpense{id(artifact.KindRun, "old").String(): old}}
	var pool []PilotArm
	for i, name := range names {
		arm := PilotArm{Name: name, Eligible: i >= 3, Factors: id(artifact.KindOutput, name), Trials: []ridgeTrial{{}}}
		reading := PilotReading{Arm: name, Plan: id(artifact.KindProfile, name), Report: id(artifact.KindEvaluation, name), Wall: charge.Wall, CPU: charge.CPU, Device: charge.Device, Peak: 8}
		if i == 4 {
			arm.Eligible, arm.Failure = false, "failed solve"
			reading = PilotReading{Arm: name, Failure: arm.Failure}
		} else {
			source := name
			if i == 5 {
				source = names[3]
				reading.Plan, reading.Report = judged.Arms[3].Plan, judged.Arms[3].Report
			}
			for j, c := range cases {
				d := PilotDraw{Arm: name, Case: testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t), Run: id(artifact.KindRun, source+c.Name), Seed: c.Seed, pilotExpense: charge}
				draws.Draws = append(draws.Draws, d)
				right := j == 0 || i == 1 || i == 2 || i >= 3 && j == 2
				reading.Cases = append(reading.Cases, PilotVerdict{Case: d.Case, Family: c.Name[:len(c.Name)-1], Run: d.Run, Photo: true, Spatial: right})
				reading.Photo++
				if right {
					reading.Spatial++
					reading.Joint++
				}
			}
		}
		pool = append(pool, arm)
		judged.Arms = append(judged.Arms, reading)
	}
	slice := ControlSlice{Declaration: ControlSliceDeclaration{ID: id(artifact.KindProfile, "slice"), Protocol: SliceProtocol{Pool: names, Progression: []ProgressionLevel{{Name: "combined constraints"}}}}, search: map[composition.SearchView][]SliceCase{composition.DevelopmentView: cases}}
	run := func() (PilotSearch, error) {
		return slice.choosePilots(receipt, pilotCost{Wall: charge.Wall, CPU: charge.CPU, Device: charge.Device, Peak: charge.Peak}, pool, draws, judged)
	}
	got := testcheck.Must(run())(t)
	// Four distinct panels of four draws and one judgment, plus setup,
	// the original failed witness and the successful witness.
	if got.Cap != 23*time.Second || got.Combined.Arm != names[3] || got.Combined.Through != 4 || got.Fixed.Through != 6 || got.Fixed.Joint != 2 ||
		got.Fixed.Device != got.Cap || got.Combined.Device != got.Cap || got.Fixed.Peak != 8 || got.Fixed.Wall != 2*got.Cap || got.Fixed.CPU != got.Cap || got.Fixed.Failures != 2 {
		t.Fatal("changed scope, double charge or control selection", got)
	}
	t.Run("template controls", func(t *testing.T) {
		// Reuse the four case fixture, with the two original controls held as prior results.
		q := QualifiedRelease{slice: slice}
		prior := pilotPass{Judged: PilotJudgments{Arms: []PilotReading{judged.Arms[0], judged.Arms[1]}}}
		prior.Judged.Arms[1].Arm = "ridge"
		report := TemplateCalibration{Receipt: projection, Cap: got.Cap}
		panel := drawPanel{}
		fresh := PilotDraws{Projection: projection}
		observed := PilotJudgments{Projection: projection}
		for i, name := range []string{"content", "all", "published-format", "published-2b", "cached-native"} {
			panel.report.Arms = append(panel.report.Arms, projectionArm{Name: name})
			reading := judged.Arms[0]
			reading.Arm, reading.Plan, reading.Report = name, id(artifact.KindProfile, name), id(artifact.KindEvaluation, name)
			reading.Cases = append([]PilotVerdict(nil), reading.Cases...)
			for j, c := range cases {
				d := draws.Draws[j]
				d.Run, d.Arm = id(artifact.KindRun, name+c.Name), name
				reading.Cases[j].Run = d.Run
				if i == 4 && j == 1 {
					d.Failure = "injected"
					reading.Cases[j].Failure = d.Failure
					reading.Cases[j].Photo = false
				}
				fresh.Draws = append(fresh.Draws, d)
			}
			reading.countAnswers()
			observed.Arms = append(observed.Arms, reading)
		}
		evaluate := func() (TemplateResult, error) {
			return q.templateResult(panel, prior, report, fresh, observed, pilotCost{})
		}
		pair := testcheck.Must(evaluate())(t)
		if pair.Cost.Failures != 1 || pair.Cost.Device != 25*time.Second || pair.CacheEffect.Arm != "cached-native" || len(pair.Paired) != 5 {
			t.Fatal("incomplete fixed comparisons", pair.Cost)
		}
		report.Cap = pair.Cost.Device - time.Nanosecond
		if over := testcheck.Must(evaluate())(t); over.Overrun != time.Nanosecond {
			t.Fatal("lost final judgment overrun", over.Cost)
		}
		report.Cap = got.Cap
		fresh.Draws[1].Seed++
		if _, err := evaluate(); err == nil {
			t.Fatal("changed calibration seed")
		}
		fresh.Draws[1].Seed--
		observed.Arms[3], observed.Arms[4] = observed.Arms[4], observed.Arms[3]
		if _, err := evaluate(); err == nil {
			t.Fatal("accepted the cache ahead of a reference")
		}
	})
	// A fresh later attempt costs another panel even when it scores the same.
	for i := range cases {
		last := &draws.Draws[len(draws.Draws)-len(cases)+i]
		last.Run = id(artifact.KindRun, "new"+cases[i].Name)
		judged.Arms[5].Cases[i].Run = last.Run
	}
	judged.Arms[5].Plan = id(artifact.KindProfile, "new")
	got = testcheck.Must(run())(t)
	if got.Cap != 28*time.Second || got.Combined.Device != 23*time.Second {
		t.Fatal("lost prefix savings", got)
	}
	for _, i := range []int{3, 5} {
		judged.Arms[i].Spatial--
		judged.Arms[i].Joint--
		judged.Arms[i].Cases[2].Spatial = false
	}
	got = testcheck.Must(run())(t)
	if got.Fixed.Arm != "native" || got.Combined != got.Fixed || got.Combined.Through != len(pool) {
		t.Fatal("controls or ties displaced native or claimed early savings", got)
	}
	judged.Arms[1].Arm = "substitute"
	if _, err := run(); err == nil {
		t.Fatal("changed control order accepted")
	}
	judged.Arms[1].Arm = names[1]
	judged.Arms[1].Joint++
	if _, err := run(); err == nil {
		t.Fatal("search accepted totals its case answers do not support")
	}
	judged.Arms[1].Joint--
	draws.Draws[0].Seed++
	if _, err := run(); err == nil {
		t.Fatal("accepted substituted search seed")
	}
	draws.Draws[0].Seed--
	judged.Arms[3].Cases[0].Run = draws.Witness.Run
	if _, err := run(); err == nil {
		t.Fatal("accepted unpaired result")
	}
	judged.Arms[3].Cases[0].Run = draws.Draws[3*len(cases)].Run
	charge.Wall = time.Duration(math.MaxInt64)
	if _, err := run(); err == nil {
		t.Fatal("wrapped search budget")
	}
}

// TestMatchedDonorScreenKeepsRequestsAndCostsPaired checks the receipt on the
// wire and a family whose photo and spatial answers move in opposite directions.
func TestMatchedDonorScreenKeepsRequestsAndCostsPaired(t *testing.T) {
	t.Parallel()
	id := func(kind artifact.Kind, name string) artifact.ID { return testutil.ArtifactID(t, kind, name) }
	parent := id(artifact.KindEvidence, "original")
	projection := id(artifact.KindEvidence, "matched")
	report := TemplateCalibration{Receipt: projection, Search: id(artifact.KindEvidence, "search"), Cap: time.Minute}
	names := []string{"published-2b", "matched-2b", "matched-4b"}
	var panel drawPanel
	for _, name := range names {
		rows := id(artifact.KindOutput, name)
		report.Arms = append(report.Arms, templateArm{Name: name, Rows: rows})
		panel.report.Arms = append(panel.report.Arms, projectionArm{Name: name, Rows: rows})
	}
	for _, width := range []int{2048, 2560} {
		report.Captures = append(report.Captures, PilotCapture{Width: width, Positions: 688, FitPositions: 256, Stage: id(artifact.KindEvidence, fmt.Sprint(width)), Attempts: 1, Device: time.Second, Wall: time.Second, Peak: 1})
	}
	fit := calibrationFit{Prefix: 6, Content: 256, All: 456}
	for _, alpha := range pilotAlphas() {
		fit.Trials = append(fit.Trials, ridgeTrial{Alpha: alpha, Penalty: alpha * 2, RidgeScore: RidgeScore{Rows: 222}})
	}
	report.Fit = fit
	decode := func(small *calibrationFit) TemplateCalibration {
		r := report
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(map[string]any{"parent": parent, "small_fit": small}))(t), &r))
		return r
	}
	report = decode(&fit)
	ids := testcheck.Must(report.rows())(t)
	if len(ids) != 3 || report.stage(id(artifact.KindRecipe, "native"), ids).Operation != parent {
		t.Fatal("matched controls share the old search stage", ids)
	}
	reject := func(r TemplateCalibration) {
		t.Helper()
		if _, err := r.rows(); err == nil {
			t.Fatal("accepted incomplete calibration")
		}
	}
	reject(decode(nil))
	fit.Best++
	reject(decode(&fit))
	report.Captures[0].FitPositions = 0
	reject(report)
	report.Captures[0].FitPositions = 256
	report.Captures[1].Stage = artifact.ID{}
	reject(report)
	report.Captures[1].Stage = id(artifact.KindEvidence, "2560")
	report.Arms[0], report.Arms[1] = report.Arms[1], report.Arms[0]
	reject(report)
	report.Arms[0], report.Arms[1] = report.Arms[1], report.Arms[0]
	report.Arms[0].Rows = report.Arms[1].Rows
	reject(report)
	report.Arms[0].Rows = ids[0]

	cases := []SliceCase{{Name: "left", Swaps: "right", Seed: 4, Protected: true}, {Name: "right", Swaps: "left", Seed: 4, Protected: true}}
	q := QualifiedRelease{slice: ControlSlice{search: map[composition.SearchView][]SliceCase{composition.DevelopmentView: cases}}}
	var prior pilotPass
	drawn := PilotDraws{Projection: projection}
	failure := pilotExpense{Failure: "failed earlier", Device: time.Second, Wall: time.Second}
	judged := PilotJudgments{Projection: projection, PriorFailures: map[string]pilotExpense{id(artifact.KindRun, "earlier").String(): failure}}
	for _, name := range append([]string{"native", "ridge"}, names...) {
		r := PilotReading{Arm: name, Plan: id(artifact.KindProfile, name), Report: id(artifact.KindEvaluation, name), Device: time.Second, Wall: time.Second, Peak: 2}
		for j, c := range cases {
			d := PilotDraw{Arm: name, Case: testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t), Request: id(artifact.KindFile, c.Name), Run: id(artifact.KindRun, name+c.Name), Seed: c.Seed, Image: id(artifact.KindOutput, name+c.Name), pilotExpense: pilotExpense{Device: time.Second, Wall: time.Second, Peak: 4}}
			v := PilotVerdict{Case: d.Case, Family: "swap", Run: d.Run, Photo: name == names[0], Spatial: name != names[0]}
			if name == names[2] && j == 1 {
				d.Image, d.Failure = artifact.ID{}, "lost"
				v.Spatial, v.Failure = false, d.Failure
			}
			r.Cases = append(r.Cases, v)
			if name == "native" || name == "ridge" {
				prior.Draws.Draws = append(prior.Draws.Draws, d)
			} else {
				drawn.Draws = append(drawn.Draws, d)
			}
		}
		r.countAnswers()
		if name == "native" || name == "ridge" {
			prior.Judged.Arms = append(prior.Judged.Arms, r)
		} else {
			judged.Arms = append(judged.Arms, r)
		}
	}
	run := func() (TemplateResult, error) {
		return q.templateResult(panel, prior, report, drawn, judged, pilotCost{Wall: 2 * time.Second, Device: 2 * time.Second})
	}
	got := testcheck.Must(run())(t)
	photo := testcheck.Must(pairedPilotVerdict(cases, judged.Arms[0], judged.Arms[1], "photo"))(t)
	if got.Cost.Failures != 2 || got.Cost.Device != 12*time.Second || got.Cost.Peak != 4 || got.CacheEffect.Arm != "" || photo.Losses != 2 || photo.Media != 1 {
		t.Fatal("incorrect costs or family pairing", got.Cost, photo)
	}
	for _, change := range []func(*PilotDraw){
		func(d *PilotDraw) { d.Seed++ }, func(d *PilotDraw) { d.Request = drawn.Draws[1].Request }, func(d *PilotDraw) { d.Device = 0 },
		func(d *PilotDraw) { d.Run = drawn.Draws[0].Run }, func(d *PilotDraw) { d.Run = prior.Draws.Draws[0].Run },
	} {
		d, v := &drawn.Draws[2], &judged.Arms[1].Cases[0]
		saved := *d
		change(d)
		v.Run = d.Run
		if _, err := run(); err == nil {
			t.Fatal("accepted changed draw", d)
		}
		*d, v.Run = saved, saved.Run
	}
	judged.Arms[1].Wall = 0
	if _, err := run(); err == nil {
		t.Fatal("uncharged judge")
	}
}
