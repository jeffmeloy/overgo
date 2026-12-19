package pilot

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/processmeasure"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
)

// The released ridge maps Qwen3.5-2B 15852e8c to MOSS-Image-SFT. These
// inputs and the upstream numerical controls use the same unpadded tokens.
const (
	templateNode = "pilot-template"
	// TemplateResultSchema identifies the completed panels used for host-only crossings.
	TemplateResultSchema = "overgo/pilot-template-result/v1"
	// PublishedDonorRecipe identifies the local 2B donor for the released ridge.
	PublishedDonorRecipe = "recipe:sha256:b2d92136fe93aac26724a696a3ffba90b58b860acf0e22a295ee199d7889ed83"
	publishedRidgeDigest = "f38d9545188a600acf6d5726d6966042420f53f3e226977bbff42ed64a1b57df"
)

var (
	templateReport = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-template/v1"}
	templateResult = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: TemplateResultSchema}
)

// publishedRidge checks the same open handle that supplies every coefficient.
func publishedRidge(roots dataroot.Roots) (key representation.CenteredProjection, err error) {
	path := roots.References("PlatoKeys-69c4f73d", "moss_image", "qwen35_2b_to_qwen35_9b_moss_image_ridge.safetensors")
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return key, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	sums, err := source.ShardDigests()
	if err != nil || len(sums) != 1 || hex.EncodeToString(sums[0].Digest[:]) != publishedRidgeDigest {
		return key, errors.Join(err, errors.New("evaluation: different published ridge"))
	}
	for name, out := range map[string]*[]float32{"mu_x": &key.Source, "mu_y": &key.Target, "weight": &key.Weight} {
		values, err := safetensors.ReadF32(source.Tensors[name])
		if err != nil {
			return key, err
		}
		*out = values
	}
	return key, nil
}

type templateArm struct {
	Name   string            `json:"name"`
	Rows   artifact.ID       `json:"rows,omitzero"`
	Errors calibrationErrors `json:"errors"`
}

// TemplateCalibration freezes the host comparison before any new image is drawn.
// The original development pass supplies the native and historical ridge controls.
type TemplateCalibration struct {
	Cross        *keyCrossing            `json:"crossing,omitempty"`
	Bridge       *evaluation.BridgeAudit `json:"bridge,omitempty"`
	Receipt      artifact.ID             `json:"receipt,omitzero"`
	Parent       artifact.ID             `json:"parent,omitzero"`
	Search       artifact.ID             `json:"search"`
	Requests     artifact.ID             `json:"requests"`
	Build        string                  `json:"build"`
	Environment  artifact.ID             `json:"capture_environment"`
	PublishedKey string                  `json:"published_ridge_sha256"`
	Captures     []PilotCapture          `json:"captures"`
	Cap          time.Duration           `json:"cap_ns"`
	Fit          calibrationFit          `json:"fit"`
	SmallFit     *calibrationFit         `json:"small_fit,omitempty"`
	Arms         []templateArm           `json:"arms"`
	CacheBytes   int                     `json:"native_cache_bytes"`
	Wall         time.Duration           `json:"wall_ns"`
	CPU          time.Duration           `json:"cpu_ns"`
}

// templateOrder keeps the two intermediate weighting and export checks host-only.
var templateOrder = []string{"content", "all", "weighted", "selected", "published-format", "published-2b", "cached-native"}

var matchedOrder = []string{"published-2b", "matched-2b", "matched-4b"}

func (r TemplateCalibration) operation() artifact.ID {
	if r.Parent.Valid() {
		return r.Parent
	}
	return r.Search
}

// matched checks the common open population and the upstream alpha choice.
// The 222 development tokens exclude the ten negative positions.
func (f calibrationFit) matched() bool {
	alphas := pilotAlphas()
	if f.Prefix != 6 || f.Content != 256 || f.All != 456 || len(f.Trials) != len(alphas) {
		return false
	}
	best := 0
	for i, v := range f.Trials {
		if v.Alpha != alphas[i] || v.Rows != 222 || !checked.PositiveFinite64(v.Penalty) || !checked.Finite64(v.Score) {
			return false
		}
		if v.Score > f.Trials[best].Score {
			best = i
		}
	}
	return best == f.Best
}

// nativeCacheBytes counts only the empty request and the first fit prompt's
// template prefix. Verification against the remaining rows costs no extra storage.
func (data pilotData) nativeCacheBytes() int {
	r := data.requests
	if len(r.Fit) == 0 || len(data.native.Matrices) == 0 {
		return 0
	}
	prefix := slices.Index(r.Fit[0].Content, true)
	if prefix <= 0 {
		return 0
	}
	n, ok := checked.ProductInt(len(r.Negative.Content)+prefix, data.native.Cost.Width, binaryschema.Uint32Bytes)
	if !ok {
		return 0
	}
	return n
}

func (r TemplateCalibration) rows() ([]artifact.ID, error) {
	var ids []artifact.ID
	order := templateOrder
	if c := r.Cross; c != nil {
		if c.Source.String() != MatchedDonorResult || c.Paid <= 0 || r.Parent.Kind() != artifact.KindEvidence || r.Bridge != nil ||
			len(r.Captures) != 0 || r.CacheBytes != 0 || r.SmallFit != nil || !reflect.DeepEqual(r.Fit, calibrationFit{}) {
			return nil, errors.New("evaluation: changed crossing sources or added a fit")
		}
		order = crossedKeys
	} else if r.Parent.Valid() {
		order = matchedOrder
		widths := []int{2048, 2560}
		if r.Bridge != nil {
			order = qwen4Order
			widths = widths[:1]
			if r.Parent.String() != MatchedDonorResult || r.CacheBytes != 212992 || r.SmallFit != nil {
				return nil, errors.New("evaluation: incomplete Qwen4 fit")
			}
		} else if r.CacheBytes != 0 || r.SmallFit == nil || !r.SmallFit.matched() {
			return nil, errors.New("evaluation: incomplete matched donor fits")
		}
		if r.Parent.Kind() != artifact.KindEvidence || !r.Fit.matched() || len(r.Captures) != len(widths) {
			return nil, errors.New("evaluation: changed donor count or fit")
		}
		for i, c := range r.Captures {
			if c.Width != widths[i] || c.Stage.Kind() != artifact.KindEvidence || i > 0 && c.Stage == r.Captures[0].Stage || c.Positions != 688 || c.FitPositions != 256 ||
				c.Attempts == 0 || c.Device <= 0 || c.Wall < c.Device || c.Peak == 0 || c.CPU < 0 || c.Reused {
				return nil, errors.New("evaluation: incomplete matched donor capture")
			}
		}
	} else if r.CacheBytes <= 0 || r.SmallFit != nil || r.Bridge != nil {
		return nil, errors.New("evaluation: changed historical calibration")
	}
	if len(r.Arms) != len(order) {
		return nil, errors.New("evaluation: incomplete calibration arms")
	}
	for i, a := range r.Arms {
		if a.Name == "cached-native" && (a.Errors.Negative.Relative != 0 || a.Errors.Prefix.Relative != 0) {
			return nil, errors.New("evaluation: native cache failed to recover fixed rows")
		}
		draw := r.renders(a.Name)
		if a.Name != order[i] || a.Rows.Valid() != draw || draw && a.Rows.Kind() != artifact.KindOutput || r.Parent.Valid() && slices.Contains(ids, a.Rows) {
			return nil, errors.New("evaluation: changed calibration order or render controls")
		}
		if draw {
			ids = append(ids, a.Rows)
		}
	}
	return ids, nil
}

// templateSequences excludes fit prompts only for the original 2B control.
// The empty request never counts as a fit row in either capture.
func (r pilotRequests) templateSequences(small bool) ([][]int, int) {
	if small {
		r.Fit = nil
	}
	return r.sequences(true)
}

// originalTemplate admits only the first calibration under its frozen search.
func (q QualifiedRelease) originalTemplate(ctx context.Context, store artifact.Reader, id artifact.ID) (TemplateCalibration, error) {
	r, err := artifact.RequireJSON[TemplateCalibration](ctx, store, templateReport, id)
	if err != nil || r.Parent.Valid() || r.Build == "" {
		return r, errors.Join(err, errors.New("evaluation: expected the original calibration"))
	}
	stage, ok, err := runrecord.ResolveStageReceipt(ctx, store, r.Search, templateNode)
	if err != nil || !ok {
		return r, errors.Join(err, errors.New("evaluation: missing original calibration stage"))
	}
	parent, err := q.loadTemplate(ctx, store, stage, r.Search, r.Build, r.Cap)
	if err != nil || parent.Receipt != id {
		return r, errors.Join(err, errors.New("evaluation: changed original calibration"))
	}
	return parent, nil
}

// PrepareTemplateCalibration freezes controls from a search or matches both
// donors on the original calibration's open captions under a new stage.
func (q QualifiedRelease) PrepareTemplateCalibration(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, env runrecord.Environment, operation artifact.ID, replay pilotReplay, check projectionCheck, smallRecipe artifact.ID, tokenize pilotEncoder, small, donor captureEncoder) (TemplateCalibration, error) {
	var out TemplateCalibration
	bridge := operation.String() == MatchedDonorResult
	if build == "" || env.ValidateIdentity() != nil {
		return out, errors.New("evaluation: incomplete template calibration inputs")
	}
	desc, found, err := store.Artifact(ctx, operation)
	if err != nil || !found {
		return out, errors.Join(err, errors.New("evaluation: missing calibration input"))
	}
	if !bridge && desc.Schema != TemplateResultSchema && smallRecipe.String() != PublishedDonorRecipe {
		return out, errors.New("evaluation: changed published donor recipe")
	}
	search := operation
	var parent TemplateCalibration
	matched := desc.Schema == templateReport.Schema
	crossing := !bridge && desc.Schema == TemplateResultSchema
	if !crossing && tokenize == nil {
		return out, errors.New("evaluation: missing calibration tokenizer")
	}
	var policy *evaluation.BridgeAudit
	var cross *keyCrossing
	if bridge {
		prior, err := artifact.RequireJSON[TemplateResult](ctx, store, templateResult, operation)
		if err != nil || len(prior.Controls) != 2 {
			return out, errors.Join(err, errors.New("evaluation: missing matched result"))
		}
		audit, err := q.bridgeAudit(smallRecipe, prior.Controls[0])
		if err != nil {
			return out, err
		}
		policy = &audit
		parent.Receipt, parent.Cap, search = operation, prior.Cap, prior.Search
	} else if crossing {
		if env.Device != "cpu" || tokenize != nil || smallRecipe.Valid() || small != nil || donor != nil {
			return out, errors.New("evaluation: key crossing requires frozen rows on the host")
		}
		c, repeat, err := q.crossingInputs(ctx, store, operation)
		if err != nil {
			return out, err
		}
		cross = &c
		parent.Receipt, parent.Cap, search = operation, repeat.Cap, repeat.Search
	} else if matched {
		parent, err = q.originalTemplate(ctx, store, operation)
		if err != nil {
			return out, err
		}
		search = parent.Search
	}
	p, _, frozen, err := q.openSearch(ctx, store, roots, search, replay, check)
	if err != nil {
		return out, err
	}
	if parent.Receipt.Valid() && parent.Cap != frozen.Cap {
		return out, errors.New("evaluation: changed matched search budget")
	}
	limit := frozen.Cap
	if cross != nil {
		limit -= cross.Paid
	}
	prior, found, err := runrecord.ResolveStageReceipt(ctx, store, operation, templateNode)
	if err != nil {
		return out, err
	}
	if found {
		out, err = q.loadTemplate(ctx, store, prior, search, build, limit)
		if err != nil || out.Environment != env.ID || out.Parent != parent.Receipt || !reflect.DeepEqual(out.Bridge, policy) || !reflect.DeepEqual(out.Cross, cross) {
			return TemplateCalibration{}, errors.Join(err, errors.New("evaluation: changed calibration capture environment"))
		}
		return out, nil
	}
	if cross != nil {
		for _, id := range []artifact.ID{cross.Source, operation} {
			if _, err := q.ReplayTemplateCalibration(ctx, store, roots, id, replay, check); err != nil {
				return out, err
			}
		}
	}
	r := p.requests
	cases := q.slice.Cases(composition.DevelopmentView)
	pairs := r.Development
	if matched || bridge {
		if len(r.Fit) != 20 || len(r.Development) != 10 {
			return out, errors.New("evaluation: changed matched caption panel")
		}
		cases = slices.Concat(q.slice.Cases(composition.FitView), cases)
		pairs = slices.Concat(r.Fit, pairs)
	}
	if len(cases) != len(pairs) || len(cases) == 0 || q.nativeWidth != 4096 || q.donorWidth != 2560 {
		return out, errors.New("evaluation: wrong calibration panel")
	}
	for i, pair := range append([]pilotPair{r.Negative}, pairs...) {
		prompt := ""
		if i > 0 {
			prompt = cases[i-1].Prompt
		}
		// RecordPilotRequests has already checked the native batch. A crossing
		// must preserve its fit offset for projections at development indices.
		seq := pair.Native
		if cross == nil {
			_, seq, err = tokenize.read(prompt)
		}
		if err != nil || !pair.complete() || !reflect.DeepEqual(seq, pair.Native) || !reflect.DeepEqual(seq, pair.Donor) {
			return out, errors.Join(err, fmt.Errorf("evaluation: published donor tokenization differs at request %d", i))
		}
	}
	data, err := q.completedPool(ctx, store, p.report.Pool)
	if err != nil {
		return out, err
	}
	var key representation.CenteredProjection
	if cross == nil {
		key, err = publishedRidge(roots)
		if err != nil {
			return out, err
		}
	}
	if err = env.Publish(ctx, store, templateNode); err != nil {
		return out, err
	}
	out = TemplateCalibration{Cross: cross, Bridge: policy, Parent: parent.Receipt, Search: search, Requests: q.requests, Build: build, Environment: env.ID, PublishedKey: publishedRidgeDigest, Cap: limit}
	var controls TemplateCalibration
	if bridge {
		controls, err = q.bridgeControls(ctx, store, out)
		if err != nil {
			return out, err
		}
	}
	var lesser captureRows
	d := q.slice.Declaration
	sides := []struct {
		recipe  artifact.ID
		width   int
		capture captureEncoder
		into    *captureRows
	}{
		{smallRecipe, len(key.Source), small, &lesser}, {d.Control.Recipe, q.donorWidth, donor, &data.donor},
	}
	if bridge {
		sides = sides[:1]
		sides[0].into = &data.donor
	} else if cross != nil {
		sides = nil
	}
	for _, side := range sides {
		controlOnly := side.into == &lesser && !matched
		ids, fit := r.templateSequences(controlOnly)
		source := captureSource{Requests: q.requests, Recipe: side.recipe, Kernels: d.Kernels, Environment: env.ID, Build: build, Width: side.width, Comparison: controlOnly}
		cost, err := source.capture(ctx, store, env, ids, fit, side.capture)
		if err != nil {
			return out, err
		}
		_, rows, err := source.readStage(ctx, store, cost.Stage, ids, fit)
		if err != nil {
			return out, err
		}
		*side.into = rows
		cost.Reused = false
		out.Captures = append(out.Captures, cost)
	}
	started := time.Now()
	before, ok, err := processmeasure.ReadUse()
	if err != nil || !ok {
		return out, errors.Join(err, errors.New("evaluation: no calibration CPU reading"))
	}
	emit := func(name string, matrices [][]byte) error {
		if err := data.checkMatrices(name == "native", matrices, check); err != nil {
			return err
		}
		residual, err := data.residuals(matrices)
		if err != nil {
			return err
		}
		a := templateArm{Name: name, Errors: residual}
		if out.renders(name) {
			content, err := artifact.JSONContent(projectionOutput, matrices)
			if err != nil {
				return err
			}
			a.Rows = content.Descriptor.ID
			if _, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-rows/" + a.Rows.String(), Contents: []artifact.Content{content}}); err != nil {
				return err
			}
		}
		out.Arms = append(out.Arms, a)
		return nil
	}
	if cross != nil {
		values, err := cross.matrices(ctx, store)
		if err != nil {
			return out, err
		}
		for i, name := range crossedKeys {
			if err := emit(name, values[i]); err != nil {
				return out, err
			}
		}
	} else if bridge {
		out.CacheBytes = data.nativeCacheBytes()
		out.Fit, err = q.bridgeArms(ctx, store, data, controls, emit)
	} else if matched {
		out.SmallFit = new(calibrationFit)
		*out.SmallFit, out.Fit, err = q.matchedDonors(data, lesser, key, emit)
	} else {
		out.CacheBytes = data.nativeCacheBytes()
		out.Fit, err = q.calibrationArms(data, lesser, key, emit)
	}
	if err != nil {
		return out, err
	}
	after, ok, err := processmeasure.ReadUse()
	if err != nil || !ok {
		return out, errors.Join(err, errors.New("evaluation: missing final calibration CPU reading"))
	}
	out.CPU, out.Wall = after.CPU-before.CPU, time.Since(started)
	ids, err := out.rows()
	if err != nil {
		return out, err
	}
	report, err := artifact.JSONContent(templateReport, out)
	if err != nil {
		return out, err
	}
	out.Receipt = report.Descriptor.ID
	stage := out.stage(d.Native.Recipe, ids)
	_, err = runrecord.PublishStageReceipt(ctx, store, stage, []artifact.Content{report}, nil)
	return out, err
}

func (r TemplateCalibration) stage(native artifact.ID, ids []artifact.ID) runrecord.StageReceipt {
	inputs := []artifact.ID{r.Requests, r.Environment}
	for _, c := range r.Captures {
		inputs = append(inputs, c.Stage)
	}
	if r.Bridge != nil {
		inputs = append(inputs, r.Parent)
	} else if r.Cross != nil {
		inputs = append(inputs, r.Parent, r.Cross.Source, r.Cross.Rows[0], r.Cross.Rows[1])
	}
	return runrecord.StageReceipt{Node: templateNode, Operation: r.operation(), Recipe: native, State: runrecord.StageCompleted, Attempt: 1,
		Inputs:  []runrecord.StageBinding{{Port: "captures", Artifacts: inputs}},
		Outputs: []runrecord.StageBinding{{Port: "matrices", Artifacts: append([]artifact.ID{r.Receipt}, ids...)}}}
}

func (q QualifiedRelease) loadTemplate(ctx context.Context, reader artifact.Reader, stage runrecord.StageReceipt, search artifact.ID, build string, cap time.Duration) (TemplateCalibration, error) {
	var out TemplateCalibration
	if len(stage.Outputs) != 1 || len(stage.Outputs[0].Artifacts) == 0 {
		return out, errors.New("evaluation: missing calibration report")
	}
	id := stage.Outputs[0].Artifacts[0]
	out, err := artifact.RequireJSON[TemplateCalibration](ctx, reader, templateReport, id)
	if err != nil || out.Receipt.Valid() || out.Search != search || out.Requests != q.requests || out.Build != build || out.PublishedKey != publishedRidgeDigest || out.Cap != cap || cap <= 0 || !out.Parent.Valid() && len(out.Captures) != 2 || out.CPU < 0 || out.Wall <= 0 {
		return out, errors.Join(err, errors.New("evaluation: changed calibration bindings"))
	}
	out.Receipt = id
	ids, err := out.rows()
	if err != nil {
		return out, err
	}
	want, err := runrecord.NewStageReceipt(out.stage(q.slice.Declaration.Native.Recipe, ids))
	if err != nil || stage.ID != want.ID {
		return out, errors.Join(err, errors.New("evaluation: changed calibration receipts"))
	}
	return out, nil
}

// templatePanel replays the original controls and validates the fixed rows
// against the original native capture before rendering and judging.
func (q QualifiedRelease) templatePanel(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, id artifact.ID, replay pilotReplay, check projectionCheck) (drawPanel, pilotPass, TemplateCalibration, error) {
	var p drawPanel
	var prior pilotPass
	report, err := artifact.RequireJSON[TemplateCalibration](ctx, store, templateReport, id)
	if err != nil {
		return p, prior, report, err
	}
	var controls TemplateCalibration
	var crossed [2][][]byte
	if report.Cross != nil {
		c, repeat, err := q.crossingInputs(ctx, store, report.Parent)
		if err != nil || repeat.Search != report.Search || !reflect.DeepEqual(*report.Cross, c) || repeat.Cap-c.Paid != report.Cap {
			return p, prior, report, errors.Join(err, errors.New("evaluation: changed crossover controls"))
		}
		crossed, err = c.matrices(ctx, store)
		if err != nil {
			return p, prior, report, err
		}
	} else if report.Bridge != nil {
		controls, err = q.bridgeControls(ctx, store, report)
		if err != nil {
			return p, prior, report, err
		}
	} else if report.Parent.Valid() {
		parent, err := q.originalTemplate(ctx, store, report.Parent)
		if err != nil || parent.Search != report.Search || parent.Cap != report.Cap {
			return p, prior, report, errors.Join(err, errors.New("evaluation: changed matched calibration parent"))
		}
	}
	stage, found, err := runrecord.ResolveStageReceipt(ctx, store, report.operation(), templateNode)
	if err != nil || !found {
		return p, prior, report, errors.Join(err, errors.New("evaluation: no matching template stage"))
	}
	original, prior, search, err := q.openSearch(ctx, store, roots, report.Search, replay, check)
	if err != nil {
		return p, prior, report, err
	}
	limit := search.Cap
	if report.Cross != nil {
		limit -= report.Cross.Paid
	}
	report, err = q.loadTemplate(ctx, store, stage, report.Search, build, limit)
	if err != nil || report.Receipt != id {
		return p, prior, report, errors.Join(err, errors.New("evaluation: different template report"))
	}
	data, err := q.completedPool(ctx, store, original.report.Pool)
	if err != nil {
		return p, prior, report, err
	}
	if (!report.Parent.Valid() || report.Bridge != nil) && report.CacheBytes != data.nativeCacheBytes() || data.native.Cost.Width != q.nativeWidth {
		return p, prior, report, errors.New("evaluation: changed native cache size or width")
	}
	for i, c := range report.Captures {
		controlOnly := i == 0 && !report.Parent.Valid()
		ids, fit := data.requests.templateSequences(controlOnly)
		expected := captureSource{Requests: q.requests, Build: build, Kernels: q.slice.Declaration.Kernels, Environment: report.Environment, Recipe: q.slice.Declaration.Control.Recipe, Width: q.donorWidth, Comparison: controlOnly}
		if report.Bridge != nil {
			expected.Width, expected.Recipe = 2048, report.Bridge.Encoder
		} else if i == 0 {
			expected.Width = 2048
			expected.Recipe, err = artifact.ParseID(PublishedDonorRecipe)
			if err != nil {
				return p, prior, report, err
			}
		}
		_, rows, err := expected.readStage(ctx, store, c.Stage, ids, fit)
		rows.Cost.Stage = c.Stage
		if err != nil || rows.Cost != c {
			return p, prior, report, errors.Join(err, errors.New("evaluation: changed template capture"))
		}
	}
	p = drawPanel{stage: stage.ID, recipe: stage.Recipe, held: prior.Draws.Witness, requests: data.requests, branches: map[artifact.ID][]PilotPrompt{}}
	p.pool.Captures = report.Captures
	p.report = PilotConditioning{Requests: id, Development: len(data.requests.Development), Width: q.nativeWidth, Wall: report.Wall, CPU: report.CPU}
	var exported [][]byte
	for i, arm := range report.Arms {
		if report.Bridge != nil && (i == 1 || i == 2) && arm != controls.Arms[i] {
			return p, prior, report, errors.New("evaluation: foreign small donor control")
		}
		if !arm.Rows.Valid() {
			continue
		}
		matrices, err := artifact.RequireJSON[[][]byte](ctx, store, projectionOutput, arm.Rows)
		if err != nil {
			return p, prior, report, err
		}
		if report.Cross != nil && !slices.EqualFunc(crossed[i], matrices, bytes.Equal) {
			return p, prior, report, errors.New("evaluation: changed crossover branch")
		}
		var prompts []PilotPrompt
		if err := data.checkMatrices(arm.Name == "native", matrices, check.collect(&prompts)); err != nil {
			return p, prior, report, err
		}
		scores, err := data.residuals(matrices)
		if err != nil || scores != arm.Errors {
			return p, prior, report, errors.Join(err, errors.New("evaluation: changed calibration residuals"))
		}
		switch arm.Name {
		case "published-format":
			exported = matrices
		case "cached-native":
			cached, err := data.cachedNative(exported)
			if err != nil || !slices.EqualFunc(cached, matrices, bytes.Equal) {
				return p, prior, report, errors.Join(err, errors.New("evaluation: changed native cache"))
			}
		}
		p.branches[arm.Rows] = prompts
		p.report.Arms = append(p.report.Arms, projectionArm{Name: arm.Name, Rows: arm.Rows})
	}
	return p, prior, report, nil
}

// DrawTemplateCalibration renders only the new arms on the original search
// prompts and seeds, including the same negative prompt and sampler fields.
func (q QualifiedRelease) DrawTemplateCalibration(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, env runrecord.Environment, id artifact.ID, replay pilotReplay, check projectionCheck, draw pilotRenderer) (PilotDraws, error) {
	if env.ID != q.native.Environment {
		return PilotDraws{}, errors.New("evaluation: changed template renderer")
	}
	p, prior, report, err := q.templatePanel(ctx, store, roots, build, id, replay, check)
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
	for i, r := range requests {
		d := prior.Draws.Draws[i]
		if d.Arm != "native" || d.Request != r.search.Descriptor.ID || d.Seed != r.searchSeed {
			return PilotDraws{}, errors.New("evaluation: different original draw or seed")
		}
	}
	cost, err := p.preparation(ctx, store)
	if err != nil || cost.Device >= report.Cap {
		return PilotDraws{}, errors.Join(err, errors.New("evaluation: calibration budget exhausted before drawing"))
	}
	p.budget = report.Cap - cost.Device
	return p.render(ctx, store, build, env, requests, draw)
}

// TemplateResult records the paired development outcome without selecting
// an arm or releasing any audit family.
type TemplateResult struct {
	Bridge      *bridgeScreen  `json:"bridge,omitempty"`
	Receipt     artifact.ID    `json:"receipt,omitzero"`
	Search      artifact.ID    `json:"search"`
	Controls    []PilotReading `json:"original_controls"`
	Draws       PilotDraws     `json:"draws"`
	Judged      PilotJudgments `json:"judgments"`
	Cost        pilotCost      `json:"additional_cost"`
	Cap         time.Duration  `json:"cap_ns"`
	Paired      []pilotScreen  `json:"against_native"`
	Overrun     time.Duration  `json:"overrun_ns"`
	CacheEffect pilotScreen    `json:"cache_against_exported,omitzero"`
	Donors      *donorScreen   `json:"matched_donors,omitempty"`
}

type donorScreen struct {
	Questions int            `json:"questions_per_arm"`
	Correct   map[string]int `json:"tifa_correct"`
	Effects   []donorEffect  `json:"paired_changes"`
}

type donorEffect struct {
	From    string                   `json:"from"`
	To      string                   `json:"to"`
	Spatial evaluation.PresetVerdict `json:"spatial"`
	Photo   evaluation.PresetVerdict `json:"photo"`
	Joint   evaluation.PresetVerdict `json:"joint"`
}

// compareDonors changes the key at fixed donor, then the donor at fixed
// calibration protocol. A missing image still costs both TIFA answers.
func compareDonors(cases []SliceCase, original, draws []PilotDraw, arms []PilotReading) (*donorScreen, error) {
	n := len(cases)
	if n == 0 || len(original) < n || len(arms) != len(matchedOrder) || len(draws) != n*len(arms) {
		return nil, errors.New("evaluation: incomplete matched panel")
	}
	seen := make(map[artifact.ID]bool)
	for _, d := range original {
		seen[d.Run] = true
	}
	out := &donorScreen{Questions: 2 * n, Correct: make(map[string]int)}
	for i, r := range arms {
		if r.Arm != matchedOrder[i] {
			return nil, errors.New("evaluation: changed matched order")
		}
		for j, d := range draws[i*n : (i+1)*n] {
			ref := original[j]
			if ref.Arm != "native" || ref.Request.Kind() != artifact.KindFile || d.Request != ref.Request || d.Seed != ref.Seed || d.Case != ref.Case || seen[d.Run] ||
				(d.Failure == "") != (d.Image.Kind() == artifact.KindOutput) || d.Failure == "" && (d.Device <= 0 || d.Peak == 0) {
				return nil, errors.New("evaluation: unpaired or unmeasured matched draw")
			}
			seen[d.Run] = true
		}
		out.Correct[r.Arm] = r.Photo + r.Spatial
		if i == 0 {
			continue
		}
		if err := out.effect(cases, arms[i-1], r); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (out *donorScreen) effect(cases []SliceCase, before, r PilotReading) error {
	effect := donorEffect{From: before.Arm, To: r.Arm}
	var err error
	effect.Spatial, err = pairedPilotVerdict(cases, before, r, "swaps")
	if err == nil {
		effect.Photo, err = pairedPilotVerdict(cases, before, r, "photo")
	}
	if err == nil {
		effect.Joint, err = pairedPilotVerdict(cases, before, r, "joint")
	}
	if err != nil {
		return err
	}
	out.Effects = append(out.Effects, effect)
	return nil
}

func (q QualifiedRelease) templateResult(p drawPanel, prior pilotPass, report TemplateCalibration, drawn PilotDraws, judged PilotJudgments, cost pilotCost) (TemplateResult, error) {
	out := TemplateResult{Search: report.Search, Draws: drawn, Judged: judged, Cost: cost, Cap: report.Cap}
	cases := q.slice.Cases(composition.DevelopmentView)
	if len(cases) == 0 || len(drawn.Draws) != len(cases)*len(p.report.Arms) || drawn.Projection != report.Receipt || judged.Projection != report.Receipt || len(judged.Arms) != len(p.report.Arms) || judged.Judge != prior.Judged.Judge {
		return out, errors.New("evaluation: changed calibration comparison")
	}
	for _, control := range prior.Judged.Arms {
		if control.Arm == "native" || control.Arm == "ridge" {
			out.Controls = append(out.Controls, control)
		}
	}
	if len(out.Controls) != 2 || out.Controls[0].Arm != "native" || out.Controls[1].Arm != "ridge" || len(out.Controls[0].Cases) != len(cases) || len(out.Controls[1].Cases) != len(cases) {
		return out, errors.New("evaluation: missing original controls")
	}
	pair := func(a, b PilotReading) (pilotScreen, error) {
		result := pilotScreen{Arm: b.Arm}
		var err error
		result.Protected, err = pairedPilotVerdict(cases, a, b, "protected")
		if err == nil {
			result.Swaps, err = pairedPilotVerdict(cases, a, b, "swaps")
		}
		return result, err
	}
	paid := pilotCharges{}
	for key, e := range judged.PriorFailures {
		id, err := artifact.ParseID(key)
		if err != nil || id.Kind() != artifact.KindRun || e.Failure == "" {
			return out, errors.Join(err, errors.New("evaluation: invalid calibration failure"))
		}
		if err := paid.charge(&out.Cost, id, e); err != nil {
			return out, err
		}
	}
	var exported PilotReading
	rows := drawn.Draws
	for i, r := range judged.Arms {
		if r.Arm != p.report.Arms[i].Name {
			return out, errors.New("evaluation: changed calibration image order")
		}
		if err := paid.panel(&out.Cost, cases, &rows, r); err != nil {
			return out, err
		}
		score, err := pair(out.Controls[0], r)
		if err != nil {
			return out, err
		}
		out.Paired = append(out.Paired, score)
		switch r.Arm {
		case "published-format":
			exported = r
		case "cached-native":
			if len(exported.Cases) != len(cases) {
				return out, errors.New("evaluation: missing export control")
			}
			out.CacheEffect, err = pair(exported, r)
			if err != nil {
				return out, err
			}
		}
	}
	if report.Bridge != nil {
		if out.CacheEffect.Arm != "cached-native" || len(rows) != 0 {
			return out, errors.New("evaluation: incomplete bridge comparison")
		}
		screen, err := screenBridge(cases, judged.Arms, out.Cost)
		if err != nil {
			return out, err
		}
		screen.MayAudit = screen.MayAudit && out.Cost.Device <= report.Cap
		out.Bridge = &screen
	} else if report.Cross != nil {
		var err error
		out.Donors, err = report.Cross.compare(cases, judged.Arms)
		if err != nil {
			return out, err
		}
	} else if report.Parent.Valid() {
		var err error
		out.Donors, err = compareDonors(cases, prior.Draws.Draws, drawn.Draws, judged.Arms)
		if err != nil {
			return out, err
		}
	} else if out.CacheEffect.Arm != "cached-native" || len(rows) != 0 {
		return out, errors.New("evaluation: incomplete cache comparison")
	}
	// An already running judgment finishes even if it crosses the cap.
	out.Overrun = max(out.Cost.Device-report.Cap, 0)
	return out, nil
}

// JudgeTemplateCalibration verifies the original image generator, independent
// judge, measurement charges, prompt pairs and seeds before reporting differences.
func (q QualifiedRelease) JudgeTemplateCalibration(ctx context.Context, roots dataroot.Roots, campaign *evaluation.Campaign, drawn PilotDraws, replay pilotReplay, check projectionCheck, meter judgeMeter) (TemplateResult, error) {
	var out TemplateResult
	store := campaign.Repository()
	p, prior, report, err := q.templatePanel(ctx, store, roots, campaign.Authorities().CodeCommit, drawn.Projection, replay, check)
	if err != nil || len(drawn.Draws) == 0 {
		return out, errors.Join(err, errors.New("evaluation: no template draws"))
	}
	run, err := runrecord.RequireExactRun(ctx, store, drawn.Draws[0].Run)
	if err != nil || run.CodeCommit != report.Build || run.Environment != q.native.Environment {
		return out, errors.Join(err, errors.New("evaluation: wrong template rendering environment"))
	}
	cost, err := p.preparation(ctx, store)
	if err != nil {
		return out, err
	}
	if cost.Device >= report.Cap {
		return out, errors.New("evaluation: calibration budget exhausted before judgment")
	}
	p.budget = report.Cap - cost.Device
	judged, err := q.judgePanel(ctx, roots, campaign, drawn, p, meter)
	if err != nil {
		return out, err
	}
	out, err = q.templateResult(p, prior, report, drawn, judged, cost)
	if err != nil {
		return out, err
	}
	content, err := artifact.JSONContent(templateResult, out)
	if err != nil {
		return out, err
	}
	out.Receipt = content.Descriptor.ID
	if meter != nil {
		err = publishPanelResult(ctx, store, "pilot-template-result", content, drawn, judged, report.Search, p.stage)
	}
	return out, err
}

// ReplayTemplateCalibration checks the recorded result on the original build.
// The native arm supplies the independent judge's plan. A missing drawing or
// answer fails replay before any model can run.
func (q QualifiedRelease) ReplayTemplateCalibration(ctx context.Context, store artifact.Repository, roots dataroot.Roots, receipt artifact.ID, replay pilotReplay, check projectionCheck) (TemplateResult, error) {
	var zero TemplateResult
	claim, err := artifact.RequireJSON[TemplateResult](ctx, store, templateResult, receipt)
	if err != nil || claim.Receipt.Valid() || claim.Judged.Judge != q.native.Judge || len(claim.Draws.Draws) == 0 || len(claim.Controls) != 2 {
		return zero, errors.Join(err, errors.New("evaluation: invalid calibration result"))
	}
	run, err := runrecord.RequireExactRun(ctx, store, claim.Draws.Draws[0].Run)
	if err != nil {
		return zero, err
	}
	controls := PilotJudgments{Judge: q.native.Judge, Arms: claim.Controls}
	campaign, err := controls.replayCampaign(ctx, store, replay(claim.Draws, q.native.Judge), q.native.Judge, run.CodeCommit)
	if err != nil {
		return zero, err
	}
	result, err := q.JudgeTemplateCalibration(ctx, roots, campaign, claim.Draws, replay, check, nil)
	if err != nil || result.Receipt != receipt {
		return zero, errors.Join(err, errors.New("evaluation: changed calibration result"))
	}
	return result, nil
}
