package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
)

// pilotComparison contains exactly the requests released after both
// searches stopped. There are no fit positions or per-case choices.
type pilotComparison struct {
	Search   artifact.ID       `json:"search"`
	Build    string            `json:"build"`
	Template artifact.ID       `json:"template"`
	Arms     []string          `json:"arms"`
	Draws    []DevelopmentDraw `json:"draws"`
	Negative pilotPair         `json:"negative"`
	Pairs    []pilotPair       `json:"pairs"`
	Requests [][]byte          `json:"requests"`
}

// ComparisonInputs identifies a frozen comparison without printing its prompts.
type ComparisonInputs struct {
	Input    artifact.ID `json:"input"`
	Search   artifact.ID `json:"search"`
	Arms     []string    `json:"arms"`
	Families int         `json:"families"`
	Cases    int         `json:"cases"`
}

var comparisonContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-comparison/v1"}

// PilotComparison holds only the admitted choices and their frozen input contract.
type PilotComparison struct {
	ComparisonInputs
	release     QualifiedRelease
	input       pilotComparison
	search      PilotSearch
	pool        PilotSolve
	witness     PilotDraw
	development PilotJudgments
}

type pilotReplay func(PilotDraws, evaluation.MediaRuntime) evaluation.Runtime

// openSearch reconstructs development only, without accessing any comparison or audit family.
func (q QualifiedRelease) openSearch(ctx context.Context, store artifact.Repository, roots dataroot.Roots, receipt artifact.ID, replay pilotReplay, check projectionCheck) (drawPanel, pilotPass, PilotSearch, error) {
	frozen, err := artifact.RequireJSON[PilotSearch](ctx, store, searchContract, receipt)
	if err != nil || frozen.Slice != q.slice.Declaration.ID || frozen.Receipt.Valid() {
		return drawPanel{}, pilotPass{}, PilotSearch{}, errors.Join(err, errors.New("evaluation: wrong comparison search"))
	}
	pass, err := artifact.RequireJSON[pilotPass](ctx, store, passContract, frozen.Pass)
	if err != nil {
		return drawPanel{}, pilotPass{}, PilotSearch{}, err
	}
	judge := replay(pass.Draws, pass.Judged.Judge)
	p, err := q.openDraws(ctx, store, pass.Draws.Projection, check)
	if err != nil {
		return drawPanel{}, pilotPass{}, PilotSearch{}, err
	}
	search, err := q.frozenSearch(ctx, store, roots, frozen.Build, judge, pass.Draws, pass.Judged, p, receipt)
	return p, pass, search, err
}

// PreparePilotComparison rebuilds the search from its original development
// receipts before asking either tokenizer for a fresh prompt.
func (q QualifiedRelease) PreparePilotComparison(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, receipt artifact.ID, replay pilotReplay, check projectionCheck, native, donor pilotEncoder) (*PilotComparison, error) {
	var out *PilotComparison
	var expected artifact.ID
	if receipt.Kind() == artifact.KindProfile {
		expected = receipt
		prior, err := artifact.RequireJSON[pilotComparison](ctx, store, comparisonContract, receipt)
		if err != nil {
			return nil, err
		}
		receipt, build = prior.Search, prior.Build
	}
	if build == "" {
		return nil, errors.New("evaluation: missing comparison build")
	}
	p, pass, search, err := q.openSearch(ctx, store, roots, receipt, replay, check)
	if err != nil {
		return nil, err
	}
	panel, err := nativeDevelopment(roots)
	if err != nil || panel.ID != q.native.Panel {
		return out, errors.Join(err, errors.New("evaluation: changed comparison population"))
	}
	template, err := artifact.RequireTypedContent(ctx, store, pass.Draws.Witness.Request)
	if err != nil {
		return out, err
	}
	input, err := q.slice.comparisonInputs(search, panel, template, native, donor)
	if err != nil {
		return out, err
	}
	input.Build = build
	content, err := artifact.JSONContent(comparisonContract, input)
	if err != nil {
		return out, err
	}
	id := content.Descriptor.ID
	if expected.Valid() && expected != id {
		return nil, errors.New("evaluation: comparison profile changed")
	}
	if !expected.Valid() {
		_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-comparison/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, receipt, q.baseline, q.requests, input.Template)})
		if err != nil {
			return out, err
		}
	}
	out = &PilotComparison{ComparisonInputs: ComparisonInputs{id, receipt, input.Arms, len(input.Draws) / 2, len(input.Draws)}, release: q, input: input, search: search, witness: pass.Draws.Witness, development: pass.Judged}
	out.pool.Input = p.pool.Input
	for _, name := range input.Arms {
		i := slices.IndexFunc(p.pool.Pool, func(a PilotArm) bool { return a.Name == name })
		if i < 0 || i != 0 && !p.pool.Pool[i].Eligible {
			return nil, errors.New("evaluation: unselected comparison map")
		}
		out.pool.Pool = append(out.pool.Pool, p.pool.Pool[i])
	}
	return out, nil
}

func (slice ControlSlice) comparisonInputs(search PilotSearch, panel MOSSDevelopment, template artifact.Content, native, donor pilotEncoder) (pilotComparison, error) {
	out := pilotComparison{Search: search.Receipt, Template: template.Descriptor.ID}
	if search.Receipt.Kind() != artifact.KindEvidence || search.Slice != slice.Declaration.ID || out.Template.Kind() != artifact.KindFile || template.Validate() != nil {
		return out, errors.New("evaluation: missing frozen search or drawing settings")
	}
	for _, arm := range []string{"native", search.Fixed.Arm, search.Combined.Arm} {
		if composition.BridgeControl(arm) || !slices.Contains(slice.Declaration.Protocol.Pool, arm) {
			return out, errors.New("evaluation: comparison requires a selected candidate or native")
		}
		if !slices.Contains(out.Arms, arm) {
			out.Arms = append(out.Arms, arm)
		}
	}
	cases := slice.Cases(composition.ComparisonView)
	if len(cases) == 0 || len(cases) != len(panel.comparison) {
		return out, errors.New("evaluation: incomplete comparison questions")
	}
	var settings map[string]json.RawMessage
	if json.Unmarshal(template.Data, &settings) != nil || settings["seed"] == nil || settings["prompt"] == nil {
		return out, errors.New("evaluation: missing native comparison settings")
	}
	var families []string
	for _, f := range slice.Declaration.Families {
		if f.View == composition.ComparisonView.View() {
			for range f.Cases {
				families = append(families, f.Family)
			}
		}
	}
	if len(families) != len(cases) {
		return out, errors.New("evaluation: changed comparison membership")
	}
	for i, c := range cases {
		d := panel.comparison[i]
		if d.Family != families[i] || d.Seed != c.Seed || d.Item.ID != c.Name || d.Item.Caption != c.Prompt || len(d.Item.Questions) != 2 {
			return out, errors.New("evaluation: changed comparison family, item or seed")
		}
		// Keep every generation option from the exact native witness.
		settings["prompt"], _ = json.Marshal(c.Prompt)
		settings["seed"], _ = json.Marshal(c.Seed)
		request, err := json.Marshal(settings)
		if err != nil {
			return out, err
		}
		out.Requests = append(out.Requests, request)
		out.Draws = append(out.Draws, d)
	}
	var err error
	out.Negative, err = slice.tokenize(native, donor, pilotRole{composition.ComparisonView, &out.Pairs})
	return out, err
}
