package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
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

type pilotReplay func(PilotDraws, MediaRuntime) Runtime

// PreparePilotComparison rebuilds the search from its original development
// receipts before asking either tokenizer for a fresh prompt.
func (q QualifiedRelease) PreparePilotComparison(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, receipt artifact.ID, replay pilotReplay, check projectionCheck, native, donor pilotEncoder) (ComparisonInputs, error) {
	var out ComparisonInputs
	frozen, err := artifact.RequireJSON[PilotSearch](ctx, store, searchContract, receipt)
	if err != nil || build == "" || frozen.Slice != q.slice.Declaration.ID || frozen.Receipt.Valid() {
		return out, errors.Join(err, errors.New("evaluation: wrong comparison search"))
	}
	pass, err := artifact.RequireJSON[pilotPass](ctx, store, passContract, frozen.Pass)
	if err != nil {
		return out, err
	}
	judge := replay(pass.Draws, pass.Judged.Judge)
	search, err := q.frozenSearch(ctx, store, roots, frozen.Build, judge, pass.Draws, pass.Judged, check, receipt)
	if err != nil {
		return out, err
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
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-comparison/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, receipt, q.baseline, q.requests, input.Template)})
	if err != nil {
		return out, err
	}
	return ComparisonInputs{id, receipt, input.Arms, len(input.Draws) / 2, len(input.Draws)}, nil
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
