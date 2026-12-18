package pilot

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
)

// probeBinding identifies a pair before either draw starts. A separate binding for
// recovery prevents reusing a native PNG as evidence that an edit was removed.
type probeBinding struct {
	Search     artifact.ID    `json:"search"`
	Projection artifact.ID    `json:"projection"`
	Native     artifact.ID    `json:"native"`
	Source     artifact.ID    `json:"source"`
	Site       string         `json:"site"`
	Runs       [2]artifact.ID `json:"runs"`
	Positions  [2][]int       `json:"positions"`
	id         artifact.ID
}

type pilotIntervention struct {
	site      string
	positions []int
	donor     PilotPrompt
	reading   representation.ProjectionReading
}

// Intervention returns the selected rows, source and destination for an instrumented draw.
func (p PilotPicture) Intervention() (string, []int, PilotPrompt, *representation.ProjectionReading) {
	if v := p.probe; v != nil {
		return v.site, slices.Clone(v.positions), v.donor, &v.reading
	}
	return "", nil, PilotPrompt{}, nil
}

var probeInput = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-probe/v1"}
var probeReading = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-projection-reading/v1"}

func (d *PilotDraw) checkProjection(v *pilotIntervention, r representation.ProjectionReading) error {
	if r.Site != v.site || r.Program.Kind() != artifact.KindProfile || r.Rows != len(v.donor.IDs) ||
		checked.Length(r.WeightBF16, 2, r.Inputs, r.Outputs) != nil || checked.Length(r.Input, r.Rows, r.Inputs) != nil ||
		len(r.Input) != len(r.DonorInput) || checked.Length(r.Output, r.Rows, r.Outputs) != nil || len(r.Output) != len(r.NativeOutput) || len(r.Output) != len(r.DonorOutput) {
		return errors.New("evaluation: incomplete projection operands")
	}
	for _, values := range [][]float32{r.Input, r.DonorInput, r.NativeOutput, r.DonorOutput, r.Output} {
		if !checked.AllFinite32(values) {
			return errors.New("evaluation: nonfinite probe operand")
		}
	}
	for i := range r.Rows {
		want := r.NativeOutput
		if _, selected := slices.BinarySearch(v.positions, i); selected {
			want = r.DonorOutput
		}
		at, end := i*r.Outputs, (i+1)*r.Outputs
		if !slices.Equal(r.Output[at:end], want[at:end]) {
			return errors.New("evaluation: wrong projection row")
		}
	}
	d.Selected = len(v.positions)
	for i, value := range r.Output {
		if r.NativeOutput[i] != value {
			d.Changed++
		}
	}
	return nil
}

// probePair selects solely on native spatial verdicts in immutable development order.
func (p drawPanel) probePair(pass pilotPass) (int, error) {
	n := p.report.Development
	if len(p.report.Arms) == 0 || p.report.Arms[0].Name != "native" || n < 2 || n%2 != 0 || len(p.requests.Development) != n || pass.Draws.Projection != p.report.Input || pass.Judged.Projection != p.report.Input ||
		len(pass.Draws.Draws) < n || !pass.Draws.Witness.Run.Valid() || len(pass.Judged.Arms) == 0 || pass.Judged.Arms[0].Arm != "native" || len(pass.Judged.Arms[0].Cases) != n {
		return 0, errors.New("evaluation: incomplete development controls")
	}
	cases := pass.Judged.Arms[0].Cases
	for i, c := range cases {
		d := pass.Draws.Draws[i]
		if c.Family == "" || d.Arm != "native" || d.Case != p.requests.Development[i].Case || c.Case != d.Case || c.Run != d.Run || d.Failure != c.Failure ||
			i%2 == 1 && (cases[i-1].Family != c.Family || pass.Draws.Draws[i-1].Seed != d.Seed) {
			return 0, errors.New("evaluation: foreign or unpaired development case")
		}
	}
	for i := 0; i < n; i += 2 {
		if cases[i].Failure == "" && cases[i+1].Failure == "" && cases[i].Spatial != cases[i+1].Spatial {
			return i, nil
		}
	}
	return 0, errors.New("evaluation: no native spatial miss with a correct reverse")
}

func (p drawPanel) probePanel(ctx context.Context, store artifact.Repository, search artifact.ID, pass pilotPass, sites [2]string) (drawPanel, []drawRequest, int, error) {
	var panel drawPanel
	first, err := p.probePair(pass)
	if err != nil || search.Kind() != artifact.KindEvidence || sites[0] == "" || sites[1] == "" || sites[0] == sites[1] {
		return panel, nil, 0, errors.Join(err, errors.New("evaluation: invalid probe panel"))
	}
	panel.recipe, panel.held = p.recipe, pass.Draws.Witness
	panel.report.Requests, panel.report.Development = search, 2
	panel.requests.Development = p.requests.Development[first : first+2]
	panel.branches = map[artifact.ID][]PilotPrompt{}
	rows := map[string]artifact.ID{}
	for _, a := range p.report.Arms {
		if a.Name != "native" && a.Name != "ridge" && a.Name != "shuffled-match" {
			continue
		}
		b := p.branches[a.Rows]
		if rows[a.Name].Valid() || a.Failure != "" || len(b) != p.report.Development+1 || !a.Rows.Valid() {
			return panel, nil, 0, errors.New("evaluation: missing development projection")
		}
		rows[a.Name] = a.Rows
		panel.branches[a.Rows] = []PilotPrompt{b[0], b[first+1], b[first+2]}
	}
	if len(rows) != 3 {
		return panel, nil, 0, errors.New("evaluation: missing matched or shuffled control")
	}
	binding := probeBinding{Search: search, Projection: p.stage, Native: rows["native"]}
	var requests []drawRequest
	for i, pair := range panel.requests.Development {
		d := pass.Draws.Draws[first+i]
		request, err := artifact.RequireTypedContent(ctx, store, d.Request)
		if err != nil || d.Image.Kind() != artifact.KindOutput || d.Run.Kind() != artifact.KindRun {
			return panel, nil, 0, errors.Join(err, errors.New("evaluation: missing native control"))
		}
		binding.Runs[i] = d.Run
		if len(pair.Pairs) != len(pair.Content) || len(pair.Excluded) != 0 || len(pair.Pairs) != len(pair.Native.IDs) || len(pair.Pairs) != len(pair.Donor.IDs) {
			return panel, nil, 0, errors.New("evaluation: inconsistent probe alignment")
		}
		for _, branches := range panel.branches {
			if !slices.Equal(branches[i+1].IDs, pair.Native.IDs) {
				return panel, nil, 0, errors.New("evaluation: probe changed native token positions")
			}
		}
		for j, content := range pair.Content {
			// A complete ascending alignment with no exclusions pairs every index with itself.
			if pair.Pairs[j] != [2]int{j, j} {
				return panel, nil, 0, errors.New("evaluation: invalid aligned row")
			}
			if content {
				binding.Positions[i] = append(binding.Positions[i], j)
			}
		}
		if len(binding.Positions[i]) == 0 {
			return panel, nil, 0, errors.New("evaluation: no content positions")
		}
		requests = append(requests, drawRequest{search: request, searchSeed: d.Seed, witness: d.Image})
	}
	add := func(site, arm string) error {
		b := binding
		b.Site, b.Source = site, rows[arm]
		contract, err := artifact.JSONContent(probeInput, b)
		if err != nil {
			return err
		}
		b.id = contract.Descriptor.ID
		parents := evaluation.UniqueArtifactIDs([]artifact.ID{search, p.stage, b.Native, b.Source, b.Runs[0], b.Runs[1]})
		_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-probe/" + b.id.String(), Contents: []artifact.Content{contract}, Lineage: artifact.DependencyLineage(b.id, parents...)})
		if err != nil {
			return err
		}
		name := "recovery"
		if site != "" {
			name = site + "/" + arm
		}
		panel.report.Arms = append(panel.report.Arms, projectionArm{Name: name, Rows: b.Source, probe: &b})
		return nil
	}
	for _, site := range sites {
		for _, arm := range []string{"ridge", "shuffled-match"} {
			if err := add(site, arm); err != nil {
				return panel, nil, 0, err
			}
		}
	}
	err = add("", "native")
	return panel, requests, first, err
}

// DrawProbes replays the frozen development evidence before drawing its paired interventions.
func (q QualifiedRelease) DrawProbes(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, env runrecord.Environment, search artifact.ID, sites [2]string, replay pilotReplay, check projectionCheck, draw pilotRenderer) (PilotDraws, error) {
	if env.ID != q.native.Environment {
		return PilotDraws{}, errors.New("evaluation: changed probe renderer")
	}
	p, pass, _, err := q.openSearch(ctx, store, roots, search, replay, check)
	if err != nil {
		return PilotDraws{}, err
	}
	panel, requests, _, err := p.probePanel(ctx, store, search, pass, sites)
	if err != nil {
		return PilotDraws{}, err
	}
	return panel.render(ctx, store, build, env, requests, draw)
}

// ProbeResult links the two original controls to the executed edits and both recovery images.
type ProbeResult struct {
	Receipt  artifact.ID    `json:"receipt,omitzero"`
	Search   artifact.ID    `json:"search"`
	Panel    artifact.ID    `json:"panel"`
	Items    [2]string      `json:"items"`
	Native   []PilotDraw    `json:"native"`
	Controls []PilotVerdict `json:"controls"`
	Draws    PilotDraws     `json:"draws"`
	Judged   PilotJudgments `json:"judged"`
}

var probeResultContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-probe-result/v1"}

// JudgeProbes verifies both recoveries against the original PNGs before asking the judge about any edit.
func (q QualifiedRelease) JudgeProbes(ctx context.Context, roots dataroot.Roots, campaign *evaluation.Campaign, drawn PilotDraws, sites [2]string, replay pilotReplay, check projectionCheck, meter judgeMeter) (ProbeResult, error) {
	var result ProbeResult
	store := campaign.Repository()
	p, pass, _, err := q.openSearch(ctx, store, roots, drawn.Projection, replay, check)
	if err != nil {
		return result, err
	}
	panel, requests, first, err := p.probePanel(ctx, store, drawn.Projection, pass, sites)
	if err != nil {
		return result, err
	}
	if err := panel.confirmDraws(ctx, store, requests, drawn); err != nil {
		return result, err
	}
	run, err := runrecord.RequireExactRun(ctx, store, drawn.Draws[0].Run)
	if err != nil || run.Environment != q.native.Environment || run.CodeCommit != campaign.Authorities().CodeCommit {
		return result, errors.Join(err, errors.New("evaluation: changed probe build or environment"))
	}
	dev, err := nativeDevelopment(roots)
	if err != nil || dev.ID != q.native.Panel || len(dev.Draws) != p.report.Development {
		return result, errors.Join(err, errors.New("evaluation: changed probe population"))
	}
	dev.Draws = dev.Draws[first : first+2]
	baseline, err := q.nativeJudgePlan(ctx, store)
	if err != nil {
		return result, err
	}

	// Recovery reuses the native answers. Never charge a second judgment for those PNGs.
	edited := drawn
	panel.report.Arms = panel.report.Arms[:len(panel.report.Arms)-1]
	edited.Draws = edited.Draws[:len(edited.Draws)-len(dev.Draws)]
	judged, err := panel.judgeArms(ctx, campaign, edited, dev, baseline.Bindings(), PilotJudgments{Projection: drawn.Projection, Judge: q.native.Judge}, meter)
	if err != nil {
		return result, err
	}
	result = ProbeResult{
		Search: drawn.Projection, Panel: dev.ID, Items: [2]string{dev.Draws[0].Item.ID, dev.Draws[1].Item.ID},
		Native: pass.Draws.Draws[first : first+2], Controls: pass.Judged.Arms[0].Cases[first : first+2], Draws: drawn, Judged: judged,
	}
	content, err := artifact.JSONContent(probeResultContract, result)
	if err != nil {
		return result, err
	}
	result.Receipt = content.Descriptor.ID
	if meter != nil {
		err = publishPanelResult(ctx, store, "pilot-probe-result", content, drawn, judged, result.Search, p.stage, pass.Judged.Arms[0].Report)
	}
	return result, err
}
