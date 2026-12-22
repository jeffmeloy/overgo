package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// AuditSupply distinguishes the general TIFA ceiling from the sealed views
// of the current handoff. The latter have no general-purpose audit reader.
type AuditSupply struct {
	unavailable map[string]bool
	Families    map[string]string     `json:"-"`
	Control     artifact.ID           `json:"control,omitzero"`
	Text        dataset.CandidateView `json:"text,omitzero"`
	MOSS        int                   `json:"moss_sealed"`
	MOSSExposed int                   `json:"moss_sealed_spent"`
	Eligible    int                   `json:"eligible_tifa"`
	Spent       int                   `json:"spent_tifa"`
	Weight      int                   `json:"weight_spent"`
	Reserved    int                   `json:"reserved_unscored"`
	Manifest    artifact.ID           `json:"family_manifest,omitzero"`
}

// AuditSupply reads exposures across all builds and judges. Map caption
// aliases to their connected component before subtracting, including MOSS
// reversals. A frozen but unfinished weight panel is unavailable to others.
func (s TIFASample) AuditSupply(ctx context.Context, store *overgodb.Store) (AuditSupply, error) {
	out := AuditSupply{Eligible: s.Eligible, Families: s.families.byItem}
	used, err := evaluation.ExposedTIFA(ctx, store)
	if err != nil {
		return out, err
	}
	spent, weight, reserved := map[string]bool{}, map[string]bool{}, map[string]bool{}
	for id := range used {
		spent[s.families.byItem[id]] = true
	}
	// An interrupted render may have stored the request but no questions.
	input := artifact.JSONContract(artifact.KindFile, "overgo.image-gen-input.v1")
	_, err = store.VisitDocuments(ctx, overgodb.DocumentQuery{Contracts: []artifact.DocumentContract{weightPanelContract, weightAuditContract, input}, Order: overgodb.DocumentOldestFirst}, func(v overgodb.DocumentView) error {
		c := v.Content
		id := c.Descriptor.ID
		if c.Descriptor.Schema == input.Schema {
			var request struct {
				Prompt string `json:"prompt"`
			}
			if err := json.Unmarshal(c.Data, &request); err != nil {
				return err
			}
			if group := s.families.byPrompt[promptKey(request.Prompt)]; group != "" {
				spent[group] = true
			}
			return nil
		}
		if c.Descriptor.Schema == weightPanelContract.Schema {
			p, err := artifact.DecodeJSON[weightPanel](weightPanelContract, c, id)
			if err != nil {
				return err
			}
			for _, d := range slices.Concat(p.Depth, p.Retention) {
				reserved[s.families.byItem[d.Family]] = true
			}
			return nil
		}
		a, err := artifact.DecodeJSON[WeightAudit](weightAuditContract, c, id)
		if err != nil {
			return err
		}
		for _, d := range a.Depth {
			weight[s.families.byItem[d.Family]] = true
		}
		for _, r := range a.Retention {
			weight[s.families.byItem[r.Family]] = true
		}
		return nil
	})
	if err != nil {
		return out, err
	}
	if spent[""] || weight[""] || reserved[""] {
		return out, errors.New("evaluation: unknown TIFA exposure")
	}
	maps.Copy(spent, weight)
	out.Weight = len(weight)
	for _, item := range s.families.fresh {
		f := s.families.byItem[item.ID]
		if spent[f] {
			out.Spent++
		} else if reserved[f] {
			out.Reserved++
		}
	}
	current, err := dataset.CurrentHandoff(ctx, store)
	if err != nil {
		return out, err
	}
	if current != nil {
		shard, err := releasedShard(ctx, store, current.Release)
		if err != nil {
			return out, err
		}
		release, err := shard.open()
		if err != nil {
			return out, err
		}
		out.Text = release.Views[dataset.SliceViewAudit]
		d, err := controlSliceCodec().Require(ctx, store, shard.Slice)
		if err != nil {
			return out, err
		}
		if d.Task != recipe.TaskImageGen || len(d.Sources) != 1 || d.Sources[0].Content != s.Source || len(d.Families) != len(s.families.controls) {
			return out, errors.New("evaluation: changed MOSS control source or family manifest")
		}
		out.Control = d.ID
		seen := map[string]bool{}
		for _, f := range d.Families {
			group := s.families.controls[f.Family]
			role, err := dataset.FamilyView(f.Family)
			if err != nil {
				return out, err
			}
			if role != string(f.View) || group == "" || seen[group] {
				return out, fmt.Errorf("evaluation: inconsistent or overlapping MOSS family in %s", d.ID)
			}
			seen[group] = true
			if role == dataset.SliceViewAudit {
				out.MOSS++
				if spent[group] || reserved[group] {
					out.MOSSExposed++
				}
			}
		}
	}
	out.Manifest, err = artifact.JSONID(artifact.KindProfile, struct {
		Source, Control artifact.ID
		Inventory       AuditSupply
		Families        map[string]string
		Spent, Reserved map[string]bool
	}{s.Source, s.Control, out, s.families.byItem, spent, reserved})
	out.unavailable = spent
	maps.Copy(out.unavailable, reserved)
	return out, err
}

// CheckPanels checks the exact TIFA selection before rendering or publishing
// a weight panel. The two weight endpoints have separate denominators. These
// held-out requests exclude the sealed control slice and cannot claim it.
func (s TIFASample) CheckPanels(w io.Writer, supply AuditSupply, weights bool, effect float64) error {
	panels := [][]evaluation.TIFAItem{s.Items}
	names := []string{"scorecard"}
	if weights {
		depth, retention, _, err := s.weightDraws(s.remaining)
		if err != nil {
			return err
		}
		panels = [][]evaluation.TIFAItem{s.remaining[:len(depth)], s.remaining[len(depth) : len(depth)+len(retention)]}
		names = []string{"depth", "retention"}
	}
	var refusal error
	for i, panel := range panels {
		available := map[string]bool{}
		for _, item := range panel {
			if group := supply.Families[item.ID]; group != "" && !supply.unavailable[group] {
				available[group] = true
			}
		}
		p := evaluation.SignPower(len(panel))
		refusal = errors.Join(refusal, p.Check(w, "held-out TIFA "+names[i]+" (no sealed control credit)", len(available), effect))
	}
	return refusal
}
