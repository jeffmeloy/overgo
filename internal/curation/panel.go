package curation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
)

// PanelItem names a selected conversation and its related family.
type PanelItem struct {
	Area         string `json:"area"`
	Conversation string `json:"conversation"`
	Family       string `json:"family"`
}

// spreadPanel chooses a medoid and then the most distant remaining question.
// A family's first pick consumes its place immediately, even within one area.
func spreadPanel(ids []string, vectors conversationVectors, take int, family map[string]string, used map[string]bool) []string {
	if len(ids) == 0 || take <= 0 {
		return nil
	}
	distance := func(a, b string) float64 {
		x, y := vectors.question[vectors.position[a]], vectors.question[vectors.position[b]]
		if x == nil || y == nil {
			return 1
		}
		return 1 - math.RoundToEven(dot(x, y)*1e9)/1e9
	}
	nearest := make([]float64, len(ids))
	for i, a := range ids {
		for _, b := range ids {
			nearest[i] += 1 - distance(a, b)
		}
	}
	var chosen []string
	for len(chosen) < take {
		best := -1
		for i, id := range ids {
			if !used[family[id]] && (best < 0 || nearest[i] > nearest[best]) {
				best = i
			}
		}
		if best < 0 {
			break
		}
		id := ids[best]
		chosen = append(chosen, id)
		used[family[id]] = true
		for i, next := range ids {
			d := distance(next, id)
			if len(chosen) == 1 || d < nearest[i] {
				nearest[i] = d
			}
		}
	}
	return chosen
}

func sampleOrder(purpose, a, b string) int {
	return cmp.Or(cmp.Compare(artifact.HashUniform(purpose, a), artifact.HashUniform(purpose, b)), cmp.Compare(a, b))
}

// selectFamilies assigns each family to one sampled question before counting
// the population. A diversity panel reserves families as it selects them.
func selectFamilies(vectors conversationVectors, eligible []string, area, family map[string]string, design string, seed int, z, width float64) ([]PanelItem, []PanelAllocation, error) {
	if design != "estimate" && design != "panel" || !checked.PositiveFinite64(z) || !checked.PositiveFinite64(width) || width > 1 {
		return nil, nil, errors.New("dataset: invalid panel design or precision")
	}
	// Use the maximum binary variance p(1-p) at p=1/2 before scores exist.
	needed := math.Ceil(z * z * 0.25 / (width * width))
	if !checked.PositiveFinite64(needed) || needed >= float64(math.MaxInt) {
		return nil, nil, errors.New("dataset: unusable panel sample size")
	}
	estimate := design == "estimate"
	byArea := map[string][]string{}
	designated := map[string]string{}
	for _, id := range eligible {
		f := family[id]
		if !estimate {
			byArea[area[id]] = append(byArea[area[id]], id)
			continue
		}
		if old := designated[f]; old == "" || sampleOrder("eval-set-item", id, old) < 0 {
			designated[f] = id
		}
	}
	for f, id := range designated {
		byArea[area[id]] = append(byArea[area[id]], f)
	}
	var picks []PanelItem
	var plans []PanelAllocation
	used := map[string]bool{}
	for _, name := range slices.Sorted(maps.Keys(byArea)) {
		ids := byArea[name]
		available := len(ids)
		var chosen []string
		if estimate {
			purpose := fmt.Sprintf("eval-set-sample:%d:%s", seed, name)
			slices.SortFunc(ids, func(a, b string) int { return sampleOrder(purpose, a, b) })
			for _, f := range ids[:min(int(needed), available)] {
				chosen = append(chosen, designated[f])
			}
		} else {
			groups := map[string]bool{}
			for _, id := range ids {
				groups[family[id]] = true
			}
			available = len(groups)
			chosen = spreadPanel(ids, vectors, min(int(needed), available), family, used)
		}
		plans = append(plans, PanelAllocation{Area: name, Available: available, Needed: int(needed), Take: min(int(needed), available), Selected: len(chosen)})
		for _, id := range chosen {
			picks = append(picks, PanelItem{Area: name, Conversation: id, Family: family[id]})
		}
	}
	return picks, plans, nil
}

// PanelRequest describes one offline selection from an existing development view.
// Rows contain one vector per present side, keyed by the membership's record IDs.
type PanelRequest struct {
	Scores     *PanelScores           `json:"scores,omitempty"`
	Membership artifact.ID            `json:"membership"`
	Space      embedding.VectorSpace  `json:"space"`
	Rows       map[string]PanelVector `json:"rows,omitempty"`
	Curation   *PanelCuration         `json:"curation,omitempty"`
	Graph      AreaSettings           `json:"graph"`
	Design     string                 `json:"design"`
	Seed       int                    `json:"seed"`
	Z          float64                `json:"z"`
	HalfWidth  float64                `json:"half_width"`
}

// PanelVector pairs question and answer directions with the record representing their related group.
type PanelVector struct {
	Question       []float32 `json:"question,omitempty"`
	Answer         []float32 `json:"answer,omitempty"`
	Representative string    `json:"representative,omitempty"`
}

// PanelAllocation records the population, requested sample size and actual picks in one area.
type PanelAllocation struct {
	Weight           float64        `json:"weight,omitempty"`
	PlannedHalfWidth *float64       `json:"planned_half_width,omitempty"`
	Estimate         *PanelEstimate `json:"estimate,omitempty"`

	Area      string `json:"area"`
	Available int    `json:"available"`
	Needed    int    `json:"needed"`
	Take      int    `json:"take"`
	Selected  int    `json:"selected"`
}

// Panel records selection, planned precision and any estimate from a complete sample.
type Panel struct {
	FitGeneration    string          `json:"fit_generation,omitempty"`
	Families         *FamilyEvidence `json:"families,omitempty"`
	PlannedHalfWidth *float64        `json:"planned_half_width,omitempty"`
	Estimate         *PanelEstimate  `json:"estimate,omitempty"`

	Membership   artifact.ID                   `json:"membership"`
	Input        artifact.ID                   `json:"input"`
	Design       string                        `json:"design"`
	Resolution   float64                       `json:"resolution"`
	Stability    *float64                      `json:"stability,omitempty"`
	Outliers     int                           `json:"outliers"`
	Areas        []PanelAllocation             `json:"areas"`
	Items        []PanelItem                   `json:"items"`
	CleanVersion string                        `json:"clean_version,omitempty"`
	Retrieval    map[string]map[string]float64 `json:"retrieval,omitempty"`
}

// BuildPanel fits the graph only after matching the entire development membership.
// Neither the partition nor the family of a record comes from the vector file.
func BuildPanel(ctx context.Context, view dataset.Membership, request PanelRequest, root, fitOut string) (Panel, error) {
	if err := view.ValidateIdentity(); err != nil {
		return Panel{}, err
	}
	if view.ID != request.Membership || view.Partition != "development" || len(view.Records) == 0 {
		return Panel{}, errors.New("dataset: expected exactly the published development membership")
	}
	space := request.Space
	if space.Modality != "text" || space.Dimensions < 1 || !dataset.ValidName(space.Model) || !dataset.ValidName(space.Processor) || !dataset.ValidName(space.Numerics) {
		return Panel{}, errors.New("dataset: missing text embedding space")
	}
	var retrieval map[string]map[string]float64
	var version string
	var families *FamilyEvidence
	if c := request.Curation; c != nil {
		if request.Rows != nil {
			return Panel{}, errors.New("dataset: supply source recordings or panel rows, never both")
		}
		rows, scores, evidence, err := c.replay(ctx, root, view, space)
		if err != nil {
			return Panel{}, err
		}
		request.Rows, retrieval, families, version = rows, scores, evidence, artifact.SHA256Hex(cleanRules)
	}
	if len(request.Rows) != len(view.Records) {
		return Panel{}, errors.New("dataset: panel row count differs from membership")
	}
	vectors := conversationVectors{position: map[string]int{}}
	family, reps := map[string]string{}, map[string]string{}
	for _, record := range view.Records {
		id := record.ID
		row, ok := request.Rows[id]
		if !ok || row.Question == nil && row.Answer == nil {
			return Panel{}, fmt.Errorf("dataset: no vector for %q", id)
		}
		for _, side := range [][]float32{row.Question, row.Answer} {
			if side == nil {
				continue
			}
			if len(side) != space.Dimensions || !checked.AllFinite32(side) || roundDecimals(dot(side, side)) != 1 {
				return Panel{}, fmt.Errorf("dataset: %q requires unit vectors of width %d", id, space.Dimensions)
			}
		}
		family[id] = record.Group
		reps[id] = cmp.Or(row.Representative, id)
		vectors.position[id] = len(vectors.ids)
		vectors.ids = append(vectors.ids, id)
		vectors.question = append(vectors.question, row.Question)
		vectors.answer = append(vectors.answer, row.Answer)
	}
	for _, id := range vectors.ids {
		rep := reps[id]
		if family[id] != family[rep] || reps[rep] != rep {
			return Panel{}, fmt.Errorf("dataset: %q has no admitted representative %q in its family", id, rep)
		}
	}
	names, resolution, stability, outliers, err := vectors.areas(reps, space.Dimensions, request.Graph)
	if err != nil {
		return Panel{}, err
	}
	areas := map[string]string{}
	for id, rep := range reps {
		areas[id] = names[rep]
	}
	items, plans, err := selectFamilies(vectors, vectors.ids, areas, family, request.Design, request.Seed, request.Z, request.HalfWidth)
	if err != nil {
		return Panel{}, err
	}
	scores := request.Scores
	request.Scores = nil
	input, err := artifact.JSONID(artifact.KindDatasetShard, request)
	if err != nil {
		return Panel{}, err
	}
	panel := Panel{Families: families, CleanVersion: version, Retrieval: retrieval, Membership: view.ID, Input: input, Design: request.Design, Resolution: resolution, Outliers: outliers, Areas: plans, Items: items}
	if checked.Finite64(stability) {
		panel.Stability = &stability
	}
	if err := panel.summarize(request.Z, scores); err != nil {
		return Panel{}, err
	}
	if fitOut != "" {
		if request.Curation == nil || request.Curation.FitMembership == nil || families == nil || *request.Curation.FitMembership != families.FitMembership {
			return Panel{}, errors.New("dataset: fit output requires verified membership")
		}
		if err := panel.publishFit(ctx, fitOut, request.Curation.Sources); err != nil {
			return Panel{}, err
		}
	}
	if families != nil && families.Phrases != nil && families.Phrases.Feedback != nil {
		families.Phrases.Feedback.files = nil
	}
	return panel, nil
}

// PanelScores binds binary outcomes to the request that selected the conversations.
// A missing or null outcome cannot stand for a measured zero.
type PanelScores struct {
	Input  artifact.ID     `json:"input"`
	Values map[string]*int `json:"values"`
}

// PanelEstimate reports the mean and normal-approximation half-width for a family sample.
type PanelEstimate struct {
	Mean      float64 `json:"mean"`
	HalfWidth float64 `json:"half_width"`
}

// summarize follows combine_sharegpt evalsets/allocate.py. Each area has
// equal weight. Within an area, sample families without replacement. Use
// maximum binary variance for planning and the observed rate for scoring.
// A census has no sampling uncertainty, even in a one-family area.
func (p *Panel) summarize(z float64, scores *PanelScores) error {
	if p.Design != "estimate" {
		if scores != nil {
			return errors.New("dataset: diversity selection cannot estimate population performance")
		}
		return nil
	}
	var hits map[string]int
	if scores != nil {
		if scores.Input != p.Input || len(scores.Values) != len(p.Items) {
			return errors.New("dataset: scores do not match the selected sample")
		}
		hits = make(map[string]int, len(p.Areas))
		for _, pick := range p.Items {
			v := scores.Values[pick.Conversation]
			if v == nil || *v != 0 && *v != 1 {
				return fmt.Errorf("dataset: expected a binary score for %q", pick.Conversation)
			}
			hits[pick.Area] += *v
		}
	}
	var planned, observed, mean float64
	weight := 1 / float64(len(p.Areas))
	for i := range p.Areas {
		a := &p.Areas[i]
		n := a.Selected
		if n <= 0 || n != a.Take || n > a.Available {
			return fmt.Errorf("dataset: incomplete sample for %q", a.Area)
		}
		factor := 0.0
		if n < a.Available {
			factor = float64(a.Available-n) / float64(a.Available-1)
		}
		a.Weight = weight
		variance := 0.25 * factor / float64(n)
		planned += weight * weight * variance
		width := z * math.Sqrt(variance)
		a.PlannedHalfWidth = &width
		if scores != nil {
			rate := float64(hits[a.Area]) / float64(n)
			variance = rate * (1 - rate) * factor / float64(n)
			mean += weight * rate
			observed += weight * weight * variance
			a.Estimate = &PanelEstimate{Mean: rate, HalfWidth: z * math.Sqrt(variance)}
		}
	}
	width := z * math.Sqrt(planned)
	p.PlannedHalfWidth = &width
	if scores != nil {
		p.Estimate = &PanelEstimate{Mean: mean, HalfWidth: z * math.Sqrt(observed)}
	}
	return nil
}
