package evaluation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/overgodb"
)

var (
	editForecastContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.edit-forecast.v1"}
	editVerdictContract  = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.edit-verdict.v1"}
)

// EditForecast is the proposer's statement before the trial. Group names
// the independent unit, fixed along with the probability. Zero is explicit.
type EditForecast struct {
	Trial       string   `json:"trial"`
	Proposer    string   `json:"proposer"`
	Group       string   `json:"group"`
	Probability *float64 `json:"probability"`
}

// EditVerdict comes from the trial judge. Missing success is no verdict.
// The judge must name the precise forecast it ran under.
type EditVerdict struct {
	Trial    string      `json:"trial"`
	Forecast artifact.ID `json:"forecast"`
	Success  *bool       `json:"success"`
}

type editTrial struct {
	EditForecast
	Forecast         artifact.ID
	ForecastSequence uint64
	VerdictSequence  uint64 `json:",omitempty"`
	Success          *bool
	Score            *editScore `json:",omitempty"`
}

type editScore struct {
	PriorRate, ForecastErrorSquared, PriorErrorSquared float64
}

type ForecastReading struct {
	Proposer                     string
	Trials                       []*editTrial
	Completed, Successes, Scored int
	Wins, Losses, Ties           uint64
	Power                        AuditPower
	GainTail                     float64
	Verdict                      string
}

// Read in introduction order, including the still-open trial. Requiring
// the previous verdict before the next prediction makes the baseline
// knowable at forecast time, even when proposers interleave.
type editHistory struct {
	byTrial    map[string]*editTrial
	byProposer map[string][]*editTrial
	recorded   map[artifact.ID]bool
}

func readEditHistory(ctx context.Context, store *overgodb.Store) (editHistory, overgodb.DocumentPage, error) {
	h := editHistory{map[string]*editTrial{}, map[string][]*editTrial{}, map[artifact.ID]bool{}}
	page, err := store.VisitDocuments(ctx, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{editForecastContract, editVerdictContract},
		Order:     overgodb.DocumentOldestFirst,
	}, h.apply)
	return h, page, err
}

// Apply the same checks on publication and replay. A forecast and its
// outcome introduced together do not establish which was known first.
func (h editHistory) apply(view overgodb.DocumentView) error {
	id := view.Content.Descriptor.ID
	h.recorded[id] = true
	if view.Content.Descriptor.Schema == editForecastContract.Schema {
		f, err := artifact.DecodeJSON[EditForecast](editForecastContract, view.Content, id)
		if err != nil {
			return err
		}
		for _, name := range []string{f.Trial, f.Proposer, f.Group} {
			if name == "" || strings.TrimSpace(name) != name {
				return errors.New("evaluation: edit forecast needs a trial, proposer and group")
			}
		}
		if f.Probability == nil || !checked.UnitInterval64(*f.Probability) {
			return errors.New("evaluation: edit forecast requires a probability between zero and one")
		}
		if h.byTrial[f.Trial] != nil {
			return fmt.Errorf("evaluation: trial %q already has a forecast", f.Trial)
		}
		trials := h.byProposer[f.Proposer]
		if n := len(trials); n > 0 && (trials[n-1].Success == nil || trials[n-1].VerdictSequence >= view.Sequence) {
			return fmt.Errorf("evaluation: missing prior verdict for %q", trials[n-1].Trial)
		}
		t := &editTrial{EditForecast: f, Forecast: id, ForecastSequence: view.Sequence}
		h.byTrial[f.Trial] = t
		h.byProposer[f.Proposer] = append(trials, t)
		return nil
	}
	v, err := artifact.DecodeJSON[EditVerdict](editVerdictContract, view.Content, id)
	if err != nil {
		return err
	}
	t := h.byTrial[v.Trial]
	if t == nil || v.Forecast != t.Forecast || t.ForecastSequence >= view.Sequence || t.Success != nil || v.Success == nil {
		return fmt.Errorf("evaluation: trial %q requires one verdict after its own forecast", v.Trial)
	}
	t.Success, t.VerdictSequence = v.Success, view.Sequence
	return nil
}

func (f EditForecast) Record(ctx context.Context, store *overgodb.Store) (artifact.ID, error) {
	return recordEdit(ctx, store, editForecastContract, f)
}

func (v EditVerdict) Record(ctx context.Context, store *overgodb.Store) (artifact.ID, error) {
	return recordEdit(ctx, store, editVerdictContract, v, v.Forecast)
}

func recordEdit(ctx context.Context, store *overgodb.Store, contract artifact.DocumentContract, value any, parents ...artifact.ID) (artifact.ID, error) {
	content, err := artifact.JSONContent(contract, value)
	if err != nil {
		return artifact.ID{}, err
	}
	id := content.Descriptor.ID
	h, page, err := readEditHistory(ctx, store)
	if err != nil {
		return artifact.ID{}, err
	}
	if h.recorded[id] {
		return id, nil
	}
	if err := h.apply(overgodb.DocumentView{Content: content, Sequence: page.Sequence + 1}); err != nil {
		return artifact.ID{}, err
	}
	// Two writers cannot both advance the same history.
	_, err = artifact.Publish(ctx, store, artifact.Batch{
		Key: "edit/" + id.String(), ExpectedHead: &page.Head, Contents: []artifact.Content{content},
		Lineage: artifact.DependencyLineage(id, parents...),
	})
	return id, err
}

func ReadEditForecasts(ctx context.Context, store *overgodb.Store, proposer string) (ForecastReading, error) {
	h, _, err := readEditHistory(ctx, store)
	if err != nil {
		return ForecastReading{}, err
	}
	r := ForecastReading{Proposer: proposer, Trials: h.byProposer[proposer]}
	if len(r.Trials) == 0 {
		return ForecastReading{}, fmt.Errorf("evaluation: no edit forecasts from %q", proposer)
	}
	var counts pairedCount
	for _, t := range r.Trials {
		if t.Success == nil {
			break
		}
		if r.Completed > 0 {
			prior := float64(r.Successes) / float64(r.Completed)
			p := *t.Probability
			// For a binary outcome squared error is monotone in p. Take
			// the sign before subtraction or squaring can round a win to a tie.
			sign := cmp.Compare(prior, p)
			a, b := p, prior
			if *t.Success {
				sign = -sign
				a, b = 1-p, 1-prior
			}
			t.Score = &editScore{prior, a * a, b * b}
			counts.add(t.Group, int64(sign))
			r.Scored++
		}
		r.Completed++
		if *t.Success {
			r.Successes++
		}
	}
	r.Wins, r.Losses, r.Ties = counts.wins, counts.losses, counts.ties
	r.Power, r.GainTail, r.Verdict = counts.compare(proposer)
	return r, nil
}
