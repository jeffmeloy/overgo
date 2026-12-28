package evaluation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/overgodb"
	"overgo/internal/tensorstats"
)

// AuditPower is the fixed-look, one-sided sign design. A win means strict
// improvement on the paired family or repeat. Pairs counts the trials of
// the particular test. The effect is excess win probability above half, not a change
// in mean accuracy. The binomial model assumes independent, identically
// sampled pairs. As in Klein's design the target power is four in five.
type AuditPower struct {
	Pairs  int     `json:"pairs"`
	Alpha  float64 `json:"alpha"`
	Power  float64 `json:"power"`
	Wins   int     `json:"required_wins,omitempty"`
	MDE    float64 `json:"mde_win_probability_above_half,omitempty"`
	Reason string  `json:"reason,omitempty"`
}

// SignPower is the audit design. Ties and losses both count against a win.
func SignPower(pairs int) AuditPower {
	return signPower(pairs, falseGain)
}

// HeldoutPower uses ReadGain's one-sided tail and conditions on discordant
// groups. Before scoring, zero ties gives the best possible sample size.
func HeldoutPower(groups, ties int) AuditPower {
	if ties < 0 || ties > groups {
		return AuditPower{Alpha: gainTail, Reason: "invalid held-out group or tie count"}
	}
	return signPower(groups-ties, gainTail)
}

// MinimumHeldoutGroups is the first n for which unanimous wins can pass:
// the chance of n wins in n fair trials is 2^-n.
func MinimumHeldoutGroups() int {
	return int(math.Ceil(-math.Log2(gainTail)))
}

// signPower inverts the exact binomial tail twice, first for the rejection
// count under exchangeability, then for the least detectable win probability.
func signPower(pairs int, alpha float64) AuditPower {
	p := AuditPower{Pairs: pairs, Alpha: alpha, Power: 0.8}
	if pairs <= 0 {
		p.Reason = "no paired samples recorded"
		return p
	}
	n := uint64(pairs)
	minimum := sort.Search(pairs, func(i int) bool {
		return tensorstats.BinomialUpperTail(n, uint64(i+1), 0.5) <= p.Alpha
	})
	if minimum == pairs {
		p.Reason = "even unanimous wins cannot reach the one-sided significance level"
		return p
	}
	p.Wins = minimum + 1
	lo, hi := 0.5, 1.0
	for math.Nextafter(lo, hi) < hi {
		mid := (lo + hi) / 2
		if tensorstats.BinomialUpperTail(n, uint64(p.Wins), mid) >= p.Power {
			hi = mid
		} else {
			lo = mid
		}
	}
	p.MDE = hi - 0.5
	return p
}

// WinDesign reports conditional win probability, including the null half.
// An impossible design has no rate and no attainable win count.
func (p AuditPower) WinDesign() string {
	summary := fmt.Sprintf("sign_trials=%d alpha=%g power=%g", p.Pairs, p.Alpha, p.Power)
	if p.Wins == 0 {
		return fmt.Sprintf("%s required_wins=unattainable least_detectable_win_rate=unknown reason=%q", summary, p.Reason)
	}
	return fmt.Sprintf("%s required_wins=%d least_detectable_win_rate=%.8g", summary, p.Wins, 0.5+p.MDE)
}

// RepeatShift returns the exclusive lower bound on a constant improvement in
// the cell's own unit under empirical repeat noise. Both arms independently
// reuse the observed noise distribution, so every ordered pair is equally
// likely. This is conditional on the recorded noise, not a population bound.
func (p AuditPower) RepeatShift(repeats []float64) *float64 {
	if p.Wins == 0 || len(repeats) < 2 {
		return nil
	}
	differences := make([]float64, 0, len(repeats)*len(repeats))
	for _, a := range repeats {
		for _, b := range repeats {
			differences = append(differences, a-b)
		}
	}
	slices.Sort(differences)
	shift := differences[int(math.Ceil((p.MDE+0.5)*float64(len(differences))))-1]
	return &shift
}

// Check reports the binding limit before refusing an oversized or
// underpowered panel. Supply is specific to the proposed endpoint.
func (p AuditPower) Check(w io.Writer, endpoint string, unspent int, effect float64) error {
	limit := p.Reason
	if p.Wins > 0 {
		limit = fmt.Sprintf("%d strict wins required, MDE %.8g above half", p.Wins, p.MDE)
	}
	if _, err := fmt.Fprintf(w, "%s: %d proposed, %d unspent, %s, target %.8g, alpha %.2g, power %.2g\n", endpoint, p.Pairs, unspent, limit, effect, p.Alpha, p.Power); err != nil {
		return err
	}
	switch {
	case unspent <= 0 || p.Pairs > unspent:
		return errors.New("evaluation: insufficient unspent families")
	case p.Wins == 0:
		return fmt.Errorf("evaluation: %s", p.Reason)
	case !(effect >= p.MDE && checked.UnitInterval64(effect+effect)):
		return errors.New("evaluation: missing, invalid or below-MDE target effect")
	}
	return nil
}

// AuditFamilies counts the independent units declared by a recorded reading.
// Training and transcription publish reports directly, without a scored run.
func AuditFamilies(ctx context.Context, store *overgodb.Store, record artifact.ID, measure string, cases uint64, families map[string]string) (int, error) {
	d, found, err := store.Artifact(ctx, record)
	if err != nil || !found {
		return 0, errors.Join(err, errors.New("missing quality source"))
	}
	media := map[string]string{}
	switch d.Schema {
	case HeldoutVerdictSchema:
		v, err := heldoutVerdictCodec().Require(ctx, store, record)
		if err != nil {
			return 0, err
		}
		view, err := sftEvaluationViewCodec().Require(ctx, store, v.View)
		if err != nil {
			return 0, err
		}
		for _, r := range view.Records {
			media[r.ID] = r.Group
		}
	case transcriptionReportContract.Schema:
		report, err := artifact.RequireJSON[TranscriptionReport](ctx, store, transcriptionReportContract, record)
		if err != nil {
			return 0, err
		}
		for _, o := range report.Observations {
			if !o.SilentControl && measure == report.Dataset.String()+"/"+o.Group {
				media[o.Name] = o.Source.String()
			}
		}
	default:
		media, err = CaseMedia(ctx, store, record)
		if err != nil {
			return 0, err
		}
	}
	if uint64(len(media)) != cases {
		return 0, errors.New("family manifest differs from the cell denominator")
	}
	groups := map[string]bool{}
	for name, g := range media {
		if name == "" || g == "" {
			return 0, errors.New("missing case or family identity")
		}
		if strings.HasPrefix(name, TIFASource+"/") || strings.HasPrefix(name, permutedTIFA+"/") {
			if families == nil {
				return 0, errors.New("missing TIFA family manifest")
			}
			g = cmp.Or(families[g], g)
		}
		groups[g] = true
	}
	return len(groups), nil
}
