package landing

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// Pace is what the campaign's runs of a checkout say of the work's pace: since the event that opened the campaign's
// window (campaignWindow), commits a day, the share of commit attempts the checks refused, and the hours nothing was
// in flight (idleHours). The week to Nov 7 read 44 idle hours and 45% refused, by gaps over an hour between gate runs.
type Pace struct {
	Since          time.Time `json:"since"`
	Opened         string    `json:"opened"`
	LandingsPerDay float64   `json:"landings_per_day"`
	RefusedShare   float64   `json:"refused_share"`
	IdleHours      float64   `json:"idle_hours"`
}

// paceDay is the day landings are counted in, a unit.
const paceDay = 24 * time.Hour

// workWindow is the span the work's records are read over, since the event that opened it, said in words.
type workWindow struct {
	since  time.Time
	opened string
}

// campaignWindow is the window the campaign's pace and its space floor are read over: from the commit the plan of the
// trunk's checkout stamps as the campaign's baseline (plan.Plan.Baseline), the start its owner set, as Git committed
// it; where the checkout holds no plan or its plan stamps none, the whole record, from the first run it keeps.
func campaignWindow(ctx context.Context, trunk processlock.Trunk) (workWindow, error) {
	document, err := plan.Load(filepath.Join(trunk.Checkout(), plan.Path))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return workWindow{}, err
	}
	if document.Baseline == nil || document.Baseline.Commit == "" {
		_, runs, err := stateRecords[spent](trunk, processlock.LandingWaits)
		first := workWindow{opened: "the record's first run"}
		for _, run := range runs {
			if first.since.IsZero() || run.Started.Before(first.since) {
				first.since = run.Started
			}
		}
		return first, err
	}
	committed, err := gitauthority.Query(ctx, trunk.Checkout(), "show", "-s", "--format=%cI", document.Baseline.Commit)
	if err != nil {
		return workWindow{}, err
	}
	since, err := time.Parse(time.RFC3339, strings.TrimSpace(string(committed)))
	return workWindow{since: since, opened: "the campaign's baseline " + document.Baseline.Commit}, err
}

// deliveryWindow is the window the work's delivery is read over: from the start of the newest measurement run the
// trunk's checkout records (plan.ReadMeasurementRun), the campaign's last measured milestone, and where none is
// recorded the campaign's (campaignWindow).
func deliveryWindow(ctx context.Context, trunk processlock.Trunk) (workWindow, error) {
	measured, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return workWindow{}, err
	}
	if recorded {
		return workWindow{since: measured.Started, opened: fmt.Sprintf("the measurement run at %.12s", measured.Commit)}, nil
	}
	return campaignWindow(ctx, trunk)
}

// idleHours are the hours from since to now in which nothing was in flight: no gate run open (runs, settled), no
// re-test run (retests, from its start to its end where its log says one, which a run cut off before saying it has
// not), no measurement run (measured, to its end, or to now while it holds the card), and no refused row awaiting the
// run of it that followed its refusal. A refusal no run followed proves no work after it, and holds nothing. The gaps
// between runs had counted as idle past an hour, a number the records never set.
func idleHours(since, now time.Time, runs []spent, retests []retestLogRun, measured plan.MeasurementRun, recorded bool) time.Duration {
	type span struct{ from, to time.Time }
	var busy []span
	waiting := map[string]time.Time{}
	ordered := slices.Clone(runs)
	slices.SortStableFunc(ordered, func(a, b spent) int { return a.Started.Compare(b.Started) })
	for _, run := range ordered {
		busy = append(busy, span{run.Started, run.Ended})
		for _, row := range referenceRows(run.Reference) {
			if refused, held := waiting[row]; held {
				busy = append(busy, span{refused, run.Started})
				delete(waiting, row)
			}
			if run.Outcome != outcomeLanded && run.Outcome != outcomePreflight {
				waiting[row] = run.Ended
			}
		}
	}
	for _, run := range retests {
		busy = append(busy, span{run.began, run.ended})
	}
	switch {
	case !recorded:
	case !measured.Ended.IsZero():
		busy = append(busy, span{measured.Started, measured.Ended})
	case measured.HoldsTheCard():
		busy = append(busy, span{measured.Started, now})
	}
	slices.SortFunc(busy, func(a, b span) int { return a.from.Compare(b.from) })
	idle, reached := time.Duration(0), since
	for _, held := range busy {
		if !held.from.Before(now) {
			break
		}
		if held.from.After(reached) {
			idle, reached = idle+held.from.Sub(reached), held.from
		}
		if held.to.After(reached) {
			reached = held.to
		}
		if !reached.Before(now) {
			return idle
		}
	}
	return idle + now.Sub(reached)
}

// CampaignPace reads the pace of the campaign's window to now (campaignWindow) from the gate's runs the trunk's
// checkout records, the re-test runners' log beside them and the newest measurement run; a preflight is no commit
// attempt and is left out of the landings and the refused share, and keeps the work in flight as any run does.
func CampaignPace(ctx context.Context, trunk processlock.Trunk, now time.Time) (Pace, error) {
	_, recordedRuns, err := stateRecords[spent](trunk, processlock.LandingWaits)
	if err != nil {
		return Pace{}, err
	}
	all := settled(recordedRuns)
	window, err := campaignWindow(ctx, trunk)
	if err != nil {
		return Pace{}, err
	}
	retests, err := readRetests(processlock.LanesLog.Path(trunk))
	if err != nil {
		return Pace{}, err
	}
	measured, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return Pace{}, err
	}
	attempts := slices.DeleteFunc(slices.Clone(all), func(run spent) bool { return run.Outcome == outcomePreflight || run.Started.Before(window.since) })
	pace := Pace{Since: window.since, Opened: window.opened, IdleHours: idleHours(window.since, now, all, retests, measured, recorded).Hours()}
	landed := 0
	for _, run := range attempts {
		if run.Outcome == outcomeLanded {
			landed++
		}
	}
	if days := now.Sub(window.since).Hours() / paceDay.Hours(); days > 0 {
		pace.LandingsPerDay = float64(landed) / days
	}
	if len(attempts) != 0 {
		pace.RefusedShare = float64(len(attempts)-landed) / float64(len(attempts))
	}
	return pace, nil
}
