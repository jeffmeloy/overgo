package landing

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/plan"
)

// reportPreflightHolders logs any active measurement run, live card and
// quiet-machine holders, and which lanes of the run under ctx and resources a
// full landing of this change would wait on.
func (l *landing) reportPreflightHolders(ctx context.Context) {
	if note := plan.MeasurementRunNotice(l.home); note != "" {
		fmt.Fprintf(l.Log, "land: %s\n", note)
	}
	holders := plan.ReadResourceHolders(l.Quiet)
	lines := holders.Lines()
	if len(lines) == 0 {
		fmt.Fprintf(l.Log, "land: holders: card and quiet machine are free\n")
	} else {
		for _, line := range lines {
			fmt.Fprintf(l.Log, "land: %s\n", line)
		}
	}
	needsCard := slices.ContainsFunc(l.verifiers, plan.OnTheCard)
	// A change to the plan alone runs no lane, and takes the card and the quiet machine only for a step's check: with
	// none it keeps no stage and waits on neither (Options.Quiet).
	if l.planOnly() {
		takes := "neither the card nor the quiet machine, keeping no stage"
		if needsCard {
			takes = "card turn, quiet machine"
		} else if len(l.verifiers) != 0 {
			takes = "quiet machine"
		}
		fmt.Fprintf(l.Log, "land: landing lanes: none (plan-only change; full landing takes: %s)\n", takes)
		return
	}
	hit, err := l.reachedLanes(ctx)
	if err != nil {
		fmt.Fprintf(l.Log, "land: landing lanes: unread (%v)\n", err)
		return
	}
	var laneNames []string
	for _, candidate := range hit {
		laneNames = append(laneNames, candidate.name)
	}
	lanesSummary := "none"
	if len(laneNames) > 0 {
		lanesSummary = strings.Join(laneNames, ", ")
	}
	var waits []string
	if needsCard {
		waits = append(waits, "card turn")
	}
	waits = append(waits, "quiet machine")
	cardNote := "no"
	if needsCard {
		cardNote = "the step's check"
	}
	fmt.Fprintf(l.Log, "land: landing lanes: %s (card: %s; full landing takes: %s)\n", lanesSummary, cardNote, strings.Join(waits, ", "))
	var contending []string
	if needsCard && len(holders.CardHolders) > 0 {
		contending = append(contending, "card ("+strings.Join(holders.CardHolders, "; ")+")")
	}
	if strings.HasPrefix(holders.QuietMachine, "exclusive") {
		contending = append(contending, "quiet machine ("+holders.QuietMachine+")")
	}
	if len(contending) > 0 {
		fmt.Fprintf(l.Log, "land: landing will wait on: %s\n", strings.Join(contending, "; "))
	}
}
