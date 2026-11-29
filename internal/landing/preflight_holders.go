package landing

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/plan"
)

// reportPreflightHolders logs any active measurement run, live card/test-turn/
// quiet-machine holders, and which lanes and resources a full landing of this
// change would wait on.
func (l *landing) reportPreflightHolders() {
	if note := plan.MeasurementRunNotice(l.Repo); note != "" {
		fmt.Fprintf(l.Log, "land: %s\n", note)
	}
	holders := plan.ReadResourceHolders()
	lines := holders.Lines()
	if len(lines) == 0 {
		fmt.Fprintf(l.Log, "land: holders: card, test turn, and quiet machine are free\n")
	} else {
		for _, line := range lines {
			fmt.Fprintf(l.Log, "land: %s\n", line)
		}
	}
	if l.planOnly() {
		fmt.Fprintf(l.Log, "land: landing lanes: none (plan-only change; will not wait on card or test turn)\n")
		return
	}
	hit, err := l.reachedLanes()
	if err != nil {
		fmt.Fprintf(l.Log, "land: landing lanes: unread (%v)\n", err)
		return
	}
	var laneNames, cardLanes []string
	for _, candidate := range hit {
		laneNames = append(laneNames, candidate.name)
		if !candidate.hostOnly {
			cardLanes = append(cardLanes, candidate.name)
		}
	}
	verifyOnCard := slices.ContainsFunc(l.verifiers, plan.OnTheCard)
	needsCard := verifyOnCard || (len(cardLanes) > 0 && !l.cardOff)
	lanesSummary := "none"
	if len(laneNames) > 0 {
		lanesSummary = strings.Join(laneNames, ", ")
	}
	var waits []string
	if needsCard {
		waits = append(waits, "card turn")
	}
	waits = append(waits, "test turn", "quiet machine")
	cardNote := "no"
	switch {
	case needsCard:
		cardNote = "yes"
	case len(cardLanes) > 0 && l.cardOff:
		cardNote = "deferred"
	}
	fmt.Fprintf(l.Log, "land: landing lanes: %s (card: %s; full landing takes: %s)\n", lanesSummary, cardNote, strings.Join(waits, ", "))
	var contending []string
	if needsCard && len(holders.CardHolders) > 0 {
		contending = append(contending, "card ("+strings.Join(holders.CardHolders, "; ")+")")
	}
	if len(holders.TestTurnHolders) > 0 {
		contending = append(contending, "test turn ("+strings.Join(holders.TestTurnHolders, "; ")+")")
	}
	if strings.HasPrefix(holders.QuietMachine, "exclusive") {
		contending = append(contending, "quiet machine ("+holders.QuietMachine+")")
	}
	if len(contending) > 0 {
		fmt.Fprintf(l.Log, "land: landing will wait on: %s\n", strings.Join(contending, "; "))
	}
}
