package main

import (
	"errors"
	"slices"
	"time"

	"overgo/internal/checked"
	"overgo/internal/evaluation"
)

func cardPerFix(card time.Duration, solved int) time.Duration {
	if solved <= 0 {
		return 0
	}
	return card / time.Duration(solved)
}

// repairArmReadings describes complete, audited first-wave pairs. Match by
// base because the candidate moves reused attempts to the front. Each stratum
// charges time holding the card during attempts. Shared setup and editor costs
// remain in the whole-run ledger, never apportioned by an assumed rate.
func repairArmReadings(base, candidate presenceReading, before, after solveAudit, exposures []string) ([]evaluation.ArmReading, error) {
	if len(exposures) != len(candidate.Attempts) || len(base.Attempts) != len(exposures) || len(exposures) == 0 {
		return nil, errors.New("unequal repair panels")
	}
	charge := func(a presenceAttempt, audit solveAudit, budget time.Duration) (evaluation.ArmAttempt, error) {
		cost := evaluation.ArmAttempt{Solved: a.Outcome == "verified" && !audit.withdrawn(a.Base), Card: a.Wall}
		if a.Outcome == interrupted {
			cost.Card = max(cost.Card, budget)
		}
		for _, turn := range a.Turns {
			var ok bool
			if cost.OutputTokens, ok = checked.AddInt(cost.OutputTokens, turn.OutputTokens); !ok {
				return cost, errors.New("invalid repair token charge")
			}
			if cost.ToolCalls, ok = checked.AddInt(cost.ToolCalls, len(turn.Reply.ToolCalls)); !ok {
				return cost, errors.New("invalid repair tool charge")
			}
		}
		return cost, nil
	}
	prior := make(map[string]presenceAttempt)
	for _, a := range base.Attempts {
		prior[a.Base] = a
	}
	strata := make(map[string][]evaluation.PairedTask)
	for i, a := range candidate.Attempts {
		exposure := exposures[i]
		b, found := prior[a.Base]
		if !found || !slices.Contains(panelExposures, exposure) || a.Outcome == "" || b.Outcome == "" {
			return nil, errors.New("unpaired or ineligible first-wave repair")
		}
		delete(prior, a.Base)
		ref, err := charge(b, before, base.Protocol.Wall)
		if err != nil {
			return nil, err
		}
		got, err := charge(a, after, candidate.Protocol.Wall)
		if err != nil {
			return nil, err
		}
		strata[exposure] = append(strata[exposure], evaluation.PairedTask{ID: a.Base, Group: a.Base, Reference: []evaluation.ArmAttempt{ref}, Candidate: []evaluation.ArmAttempt{got}})
	}
	var out []evaluation.ArmReading
	for _, name := range panelExposures {
		if tasks := strata[name]; len(tasks) > 0 {
			reading, err := evaluation.CompareArms("first-wave repairs", name, tasks)
			if err != nil {
				return nil, err
			}
			out = append(out, reading)
		}
	}
	return out, nil
}
