package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
)

// The search is the qualified worker's baseline on the panel: every scorable repair of the first wave at the level
// and budget it qualified at, with nothing retrieved. A repair an identical attempt has already scored is not run
// again. The attempt stands as it was, an interrupted one included, so no repair is read twice by one worker, and
// each rank's exposure says what its attempt had seen before.
const searchRule = panelRule + "; the scorable repairs alone, those an identical attempt has already scored first, each standing as that attempt, then the rest, both in rank order"

// The spent ladder's table names the receipts of the runs on the two spent sets.
//
//go:embed testdata/spent_ladder.json
var ladderHeld []byte

//go:embed repair_search.json
var searchHeld []byte

// searchCount is the search's tally over the repairs of one exposure.
type searchCount struct {
	Attempts, Reused, Tested, Verified, Withdrawn int
}

// add counts one attempt of the exposure.
func (c *searchCount) add(reused, tested, verified, withdrawn bool) {
	c.Attempts++
	for count, counted := range map[*int]bool{&c.Reused: reused, &c.Tested: tested, &c.Verified: verified, &c.Withdrawn: withdrawn} {
		if counted {
			*count++
		}
	}
}

// searchBaseline is the search as its receipt and its audit hold it.
type searchBaseline struct {
	Protocol                         presenceProtocol
	Series, Receipt                  artifact.ID
	Attempts, Reused, Tested, Solved int
	Verdict                          string
	Stages                           repairStages
	Exposures                        map[string]searchCount
	Audit                            artifact.ID    `json:",omitzero"`
	Audited                          []auditedSolve `json:",omitempty"`
}

type searchTable struct {
	Rule string
	Run  *searchBaseline `json:",omitempty"`
}

// heldSearch reads the kept table of the search.
func heldSearch() (searchTable, error) {
	var table searchTable
	decoder := json.NewDecoder(bytes.NewReader(searchHeld))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&table); err != nil {
		return table, err
	}
	if table.Rule != searchRule {
		return table, errors.New("the search's table was kept under another rule")
	}
	return table, nil
}

// searchPlan is the search's cases in the order it scores them, with the attempts that already stand.
type searchPlan struct {
	cases     []presenceCase
	ranks     []int
	exposures []string
	streams   [][]string
	reused    []presenceAttempt
	sources   []artifact.ID
	// windows are the texts placed first in each case's window (cited); the search and the scoped runs place none.
	windows []string
	shown   string
	lessons *lessonDocument
	scoped  *presenceReading
	screen  *adviceScreen
}

func (s searchPlan) bind(p presenceProtocol, rule string) (presenceProtocol, error) {
	selection, err := artifact.JSONID(artifact.KindEvidence, s.cases)
	if err != nil {
		return p, err
	}
	controls, err := presenceReading{Attempts: s.attempts()}.controlID()
	p.Selection, p.Rule, p.Controls, p.Shown = selection.String(), rule, controls.DigestHex(), s.shown
	if err == nil && rule == interventionRule {
		// Refuse a changed protocol before a new alias can authorize a
		// second trial. This pin covers both the worker and the controls.
		series, err := artifact.JSONID(artifact.KindProfile, p)
		if err != nil || series.DigestHex() != "49b93cc037f934d553a79da1c6e588f8dcf3745be53a3822fc179065b946417d" {
			return p, errors.Join(err, fmt.Errorf("changed preregistered advice series %s", series))
		}
	}
	return p, err
}

// window is what the plan places first in a case's window, nothing where it names none.
func (s searchPlan) window(i int) string {
	if i < len(s.windows) {
		return s.windows[i]
	}
	return ""
}

// attempts are the plan's attempts before the search generates: the reused ones as they stand, and the rest bound to
// the controls that admitted their repairs.
func (s searchPlan) attempts() []presenceAttempt {
	attempts := slices.Clone(s.reused)
	for i := len(attempts); i < len(s.cases); i++ {
		attempts = append(attempts, presenceAttempt{Base: s.cases[i].Base, PositiveStreams: s.streams[i]})
	}
	return attempts
}

// identical says whether a reading's protocol is this worker's in everything but the cases it ran on.
func (p presenceProtocol) identical(other presenceProtocol) bool {
	other.Selection, other.Rule, other.Controls = p.Selection, p.Rule, p.Controls
	return p == other
}

// searchSources are the receipts a reused attempt may come from: the qualification's stages and the spent ladder's
// runs. Which of them ran this worker is read off each receipt's own protocol.
func searchSources() ([]artifact.ID, error) {
	qualification, err := heldQualification()
	if err != nil {
		return nil, err
	}
	var ladder struct {
		Runs []struct{ Receipt artifact.ID }
	}
	if err := json.Unmarshal(ladderHeld, &ladder); err != nil {
		return nil, err
	}
	var receipts []artifact.ID
	for _, run := range qualification.Runs {
		receipts = append(receipts, run.Receipt)
	}
	for _, run := range ladder.Runs {
		receipts = append(receipts, run.Receipt)
	}
	return receipts, nil
}

// planSearch reads the frozen panel's scorable repairs and the complete readings this worker already has on them.
func planSearch(ctx context.Context, store artifact.Reader, root string, protocol presenceProtocol) (searchPlan, error) {
	panel, err := frozenPanel()
	if err != nil {
		return searchPlan{}, err
	}
	if len(panel.Repairs) == 0 || protocol.Wall != panel.Budget || protocol.Information != panel.Shows || protocol.Search.DigestHex() != freshWorker {
		return searchPlan{}, fmt.Errorf("the search scores the frozen panel at the %s level and %v a task on worker %s", panel.Shows, panel.Budget, freshWorker[:12])
	}
	sources, err := searchSources()
	if err != nil {
		return searchPlan{}, err
	}
	type scored struct {
		attempt presenceAttempt
		c       presenceCase
		source  artifact.ID
	}
	stands := map[string]scored{}
	for _, receipt := range sources {
		reading, err := artifact.RequireJSON[presenceReading](ctx, store, presenceEvidence, receipt)
		if err != nil {
			return searchPlan{}, err
		}
		if !protocol.identical(reading.Protocol) {
			continue
		}
		if err := reading.verify(reading.Protocol); err != nil {
			return searchPlan{}, fmt.Errorf("the reading %s is not complete: %w", receipt, err)
		}
		for i, c := range reading.Cases {
			if _, held := stands[c.Base]; !held {
				stands[c.Base] = scored{reading.Attempts[i], c, receipt}
			}
		}
	}
	tasks, admitted, err := repairWave(ctx, store)
	if err != nil {
		return searchPlan{}, err
	}
	var plan, rest searchPlan
	for _, r := range panel.Repairs {
		if r.Case == nil {
			continue
		}
		c, err := freshCase(ctx, root, tasks[r.Rank], admitted[r.Rank], 1)
		if err != nil {
			return searchPlan{}, err
		}
		c.Neighbor = r.Case.Neighbor
		if c.Base != r.Case.Base || !slices.Equal(c.Checks, r.Case.Checks) || !slices.Equal(c.Paths, r.Case.Paths) {
			return searchPlan{}, fmt.Errorf("the repair at rank %d is not the one frozen", r.Rank)
		}
		to := &rest
		if stood, held := stands[c.Base]; held && stood.c.Neighbor == c.Neighbor && slices.Equal(stood.c.Checks, c.Checks) && slices.Equal(stood.c.Paths, c.Paths) {
			to = &plan
			plan.reused, plan.sources = append(plan.reused, stood.attempt), append(plan.sources, stood.source)
		}
		to.cases, to.ranks, to.exposures, to.streams = append(to.cases, c), append(to.ranks, r.Rank), append(to.exposures, r.Exposure), append(to.streams, r.Streams)
	}
	plan.cases, plan.ranks = append(plan.cases, rest.cases...), append(plan.ranks, rest.ranks...)
	plan.exposures, plan.streams = append(plan.exposures, rest.exposures...), append(plan.streams, rest.streams...)
	return plan, nil
}
