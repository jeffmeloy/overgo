package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
)

type editCount struct {
	Turns, OutputTokens int
}

type editReport struct {
	Receipt                     artifact.ID
	Attempts, Submitted, Tested int
	Exposures                   map[string]searchCount
	Outcomes                    map[string]int
	ByCause                     map[string]map[string]editCount
}

// A submission is one patch call, as in presenceAttempt.score. A stream
// means the judge ran, even when the build failed. Other malformed
// generations cost a turn but never enter the submission denominator.
func (t repairTurn) editCause(p presenceProtocol, patch bool) string {
	calls := t.Reply.ToolCalls
	if patch && len(t.Streams) > 0 {
		switch {
		case t.Result == "verified":
			return "verified"
		case strings.HasPrefix(t.Result, "failed Test"):
			return "assertion failed"
		case t.verdict() == "protected neighbor failed":
			return "neighbor failed"
		default:
			return "build or incomplete"
		}
	}
	if t.Result == "malformed tool call" {
		if t.OutputTokens == min(p.Output, p.Context-t.PromptTokens) {
			return "malformed at output limit"
		}
		return "malformed below output limit"
	}
	if !validRepairCalls(calls) {
		if t.Result == "" && len(calls) == 0 && t.Reply.Content == "" {
			return "no recorded call or result"
		}
		return "invalid call count or batch"
	}
	if !patch {
		for i := range calls {
			if strings.HasPrefix(t.resultAt(i), "refused: ") {
				return "inspection refused"
			}
		}
		return "inspection"
	}
	reason := strings.TrimPrefix(t.verdict(), `refused: agent tool: "repair.patch" failed: `)
	switch strings.TrimPrefix(reason, "refused: ") {
	case "path outside assigned files":
		return "path outside assignment"
	case "unchanged replacement":
		return "unchanged replacement"
	case "empty old requires an empty file":
		return "empty old"
	case "old not found in current source":
		return "old not found"
	case "ambiguous old, include surrounding code":
		return "ambiguous old"
	case "tests are read-only, repair the production code":
		return "read-only tests"
	case "already tested this revision and it failed. Source unchanged. Try a different fix":
		return "already tested"
	case `agent tool: "repair.patch" requires argument "old"`:
		return "missing old"
	case "expected a nonempty edits array only":
		return "invalid edit list"
	}
	if strings.HasPrefix(t.Result, "refused: ") {
		return "other refusal"
	}
	return "unknown untested patch"
}

func countEdits(run *searchBaseline, attempts []presenceAttempt) (editReport, error) {
	r := editReport{Receipt: run.Receipt, Exposures: run.Exposures, Attempts: len(attempts), Outcomes: map[string]int{}, ByCause: map[string]map[string]editCount{}}
	for _, a := range attempts {
		r.Outcomes[a.Outcome]++
		for _, t := range a.Turns {
			calls := t.Reply.ToolCalls
			patch := len(calls) == 1 && calls[0].Function.Name == "repair.patch"
			if patch {
				r.Submitted++
				if len(t.Streams) > 0 {
					r.Tested++
				}
			}
			cause := t.editCause(run.Protocol, patch)
			if r.ByCause[cause] == nil {
				r.ByCause[cause] = map[string]editCount{}
			}
			n := r.ByCause[cause][a.Outcome]
			n.Turns++
			n.OutputTokens += t.OutputTokens
			r.ByCause[cause][a.Outcome] = n
		}
	}
	if r.Attempts != run.Attempts || r.Submitted != run.Stages.Submitted || r.Tested != run.Stages.Tested {
		return editReport{}, errors.New("edit counts differ from the frozen first-wave search")
	}
	return r, nil
}

// Only open the receipt embedded in the first-wave search. No panel
// enumeration, checkout, model or judge is needed to read these counts.
func readEditRefusals(ctx context.Context) (err error) {
	search, err := heldSearch()
	if err != nil {
		return err
	}
	run := search.Run
	if run == nil || run.Protocol.Rule != searchRule {
		return errors.New("missing first-wave search")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	reading, err := artifact.RequireJSON[presenceReading](ctx, db, presenceEvidence, run.Receipt)
	if err != nil {
		return err
	}
	if err := reading.verify(run.Protocol); err != nil {
		return err
	}
	r, err := countEdits(run, reading.Attempts)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}
