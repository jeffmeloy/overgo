package main

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
)

// unrecordedWorker names the landings whose cost names no worker: no attempt the driver recorded, an interactive
// session's work or a driver's whose record was not written, which the record cannot tell apart (SQA-356).
const unrecordedWorker = "no recorded attempt"

// workerCost is what one worker's landings landed and cost: the steps, the landings, the attempts at them, the
// workers' wall, the gate's wall, and token usage. A refused row summarizes refused attempts' token usage.
type workerCost struct {
	worker                         string
	landings, steps                int
	attempts                       int
	workerWall, gate               time.Duration
	promptTokens, completionTokens int
	refused                        bool
}

// landingCosts reads the cost and benefit of each landing since the date from its trailers (landing's Cost line), by
// the worker that ran its last attempt, counts landings from before landings said their cost, and appends a summary
// row for refused attempts that recorded worker token usage.
func landingCosts(ctx context.Context, root, since string) (costs []workerCost, unsaid int, err error) {
	fields := []string{
		landedRowTrailer,
		landing.WorkerAttemptsTrailer,
		landing.WorkerWallTrailer,
		landing.GateWallTrailer,
		landing.WorkerTrailer,
		landing.WorkerPromptTokensTrailer,
		landing.WorkerCompletionTokensTrailer,
	}
	var format strings.Builder
	format.WriteString("--format=%H")
	for _, field := range fields {
		format.WriteString("%x00%(trailers:key=" + field + ",valueonly,separator=%x2C)")
	}
	log, err := gitauthority.Query(ctx, root, "log", "--since="+since, "--grep="+landedRowTrailer+":", format.String()+"%x1e")
	if err != nil {
		return nil, 0, err
	}
	by := map[string]*workerCost{}
	var order []string
	for record := range strings.SplitSeq(string(log), "\x1e") {
		// The commit, then each field's trailers in the order fields names them.
		_, trailers, _ := strings.Cut(strings.TrimSpace(record), "\x00")
		values := strings.Split(trailers, "\x00")
		if len(values) != len(fields) {
			continue
		}
		read := func(field string) string { return values[slices.Index(fields, field)] }
		steps, attempts, workerWall := read(landedRowTrailer), read(landing.WorkerAttemptsTrailer), read(landing.WorkerWallTrailer)
		gate, workers := read(landing.GateWallTrailer), read(landing.WorkerTrailer)
		promptTok, completionTok := read(landing.WorkerPromptTokensTrailer), read(landing.WorkerCompletionTokensTrailer)
		if strings.TrimSpace(steps) == "" {
			continue
		}
		if strings.TrimSpace(attempts) == "" {
			unsaid++
			continue
		}
		worker := unrecordedWorker
		if named := strings.Split(strings.TrimSpace(workers), ","); named[0] != "" {
			// The last worker named ran the attempt that landed.
			worker = strings.TrimSpace(named[len(named)-1])
		}
		if by[worker] == nil {
			by[worker] = &workerCost{worker: worker}
			order = append(order, worker)
		}
		cost := by[worker]
		cost.landings++
		cost.steps += len(strings.Split(steps, ","))
		cost.attempts += atoi(attempts)
		cost.workerWall += time.Duration(atoi(workerWall)) * time.Second
		cost.gate += time.Duration(atoi(gate)) * time.Second
		cost.promptTokens += atoi(promptTok)
		cost.completionTokens += atoi(completionTok)
	}
	for _, worker := range order {
		costs = append(costs, *by[worker])
	}
	slices.SortStableFunc(costs, func(a, b workerCost) int { return b.steps - a.steps })
	if refusedCount, refusedPrompt, refusedCompletion, readErr := landing.RefusedAttemptTokens(root); readErr == nil && refusedCount > 0 {
		costs = append(costs, workerCost{
			worker:           "refused attempts",
			attempts:         refusedCount,
			promptTokens:     refusedPrompt,
			completionTokens: refusedCompletion,
			refused:          true,
		})
	}
	return costs, unsaid, nil
}

// parseWorkerTokens extracts prompt and completion token counts emitted by a worker's stdout/stderr log.
func parseWorkerTokens(output string) (prompt, completion int) {
	for line := range strings.SplitSeq(output, "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), localTokenLinePrefix)
		if !ok {
			continue
		}
		for field := range strings.FieldsSeq(rest) {
			if value, ok := strings.CutPrefix(field, "prompt="); ok {
				prompt += atoi(value)
			}
			if value, ok := strings.CutPrefix(field, "completion="); ok {
				completion += atoi(value)
			}
		}
	}
	return prompt, completion
}

// atoi is a trailer's whole number, zero where it holds none.
func atoi(value string) int {
	number, _ := strconv.Atoi(strings.TrimSpace(value))
	return number
}

// printCosts prints, for each worker, the steps its landings landed against what they cost, any refused attempts'
// token usage, and how many landings before landings said their cost are not counted.
func printCosts(out io.Writer, costs []workerCost, unsaid int) {
	for _, cost := range costs {
		if cost.refused {
			fmt.Fprintf(out, "refused attempts: %d refusals, %d prompt / %d completion tokens\n",
				cost.attempts, cost.promptTokens, cost.completionTokens)
			continue
		}
		tokens := ""
		if cost.promptTokens > 0 || cost.completionTokens > 0 {
			tokens = fmt.Sprintf(", %d prompt / %d completion tokens", cost.promptTokens, cost.completionTokens)
		}
		fmt.Fprintf(out, "%s: landed %d steps in %d landings, %d worker attempts in %s of their wall, the gate %s%s\n",
			cost.worker, cost.steps, cost.landings, cost.attempts, cost.workerWall, cost.gate, tokens)
	}
	if unsaid > 0 {
		fmt.Fprintf(out, "%d landings from before landings said their cost are not counted\n", unsaid)
	}
}
