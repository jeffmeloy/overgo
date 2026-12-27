package landing

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"overgo/internal/plan"
)

// TrialCounts counts published row results on the commit's calendar day.
// A stop consumes an attempt but judges no candidate. GPUHours is measured
// gate time only, with missing or inseparable costs counted apart.
type TrialCounts struct {
	Attempts          int     `json:"attempts"`
	Judged            int     `json:"judged_candidates"`
	Positive          int     `json:"positive"`
	Negative          int     `json:"negative"`
	Stopped           int     `json:"stopped"`
	Unknown           int     `json:"unknown_outcomes"`
	UnknownCandidates int     `json:"unknown_candidates"`
	GPUHours          float64 `json:"gpu_hours"`
	UnknownGPU        int     `json:"unknown_gpu_costs"`
	trees             map[string]bool
	gpu               time.Duration
}

// readTrials counts only results bound to a row in the landing's final
// trailers. An older Trial-Row without a result is an unknown outcome.
// Ordinary Landed-Row trailers alone say nothing about experiments.
func (delivery *Delivery) readTrials(commit historyCommit, run *spent) {
	body := strings.TrimSpace(commit.body)
	last := strings.LastIndex(body, "\n\n")
	if last < 0 {
		return
	}
	var named []ref
	open := map[string]bool{}
	for line := range strings.Lines(body[last:]) {
		key, row, _ := strings.Cut(strings.TrimSpace(line), ": ")
		if key != plan.LandedRowTrailer && key != plan.TrialRowTrailer {
			continue
		}
		parsed, err := rows(row)
		if err != nil {
			delivery.TrialErrors = append(delivery.TrialErrors, fmt.Sprintf("%.12s: %v", commit.hash, err))
			return
		}
		if len(parsed) != 1 || slices.Contains(named, parsed[0]) {
			delivery.TrialErrors = append(delivery.TrialErrors, fmt.Sprintf("%.12s: ambiguous trial row %q", commit.hash, row))
			return
		}
		named = append(named, parsed[0])
		open[row] = key == plan.TrialRowTrailer
	}
	results, err := trialResults(body, named)
	if err != nil {
		// A malformed judgment cannot establish a win. Keep any
		// explicit Trial-Row as an attempt with an unknown outcome.
		delivery.TrialErrors = append(delivery.TrialErrors, fmt.Sprintf("%.12s: %v", commit.hash, err))
	}
	date := commit.at.Format(time.DateOnly)
	charged := map[string]bool{}
	for _, row := range named {
		result, explicit := results[row.String()]
		if !explicit && !open[row.String()] {
			continue
		}
		if delivery.Trials == nil {
			delivery.Trials = map[string]map[string]*TrialCounts{}
		}
		if delivery.Trials[date] == nil {
			delivery.Trials[date] = map[string]*TrialCounts{}
		}
		counts := delivery.Trials[date][row.item]
		if counts == nil {
			counts = &TrialCounts{trees: map[string]bool{}}
			delivery.Trials[date][row.item] = counts
		}
		if !charged[row.item] {
			// A batch has one gate wall. Never charge it to several items.
			charged[row.item] = true
			shared := slices.ContainsFunc(named, func(other ref) bool { return other.item != row.item })
			if run == nil {
				counts.UnknownGPU++
			} else if _, recorded := run.Stages["verify"]; !recorded || shared && run.modelDuration() > 0 {
				counts.UnknownGPU++
			} else {
				counts.gpu += run.modelDuration()
				counts.GPUHours = counts.gpu.Hours()
			}
		}
		counts.add(result, run)
	}
}

func (counts *TrialCounts) add(result string, run *spent) {
	counts.Attempts++
	switch result {
	case "positive":
		counts.Positive++
	case "negative":
		counts.Negative++
	case "stop":
		counts.Stopped++
		return
	default:
		counts.Unknown++
		return
	}
	if run == nil || run.Tree == "" {
		counts.UnknownCandidates++
		return
	}
	counts.trees[run.Tree] = true
	counts.Judged = len(counts.trees)
}

func (delivery Delivery) trialLines() string {
	var out strings.Builder
	for _, problem := range delivery.TrialErrors {
		fmt.Fprintf(&out, "\ninvalid trial evidence %s", problem)
	}
	if len(delivery.Trials) == 0 {
		return out.String() + "\ntrial outcomes unknown (no recorded trials in this window)"
	}
	for _, day := range slices.Sorted(maps.Keys(delivery.Trials)) {
		for _, item := range slices.Sorted(maps.Keys(delivery.Trials[day])) {
			c := delivery.Trials[day][item]
			fmt.Fprintf(&out, "\ntrials %s %s: %d attempts, %d distinct judged candidates (%d unknown), %d positive, %d negative, %d stopped, %d unknown, %.3f gate GPU hours (%d unknown costs)",
				day, item, c.Attempts, c.Judged, c.UnknownCandidates, c.Positive, c.Negative, c.Stopped, c.Unknown, c.GPUHours, c.UnknownGPU)
		}
	}
	return out.String()
}
