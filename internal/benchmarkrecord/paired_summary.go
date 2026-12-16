package benchmarkrecord

import (
	"overgo/internal/scorecard/metric"
	"overgo/internal/tensorstats"
)

// PairedServingSummary describes measured rounds at one prompt independently of the verdict.
// Contended rounds are counted first, failures among the remainder. Step zero is the prompt pick.
// A missing trace contributes no picks. Historical readings without counters contribute no work totals.
type PairedServingSummary struct {
	Tokens          int                          `json:"tokens"`
	Warmups         int                          `json:"warmups"`
	Rounds          int                          `json:"rounds"`
	Contended       int                          `json:"contended"`
	Failed          int                          `json:"failed"`
	Measured        int                          `json:"measured"`
	Picks           int                          `json:"picks"`
	Differences     int                          `json:"differences"`
	FirstDifference *int                         `json:"first_difference,omitempty"`
	Metrics         map[metric.Name]pairedMetric `json:"metrics,omitempty"`
	Control         *decodeTotals                `json:"control,omitempty"`
	Candidate       *decodeTotals                `json:"candidate,omitempty"`
}

// pairedMetric compares medians in the metric's own unit. Delta is the median of
// candidate minus control in each round. Better and Worse count strict changes.
type pairedMetric struct {
	Control   float64 `json:"control"`
	Candidate float64 `json:"candidate"`
	Delta     float64 `json:"delta"`
	Better    int     `json:"better"`
	Worse     int     `json:"worse"`
}

type decodeTotals struct {
	Kernels  uint64 `json:"kernel_launches"`
	Graphs   uint64 `json:"graph_launches"`
	Captures uint64 `json:"graph_instantiations"`
	Updates  uint64 `json:"graph_updates"`
	Waits    uint64 `json:"compute_stream_synchronizations"`
}

func (d *decodeTotals) add(r PairedServingReading) {
	d.Kernels += *r.KernelLaunches
	d.Graphs += r.GraphLaunches
	d.Captures += r.GraphInstantiations
	d.Updates += *r.GraphUpdates
	d.Waits += *r.ComputeStreamSynchronizations
}

// PickDifferences counts comparable positions and disagreements and locates the earliest one.
func (turn PairedServingTurn) PickDifferences() (positions, different int, first *int) {
	a, b := turn.Control.Selected, turn.Candidate.Selected
	if len(a) != len(b) {
		return 0, 0, nil
	}
	for i, pick := range a {
		if pick != b[i] {
			if first == nil {
				first = new(i)
			}
			different++
		}
	}
	return len(a), different, first
}

// Summaries reduces the raw paired measurements without re-running either arm.
func (record PairedServingRecord) Summaries() []PairedServingSummary {
	var summaries []PairedServingSummary
	for _, prompt := range record.Prompts {
		busy, clean, _ := contendedRounds(prompt.Rounds)
		s := PairedServingSummary{Tokens: prompt.Tokens, Warmups: len(prompt.Warmups), Rounds: len(prompt.Rounds), Contended: len(busy)}
		var control, candidate decodeTotals
		complete := true
		used := clean[:0]
		for _, index := range clean {
			turn := prompt.Rounds[index]
			if turn.Control.Failure != "" || turn.Candidate.Failure != "" {
				s.Failed++
				continue
			}
			used = append(used, index)
			n, differences, first := turn.PickDifferences()
			s.Picks += n
			s.Differences += differences
			if first != nil && (s.FirstDifference == nil || *first < *s.FirstDifference) {
				s.FirstDifference = first
			}
			if !turn.Control.hasCounters() || !turn.Candidate.hasCounters() {
				complete = false
				continue
			}
			control.add(turn.Control)
			candidate.add(turn.Candidate)
		}
		s.Measured = len(used)
		if s.Measured > 0 {
			if complete {
				s.Control, s.Candidate = &control, &candidate
			}
			s.Metrics = map[metric.Name]pairedMetric{}
			for _, m := range pairedServingMetrics {
				var a, b, changes []float64
				var result pairedMetric
				for _, index := range used {
					turn := prompt.Rounds[index]
					x, y := m.read(turn.Control), m.read(turn.Candidate)
					a, b, changes = append(a, x), append(b, y), append(changes, y-x)
					if x != y {
						if (y > x) == m.higher {
							result.Better++
						} else {
							result.Worse++
						}
					}
				}
				result.Control, result.Candidate, result.Delta = tensorstats.Median(a), tensorstats.Median(b), tensorstats.Median(changes)
				s.Metrics[m.name] = result
			}
		}
		summaries = append(summaries, s)
	}
	return summaries
}
