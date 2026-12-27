package evaluation

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"overgo/internal/checked"
)

// pairedCount keeps case outcomes and the signed total for each independent
// unit. Even a tied case registers its group in the design.
type pairedCount struct {
	wins, losses, ties uint64
	nets               map[string]int64
}

func (c *pairedCount) add(group string, delta int64) {
	if c.nets == nil {
		c.nets = map[string]int64{}
	}
	c.nets[group] += delta
	switch {
	case delta > 0:
		c.wins++
	case delta < 0:
		c.losses++
	default:
		c.ties++
	}
}

func (c *pairedCount) binary(group string, before, after bool) {
	var delta int64
	if before != after {
		delta = 1
		if before {
			delta = -1
		}
	}
	c.add(group, delta)
}

func (c pairedCount) verdict(name string) PresetVerdict {
	return GroupedPresetVerdict(name, c.wins, c.losses, c.ties, c.nets)
}

// ArmAttempt includes all turns charged to one attempt. Solved means the
// result survived the audit. Attempts without credit still incur their cost.
type ArmAttempt struct {
	Solved                  bool
	OutputTokens, ToolCalls int
	Card                    time.Duration
}

// PairedTask holds complete histories for one task in both arms.
type PairedTask struct {
	ID, Group            string
	Reference, Candidate []ArmAttempt
}

type ArmCost struct {
	Attempts, Solved, OutputTokens, ToolCalls int
	Card                                      time.Duration
	PerSolved                                 *SolvedCost `json:",omitempty"`
}

type SolvedCost struct {
	OutputTokens, ToolCalls, CardSeconds float64
}

func (c *ArmCost) charge(attempts []ArmAttempt) (bool, error) {
	if len(attempts) == 0 {
		return false, errors.New("missing arm attempts")
	}
	solved := false
	for _, a := range attempts {
		tokens, ok := checked.AddInt(c.OutputTokens, a.OutputTokens)
		calls, valid := checked.AddInt(c.ToolCalls, a.ToolCalls)
		if !ok || !valid || a.Card < 0 || a.Card > math.MaxInt64-c.Card {
			return false, errors.New("invalid or overflowing arm cost")
		}
		c.Attempts++
		c.OutputTokens, c.ToolCalls = tokens, calls
		c.Card += a.Card
		solved = solved || a.Solved
	}
	if solved {
		c.Solved++
	}
	return solved, nil
}

func (c *ArmCost) finish() {
	if c.Solved > 0 {
		n := float64(c.Solved)
		c.PerSolved = &SolvedCost{float64(c.OutputTokens) / n, float64(c.ToolCalls) / n, c.Card.Seconds() / n}
	}
}

// ArmReading prints the fixed-look design before the descriptive outcomes.
// An inapplicable reading still reports the observed wins, losses and ties. The power design
// counts groups, while the exact tail flips their complete signed totals.
type ArmReading struct {
	Power                AuditPower
	Source, Exposure     string
	Reference, Candidate ArmCost
	Wins, Losses, Ties   uint64
	GainTail             float64
	Verdict              string
}

func CompareArms(source, exposure string, tasks []PairedTask) (ArmReading, error) {
	if strings.TrimSpace(source) == "" || strings.TrimSpace(exposure) == "" || strings.EqualFold(strings.TrimSpace(exposure), "sealed") || len(tasks) == 0 {
		return ArmReading{}, errors.New("evaluation: expected nonempty unsealed task stratum")
	}
	var counts pairedCount
	seen := make(map[string]bool)
	r := ArmReading{Source: source, Exposure: exposure}
	for _, task := range tasks {
		if task.ID == "" || task.Group == "" || seen[task.ID] {
			return ArmReading{}, fmt.Errorf("evaluation: invalid or repeated paired task %q", task.ID)
		}
		seen[task.ID] = true
		before, err := r.Reference.charge(task.Reference)
		if err != nil {
			return ArmReading{}, err
		}
		after, err := r.Candidate.charge(task.Candidate)
		if err != nil {
			return ArmReading{}, err
		}
		counts.binary(task.Group, before, after)
	}
	r.Reference.finish()
	r.Candidate.finish()
	r.Power = SignPower(len(counts.nets))
	r.Wins, r.Losses, r.Ties = counts.wins, counts.losses, counts.ties
	test := counts.verdict(source)
	r.GainTail = test.Tail
	switch {
	case r.Power.Wins == 0:
		r.Verdict = "inapplicable"
	case test.Gained():
		r.Verdict = "gain"
	case !test.Admitted:
		r.Verdict = "loss"
	default:
		r.Verdict = fmt.Sprintf("no detected loss or gain, minimum detectable win probability %.8g", 0.5+r.Power.MDE)
	}
	return r, nil
}
