package trainingworkflow

import (
	"fmt"
	"io"
	"slices"
	"time"

	"overgo/internal/densecausal"
	"overgo/internal/trainingdata"
)

// RewardGroupCost describes one consumed position. A control may learn
// from a uniform group, so a tie and a skipped update are separate facts.
// DeviceStep is elapsed time in the resident trainer's step (host and
// device), not a kernel timer. Resident covers forward, backward and device update wall only.
// A missing measurement leaves its duration unknown.
type RewardGroupCost struct {
	Position             uint64
	Mixed, Skipped       bool
	Tokens               uint64
	Draw, Score          time.Duration
	DeviceStep, Resident *time.Duration
}

// Observe only the groups admitted by checkDense. Prepared answers cost
// no new draws so report the entire scheduled batch. On-policy answers
// are a random sample under the current weights. Report each group before
// its update rather than spending extra draws or changing the next model.
func (trace *RewardTrace) inspect(groups []trainingdata.RolloutGroup, weighted [][]densecausal.WeightedSequence, progress io.Writer) {
	for i, group := range groups {
		cost := RewardGroupCost{Position: group.State.Position, Skipped: !slices.ContainsFunc(weighted[i], densecausal.WeightedSequence.Weighs)}
		for _, r := range group.Rollouts {
			cost.Mixed = cost.Mixed || r.Reward != group.Rollouts[0].Reward
			for _, target := range r.Sequence.Completion {
				if target {
					cost.Tokens++
				}
			}
		}
		trace.observe(cost)
		if !cost.Skipped {
			trace.Updated++
			trace.TrainedTokens += cost.Tokens
		}
	}
	if progress != nil {
		fmt.Fprintf(progress, "reward pool before update: groups=%d mixed=%d uniform=%d skipped=%d completion_tokens=%d\n", trace.Sampled, trace.Mixed, trace.Sampled-trace.Mixed, trace.Skipped, trace.SampledTokens)
	}
}

// observe accounts for sampling independently of an actual optimizer
// step. A base reading reports how many groups GRPO would skip on ties.
func (trace *RewardTrace) observe(cost RewardGroupCost) {
	trace.Groups = append(trace.Groups, cost)
	trace.Sampled++
	trace.SampledTokens += cost.Tokens
	if cost.Mixed {
		trace.Mixed++
	}
	if cost.Skipped {
		trace.Skipped++
	}
}
