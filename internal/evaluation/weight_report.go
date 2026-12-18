package evaluation

import (
	"fmt"
	"time"
)

// WeightComparison reports retention and serving costs in teacher-first order.
type WeightComparison struct {
	Ranks                                   [2]int
	Device                                  [2]time.Duration
	Peak                                    [2]uint64
	correct                                 [2]int
	questions, families, harmed, incomplete int
}

// AddFamily counts every scheduled question and separates missing pairs from losses.
func (c *WeightComparison) AddFamily(questions int, accepted [2][]bool) {
	c.questions += questions
	c.families++
	var right [2]int
	for arm, answers := range accepted {
		for _, ok := range answers {
			if ok {
				right[arm]++
			}
		}
		c.correct[arm] += right[arm]
	}
	if len(accepted[0]) != questions || len(accepted[1]) != questions {
		c.incomplete++
	} else if right[1] < right[0] {
		c.harmed++
	}
}

// String identifies both ranks and their full retention denominators.
func (c WeightComparison) String() string {
	return fmt.Sprintf("teacher rank %d vs compiled rank %d. Retention %d/%d vs %d/%d correct over %d families, %d harmed and %d incomplete. "+
		"Serving used %s vs %s on device and peaked at %d vs %d bytes.",
		c.Ranks[0], c.Ranks[1], c.correct[0], c.questions, c.correct[1], c.questions, c.families, c.harmed, c.incomplete,
		c.Device[0], c.Device[1], c.Peak[0], c.Peak[1])
}
