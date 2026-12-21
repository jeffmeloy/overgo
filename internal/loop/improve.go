// Package loop runs a requested measurement and proposes findings within the campaign.
package loop

import (
	"errors"

	"overgo/internal/scorecard"
)

// ImprovementWorld is what a measurement cycle runs in: the scorecard run measures, each cell is judged against what
// its earlier readings held, and the run's gaps, the declines among them, return as plan rows, the next work.
type ImprovementWorld interface {
	// Measure runs the scorecard at the main checkout's HEAD, in a checkout
	// apart from it so rows land while it runs, and returns the record it
	// published and the reference its cells are compared with (the scorecard
	// package's Reference), both read with the store's judgement of the
	// published readings (the scorecard package's History): no reference when
	// no record is earlier, and neither when the store cannot judge them, whose
	// error it returns. A failed validation returns its error beside the
	// published record, whose finished cells stand; a run that published
	// nothing returns no record.
	Measure() (published, reference *scorecard.Record, err error)
	// Propose writes the gaps the plan does not hold as rows and reports how
	// many it added.
	Propose(published scorecard.Record, gaps []scorecard.Gap) (added int, err error)
	// Finish ends the run after filing its findings.
	Finish()
}

// Improve files findings from the run that actually published a record.
// A partial failure is still reported. Other suites run only on request.
func Improve(improver ImprovementWorld) (int, error) {
	published, reference, err := improver.Measure()
	if published == nil {
		return 0, errors.Join(errors.New("loop: no scorecard was published"), err)
	}
	added, proposeErr := improver.Propose(*published, published.Gaps(reference))
	improver.Finish()
	return added, errors.Join(err, proposeErr)
}
