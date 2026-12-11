// Package loop holds the measurement cycle a run of cmd/loop -improve takes: when the plan asks for one, the scorecard
// measures what the work changed, each cell is judged against what its earlier readings held, and the gaps become the
// next rows. The small-model loop's driver that once ran here was retired on 2026-12-07.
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
	// Fill runs the validations the scorecard does not compare at the commit
	// the scorecard measured, after the gaps are filed, so their evidence flows
	// without delaying them. It reports its own failure. The cycle has reached
	// its decision; finished says every cell of it measured, and one whose cells
	// did not keeps the credit of those that passed for the cycle after it.
	Fill(commit string, finished bool)
}

// Improve runs one improvement cycle: it measures the scorecard, proposes
// the gaps as rows (each cell judged against what its earlier readings
// held, so a decline is a row and an Unknown is only reported), then fills
// the validations the scorecard does not compare at the measured commit. The
// measurement and the fill record their claims in a checkout of that commit
// apart from the main one, so rows land while they run and the proposals do not
// wait on the fill: the rows reach the plan before the fill's hours start, and
// a fill that is stopped loses none of them. A failed validation does not
// discard the cells that finished: the record is published and compared, and
// the failure is returned beside it for the repair work it asks. Completeness
// and acceptance are separate: nothing here accepts a commit. cmd/loop -improve
// runs it.
func Improve(improver ImprovementWorld) (int, error) {
	published, reference, err := improver.Measure()
	if published == nil {
		return 0, errors.Join(errors.New("loop: no scorecard was published"), err)
	}
	added, proposeErr := improver.Propose(*published, published.Gaps(reference))
	improver.Fill(published.Commit, err == nil)
	return added, errors.Join(err, proposeErr)
}
