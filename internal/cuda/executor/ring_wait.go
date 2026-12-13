package executor

import (
	"context"
	"errors"
	"sync/atomic"
)

// errUnrung ends a host's wait on a word a launched run writes when the run has finished without writing it: the card
// will never write it.
var errUnrung = errors.New("the run finished without ringing")

// ringPolls is the interval between cancellation checks and the first stream query.
const ringPolls = 1 << 12

// awaitRing spins until rung, checking the stream after ringPolls polls and then at each doubling,
// for the MoE doorbell, a Strata window's doorbell and a draft's output alike. The wait ends on the ring, on the
// device's failure, on ctx's end, or on the run done without the ring (errUnrung), never on a clock: the run's own
// lifetime bounds it. The host does not yield its processor between polls, as Strata's host thread does not: a yielded
// spin served a ring late while the card waited.
func awaitRing(ctx context.Context, rung func() bool, query func() (bool, error)) error {
	for polls := uint64(1); !rung(); polls++ {
		if polls%ringPolls != 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		// A stream query crosses to the worker on Strata. Keep checking the ring
		// and cancellation at full cadence. Only the query interval grows, by
		// at most the polls already waited, so a failed launch is still detected.
		if polls&(polls-1) != 0 {
			continue
		}
		done, err := query()
		if err != nil {
			return err
		}
		// The ring is read again once the run is done: it may have come between the first read and the ask.
		if done && !rung() {
			return errUnrung
		}
	}
	return nil
}

// ringReached reports whether word, a ring count a launched run's card raises, has reached ring, across the count's
// wrap.
func ringReached(word *uint32, ring uint32) func() bool {
	return func() bool { return int32(atomic.LoadUint32(word)-ring) >= 0 }
}
