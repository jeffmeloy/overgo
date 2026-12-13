package executor

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
)

// launchOutcome is a host fake of a launched run as a ring wait sees it: the word its card writes, and its stream,
// whose every ask the test answers in turn.
type launchOutcome struct {
	word    uint32
	asked   chan struct{}
	answers chan streamAnswer
}

// streamAnswer is the test's answer to an ask of the fake run's stream: done, or the device's failure.
type streamAnswer struct {
	done bool
	err  error
}

// query is the fake stream's ask: it tells the test it was asked and waits for the answer.
func (o *launchOutcome) query() (bool, error) {
	o.asked <- struct{}{}
	answer := <-o.answers
	return answer.done, answer.err
}

// ringEvent is the fake run's answer to one ask of its stream, its card writing the word first where ring is set.
type ringEvent struct {
	ring   bool
	answer streamAnswer
}

// TestDoorbellWaitFollowsLaunchOutcome holds the host's waits on a launched run's ring (awaitRing, the MoE doorbell's,
// a Strata window's and a draft's) to the run's lifetime: driven by controlled events on a host fake of the run, a
// ring that comes after many asks of a working run ends the wait well however late it comes, as does one that comes
// just before the run is reported done; a run done without ringing ends it with errUnrung, the device's failure with
// that failure, and the caller's cancellation with the context's error, asking the stream no more. Each wait's
// goroutine is waited on to its end, and no ask is left unanswered, so teardown strands no worker.
func TestDoorbellWaitFollowsLaunchOutcome(t *testing.T) {
	t.Parallel()
	failed := errors.New("an illegal address")
	// working is the answer of a run still working.
	working := streamAnswer{}
	cases := []struct {
		name string
		// events answers the wait's asks in turn.
		events []ringEvent
		cancel bool
		want   error
	}{
		{name: "late success", events: []ringEvent{{false, working}, {false, working}, {false, working}, {false, working}, {true, working}}},
		{name: "rung as it finished", events: []ringEvent{{false, working}, {true, streamAnswer{done: true}}}},
		{name: "finished producer with no ring", events: []ringEvent{{false, working}, {false, streamAnswer{done: true}}}, want: errUnrung},
		{name: "device failure", events: []ringEvent{{false, working}, {false, streamAnswer{err: failed}}}, want: failed},
		{name: "cancellation", events: []ringEvent{{false, working}}, cancel: true, want: context.Canceled},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			outcome := &launchOutcome{asked: make(chan struct{}), answers: make(chan streamAnswer)}
			const want = 7
			ended := make(chan error)
			go func() {
				ended <- awaitRing(ctx, ringReached(&outcome.word, want), outcome.query)
			}()
			for index, event := range c.events {
				select {
				case <-outcome.asked:
				case err := <-ended:
					t.Fatalf("the wait ended with %v before ask %d", err, index+1)
				}
				if event.ring {
					atomic.StoreUint32(&outcome.word, want)
				}
				if c.cancel && index == len(c.events)-1 {
					cancel()
				}
				outcome.answers <- event.answer
			}
			// The wait's goroutine is waited on to its end: an ask past the events is a wait the run's outcome did
			// not end.
			select {
			case err := <-ended:
				if c.want == nil && err != nil || c.want != nil && !errors.Is(err, c.want) {
					t.Fatalf("the wait ended with %v; want %v", err, c.want)
				}
			case <-outcome.asked:
				t.Fatalf("the wait asked the stream again after its outcome (%s)", c.name)
			}
		})
	}
}

// TestStrataWaitQueryCost counts stream queries separately from ring reads and cancellation checks.
func TestStrataWaitQueryCost(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	const intervals = 64
	polls, asks := 0, 0
	err := awaitRing(ctx, func() bool {
		polls++
		if polls == (intervals+1)*ringPolls+1 {
			cancel()
		}
		return false
	}, func() (bool, error) {
		asks++
		return false, nil
	})
	if !errors.Is(err, context.Canceled) || polls != (intervals+2)*ringPolls || asks != intervals+1 {
		t.Fatalf("cancellation after %d polls, %d queries: %v, want %d polls and %d queries", polls, asks, err, (intervals+2)*ringPolls, intervals+1)
	}
	// A device failure or a run that finishes without its ring, arising after many intervals, is noticed at the next
	// interval's boundary, not after a gap that grows with the time already waited (SQA-811).
	const arises = intervals*ringPolls + ringPolls/2
	failure := errors.New("the stream failed")
	// The unrung run reads its ring once more after the stream says done (the ring may have come meanwhile).
	for _, outcome := range []struct {
		name   string
		ask    func() (bool, error)
		want   error
		reread int
	}{
		{"failure", func() (bool, error) { return false, failure }, failure, 0},
		{"unrung", func() (bool, error) { return true, nil }, errUnrung, 1},
	} {
		polls = 0
		err = awaitRing(t.Context(), func() bool {
			polls++
			return false
		}, func() (bool, error) {
			if polls < arises {
				return false, nil
			}
			return outcome.ask()
		})
		if boundary := (intervals+1)*ringPolls + outcome.reread; !errors.Is(err, outcome.want) || polls != boundary {
			t.Fatalf("%s arising after %d polls was seen after %d polls: %v, want %v at the next boundary, %d polls", outcome.name, arises, polls, err, outcome.want, boundary)
		}
	}
	// A late ring across wrap is visible on its very first read, even between queries.
	var word = ^uint32(0)
	reached := ringReached(&word, 0)
	polls = 0
	const at = intervals*ringPolls + 1
	err = awaitRing(t.Context(), func() bool {
		polls++
		if polls == at {
			atomic.AddUint32(&word, 1)
		}
		return reached()
	}, func() (bool, error) { return false, nil })
	if err != nil || polls != at {
		t.Fatalf("wrapped ring at %d, seen after %d polls: %v", at, polls, err)
	}
}
