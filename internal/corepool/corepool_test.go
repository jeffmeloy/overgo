package corepool

import (
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// TestSplitsHoldAThreadOfEachCore holds Size to the cores processmeasure reads, no more than Go's processors, and the
// process's splits to it: a split of more parts than Size, with parts that split again inside it, covers every index
// once, and never has more than Size parts at work at once, the goroutine that split it among them.
func TestSplitsHoldAThreadOfEachCore(t *testing.T) {
	t.Parallel()
	cores, measured, err := processmeasure.Cores()
	testcheck.NoError(t, err)
	want := runtime.GOMAXPROCS(0)
	if measured {
		want = max(min(cores, want), 1)
	}
	if Size() != want {
		t.Fatalf("Size = %d, want %d: the cores read (%d, measured %t) and no more than GOMAXPROCS %d", Size(), want, cores, measured, runtime.GOMAXPROCS(0))
	}
	const inner = 3
	parts := 4 * Size()
	covered := make([]int, parts*inner)
	var atWork, most atomic.Int64
	var mu sync.Mutex
	Split(parts, parts, func(start, end int) {
		for part := start; part < end; part++ {
			Split(inner, inner, func(innerStart, innerEnd int) {
				now := atWork.Add(1)
				for {
					seen := most.Load()
					if now <= seen || most.CompareAndSwap(seen, now) {
						break
					}
				}
				mu.Lock()
				for index := innerStart; index < innerEnd; index++ {
					covered[part*inner+index]++
				}
				mu.Unlock()
				atWork.Add(-1)
			})
		}
	})
	if slices.ContainsFunc(covered, func(runs int) bool { return runs != 1 }) {
		t.Errorf("a split of %d parts of %d covered its indexes %v times, want each once", parts, inner, covered)
	}
	if most.Load() > int64(Size()) {
		t.Errorf("%d parts were at work at once, more than the %d cores", most.Load(), Size())
	}
}

// TestASplitRunsInsideASynctestBubble splits work inside a testing/synctest bubble, each part sending on a channel the
// bubble made: every part runs inside the bubble, and the bubble ends. A part handed to a worker kept outside it is a
// fatal error ("send on synctest channel from outside bubble"), as an evaluation test that opened a store in a bubble
// found.
func TestASplitRunsInsideASynctestBubble(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		parts := 2 * Size()
		sent := make(chan int, parts)
		Split(parts, parts, func(start, end int) {
			for index := start; index < end; index++ {
				sent <- index
			}
		})
		close(sent)
		var got []int
		for index := range sent {
			got = append(got, index)
		}
		slices.Sort(got)
		want := make([]int, parts)
		for index := range want {
			want[index] = index
		}
		if !slices.Equal(got, want) {
			t.Errorf("a split of %d parts in a bubble sent %v, want each index once", parts, got)
		}
	})
}
