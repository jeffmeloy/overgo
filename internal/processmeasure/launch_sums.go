package processmeasure

import (
	"cmp"
	"math"
	"slices"
	"sync"

	"overgo/internal/tensorstats"
)

// LaunchSums sums the launches a profiled device hands over (LaunchRecorder) by their identity: the
// launches of one kernel in one phase of one operation, of one attention shape, are one Launch.
type LaunchSums struct {
	sync.Mutex
	byKey map[launchKey]Launch
}

// launchKey is a Launch's identity.
type launchKey struct {
	part, phase, kernel string
	device              string
	work                LaunchWork
	attention           AttentionShape
	attends             bool
}

func (l Launch) key() launchKey {
	key := launchKey{part: l.Part, phase: l.Phase, kernel: l.Kernel, device: l.Device, work: l.Work, attends: l.Attention != nil}
	if l.Attention != nil {
		key.attention = *l.Attention
	}
	return key
}

// Take measures once per group, including across separate executions in a section.
func (sums *LaunchSums) Take(l Launch) {
	key := l.key()
	sums.Lock()
	defer sums.Unlock()
	if sums.byKey == nil {
		sums.byKey = make(map[launchKey]Launch)
	}
	sum, held := sums.byKey[key]
	if !held {
		sum = l
		sum.read = nil
		if key.attends {
			shape := key.attention
			sum.Attention = &shape
		}
		sum.Floor, sum.FloorUnavailable = l.measure()
	} else {
		sum.Launches += l.Launches
		sum.Milliseconds += l.Milliseconds
	}
	sums.byKey[key] = sum
}

func (l Launch) measure() (*LaunchFloor, string) {
	if l.Phase == LaunchPhaseHostGap || l.Phase == LaunchPhaseStreamGap {
		return nil, "gap between launches"
	}
	w := l.Work
	if w.Rows == 0 || w.DType == "" || w.Output == "" || (w.Bytes == 0 && (w.Columns == 0 || w.Inner == 0 || w.Stride < w.Rows)) {
		return nil, "no matching copy or tensor-core product"
	}
	if l.Device == "" || l.read == nil || *l.read == nil {
		return nil, "missing device measurement"
	}
	f := LaunchFloor{Kind: "tensor-core product"}
	if w.Bytes != 0 {
		if w.Inner != 0 || w.Stride != 0 || w.Bytes%2 != 0 {
			return nil, "traffic cannot match a copy"
		}
		f.Kind = "copy"
	}
	for i := range f.ReadsMS {
		f.ReadsMS[i] = math.NaN()
	}
	if err := (*l.read)(w, f.ReadsMS[:]); err != nil {
		return nil, err.Error()
	}
	for _, ms := range f.ReadsMS {
		if ms <= 0 || math.IsNaN(ms) || math.IsInf(ms, 0) {
			return nil, "incomplete or invalid device readings"
		}
	}
	f.Milliseconds = tensorstats.Median(f.ReadsMS[:])
	f.SpreadMS = tensorstats.ConsecutiveSpread(f.ReadsMS[:])
	return &f, ""
}

// Sorted reports signed excess first, followed by unmeasured groups in
// descending elapsed time. Repeated reports leave the per-launch floor intact.
func (sums *LaunchSums) Sorted() []Launch {
	if sums == nil {
		return nil
	}
	sums.Lock()
	defer sums.Unlock()
	sorted := make([]Launch, 0, len(sums.byKey))
	for _, sum := range sums.byKey {
		if sum.Floor != nil {
			f := *sum.Floor
			f.Milliseconds *= float64(sum.Launches)
			f.SpreadMS *= float64(sum.Launches)
			f.ExcessMS = sum.Milliseconds - f.Milliseconds
			sum.Floor = &f
		}
		sorted = append(sorted, sum)
	}
	slices.SortFunc(sorted, func(a, b Launch) int {
		if a.Floor != nil && b.Floor != nil {
			if order := cmp.Compare(b.Floor.ExcessMS, a.Floor.ExcessMS); order != 0 {
				return order
			}
		} else if a.Floor != b.Floor {
			return cmp.Compare(boolOrder(a.Floor == nil), boolOrder(b.Floor == nil))
		}
		left, right := a.key(), b.key()
		return cmp.Or(cmp.Compare(b.Milliseconds, a.Milliseconds),
			cmp.Compare(left.part, right.part), cmp.Compare(left.phase, right.phase), cmp.Compare(left.kernel, right.kernel),
			cmp.Compare(left.device, right.device), cmp.Compare(left.work.Bytes, right.work.Bytes),
			cmp.Compare(left.work.Rows, right.work.Rows), cmp.Compare(left.work.Columns, right.work.Columns),
			cmp.Compare(left.work.Inner, right.work.Inner), cmp.Compare(left.work.Stride, right.work.Stride),
			cmp.Compare(left.work.DType, right.work.DType), cmp.Compare(left.work.RightDType, right.work.RightDType), cmp.Compare(left.work.Output, right.work.Output),
			cmp.Compare(boolOrder(left.attends), boolOrder(right.attends)),
			cmp.Compare(left.attention.QueryTokens, right.attention.QueryTokens), cmp.Compare(left.attention.KeyTokens, right.attention.KeyTokens),
			cmp.Compare(left.attention.QueryHeads, right.attention.QueryHeads), cmp.Compare(left.attention.KeyValueHeads, right.attention.KeyValueHeads),
			cmp.Compare(left.attention.Width, right.attention.Width), cmp.Compare(left.attention.Sequences, right.attention.Sequences),
			cmp.Compare(boolOrder(left.attention.KeyBias), boolOrder(right.attention.KeyBias)),
			cmp.Compare(boolOrder(left.attention.Causal), boolOrder(right.attention.Causal)),
			cmp.Compare(boolOrder(left.attention.BlockMask), boolOrder(right.attention.BlockMask)))
	})
	return sorted
}

// boolOrder orders false before true.
func boolOrder(value bool) int {
	if value {
		return 1
	}
	return 0
}
