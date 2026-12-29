package strataspec

import (
	"fmt"
	"time"
)

// LookupWindow is the verifier and CPU pool's common capacity.
const LookupWindow = windowMaxT

// LookupProfile prices the windows from actual verification times and the
// lengths of earlier continuations that matched a completed development edit.
// A copied profile has no shared state with the observations that built it.
type LookupProfile struct {
	Elapsed [LookupWindow + 1]time.Duration
	Rounds  [LookupWindow + 1]int
	Runs    [matchBuckets][LookupWindow]int
}

// RecordRun observes one opportunity, including those rejected immediately.
// Count only full-length proposals with enough future tokens to judge every
// length on the very same positions.
func (p *LookupProfile) RecordRun(match, accepted int) {
	p.Runs[bucket(match)][accepted]++
}

func (p *LookupProfile) RecordTime(window int, elapsed time.Duration) {
	if elapsed > 0 {
		p.Elapsed[window] += elapsed
		p.Rounds[window]++
	}
}

// Probe the least observed eligible size first, preferring wider sizes
// on ties, since short suffixes will also exercise the narrower ones.
func (p *LookupProfile) Probe(limit int) int {
	best := limit
	for w := limit - 1; w >= 1; w-- {
		if p.Rounds[w] < p.Rounds[best] {
			best = w
		}
	}
	return best
}

// Wide returns zero unless the first MTP token agrees and a longer
// lookup beats every shorter window on the same continuation lengths.
// Credit one verified token even on rejection. Ties keep the shorter size.
func (p *LookupProfile) Wide(offer []int32, first int32, match, baseline int) int {
	limit := len(offer) + 1
	if len(offer) == 0 || limit <= baseline || limit > LookupWindow || offer[0] != first {
		return 0
	}
	best, rate := 0, 0.0
	for w := 1; w <= limit; w++ {
		if p.Rounds[w] == 0 || p.Elapsed[w] <= 0 {
			return 0
		}
		tokens := 0
		for run, count := range p.Runs[bucket(match)] {
			tokens += count * min(run+1, w)
		}
		if r := float64(tokens) * float64(p.Rounds[w]) / float64(p.Elapsed[w]); r > rate {
			best, rate = w, r
		}
	}
	if best <= baseline {
		return 0
	}
	return best
}

// LookupTrial belongs to a single stream of requests. Calibration explores
// eligible windows. Later runs read a copy of its measurements. The existing
// online policy is private to each arm so neither teaches the other.
type LookupTrial struct {
	Profile   LookupProfile
	Calibrate bool
	policy    DraftPolicy
}

// Calibrate runs a reference and a measurement with independent policies.
// Graph allocation can evict held experts during the first pass. Only in
// that case is it setup, and the next pass must replace the reference.
// The caller compares outputs and keeps only the measured costs.
func Calibrate(cardExperts func() (uint64, error), run func(trial *LookupTrial, measure bool) error) (LookupProfile, uint64, error) {
	before, err := cardExperts()
	if err != nil {
		return LookupProfile{}, 0, err
	}
	if before == 0 {
		return LookupProfile{}, 0, fmt.Errorf("lookup calibration: no device experts")
	}
	measure := false
	for pass := 0; ; pass++ {
		trial := LookupTrial{Calibrate: true}
		if err := run(&trial, measure); err != nil {
			return LookupProfile{}, 0, err
		}
		after, err := cardExperts()
		if err != nil {
			return LookupProfile{}, 0, err
		}
		if after != before {
			if pass != 0 || after > before || after == 0 {
				return LookupProfile{}, 0, fmt.Errorf("lookup calibration: device expert count changed from %d to %d", before, after)
			}
			before = after
			continue
		}
		if measure {
			return trial.Profile, after, nil
		}
		measure = true
	}
}

// Baseline keeps the unmodified online policy local to this run.
func (t *LookupTrial) Baseline(window int) *DraftPolicy {
	if t.policy.maxT == 0 {
		t.policy = *NewDraftPolicy(window, DefaultMargin)
	}
	return &t.policy
}
