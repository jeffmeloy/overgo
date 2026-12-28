package trainingdata

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"fmt"
	"math"
	"slices"
	"time"

	"overgo/internal/dataset"
)

// SplitBudget prices one pass over the held-out records. Target is the
// preferred record count. Only the group minimum can require taking more
// whole groups, and neither can override the time budget.
type SplitBudget struct {
	PerRecord, PerPass    time.Duration
	Target, MinimumGroups int
}

type GroupSplit struct {
	Training, Heldout                []dataset.Record
	Groups, HeldoutGroups, RecordCap int
	OversizeGroups, OversizeRecords  int
}

// AssignSplit orders groups by the least digest of their record identities,
// preserving the conversation draw whenever it fits. If an early large
// group crowds out the required signs, the smallest groups (digest first
// among equals) give the most signs possible under the same cap. One whole
// group must remain for training. No score enters either order.
func (b SplitBudget) AssignSplit(records []dataset.Record) (GroupSplit, error) {
	if b.PerRecord <= 0 || b.PerPass <= 0 || b.MinimumGroups <= 0 || b.Target < 0 {
		return GroupSplit{}, fmt.Errorf("training data: invalid split budget %+v", b)
	}
	split := GroupSplit{RecordCap: int(min(b.PerPass/b.PerRecord, time.Duration(math.MaxInt)))}
	type group struct {
		first   [sha256.Size]byte
		members []dataset.Record
	}
	var groups []group
	index := make(map[string]int)
	for _, r := range records {
		key := sha256.Sum256([]byte(r.ID))
		i, ok := index[r.Group]
		if !ok {
			i = len(groups)
			index[r.Group] = i
			groups = append(groups, group{first: key})
		}
		g := &groups[i]
		if bytes.Compare(key[:], g.first[:]) < 0 {
			g.first = key
		}
		g.members = append(g.members, r)
	}
	split.Groups = len(groups)
	for _, g := range groups {
		if len(g.members) > split.RecordCap {
			split.OversizeGroups++
			split.OversizeRecords += len(g.members)
		}
	}
	slices.SortFunc(groups, func(a, b group) int { return bytes.Compare(a.first[:], b.first[:]) })
	draw := func() {
		split.Heldout, split.Training, split.HeldoutGroups = split.Heldout[:0], split.Training[:0], 0
		for _, g := range groups {
			if (len(split.Heldout) < b.Target || split.HeldoutGroups < b.MinimumGroups) &&
				len(g.members) <= split.RecordCap-len(split.Heldout) && split.HeldoutGroups+1 < len(groups) {
				split.Heldout = append(split.Heldout, g.members...)
				split.HeldoutGroups++
			} else {
				split.Training = append(split.Training, g.members...)
			}
		}
	}
	draw()
	if split.HeldoutGroups < b.MinimumGroups && split.HeldoutGroups < min(len(groups)-1, split.RecordCap) {
		slices.SortStableFunc(groups, func(a, b group) int { return cmp.Compare(len(a.members), len(b.members)) })
		draw()
	}
	if split.HeldoutGroups < b.MinimumGroups {
		return split, fmt.Errorf("training data: %d records in %d groups, held out %d records in %d groups, need %d groups and a separate training group (record cap %d, oversize %d groups of %d records)", len(records), len(groups), len(split.Heldout), split.HeldoutGroups, b.MinimumGroups, split.RecordCap, split.OversizeGroups, split.OversizeRecords)
	}
	return split, nil
}
