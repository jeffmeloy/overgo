package dataset

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
)

// The four family views separate fitting, development, comparison and audit.
const (
	// SliceViewFit names the families used to fit a candidate.
	SliceViewFit = "fit"
	// SliceViewDevelopment names the families used to guide changes.
	SliceViewDevelopment = "development"
	// SliceViewComparison names the families used to compare frozen candidates.
	SliceViewComparison = "comparison"
	// SliceViewAudit reserves independent families for the final audit.
	SliceViewAudit = "audit"
)

// FamilyView assigns a whole family by the first eight bytes of its digest.
// The four equal shares follow the order used by composition's control slice.
func FamilyView(family string) (string, error) {
	digest, err := hex.DecodeString(family)
	if err != nil || len(digest) < binary.Size(uint64(0)) {
		return "", errors.Join(err, fmt.Errorf("dataset: family %q is no digest", family))
	}
	views := [...]string{SliceViewFit, SliceViewDevelopment, SliceViewComparison, SliceViewAudit}
	return views[binary.BigEndian.Uint64(digest)%uint64(len(views))], nil
}
