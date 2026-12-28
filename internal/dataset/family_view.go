package dataset

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/artifact"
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

// InventoryFamilyViews assigns the whole registered suite without opening
// its files. As in trainingdata.Materialize, exact file copies contribute
// only their first record. Memberships use record identity order.
func InventoryFamilyViews(ctx context.Context, reader artifact.Reader, source artifact.ID) (map[string][]Record, error) {
	version, found, err := Load(ctx, reader, source)
	if err != nil || !found || version.Type != TypeVersion || len(version.Assets) != 1 || version.Assets[0].Name != InventoryAssetName {
		return nil, errors.Join(err, errors.New("dataset: target suite needs a registered inventory"))
	}
	asset := version.Assets[0]
	inventory, found, err := LoadInventory(ctx, reader, asset.Artifact)
	if err != nil || !found || uint64(len(inventory.Files)) != asset.Records {
		return nil, errors.Join(err, errors.New("dataset: incomplete target suite inventory"))
	}
	views := map[string][]Record{}
	seen := map[string]bool{}
	for i, file := range inventory.Files {
		digest := strings.ToLower(file.Digest)
		if seen[digest] {
			continue
		}
		role, err := FamilyView(digest)
		if err != nil || !artifact.ValidHexDigest(digest) {
			return nil, errors.Join(err, fmt.Errorf("dataset: suite record %d lacks a content digest", i))
		}
		seen[digest] = true
		views[role] = append(views[role], Record{ID: RecordID(source, asset.Name, uint64(i)), Group: digest})
	}
	for _, records := range views {
		if err := canonicalizeRecords(&records, false); err != nil {
			return nil, err
		}
	}
	return views, nil
}
