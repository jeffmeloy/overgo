package dataset

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// RelatedRecord is one record and the keys that relate it to others: two records that share any key, directly or
// through a chain of records that do, are one group, as near duplicates and the cases of one source item are.
type RelatedRecord struct {
	ID   string
	Keys []string
}

// GroupRelated groups records before any split, so a split that assigns whole groups never puts two related records,
// or two duplicates, on different sides. Each record's Group is the SHA-256, in hex, of its group's record identities in
// order, each ended by a newline: the same records always make the same group, whatever else the input holds, and a
// rule that assigns a group by its name assigns it by its members alone. The records return in identity order.
func GroupRelated(records []RelatedRecord) ([]Record, error) {
	if len(records) == 0 {
		return nil, errors.New("dataset: no records to group")
	}
	parent := make([]int, len(records))
	find := func(at int) int {
		for parent[at] != at {
			parent[at], at = parent[parent[at]], parent[at]
		}
		return at
	}
	owner, seen := map[string]int{}, map[string]bool{}
	for at, record := range records {
		parent[at] = at
		if !ValidName(record.ID) || seen[record.ID] {
			return nil, fmt.Errorf("dataset: related record %q is unnamed or named twice", record.ID)
		}
		seen[record.ID] = true
		for _, key := range record.Keys {
			if key == "" {
				return nil, fmt.Errorf("dataset: related record %q has an empty key", record.ID)
			}
			if first, known := owner[key]; known {
				parent[find(at)] = find(first)
			} else {
				owner[key] = at
			}
		}
	}
	members := map[int][]string{}
	for at, record := range records {
		root := find(at)
		members[root] = append(members[root], record.ID)
	}
	names := make(map[int]string, len(members))
	for root, ids := range members {
		slices.Sort(ids)
		digest := sha256.Sum256([]byte(strings.Join(ids, "\n") + "\n"))
		names[root] = hex.EncodeToString(digest[:])
	}
	grouped := make([]Record, len(records))
	for at, record := range records {
		grouped[at] = Record{ID: record.ID, Group: names[find(at)]}
	}
	slices.SortFunc(grouped, func(left, right Record) int { return strings.Compare(left.ID, right.ID) })
	return grouped, nil
}

// EvidenceUnits joins cases by shared content or source before a draw. The
// first key names the source item. Digest the least such key per component,
// so repeated observations and renamed cases leave its family view intact.
func EvidenceUnits(cases []RelatedRecord) (map[string]string, error) {
	grouped, err := GroupRelated(cases)
	if err != nil {
		return nil, err
	}
	primary := make(map[string]string, len(cases))
	for _, c := range cases {
		if len(c.Keys) == 0 {
			return nil, fmt.Errorf("dataset: case %q has no evidence key", c.ID)
		}
		primary[c.ID] = c.Keys[0]
	}
	least := map[string]string{}
	for _, r := range grouped {
		if old := least[r.Group]; old == "" || primary[r.ID] < old {
			least[r.Group] = primary[r.ID]
		}
	}
	for group, key := range least {
		digest := sha256.Sum256([]byte(key))
		least[group] = hex.EncodeToString(digest[:])
	}
	for _, r := range grouped {
		primary[r.ID] = least[r.Group]
	}
	return primary, nil
}
