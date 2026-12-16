package artifact

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/textcheck"
)

// The rest of the reference's record identities (SPEC §3: split.py): the choices derived from a SHA-256. No command
// calls them yet, so they live beside their test: the split stage's port moves them to record_identity.go with their
// callers, unchanged. canon.py prefix_hashes is ConversationHash over each prefix of the turns.

// HashPartition is one named, weighted partition of a hash-derived split.
type HashPartition struct {
	Name   string
	Weight uint64
}

// SelectHashPartition names the partition group lands in (split.py select_partition, Overgo's former selectPartition):
// the first eight bytes of SHA-256(seed big-endian, 0x00, group) as a big-endian integer, modulo the total weight,
// counted through the partitions in name order. The partitions are refused as the reference refuses them: fewer than
// two, a name that is empty, longer than the content bound, trimmable of Unicode space or holding CR, LF or a
// backslash, a zero weight, a repeated name, or weights whose total overflows 64 bits.
func SelectHashPartition(seed uint64, group string, partitions []HashPartition) (string, error) {
	if len(partitions) < 2 {
		return "", errors.New("artifact: a split needs at least two partitions")
	}
	ordered := slices.SortedFunc(slices.Values(partitions), func(left, right HashPartition) int {
		return strings.Compare(left.Name, right.Name)
	})
	var total uint64
	for index, partition := range ordered {
		switch {
		case !textcheck.Bounded(partition.Name, MaxContentBytes, "\r\n\\"):
			return "", fmt.Errorf("artifact: invalid partition name %q", partition.Name)
		case partition.Weight == 0:
			return "", fmt.Errorf("artifact: partition %q needs a positive weight", partition.Name)
		case index > 0 && ordered[index-1].Name == partition.Name:
			return "", fmt.Errorf("artifact: duplicate partition name %q", partition.Name)
		case math.MaxUint64-total < partition.Weight:
			return "", errors.New("artifact: partition weights overflow 64 bits")
		}
		total += partition.Weight
	}
	target := hashPrefix(binary.BigEndian.AppendUint64(nil, seed), []byte(group)) % total
	for _, partition := range ordered {
		if target < partition.Weight {
			return partition.Name, nil
		}
		target -= partition.Weight
	}
	return ordered[len(ordered)-1].Name, nil
}
