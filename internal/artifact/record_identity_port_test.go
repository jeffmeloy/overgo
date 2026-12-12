package artifact

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/big"
	"slices"
	"strings"

	"overgo/internal/textcheck"
)

// The rest of the reference's record identities (SPEC §2-§3: canon.py prefix_hashes and split.py): the cumulative
// prefix hashes and the choices derived from a SHA-256. No command calls them yet, so they live beside their test: the
// clean stage's port moves ConversationPrefixHashes, and the split stage's the choices, to record_identity.go with
// their callers, unchanged.

// ConversationPrefixHashes are the cumulative hashes of turns (canon.py prefix_hashes): entry k is the hash of turns
// 0..k, so the last is the ConversationHash.
func ConversationPrefixHashes(turns []RecordTurn) ([]string, error) {
	forms, err := conversationForms(turns)
	if err != nil {
		return nil, err
	}
	hashes := make([]string, len(forms))
	for index := range forms {
		encoded, err := EncodeRecordJSON(forms[:index+1])
		if err != nil {
			return nil, err
		}
		hashes[index] = SHA256Hex(encoded.data)
	}
	return hashes, nil
}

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

// HashUniform is the hash-derived uniform integer in [0, 2^64) of identifier for purpose (split.py uniform): the first
// eight bytes of SHA-256(purpose, 0x00, identifier) as a big-endian integer.
func HashUniform(purpose, identifier string) uint64 {
	return hashPrefix([]byte(purpose), []byte(identifier))
}

// HashChosen says whether identifier falls in fraction for purpose (split.py chosen): HashUniform / 2^64 < fraction,
// compared exactly as integers. A fraction outside [0, 1] is refused.
func HashChosen(purpose, identifier string, fraction *big.Rat) (bool, error) {
	if fraction == nil || fraction.Sign() < 0 || fraction.Cmp(big.NewRat(1, 1)) > 0 {
		return false, fmt.Errorf("artifact: fraction %v is outside [0, 1]", fraction)
	}
	value := new(big.Int).Mul(new(big.Int).SetUint64(HashUniform(purpose, identifier)), fraction.Denom())
	bound := new(big.Int).Lsh(fraction.Num(), 64)
	return value.Cmp(bound) < 0, nil
}

// hashPrefix is the first eight bytes of SHA-256(head, 0x00, tail) as a big-endian integer.
func hashPrefix(head, tail []byte) uint64 {
	hasher := sha256.New()
	hasher.Write(head)
	hasher.Write([]byte{0})
	hasher.Write(tail)
	return binary.BigEndian.Uint64(hasher.Sum(nil))
}
