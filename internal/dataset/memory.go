package dataset

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/tokenizer"
)

// MemoryLayout identifies one project's independent tables at a particular revision.
type MemoryLayout struct {
	Project  string `json:"project"`
	Revision string `json:"revision"`
	Rows     uint32 `json:"rows"`
}

// MemoryReport binds both projections without publishing text or individual addresses.
type MemoryReport struct {
	Layout      MemoryLayout `json:"layout"`
	Version     string       `json:"version"`
	Fit         MemoryCounts `json:"fit"`
	Development MemoryCounts `json:"development"`
}

// MemoryCounts distinguishes repeated terms and variant spellings from address collisions.
// Common counts distinct keys repeated in this view, aliases counts extra raw spellings
// of the same key. InFit counts distinct development keys found in fit. Among the other
// distinct keys, a collision hits an occupied row or a complete tuple in the same order.
// Fit counts excess keys in its own tables. Development never inserts into those tables.
type MemoryCounts struct {
	Binding        string                     `json:"binding"`
	Keys           int                        `json:"keys"`
	Distinct       int                        `json:"distinct"`
	Common         int                        `json:"common"`
	Aliases        int                        `json:"aliases"`
	InFit          int                        `json:"in_fit"`
	HeadCollisions [tokenizer.MemoryHeads]int `json:"head_collisions"`
	Collisions     int                        `json:"collisions"`
}

type memoryAddress struct {
	order int
	rows  [tokenizer.MemoryHeads]uint32
}

type memoryTable struct {
	terms     map[string]memoryAddress
	addresses map[memoryAddress]bool
	heads     map[[3]uint32]bool
}

// Measure addresses only text from the two verified memberships, in their
// recorded order. Resolve each conversation after checking its family role.
func (m MemoryLayout) Measure(ctx context.Context, fit, development Membership, read func(string) []ReferenceTurn) (*MemoryReport, error) {
	if !ValidName(m.Project) || !ValidName(m.Revision) || m.Rows == 0 || fit.Partition != SliceViewFit || development.Partition != SliceViewDevelopment {
		return nil, errors.New("dataset: memory needs project, revision, rows and the fit and development views")
	}
	views := []Membership{fit, development}
	for _, view := range views {
		if err := view.ValidateIdentity(); err != nil {
			return nil, err
		}
		for _, record := range view.Records {
			role, err := FamilyView(record.Group)
			if err != nil || role != view.Partition || !artifact.ValidHexDigest(record.Group) {
				return nil, errors.Join(err, fmt.Errorf("dataset: family %q outside %s", record.Group, view.Partition))
			}
		}
	}
	if err := ValidateSplitIsolation(views); err != nil {
		return nil, err
	}
	report := &MemoryReport{Layout: m, Version: tokenizer.MemoryVersion}
	scope, err := json.Marshal([3]string{report.Version, m.Project, m.Revision})
	if err != nil {
		return nil, err
	}
	namespace := sha256.Sum256(scope)
	table := memoryTable{terms: map[string]memoryAddress{}, addresses: map[memoryAddress]bool{}, heads: map[[3]uint32]bool{}}
	for i, counts := range []*MemoryCounts{&report.Fit, &report.Development} {
		view := views[i]
		digest := sha256.New()
		encoder := json.NewEncoder(digest)
		if err := encoder.Encode([]any{namespace, m.Rows, view.ID}); err != nil {
			return nil, err
		}
		// Each turn header is a JSON array starting with '['. A key starts
		// with its order, followed by two byte offsets and one row per head.
		frame := make([]byte, 0, 1+2*binary.Size(uint64(0))+tokenizer.MemoryHeads*binary.Size(uint32(0)))
		frequency := map[string]int{}
		spellings := map[string]bool{}
		for _, record := range view.Records {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			turns := read(record.ID)
			if len(turns) == 0 {
				return nil, fmt.Errorf("dataset: missing memory record %q", record.ID)
			}
			for index, turn := range turns {
				// Each turn starts a fresh history. Media, system prompts and tool payloads contribute no terms.
				if turn.Kind != TurnText || turn.Role != RoleUser && turn.Role != RoleAssistant {
					continue
				}
				if err := encoder.Encode([]any{record, index, turn.Role, artifact.SHA256Hex([]byte(turn.Text))}); err != nil {
					return nil, err
				}
				var stream tokenizer.MemoryPrefix
				err := stream.Scan(turn.Text, true, func(k tokenizer.MemoryKey) {
					counts.Keys++
					frequency[k.Text]++
					if frequency[k.Text] == 2 {
						counts.Common++
					}
					spellings[turn.Text[k.Start:k.End]] = true
					address := table.observe(k, namespace, m.Rows, i == 0, frequency[k.Text] == 1, counts)
					frame = append(frame[:0], byte(k.Order))
					frame = binary.LittleEndian.AppendUint64(frame, uint64(k.Start))
					frame = binary.LittleEndian.AppendUint64(frame, uint64(k.End))
					for _, row := range address.rows {
						frame = binary.LittleEndian.AppendUint32(frame, row)
					}
					digest.Write(frame)
				})
				if err != nil {
					return nil, err
				}
			}
		}
		if counts.Keys == 0 {
			return nil, fmt.Errorf("dataset: empty %s memory projection", view.Partition)
		}
		counts.Distinct = len(frequency)
		counts.Aliases = len(spellings) - counts.Distinct
		counts.Binding = hex.EncodeToString(digest.Sum(nil))
	}
	return report, nil
}

func (table memoryTable) observe(k tokenizer.MemoryKey, namespace [32]byte, rows uint32, fit, first bool, counts *MemoryCounts) memoryAddress {
	if known, ok := table.terms[k.Text]; ok {
		if !fit && first {
			counts.InFit++
		}
		return known
	}
	address := memoryAddress{order: k.Order}
	for head, hash := range k.Hashes(namespace) {
		address.rows[head] = uint32(hash % uint64(rows))
		slot := [3]uint32{uint32(k.Order), uint32(head), address.rows[head]}
		if first && table.heads[slot] {
			counts.HeadCollisions[head]++
		}
		if fit {
			table.heads[slot] = true
		}
	}
	if first && table.addresses[address] {
		counts.Collisions++
	}
	if fit {
		table.terms[k.Text] = address
		table.addresses[address] = true
	}
	return address
}
