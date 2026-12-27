package dataset

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// These are comparisons to make, never an assertion that the conversions agree.
var rolePlayPairs = [][2]string{
	{"RolePlay-Mixed-Bluemoon-Limarp", "roleplay_mixed_sharegpt"},
	{"SynthRP-Gens_processed_09-25-2024-ShareGPT_converted_cleaned", "synthrp_sharegpt"},
	{"stheno_data_filtered_v1.1", "stheno_sharegpt"},
}

type ConversationAudit struct {
	Original      string `json:"original"`
	Converted     string `json:"converted"`
	OriginalKeys  int    `json:"original_keys"`
	ConvertedKeys int    `json:"converted_keys"`
	Shared        int    `json:"shared"`
}

type conversationKeys map[string]map[string]bool

func (keys conversationKeys) forSource(row CatalogCoverageEntry) map[string]bool {
	if row.Available {
		for _, pair := range rolePlayPairs {
			if row.Entry.Name == pair[0] || row.Entry.Name == pair[1] {
				keys[row.Entry.Name] = map[string]bool{}
				return keys[row.Entry.Name]
			}
		}
	}
	return nil
}

func (keys conversationKeys) compare() []ConversationAudit {
	var result []ConversationAudit
	for _, pair := range rolePlayPairs {
		a, b := keys[pair[0]], keys[pair[1]]
		if a == nil || b == nil {
			continue
		}
		row := ConversationAudit{Original: pair[0], Converted: pair[1], OriginalKeys: len(a), ConvertedKeys: len(b)}
		for key := range b {
			if a[key] {
				row.Shared++
			}
		}
		result = append(result, row)
	}
	return result
}

// Count the exact mapped turns before the training grammar can reject an
// assistant-first opening, merge turns or trim a trailing question. Use the same
// system-excluding identity as curation. Only keys survive past each record.
func (s *SourceAudit) readConversations(ctx context.Context, path string, keys map[string]bool) (string, error) {
	file, err := os.Open(dataroot.ReadPath(path))
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	err = ReadRawRecords(io.TeeReader(file, hash), DefaultRecordLimits, func(raw RawRecord) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		s.Records++
		if raw.Problem != "" {
			if s.FirstProblem == "" {
				s.FirstProblem = raw.Problem
			}
			s.Excluded++
			return nil
		}
		value, err := artifact.ParseRecordJSON(raw.Raw)
		if err != nil {
			if s.FirstProblem == "" {
				s.FirstProblem = err.Error()
			}
			s.Excluded++
			return nil
		}
		object, ok := value.(map[string]any)
		if !ok {
			s.Excluded++
			return nil
		}
		if marker := object["canary_string"]; marker != nil && marker != "" {
			s.Canaries++
		}
		if keys == nil {
			return nil
		}
		convention := conventionByAnchor(object)
		if convention == nil {
			s.Excluded++
			return nil
		}
		record, err := convention.apply(object, convention.Roles)
		if err == nil && len(record.Turns) > 0 {
			record, err = identifyConversation(record)
		}
		if _, quarantined := errors.AsType[*RecordQuarantine](err); quarantined {
			s.Excluded++
			return nil
		}
		if err != nil {
			return err
		}
		if len(record.Turns) == 0 {
			s.Excluded++
			return nil
		}
		keys[record.ID] = true
		return nil
	})
	return hex.EncodeToString(hash.Sum(nil)), err
}
