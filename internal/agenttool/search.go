package agenttool

import (
	"context"
	"errors"
	"slices"
	"sort"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/textcheck"
)

const (
	// CatalogSnapshotMediaType identifies encoded tool-catalog snapshot documents.
	CatalogSnapshotMediaType = "application/vnd.overgo.agent-tool-catalog+json"
	// CatalogSnapshotSchema identifies the exact stored tool-catalog snapshot schema.
	CatalogSnapshotSchema = "overgo/agent-tool-catalog/v1"

	catalogMaxEntries = 4096
)

// CatalogEntry is the exact context needed to select a manual without loading
// every full document into a model prompt. Manual remains the execution
// authority; this is a content-identified compiled projection of it.
type CatalogEntry struct {
	Name        string      `json:"name"`
	Manual      artifact.ID `json:"manual"`
	Description string      `json:"description"`
	Effect      Effect      `json:"effect"`
	Arguments   []Field     `json:"arguments,omitempty"`
}

// CatalogSnapshot is one immutable, canonically ordered manual catalog.
type CatalogSnapshot struct {
	Version uint16         `json:"version"`
	Entries []CatalogEntry `json:"entries"`
	ID      artifact.ID    `json:"-"`
}

var catalogSnapshotCodec = sync.OnceValue(func() artifact.DocumentCodec[CatalogSnapshot] {
	return artifact.JSONDocumentCodec(
		"agent tool catalog", artifact.KindProfile, CatalogSnapshotMediaType, CatalogSnapshotSchema,
		canonicalizeCatalogSnapshot,
		func(value CatalogSnapshot) artifact.ID { return value.ID },
		func(value *CatalogSnapshot, id artifact.ID) { value.ID = id },
	)
})

// NewCatalogSnapshot compiles exact manuals into one searchable catalog.
func NewCatalogSnapshot(manuals []Manual) (CatalogSnapshot, error) {
	if err := validateManualSet(manuals); err != nil {
		return CatalogSnapshot{}, err
	}
	entries := make([]CatalogEntry, len(manuals))
	for index, manual := range manuals {
		entries[index] = CatalogEntry{
			Name: manual.Name, Manual: manual.ID, Description: manual.Description,
			Effect: manual.Effect, Arguments: slices.Clone(manual.Arguments),
		}
	}
	return catalogSnapshotCodec().NewInitial(CatalogSnapshot{
		Entries: entries,
	})
}

// RequireCatalogSnapshot loads one exact compiled catalog.
func RequireCatalogSnapshot(ctx context.Context, reader artifact.Reader, id artifact.ID) (CatalogSnapshot, error) {
	return catalogSnapshotCodec().Require(ctx, reader, id)
}

// ArtifactContent returns the snapshot's canonical repository bytes.
func (snapshot CatalogSnapshot) ArtifactContent() (artifact.Content, error) {
	return catalogSnapshotCodec().Content(snapshot)
}

func canonicalizeCatalogSnapshot(snapshot *CatalogSnapshot) error {
	if snapshot == nil || snapshot.Version != artifact.InitialDocumentVersion ||
		len(snapshot.Entries) == 0 || len(snapshot.Entries) > catalogMaxEntries {
		return errors.New("agent tool: invalid catalog snapshot")
	}
	for index := range snapshot.Entries {
		entry := &snapshot.Entries[index]
		if !validManualName(entry.Name) || entry.Manual.Kind() != artifact.KindRecipe ||
			entry.Description == "" || !textcheck.Bounded(entry.Description, len(entry.Description), "\x00\r\n") ||
			!entry.Effect.Valid() {
			return errors.New("agent tool: invalid catalog entry")
		}
		entry.Arguments = slices.Clone(entry.Arguments)
		for _, field := range entry.Arguments {
			if !validManualName(field.Name) || !field.Kind.Valid() ||
				field.Description != "" && !textcheck.Bounded(field.Description, len(field.Description), "\x00\r\n") {
				return errors.New("agent tool: invalid catalog field")
			}
		}
		sort.Slice(entry.Arguments, func(left, right int) bool {
			return entry.Arguments[left].Name < entry.Arguments[right].Name
		})
		if duplicateCatalogFields(entry.Arguments) {
			return errors.New("agent tool: duplicate catalog field")
		}
	}
	sort.Slice(snapshot.Entries, func(left, right int) bool {
		return snapshot.Entries[left].Name < snapshot.Entries[right].Name
	})
	seenEntries := make(map[string]bool, len(snapshot.Entries))
	for _, entry := range snapshot.Entries {
		if seenEntries[entry.Name] {
			return errors.New("agent tool: duplicate catalog entry")
		}
		seenEntries[entry.Name] = true
	}
	return nil
}

func duplicateCatalogFields(fields []Field) bool {
	seen := make(map[string]bool, len(fields))
	for _, field := range fields {
		if seen[field.Name] {
			return true
		}
		seen[field.Name] = true
	}
	return false
}
