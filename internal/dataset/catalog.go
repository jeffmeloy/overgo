package dataset

import (
	"context"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/pathidentity"
)

const (
	// CatalogAlias names the active catalog document.
	CatalogAlias = "datasets/catalog/active"
	// RegisteredAliasPrefix scopes stable dataset names.
	RegisteredAliasPrefix = "dataset.registered."
	legacyUnknownFact     = "unknown"
)

// CatalogEntryStatus classifies one published dataset binding.
type CatalogEntryStatus string

const (
	// CatalogEntryPublished marks a valid registered dataset.
	CatalogEntryPublished CatalogEntryStatus = "published"
	// CatalogEntryMissing marks an absent registered alias.
	CatalogEntryMissing CatalogEntryStatus = "missing"
	// CatalogEntryInvalid marks inconsistent catalog facts.
	CatalogEntryInvalid CatalogEntryStatus = "invalid"
)

// CatalogCoverage reports active dataset catalog integrity.
type CatalogCoverage struct {
	Catalog    *artifact.ID           `json:"catalog,omitempty"`
	Registered int                    `json:"registered"`
	Published  int                    `json:"published"`
	Available  int                    `json:"available"`
	Complete   bool                   `json:"complete"`
	Entries    []CatalogCoverageEntry `json:"entries"`
}

// CatalogCoverageEntry reports one dataset binding.
type CatalogCoverageEntry struct {
	Entry     CatalogEntry       `json:"entry"`
	Alias     string             `json:"alias"`
	Status    CatalogEntryStatus `json:"status"`
	Available bool               `json:"available"`
	Location  string             `json:"location,omitzero"`
	Detail    string             `json:"detail,omitzero"`
}

// ResolveCatalog returns the active dataset catalog document.
func ResolveCatalog(ctx context.Context, reader artifact.Reader) (Document, bool, error) {
	return Resolve(ctx, reader, CatalogAlias)
}

// InspectCatalog validates active aliases, documents, inventories, and locations.
func InspectCatalog(ctx context.Context, reader artifact.Reader) (CatalogCoverage, error) {
	return inspectCatalog(ctx, reader, nil)
}

func inspectCatalog(ctx context.Context, reader artifact.Reader, visit func(CatalogCoverageEntry, Inventory) error) (CatalogCoverage, error) {
	if ctx == nil || reader == nil {
		return CatalogCoverage{}, errors.New("dataset: nil catalog context or reader")
	}
	catalog, found, err := ResolveCatalog(ctx, reader)
	if err != nil || !found {
		return CatalogCoverage{}, err
	}
	if catalog.Type != TypeCatalog {
		return CatalogCoverage{}, errors.New("dataset: active catalog alias is not a catalog")
	}
	coverage := CatalogCoverage{
		Catalog: artifact.IDPointer(catalog.ID), Registered: len(catalog.Catalog),
		Entries: make([]CatalogCoverageEntry, len(catalog.Catalog)),
	}
	for index, entry := range catalog.Catalog {
		row := CatalogCoverageEntry{Entry: entry, Alias: registeredAlias(entry.Name), Status: CatalogEntryMissing}
		target, aliasFound, resolveErr := reader.ResolveAlias(ctx, row.Alias)
		if resolveErr != nil {
			return CatalogCoverage{}, resolveErr
		}
		var inventory Inventory
		if aliasFound && target == entry.Dataset {
			inventory, row.Status, row.Detail = validateCatalogEntry(ctx, reader, entry)
			if row.Status == CatalogEntryPublished {
				coverage.Published++
			}
		} else if aliasFound {
			row.Status, row.Detail = CatalogEntryInvalid, "registered alias target differs"
		}
		locations, locationErr := reader.Locations(ctx, entry.Dataset)
		if locationErr != nil {
			return CatalogCoverage{}, locationErr
		}
		for _, location := range locations {
			if location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory {
				continue
			}
			_, present, statErr := pathidentity.Present(dataroot.ReadPath(location.Value))
			if statErr != nil {
				return CatalogCoverage{}, statErr
			}
			if present {
				row.Available, row.Location = true, location.Value
				coverage.Available++
				break
			}
		}
		if visit != nil {
			if err := visit(row, inventory); err != nil {
				return CatalogCoverage{}, err
			}
		}
		coverage.Entries[index] = row
	}
	coverage.Complete = coverage.Registered != 0 && coverage.Published == coverage.Registered
	return coverage, nil
}

func validateCatalogEntry(ctx context.Context, reader artifact.Reader, entry CatalogEntry) (Inventory, CatalogEntryStatus, string) {
	document, found, err := Load(ctx, reader, entry.Dataset)
	if err != nil || !found {
		return Inventory{}, CatalogEntryInvalid, errorDetail(err, "dataset document is absent")
	}
	if document.Type != TypeVersion || len(document.Assets) != 1 || document.Assets[0].Artifact != entry.Inventory || document.Assets[0].Records != entry.Files {
		return Inventory{}, CatalogEntryInvalid, "dataset version differs from catalog"
	}
	inventory, found, err := LoadInventory(ctx, reader, entry.Inventory)
	if err != nil || !found {
		return Inventory{}, CatalogEntryInvalid, errorDetail(err, "dataset inventory is absent")
	}
	var bytes uint64
	for _, file := range inventory.Files {
		bytes += file.Bytes
	}
	if len(inventory.Files) != int(entry.Files) || bytes != entry.Bytes {
		return Inventory{}, CatalogEntryInvalid, "dataset inventory rollup differs"
	}
	return inventory, CatalogEntryPublished, ""
}

func errorDetail(err error, fallback string) string {
	if err != nil {
		return err.Error()
	}
	return fallback
}

func registeredAlias(name string) string {
	return RegisteredAliasPrefix + name
}
