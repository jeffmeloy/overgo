package modelrecipe

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/model"
)

// RegisteredProfileAliasPrefix scopes current architecture profiles.
const RegisteredProfileAliasPrefix = "profile.registered."

// ProfileCatalogStatus classifies one registry binding.
type ProfileCatalogStatus string

const (
	// ProfileCatalogPublished marks an exact, valid binding.
	ProfileCatalogPublished ProfileCatalogStatus = "published"
	// ProfileCatalogMissing marks an absent binding.
	ProfileCatalogMissing ProfileCatalogStatus = "missing"
	// ProfileCatalogMismatched marks an unexpected target.
	ProfileCatalogMismatched ProfileCatalogStatus = "mismatched"
	// ProfileCatalogInvalid marks invalid bound content or lineage.
	ProfileCatalogInvalid ProfileCatalogStatus = "invalid"
)

// ProfileCatalogEntry reports one registered architecture binding.
type ProfileCatalogEntry struct {
	Architecture string               `json:"architecture"`
	Alias        string               `json:"alias"`
	Expected     artifact.ID          `json:"expected"`
	Actual       *artifact.ID         `json:"actual,omitempty"`
	Status       ProfileCatalogStatus `json:"status"`
	Detail       string               `json:"detail,omitzero"`
}

// ProfileCatalogCoverage reports registry-to-OvergoDB parity.
type ProfileCatalogCoverage struct {
	Registered int                   `json:"registered"`
	Published  int                   `json:"published"`
	Complete   bool                  `json:"complete"`
	Entries    []ProfileCatalogEntry `json:"entries"`
}

func compileArchitectureProfileCatalog() ([]ProfileDocument, error) {
	names := model.SupportedArchitectures()
	documents := make([]ProfileDocument, len(names))
	for index, name := range names {
		profile, ok := model.LookupArchitecture(name)
		if !ok {
			return nil, fmt.Errorf("model recipe: registered architecture %q is absent", name)
		}
		document, err := NewProfileDocument(profile)
		if err != nil {
			return nil, fmt.Errorf("model recipe: compile architecture %q: %w", name, err)
		}
		documents[index] = document
	}
	return documents, nil
}

// InspectArchitectureProfileCatalog compares OvergoDB with the registry.
func InspectArchitectureProfileCatalog(ctx context.Context, reader artifact.Reader) (ProfileCatalogCoverage, error) {
	if ctx == nil || reader == nil {
		return ProfileCatalogCoverage{}, errors.New("model recipe: nil profile catalog context or reader")
	}
	documents, err := compileArchitectureProfileCatalog()
	if err != nil {
		return ProfileCatalogCoverage{}, err
	}
	return inspectArchitectureProfileCatalog(ctx, reader, documents)
}

// ResolveRegisteredArchitectureProfile requires the published registry profile.
func ResolveRegisteredArchitectureProfile(
	ctx context.Context,
	reader artifact.Reader,
	architecture string,
) (ProfileDocument, error) {
	if ctx == nil || reader == nil {
		return ProfileDocument{}, errors.New("model recipe: nil registered profile context or reader")
	}
	profile, ok := model.LookupArchitecture(architecture)
	if !ok {
		return ProfileDocument{}, fmt.Errorf("model recipe: architecture %q is not registered", architecture)
	}
	expected, err := NewProfileDocument(profile)
	if err != nil {
		return ProfileDocument{}, err
	}
	alias := registeredProfileAlias(architecture)
	target, found, err := reader.ResolveAlias(ctx, alias)
	if err != nil {
		return ProfileDocument{}, err
	}
	if !found {
		return ProfileDocument{}, fmt.Errorf("model recipe: registered profile alias %q is absent", alias)
	}
	if target != expected.ID {
		return ProfileDocument{}, fmt.Errorf("model recipe: registered profile alias %q is stale", alias)
	}
	document, err := loadProfile(ctx, reader, target)
	if err != nil {
		return ProfileDocument{}, err
	}
	if document.Architecture != architecture {
		return ProfileDocument{}, errors.New("model recipe: registered profile architecture differs")
	}
	return document, nil
}

func inspectArchitectureProfileCatalog(
	ctx context.Context,
	reader artifact.Reader,
	documents []ProfileDocument,
) (ProfileCatalogCoverage, error) {
	coverage := ProfileCatalogCoverage{Registered: len(documents), Entries: make([]ProfileCatalogEntry, len(documents))}
	for index, document := range documents {
		entry := ProfileCatalogEntry{
			Architecture: document.Architecture,
			Alias:        registeredProfileAlias(document.Architecture),
			Expected:     document.ID,
			Status:       ProfileCatalogMissing,
		}
		actual, found, err := reader.ResolveAlias(ctx, entry.Alias)
		if err != nil {
			return ProfileCatalogCoverage{}, err
		}
		if found {
			entry.Actual = artifact.IDPointer(actual)
			switch {
			case actual != document.ID:
				entry.Status = ProfileCatalogMismatched
			case actual == document.ID:
				loaded, loadErr := loadProfile(ctx, reader, actual)
				if loadErr != nil {
					entry.Status, entry.Detail = ProfileCatalogInvalid, loadErr.Error()
				} else if loaded.Architecture != document.Architecture || loaded.Policy.Name != document.Architecture {
					entry.Status, entry.Detail = ProfileCatalogInvalid, "profile architecture differs"
				} else {
					entry.Status = ProfileCatalogPublished
					coverage.Published++
				}
			}
		}
		coverage.Entries[index] = entry
	}
	coverage.Complete = coverage.Published == coverage.Registered
	return coverage, nil
}

func registeredProfileAlias(architecture string) string {
	return RegisteredProfileAliasPrefix + architecture
}
