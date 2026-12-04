package modelrecipetest

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
)

// ProfileCatalogPublication reports one atomic catalog publication.
type ProfileCatalogPublication struct {
	Commit   artifact.CommitID                  `json:"commit"`
	Changed  bool                               `json:"changed"`
	Coverage modelrecipe.ProfileCatalogCoverage `json:"coverage"`
}

// PublishArchitectureProfileCatalog atomically publishes registry authority.
func PublishArchitectureProfileCatalog(ctx context.Context, repository artifact.Repository) (ProfileCatalogPublication, error) {
	if ctx == nil || repository == nil {
		return ProfileCatalogPublication{}, errors.New("model recipe: nil profile catalog context or repository")
	}
	documents, err := compileArchitectureProfileCatalog()
	if err != nil {
		return ProfileCatalogPublication{}, err
	}
	coverage, err := modelrecipe.InspectArchitectureProfileCatalog(ctx, repository)
	if err != nil {
		return ProfileCatalogPublication{}, err
	}
	if coverage.Complete {
		commit, _ := repository.Head()
		return ProfileCatalogPublication{Commit: commit, Coverage: coverage}, nil
	}
	batch, err := profileCatalogBatch(ctx, repository, documents)
	if err != nil {
		return ProfileCatalogPublication{}, err
	}
	commit, err := artifact.CommitBatch(ctx, repository, batch)
	if err != nil {
		return ProfileCatalogPublication{}, err
	}
	coverage, err = modelrecipe.InspectArchitectureProfileCatalog(ctx, repository)
	if err != nil {
		return ProfileCatalogPublication{}, err
	}
	if !coverage.Complete {
		return ProfileCatalogPublication{}, errors.New("model recipe: profile catalog publication is incomplete")
	}
	return ProfileCatalogPublication{Commit: commit, Changed: true, Coverage: coverage}, nil
}

func compileArchitectureProfileCatalog() ([]modelrecipe.ProfileDocument, error) {
	names := model.SupportedArchitectures()
	documents := make([]modelrecipe.ProfileDocument, len(names))
	for index, name := range names {
		profile, ok := model.LookupArchitecture(name)
		if !ok {
			return nil, fmt.Errorf("model recipe: registered architecture %q is absent", name)
		}
		document, err := modelrecipe.NewProfileDocument(profile)
		if err != nil {
			return nil, fmt.Errorf("model recipe: compile architecture %q: %w", name, err)
		}
		documents[index] = document
	}
	return documents, nil
}

func profileCatalogBatch(
	ctx context.Context,
	repository artifact.Repository,
	documents []modelrecipe.ProfileDocument,
) (artifact.Batch, error) {
	batch := artifact.Batch{}
	digest := sha256.New()
	for _, document := range documents {
		contents, lineage, err := modelrecipe.ProfilePublicationFacts(document)
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Contents = append(batch.Contents, contents...)
		batch.Lineage = append(batch.Lineage, lineage...)
		alias := modelrecipe.RegisteredProfileAliasPrefix + document.Architecture
		actual, found, err := repository.ResolveAlias(ctx, alias)
		if err != nil {
			return artifact.Batch{}, err
		}
		fmt.Fprintf(digest, "%s\x00%s\x00", alias, document.ID)
		binding := artifact.AliasBinding{Name: alias, Target: document.ID}
		if found {
			fmt.Fprintf(digest, "current=%s\x00", actual)
			if actual == document.ID {
				continue
			}
			binding = artifact.AliasMove(binding.Name, binding.Target, actual)
		} else {
			fmt.Fprint(digest, "missing\x00")
		}
		batch.Aliases = append(batch.Aliases, binding)
	}
	batch.Contents = compactProfileContents(batch.Contents)
	batch.Lineage = compactProfileLineage(batch.Lineage)
	batch.Key = fmt.Sprintf("profile/catalog/%x", digest.Sum(nil))
	return batch, nil
}

func compactProfileContents(contents []artifact.Content) []artifact.Content {
	slices.SortFunc(contents, func(left, right artifact.Content) int {
		return artifact.CompareID(left.Descriptor.ID, right.Descriptor.ID)
	})
	return slices.CompactFunc(contents, func(left, right artifact.Content) bool {
		return left.Descriptor.ID == right.Descriptor.ID
	})
}

func compactProfileLineage(lineage []artifact.Lineage) []artifact.Lineage {
	slices.SortFunc(lineage, compareLineage)
	return slices.Compact(lineage)
}

func compareLineage(left, right artifact.Lineage) int {
	if order := artifact.CompareID(left.Child, right.Child); checked.Nonzero(order) {
		return order
	}
	if order := artifact.CompareID(left.Parent, right.Parent); checked.Nonzero(order) {
		return order
	}
	return int(left.Relation) - int(right.Relation)
}
