package repoanalysis

import (
	"go/ast"
	"path"
	"slices"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// TestIdempotentCommitHasOneOwner holds the idempotent commit to its owner. Committing a batch and treating an
// unchanged repeat as success is artifact.Publish; outside the artifact package only the files listed here read
// artifact.ErrNoChange, because they branch on an unchanged repeat or pass it up through a publisher of their own. An
// overlaid package that writes the statement out is held to being found, so the walk is not vacuous.
func TestIdempotentCommitHasOneOwner(t *testing.T) {
	t.Parallel()
	readers := []string{"internal/evaluation/transcription.go", "internal/evaluation/transcription_resources.go",
		"internal/overgodb/rebuild.go", "internal/overgodb/store.go", "internal/workflowruntime/runtime.go"}
	snapshot := testcheck.Must(liveTree())(t)
	survey := func(snapshot gosyntax.Snapshot) (reading []string) {
		for _, file := range snapshot.Files {
			if file.Test || path.Dir(file.Path) == "internal/artifact" {
				continue
			}
			ast.Inspect(testcheck.Must(file.Syntax())(t), func(node ast.Node) bool {
				if selector, ok := node.(*ast.SelectorExpr); ok && selector.Sel.Name == "ErrNoChange" {
					reading = append(reading, file.Path)
				}
				return true
			})
		}
		slices.Sort(reading)
		return slices.Compact(reading)
	}
	if reading := survey(snapshot); !slices.Equal(reading, readers) {
		t.Fatalf("ErrNoChange is read in %v, want %v: use artifact.Publish, and take a file that stopped reading it off the list", reading, readers)
	}

	const rogue = `package rogue

import (
	"context"
	"errors"

	"overgo/internal/artifact"
)

func publish(ctx context.Context, repository artifact.Repository, batch artifact.Batch) error {
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil && !errors.Is(err, artifact.ErrNoChange) {
		return err
	}
	return nil
}
`
	overlaid := testcheck.Must(snapshot.Overlay(map[string][]byte{"internal/rogue/rogue.go": []byte(rogue)}))(t)
	if reading := survey(overlaid); !slices.Contains(reading, "internal/rogue/rogue.go") {
		t.Fatalf("the walk found %v with a package that writes the statement out", reading)
	}
}
