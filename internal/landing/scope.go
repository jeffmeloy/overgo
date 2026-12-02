package landing

import (
	"context"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/finding"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/repoanalysis"
)

// commitScope is what a landing commits: the files its named steps list, the plan and the findings register a review
// left; what the repository's generators derive enters only as derive wrote it from the candidate, or as a step that
// lists it wrote it (held). A listed directory holds everything under it, tests and fixtures among them. The list a
// step is judged by is the one the commit it builds on holds (doctrine-to-code/files-frozen): widening a step's files
// lands first as its own plan change naming old and new, rather than widening inside the same landing. A step the
// change itself adds is read from the plan it holds. Only a merge leaves the scope open to the whole tree; an ordinary
// landing whose step names no files (and no run record) is refused so an omitted list never silently widens to the
// checkout (SQA-562).
func (l *landing) commitScope(ctx context.Context) ([]string, error) {
	named, err := rows(l.Ref)
	if err != nil || len(l.merging) > 0 {
		return nil, err
	}
	var terms, document plan.Plan
	if held, err := gitauthority.Query(ctx, l.Repo, "cat-file", "blob", l.builtOn()+":"+plan.Path); err == nil {
		terms, _ = plan.Parse(held)
	}
	if written, err := os.ReadFile(filepath.Join(l.Repo, filepath.FromSlash(plan.Path))); err == nil {
		document, _ = plan.Parse(written)
	}
	var listed []string
	for _, row := range named {
		step, found := plan.ExactStep(terms, row.item, row.step)
		if !found {
			step, found = plan.ExactStep(document, row.item, row.step)
		}
		if !found {
			return nil, fmt.Errorf("land: %s/%s is not an open step in %s; cannot scope commit", row.item, row.step, plan.Path)
		}
		files := step.Files
		if len(files) == 0 && step.Record != "" {
			files = []string{step.Record}
		}
		if len(files) == 0 {
			return nil, fmt.Errorf("land: %s/%s lists no files; an ordinary landing requires an explicit file list — set one and land that plan change first: go run ./cmd/plan -setfiles -files <paths> -reason %q %s %s",
				row.item, row.step, "scope "+row.item+"/"+row.step, row.item, row.step)
		}
		listed = append(listed, files...)
	}
	return append(listed, plan.Path, findingsRegister), nil
}

// held splits the changed paths of the checkout into those the commit takes and those it leaves as they stand: those
// its scope holds (inside), and a generator's file only as derive wrote it from the candidate or as a step that lists
// it wrote it. The checkout's own copy of a derived file is of whatever it was last derived from: on 2026-11-14 a
// change to the plan alone took an API manifest regenerated for uncommitted code, ran every stage as a change to code,
// derived nothing, since only a change to Go derived, and was refused twice by the manifest's own test
// (derive-always/do).
func (l *landing) held(changed []repoanalysis.DirtyPath) (held []repoanalysis.DirtyPath, left []string) {
	scope := l.scope
	if scope != nil {
		scope = append(slices.Clone(scope), l.derived...)
	}
	within, left := inside(scope, changed)
	var generated []string
	for _, generator := range l.generators() {
		generated = append(generated, generator.writes...)
	}
	for _, entry := range within {
		if slices.Contains(generated, entry.Path) && !slices.Contains(l.derived, entry.Path) {
			left = append(left, entry.Path)
			continue
		}
		held = append(held, entry)
	}
	return held, left
}

// inside splits the changed paths of the checkout into those the scope holds and those it leaves as they stand; an
// open scope holds them all.
func inside(scope []string, entries []repoanalysis.DirtyPath) (held []repoanalysis.DirtyPath, left []string) {
	for _, entry := range entries {
		if scope == nil || plan.Lists(scope, entry.Path) && (entry.OriginalPath == "" || plan.Lists(scope, entry.OriginalPath)) {
			held = append(held, entry)
			continue
		}
		left = append(left, entry.Path)
	}
	return held, left
}

// nameLeft says, once, which changed paths a landing leaves as they stand outside its commit, and keeps the latest for
// a refusal to name (leftOut).
func (l *landing) nameLeft(left []string) {
	l.left = left
	if len(left) > 0 && !l.leftNamed {
		fmt.Fprintf(l.Log, "land: left as it stands, outside the commit, since %s lists none of it: %s\n", l.Ref, strings.Join(left, ", "))
		l.leftNamed = true
	}
}

// leftOut is what a refused landing adds when its commit left changed paths out, since a check that fails on a path the
// commit lacks names none: the paths, and the plan -setfiles command that adds their directories to the first step's
// list, after which landing again takes them (commitScope). A landing that left nothing out adds nothing.
func (l *landing) leftOut() string {
	named, err := rows(l.Ref)
	if err != nil || len(l.left) == 0 || l.scope == nil {
		return ""
	}
	said := fmt.Sprintf("land: the commit left out %s, which %s does not list", strings.Join(l.left, ", "), l.Ref)
	var step plan.Step
	var found bool
	if held, readErr := gitauthority.Query(context.Background(), l.Repo, "cat-file", "blob", l.builtOn()+":"+plan.Path); readErr == nil {
		if terms, parseErr := plan.Parse(held); parseErr == nil {
			step, found = plan.ExactStep(terms, named[0].item, named[0].step)
		}
	}
	if !found {
		if document, loadErr := plan.Load(filepath.Join(l.Repo, filepath.FromSlash(plan.Path))); loadErr == nil {
			step, found = plan.ExactStep(document, named[0].item, named[0].step)
		}
	}
	if !found {
		return said
	}
	files, added := slices.Clone(step.Files), []string(nil)
	for _, left := range l.left {
		if plan.Lists(files, left) {
			continue
		}
		entry := path.Dir(left)
		if entry == "." {
			entry = left
		}
		files, added = append(files, entry), append(added, entry)
	}
	return fmt.Sprintf("%s; if the change needs them, widen the list and land that plan change before landing again: go run ./cmd/plan -setfiles -files %s -reason %q %s %s",
		said, strings.Join(files, ","), "the change needs "+strings.Join(added, ", "), named[0].item, named[0].step)
}

// fileLeftOut files any non-generated changed paths that a scoped landing left
// outside its commit as a typed open finding in the checkout's OvergoDB store
// so promised edits are either landed or visibly open, never silently dropped.
func (l *landing) fileLeftOut(ctx context.Context, landed string) {
	if l.scope == nil || len(l.left) == 0 {
		return
	}
	var generated []string
	for _, generator := range l.generators() {
		generated = append(generated, generator.writes...)
	}
	var paths []string
	for _, left := range l.left {
		if !slices.Contains(generated, left) {
			paths = append(paths, left)
		}
	}
	if len(paths) == 0 {
		return
	}
	slices.Sort(paths)
	storeRoot := l.findingStoreRoot()
	if storeRoot == "" {
		fmt.Fprintf(l.Log, "land: no OvergoDB store found for %s; could not file left-out paths: %s\n", l.Repo, strings.Join(paths, ", "))
		return
	}
	store, err := overgodb.Open(storeRoot)
	if err != nil {
		fmt.Fprintf(l.Log, "land: could not open store %s to file left-out paths (%s): %v\n", storeRoot, strings.Join(paths, ", "), err)
		return
	}
	defer store.Close()
	for _, left := range paths {
		document, batch, alreadyOpen, err := finding.NewLeftOutBatch(ctx, store, l.Ref, left, landed)
		if err != nil {
			fmt.Fprintf(l.Log, "land: could not prepare finding for left-out path %s: %v\n", left, err)
			continue
		}
		if alreadyOpen {
			fmt.Fprintf(l.Log, "land: left-out path %s already has open finding %s\n", left, document.ID)
			continue
		}
		if _, err := store.Commit(ctx, batch); err != nil {
			fmt.Fprintf(l.Log, "land: could not commit finding for left-out path %s: %v\n", left, err)
			continue
		}
		fmt.Fprintf(l.Log, "land: filed finding %s for path left outside %s: %s\n", document.ID, l.Ref, left)
	}
}

// findingStoreRoot locates the OvergoDB store belonging to l.Repo, preferring a
// store inside the repository directory and falling back to local-models.json
// when present in l.Repo so isolated test repositories never write to the host
// store.
func (l *landing) findingStoreRoot() string {
	localStore := filepath.Join(l.Repo, "overgodb-store")
	if info, err := os.Stat(localStore); err == nil && info.IsDir() {
		return localStore
	}
	if _, err := os.Stat(filepath.Join(l.Repo, dataroot.ConfigFile)); err == nil {
		if roots, err := dataroot.Resolve(l.Repo); err == nil && roots.Store != "" {
			if info, statErr := os.Stat(roots.Store); statErr == nil && info.IsDir() {
				return roots.Store
			}
		}
	}
	return ""
}
