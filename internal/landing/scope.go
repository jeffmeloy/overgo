package landing

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/finding"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/repoanalysis"
)

// notOpenStep says, in the refusal of a landing that names a step its plan holds no open step for, what the step is
// not: the history puts such a refusal down to the request.
const notOpenStep = "is not an open step in"

// commitScope is what a landing commits: the files the plan it carries gives its named steps, the plan and the findings
// register a review left; what the repository's generators derive enters only as derive wrote it from the candidate, or
// as a step that lists it wrote it (held). A listed directory holds everything under it, tests and fixtures among them.
// Widening a step's files lands in the same commit with old and new recorded in Changed-Files (termsChanged), while the
// step's verify check stays judged by HEAD's plan (SQA-611); a worktree's change, a landing from a ref's among them,
// widens its first step's files to what it wrote that way by itself (widen). Only a merge leaves the scope open to the
// whole tree; a landing in the trunk's own checkout whose step names no files (and no run record) is refused so an
// omitted list never silently widens to the checkout and another session's edits in it (SQA-562): its change lands
// from a clean ref (Options.From). A worktree's step that names none takes the worktree's change, which is the one
// change it holds (widen).
func (l *landing) commitScope(ctx context.Context) ([]string, error) {
	named, err := rows(l.Ref)
	if err != nil || len(l.merging) > 0 {
		return nil, err
	}
	if len(named) == 0 {
		return slices.Clone(reviewerFiles), nil
	}
	// A checkout, or a base, that holds no plan holds no step.
	var document, terms plan.Plan
	written, err := os.ReadFile(filepath.Join(l.Repo, filepath.FromSlash(plan.Path)))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	if len(written) != 0 {
		if document, err = plan.Parse(written); err != nil {
			return nil, err
		}
	}
	held, holds, err := gitauthority.Blob(ctx, l.Repo, l.builtOn()+":"+plan.Path)
	if err != nil {
		return nil, err
	}
	if holds {
		if terms, err = plan.Parse(held); err != nil {
			return nil, err
		}
	}
	var listed []string
	for _, row := range named {
		step, found := plan.ExactStep(document, row.item, row.step)
		if !found {
			step, found = plan.ExactStep(terms, row.item, row.step)
		}
		if !found {
			return nil, fmt.Errorf("land: %s/%s %s %s; cannot scope commit", row.item, row.step, notOpenStep, plan.Path)
		}
		files := step.Files
		if len(files) == 0 && step.Record != "" {
			files = []string{step.Record}
		}
		if len(files) == 0 && l.onto == "" {
			return nil, fmt.Errorf("land: %s/%s lists no files, so its change is not told from another session's edits in this checkout; land it from a clean ref, which lists what it writes in the same commit: go run ./cmd/loop -land %s/%s -from <clone directory>:<branch>",
				row.item, row.step, row.item, row.step)
		}
		listed = append(listed, files...)
	}
	return append(listed, reviewerFiles...), nil
}

// held splits the changed paths of the checkout into those the commit takes and those it leaves as they stand: those
// its scope holds (inside), and a generator's file only as derive wrote it from the candidate or as a step that lists
// it wrote it. The checkout's own copy of a derived file is of whatever it was last derived from: on 2026-11-14 a
// change to the plan alone took an API manifest regenerated for uncommitted code, ran every stage as a change to code,
// derived nothing, since only a change to Go derived, and was refused twice by the manifest's own test
// (derive-always/do).
func (l *landing) held(changed []repoanalysis.DirtyPath, generated []string) (held []repoanalysis.DirtyPath, left []string) {
	within, left := inside(l.scope, changed)
	for _, entry := range within {
		if slices.Contains(generated, entry.Path) {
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

const (
	workbenchStylesheet = "internal/server/webui/style.css"
	workbenchDesign     = "docs/workbench_design.json"
)

// generated are the files the repository's generators write, which a landing takes only as derive wrote them.
func (l *landing) generated() ([]string, error) {
	var outputs []string
	_, present, err := pathidentity.Present(filepath.Join(l.Repo, "cmd", "api-manifest"))
	if err != nil {
		return nil, err
	}
	if present {
		outputs = []string{"docs/api_manifest.json", "docs/COMPATIBILITY.md", "docs/TRAINING_COMPATIBILITY.md"}
	}
	_, present, err = pathidentity.Present(filepath.Join(l.Repo, workbenchStylesheet))
	if present {
		outputs = append(outputs, workbenchDesign)
	}
	return outputs, err
}

// widen takes into a worktree's scope every path its change writes that the scope does not list, both sides of a
// rename among them, and keeps them as the first named step's widening (widened), which the commit records as that
// step's Changed-Files (row) and the undo run restores for that step's check. A worktree brought up to the trunk
// (integrate), a delegate's or one a landing from a ref made (enterFrom), holds its own change alone, taken from its
// base whole, so what it writes is the explicit list: a change left with a path of it outside the commit had landed one
// side of a rename without the other (SQA-775), and one refused for it had its list committed first in a plan-only
// commit of its own (SQA-791). The trunk's own checkout, and its index, hold other sessions' edits beside the change,
// and its scope stays the list (nameLeft). A generator's file is derive's (held), and the plan and the review's files
// are every landing's (reviewerFiles).
func (l *landing) widen(changed []repoanalysis.DirtyPath, generated []string) {
	if l.onto == "" || l.scope == nil {
		return
	}
	for _, entry := range changed {
		for _, name := range []string{entry.Path, entry.OriginalPath} {
			if name == "" || plan.Lists(l.scope, name) || slices.Contains(generated, name) {
				continue
			}
			l.scope = append(l.scope, name)
			l.widened = append(l.widened, name)
		}
	}
}

// widenedTerms is the plan the candidate carries with its first named step's files widened by what its change wrote
// beyond them (widen): the terms the commit is scoped by, which termsChanged sets beside HEAD's in
// Changed-Files. Only the files widen; the step's check is not touched. The step leaves the plan with the commit, so
// the record is the trailer, and the plan the trunk's checkout follows is the candidate's as it was written.
func (l *landing) widenedTerms(document plan.Plan) plan.Plan {
	named, err := rows(l.Ref)
	if err != nil || len(named) == 0 || len(l.widened) == 0 {
		return document
	}
	document.Items = slices.Clone(document.Items)
	for at, item := range document.Items {
		index := slices.IndexFunc(item.Steps, func(step plan.Step) bool { return step.ID == named[0].step })
		if item.ID != named[0].item || index < 0 {
			continue
		}
		item.Steps = slices.Clone(item.Steps)
		item.Steps[index].Files = slices.Concat(item.Steps[index].Files, l.widened)
		document.Items[at] = item
	}
	return document
}

// nameLeft says, once, which changed paths a landing leaves as they stand outside its commit, and keeps the latest for
// a refusal to name (leftOut) and the commit to file (fileLeftOut). A generator's file is none of them: derive writes it
// from the candidate, and it had been named left out for a file the step already listed (linux-truth, 2026-12-09). A
// worktree's change leaves nothing out (widen); the trunk's own checkout leaves another session's edit outside the
// commit.
func (l *landing) nameLeft(left, generated []string) {
	l.left = slices.DeleteFunc(slices.Clone(left), func(path string) bool { return slices.Contains(generated, path) })
	if len(l.left) > 0 && !l.leftNamed {
		fmt.Fprintf(l.Log, "land: left as it stands, outside the commit, since %s lists none of it: %s; a change that needs them lands from a clean ref: go run ./cmd/loop -land %s -from <clone directory>:<branch>\n",
			l.Ref, strings.Join(l.left, ", "), l.Ref)
		l.leftNamed = true
	}
}

// leftOut is what a refused landing adds when its commit left changed paths out, since a check that fails on a path the
// commit lacks names none: the paths, and the one-commit way to land a change that needs them, from a clean ref, whose
// landing widens the first step's list by them in its own commit (widen). A landing that left nothing out adds nothing.
func (l *landing) leftOut() string {
	named, err := rows(l.Ref)
	if err != nil || len(l.left) == 0 || l.scope == nil {
		return ""
	}
	said := fmt.Sprintf("land: the commit left out %s, which %s does not list", strings.Join(l.left, ", "), l.Ref)
	if len(named) == 0 {
		return said
	}
	return fmt.Sprintf("%s; if the change needs them, commit it in a clean clone or worktree and land it from there, which widens %s's files by them in the same commit: go run ./cmd/loop -land %s -from <clone directory>:<branch>",
		said, named[0], l.Ref)
}

// fileLeftOut files any non-generated changed paths that a scoped landing left
// outside its commit as a typed open finding in the checkout's OvergoDB store
// so promised edits are either landed or visibly open, never silently dropped.
func (l *landing) fileLeftOut(ctx context.Context, landed string) {
	if l.scope == nil || len(l.left) == 0 {
		return
	}
	paths := slices.Sorted(slices.Values(l.left))
	store, err := l.openFindingStore()
	if err != nil {
		fmt.Fprintf(l.Log, "land: no OvergoDB store found for %s; could not file left-out paths: %s (%v)\n", l.Repo, strings.Join(paths, ", "), err)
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

// openFindingStore opens the OvergoDB store belonging to l.Repo, preferring a
// store inside the repository directory and falling back to OVERGO_DATA_ROOT.
func (l *landing) openFindingStore() (*overgodb.Store, error) {
	candidates := []string{filepath.Join(l.Repo, "overgodb-store")}
	switch roots, held, err := dataroot.Held(); {
	case err != nil:
		return nil, err
	case held && roots.Store != "" && roots.Store != candidates[0]:
		candidates = append(candidates, roots.Store)
	}
	for _, root := range candidates {
		if !overgodb.Initialized(root) {
			continue
		}
		return overgodb.Open(root)
	}
	return nil, os.ErrNotExist
}
