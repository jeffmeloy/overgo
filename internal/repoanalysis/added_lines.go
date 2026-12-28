package repoanalysis

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
)

type fileAddedLines struct {
	all   bool
	lines map[int]bool
}

type addedLineSet map[string]fileAddedLines

func (s addedLineSet) has(rel string, line int) bool {
	entry, ok := s[rel]
	if !ok {
		return false
	}
	return entry.all || entry.lines[line]
}

// parseAddedDiff extracts added line numbers per relative path from `git diff --unified=0`; a hunk header it cannot
// read fails the check, as one passed over would hide the lines it adds from every added-line rule.
func parseAddedDiff(diff string) (addedLineSet, error) {
	added := addedLineSet{}
	current := ""
	for line := range strings.Lines(diff) {
		line = strings.TrimRight(line, "\r\n")
		switch {
		case strings.HasPrefix(line, "+++ b/"):
			current = strings.TrimPrefix(line, "+++ b/")
		case strings.HasPrefix(line, "+++ "):
			current = ""
		case strings.HasPrefix(line, "@@ ") && current != "":
			_, rest, ok := strings.Cut(line, "+")
			span, _, _ := strings.Cut(rest, " ")
			startStr, countStr, hasCount := strings.Cut(span, ",")
			start, err := strconv.Atoi(startStr)
			count := 1
			if hasCount && err == nil {
				count, err = strconv.Atoi(countStr)
			}
			if !ok || err != nil {
				return nil, fmt.Errorf("git diff's hunk header %q cannot be read: %v", line, err)
			}
			if count <= 0 {
				continue
			}
			entry := added[current]
			if entry.lines == nil {
				entry.lines = map[int]bool{}
			}
			for n := start; n < start+count; n++ {
				entry.lines[n] = true
			}
			added[current] = entry
		}
	}
	return added, nil
}

type lineSite struct {
	file string
	line int
}

// addedLines reads the same whitespace-insensitive changes for the staged
// candidate and the independent checks on the working tree.
func addedLines(ctx context.Context, root string, revisions ...string) (addedLineSet, error) {
	args := []string{"diff", "--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/", "--unified=0", "--ignore-space-change"}
	data, err := gitauthority.Query(ctx, root, append(args, revisions...)...)
	if err != nil {
		return nil, err
	}
	return parseAddedDiff(string(data))
}

// ValidateSourceDelta rejects new error fallbacks, unexplained numbers and duplicate rounding constants.
func ValidateSourceDelta(ctx context.Context, root, tree, from, to string, candidate, base, imports gosyntax.Snapshot) error {
	added, err := addedLines(ctx, root, from, to, "--", "*.go")
	if err != nil {
		return err
	}
	var findings []error
	prior := map[string]gosyntax.File{}
	for _, file := range base.Files {
		prior[file.Path] = file
	}
	for _, file := range candidate.Files {
		before := prior[file.Path]
		if file.ContentID == before.ContentID || strings.Contains("/"+file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return err
		}
		lines := unansweredErrors(syntax, file.Test, file.Line)
		if len(lines) == 0 {
			continue
		}
		var changed []errorBranch
		for _, branch := range lines {
			if before.ContentID == "" || added.has(file.Path, branch.line) {
				changed = append(changed, branch)
			}
		}
		if len(changed) < len(lines) {
			// A changed body can drop the error without changing its condition.
			old, err := before.Syntax()
			if err != nil {
				return err
			}
			previous := len(unansweredErrors(old, before.Test, before.Line))
			if previous == 0 {
				changed = lines
			} else if len(changed) == 0 && len(lines) > previous {
				changed = lines[:1]
			}
		}
		edit := "return, wrap, test or report each error (errors.Join for combined failures)"
		if file.Test {
			edit = "fail the test, propagate the error or check it with errors.Is"
		}
		for _, branch := range slices.Compact(changed) {
			if branch.omitted != "" {
				findings = append(findings, fmt.Errorf("%s:%d: unanswered error branch returns without %s, edit: include %s in errors.Join", file.Path, branch.line, branch.omitted, branch.omitted))
				continue
			}
			findings = append(findings, fmt.Errorf("%s:%d: unanswered error branch, edit: %s", file.Path, branch.line, edit))
		}
	}
	findings = append(findings, checkTestLayers(tree, base, candidate))
	loads, err := unjustifiedLoads(base, candidate)
	findings = append(findings, err)
	for _, test := range loads {
		findings = append(findings, fmt.Errorf("%s: %s loads real weights (%s) without a recorded reference, card or integration program, edit: check a recorded reference or use a tiny fixture", test.File, test.Name, strings.Join(test.Loads, ", ")))
	}
	sites, err := writtenRoundoffs(candidate)
	findings = append(findings, err)
	for _, site := range sites {
		if added.has(site.file, site.line) {
			findings = append(findings, fmt.Errorf("%s:%d: duplicate roundoff, edit: read roundoff.F32, roundoff.F64 or their epsilons", site.file, site.line))
		}
	}
	findings = append(findings, checkNumbers(candidate, base, imports, added))
	return errors.Join(findings...)
}

func checkNumbers(candidate, base, imports gosyntax.Snapshot, added addedLineSet) error {
	numbers, err := decidingNumbers(candidate, "overgo", imports.Files...)
	if err != nil {
		return err
	}
	before, err := decidingNumbers(base, "overgo", imports.Files...)
	if err != nil {
		return err
	}
	refused, err := refusedNumbers(numbers, before, added, base)
	if err != nil {
		return err
	}
	if len(refused) > 0 {
		return errors.New(strings.Join(refused, "\n") + "\n" + numberDefinition)
	}
	return nil
}
