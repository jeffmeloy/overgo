package repoanalysis

import (
	"go/ast"
	"slices"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

func unnamedErrorBranches(source gosyntax.File, file *ast.File) []int {
	var lines []int
	for _, branch := range unansweredErrors(file, source.Test, source.Line) {
		lines = append(lines, branch.line)
	}
	return lines
}

// TestNoErrorFallsBackToABuiltInValue refuses an error branch of the tree that answers the error without naming it
// (implicit-invariants): a fallback hides the failure it answers, as CycleLanes' compiled-in list answered a lane whose
// packages could not be found on 2026-12-05, and RetestLanes dropped such a lane from the re-test. The branch returns
// or wraps the error, tests it for the case it means (errors.Is(err, fs.ErrNotExist)), or says it. A branch that
// refuses in words of its own, as one that leaves out git's words, which carry a person's name and address, fails loud
// and stands. Every Go file of the tree is read whole (implicit-invariants/rest-of-tree), unchanged lines with added
// ones, so the tree holds none.
func TestNoErrorFallsBackToABuiltInValue(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func read() (int, error) {
	value, err := load()
	if err != nil {
		return 0, nil
	}
	if statErr := stat(); statErr != nil {
		return 0, statErr
	}
	if err != nil {
		say(err)
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return 0, err
	}
	if err != nil {
		return 0, errors.New("the load failed")
	}
	for range items {
		if _, err := open(); err != nil {
			continue
		}
	}
	if decode(path) != nil {
		return 0, nil
	}
	if ready && decode(path) != nil {
		return 0, errors.New("the record cannot be read")
	}
	if ctx.Err() != nil {
		return 0, nil
	}
	return value, nil
}
`
	if got := scanFixture(t, "p.go", fixture, unnamedErrorBranches); !slices.Equal(got, []int{5, 21, 25}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the built-in return, the skipped item and the inline call's built-in return, 5, 21 and 25", got)
	}
	total, added := scanGoFiles(t, checkoutRoot, nil, false, unnamedErrorBranches)
	t.Logf("%sunnamed_error_branch=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range added {
		t.Errorf("%s:%d: answers an error without naming it; return, wrap, test (errors.Is) or say it", site.file, site.line)
	}
}

// TestFallbackSeesLoopErrorLostAfterBreak keeps a loop's error carried out by a break, or by a visitor's bare return,
// an answered one only where the function reads it after (SQA-775): `if loopErr = step(); loopErr != nil { break }`
// followed by `return nil` dropped the error and passed. Propagation, a named absence and a break on no error stand.
func TestFallbackSeesLoopErrorLostAfterBreak(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func dropped() error {
	var loopErr error
	for range items {
		if loopErr = step(); loopErr != nil {
			break
		}
	}
	return nil
}

func overwritten() error {
	var loopErr error
	for range items {
		if loopErr = step(); loopErr != nil {
			break
		}
	}
	loopErr = nil
	return nil
}

func visited() error {
	var loopErr error
	visit(func() {
		if loopErr != nil {
			return
		}
	})
	return nil
}

func propagated() error {
	var loopErr error
	for range items {
		if loopErr = step(); loopErr != nil {
			break
		}
	}
	return loopErr
}

func visitedPropagated() error {
	var loopErr error
	visit(func() {
		if loopErr != nil {
			return
		}
	})
	return fmt.Errorf("visit: %w", loopErr)
}

func absent() error {
	var loopErr error
	for range items {
		if loopErr = step(); errors.Is(loopErr, fs.ErrNotExist) {
			break
		}
	}
	return nil
}

func unrelated() error {
	for range items {
		if done() {
			break
		}
	}
	return nil
}
`
	if got := scanFixture(t, "p.go", fixture, unnamedErrorBranches); !slices.Equal(got, []int{6, 16, 27}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the break whose error is returned as nil, the one whose error is overwritten and the visitor's return whose error is never read, 6, 16 and 27; a propagated error, a named absence and a break on no error are none", got)
	}
}

func TestErrorBranchScope(t *testing.T) {
	t.Parallel()
	const joined = "package p\nfunc read(err, otherErr error) error { if err != nil || otherErr != nil { return err }; return nil }"
	source := fixtureSnapshot(t, map[string]string{"p.go": joined}).Files[0]
	file := testcheck.Must(source.Syntax())(t)
	if got := unansweredErrors(file, false, source.Line); len(got) != 1 || got[0].omitted != "otherErr" {
		t.Errorf("want the omitted otherErr, got %v", got)
	}
	for _, tc := range []struct {
		body string
		want int
	}{
		{"if err != nil { cleanup() }; return err", 0},
		{"if err != nil { cleanup() }; work(); return err", 1},
		{"if err != nil { return nil }; return err", 1},
		{"if err != nil { cleanup() }; return otherErr", 1},
		{"if err := next(); err != nil { cleanup() }; return err", 1},
		{"if err != nil { cleanup() }; return record.err", 1},
		{"for { if ok { err := next(); say(err) }; if err = next(); err != nil { break } }; return err", 0},
		{"for { if err := next(); err != nil { break } }; return err", 1},
		{"for { if err = next(); err != nil { break } }; if err := next(); err == nil { work() }; return nil", 1},
		{"if err != nil || otherErr != nil { return err }; return nil", 1},
		{"if err != nil || otherErr != nil { return errors.Join(err, otherErr) }; return nil", 0},
	} {
		source := "package p\nfunc read(err, otherErr error) error { " + tc.body + " }"
		if got := scanFixture(t, "p.go", source, unnamedErrorBranches); len(got) != tc.want {
			t.Errorf("%s: got lines %v, want %d findings", tc.body, got, tc.want)
		}
	}
}
