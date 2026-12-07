package landing

import (
	"context"
	"go/ast"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
)

// codeChanges are what changed in a checkout's Go code between two commits, as a pass's reach reads it: the functions
// whose declaration changed, the package directories whose package-level declarations, files or non-Go files changed
// (every function of which counts as changed), the package directories whose test files changed (whose own tests a
// change reaches, coverage leaving test code out), and the paths outside any package, which the record of what each
// lane reads decides (StillCurrent).
type codeChanges struct {
	functions, packages, testPackages map[string]bool
	elsewhere                         []string
}

// changesSince reads what changed in the checkout at root between base and its HEAD.
func changesSince(ctx context.Context, root, base string) (codeChanges, error) {
	listed, err := gitauthority.Query(ctx, root, "diff", "--name-status", "--no-renames", base)
	if err != nil {
		return codeChanges{}, err
	}
	changes := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{}}
	for line := range strings.Lines(string(listed)) {
		status, path, found := strings.Cut(strings.TrimSpace(line), "\t")
		if !found {
			continue
		}
		directory := filepath.ToSlash(filepath.Dir(path))
		switch {
		case strings.HasSuffix(path, "_test.go"):
			changes.testPackages[directory] = true
		case strings.HasSuffix(path, ".go") && status == "M":
			before, err := gitauthority.Query(ctx, root, "show", base+":"+path)
			if err != nil {
				return codeChanges{}, err
			}
			after, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(path)))
			if err != nil {
				return codeChanges{}, err
			}
			changed, packageLevel, err := changedDeclarations(path, before, after)
			if err != nil {
				return codeChanges{}, err
			}
			for _, key := range changed {
				changes.functions[key] = true
			}
			if packageLevel {
				changes.packages[directory] = true
			}
		case strings.HasSuffix(path, ".go") || goPackageDirectory(root, directory):
			changes.packages[directory] = true
		default:
			changes.elsewhere = append(changes.elsewhere, path)
		}
	}
	return changes, nil
}

// goPackageDirectory says the directory of the checkout at root holds Go source, whose non-Go files (a kernel, an
// embedded asset) its code may read.
func goPackageDirectory(root, directory string) bool {
	matches, _ := filepath.Glob(filepath.Join(root, filepath.FromSlash(directory), "*.go"))
	return len(matches) > 0
}

// changedDeclarations are the functions of file whose declaration differs between before and after, read as their
// tokens so comments and layout change nothing, and whether the file changed at its package's level: a declaration
// that is no function (a type, a variable, a constant, init, an import), or a comment the toolchain reads as code (a
// //go: directive such as //go:embed or //go:build, a // +build line, or the cgo preamble with its #cgo lines above
// import "C"), any of which changes what every function of the package does (SQA-659: a cgo preamble every recorded
// test executes, and 50 //go:embed directives, kept passes current).
func changedDeclarations(file string, before, after []byte) (functions []string, packageLevel bool, err error) {
	read := func(source []byte) (map[string]string, []string, error) {
		fset := token.NewFileSet()
		parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution|parser.ParseComments)
		if err != nil {
			return nil, nil, err
		}
		functions, others := map[string]string{}, []string(nil)
		for _, declaration := range parsed.Decls {
			tokens := declarationTokens(fset, source, declaration)
			function, isFunction := declaration.(*ast.FuncDecl)
			if isFunction && function.Name.Name != "init" {
				functions[plan.FunctionKey(file, function)] = tokens
				continue
			}
			others = append(others, tokens)
			if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && general.Tok == token.IMPORT {
				others = append(others, cgoPreambles(general)...)
			}
		}
		for _, group := range parsed.Comments {
			for _, comment := range group.List {
				if strings.HasPrefix(comment.Text, "//go:") || strings.HasPrefix(comment.Text, "// +build") {
					others = append(others, comment.Text)
				}
			}
		}
		slices.Sort(others)
		return functions, others, nil
	}
	old, oldOthers, err := read(before)
	if err != nil {
		return nil, false, err
	}
	now, nowOthers, err := read(after)
	if err != nil {
		return nil, false, err
	}
	for key, text := range now {
		if old[key] != text {
			functions = append(functions, key)
		}
	}
	for key := range old {
		if _, kept := now[key]; !kept {
			functions = append(functions, key)
		}
	}
	return functions, !slices.Equal(oldOthers, nowOthers), nil
}

// cgoPreambles are the comments above import "C" in an import declaration, the cgo preamble whose C code and #cgo
// lines build into the package, each comment as written.
func cgoPreambles(imports *ast.GenDecl) []string {
	var preambles []string
	for _, spec := range imports.Specs {
		imported, isImport := spec.(*ast.ImportSpec)
		if !isImport || imported.Path.Value != `"C"` {
			continue
		}
		for _, doc := range []*ast.CommentGroup{imports.Doc, imported.Doc} {
			if doc == nil {
				continue
			}
			for _, comment := range doc.List {
				preambles = append(preambles, "cgo "+comment.Text)
			}
		}
	}
	return preambles
}

// declarationTokens is a declaration of source as its tokens, a space between each, without its comments or layout.
func declarationTokens(fset *token.FileSet, source []byte, declaration ast.Decl) string {
	from, to := fset.Position(declaration.Pos()).Offset, fset.Position(declaration.End()).Offset
	text := source[from:to]
	var scan scanner.Scanner
	scan.Init(token.NewFileSet().AddFile("", -1, len(text)), text, nil, 0)
	var tokens []string
	for {
		_, kind, literal := scan.Scan()
		if kind == token.EOF {
			break
		}
		// The scanner inserts a semicolon where a line ends; a declaration laid out on more lines reads the same.
		if kind == token.SEMICOLON && literal == "\n" {
			continue
		}
		if literal == "" {
			literal = kind.String()
		}
		tokens = append(tokens, literal)
	}
	return strings.Join(tokens, " ")
}

// reachStillHolds says a pass of test in the package directory pkg, whose reach is reach, holds across changes: no
// function it executed changed, no package it executed code of changed beyond its functions, no test file of its own
// package changed, it ran on this machine and started no process; the paths outside any package are left to the
// lane's reads (elsewhere, answered by the caller).
func reachStillHolds(reach plan.ExecutedReach, pkg, machine string, changes codeChanges) bool {
	if reach.Spawns || reach.Machine != machine || changes.testPackages[strings.TrimPrefix(pkg, "./")] {
		return false
	}
	for _, function := range reach.Functions {
		file, _, _ := strings.Cut(function, " ")
		if changes.functions[function] || changes.packages[filepath.ToSlash(filepath.Dir(file))] {
			return false
		}
	}
	return true
}

// StillCurrent says whether a result kept under key, a test of pkg in lane, or the lane itself run whole (pkg empty),
// is a pass that is current: one whose commit's changes, as diff reads them, reach neither the package nor, for a lane
// run whole, the lane (the package reach of every lane, discovered once), and whose recorded external data digest matches dataDigest when
// dataDigest is non-empty (SQA-315, SQA-631). A failure, a test with no result, a changed external data root, and a
// commit whose changes diff cannot read are never current (lanes-record). Where judge answers for a test (what its pass
// executed, retries-keep-passes), its answer replaces package reach for the code, and the changed paths outside any
// package it names are read by the lane's reads as before.
func StillCurrent(root string, results map[string]plan.TestResult, dataDigest string, diff func(base string) ([]string, error), judge ReachJudge) func(lane, pkg, key string) bool {
	// every lane a test can belong to, the cycle's and the gate's, by name, with their package reach, discovered once a
	// check (SQA-661: the fallback knew only the cycle's lanes, called the others' tests current, and discovered the
	// reach again for every commit a pass was kept at).
	type laneIndex struct {
		lanes   map[string]lane
		reaches func(lane, []string) reach
	}
	index := sync.OnceValues(func() (laneIndex, error) {
		cycle, err := cycleLanesOf(root)
		if err != nil {
			return laneIndex{}, err
		}
		gate, err := lanesOf(root)
		if err != nil {
			return laneIndex{}, err
		}
		named, all := map[string]lane{}, []lane(nil)
		for _, candidate := range slices.Concat(cycle, gate) {
			if _, seen := named[candidate.name]; !seen {
				named[candidate.name], all = candidate, append(all, candidate)
			}
		}
		reaches, err := discover(root, all...)
		return laneIndex{lanes: named, reaches: reaches}, err
	})
	reached := map[[3]string]func(pkg string) bool{}
	// reachedBy says which packages of lane the paths reach, read once for each commit and lane (and kind of paths); the
	// empty package asks whether they reach the lane at all. A lane the reach does not know, or paths that cannot be read,
	// reach every package, so its tests run.
	reachedBy := func(commit, lane, kind string, paths func() ([]string, error)) func(pkg string) bool {
		at := [3]string{commit, lane, kind}
		if decided, read := reached[at]; read {
			return decided
		}
		decided := func(string) bool { return true }
		listed, err := paths()
		known, indexErr := index()
		if candidate, ok := known.lanes[lane]; err == nil && indexErr == nil && ok {
			got := known.reaches(candidate, listed)
			decided = func(pkg string) bool {
				return got.by != "" && (pkg == "" || len(got.packages) == 0 || slices.Contains(got.packages, pkg))
			}
		}
		reached[at] = decided
		return decided
	}
	return func(lane, pkg, key string) bool {
		result, held := results[key]
		if !held || result.Failed || result.Yielded || result.Commit == "" {
			return false
		}
		if dataDigest != "" && result.DataDigest != dataDigest {
			return false
		}
		if judge != nil && pkg != "" {
			if judged, holds, elsewhere := judge(pkg, key, result.Commit); judged {
				if !holds || len(elsewhere) == 0 {
					return holds
				}
				return !reachedBy(result.Commit, lane, "elsewhere", func() ([]string, error) { return elsewhere, nil })(pkg)
			}
		}
		return !reachedBy(result.Commit, lane, "all", func() ([]string, error) { return diff(result.Commit) })(pkg)
	}
}

// ReachJudge answers, for a test of pkg kept under key whose pass ran at base, whether what that pass executed decides
// it (judged), whether the pass holds across what changed in the code since, and which changed paths lie outside any
// package, left to the lane's reads.
type ReachJudge func(pkg, key, base string) (judged, holds bool, elsewhere []string)

// ExecutedReach is the ReachJudge of the records kept at kept for the checkout at root, at its HEAD: a test with a
// record of what its pass at base executed, which started no process, is judged by it; any other is not.
func ExecutedReach(ctx context.Context, root, kept string) ReachJudge {
	reaches, machine := plan.ReadTestReach(kept), plan.MachineIdentity()
	changes := map[string]codeChanges{}
	failed := map[string]bool{}
	return func(pkg, key, base string) (bool, bool, []string) {
		reach, recorded := reaches[key]
		if !recorded || reach.Commit != base || reach.Spawns {
			return false, false, nil
		}
		changed, read := changes[base]
		if !read && !failed[base] {
			var err error
			if changed, err = changesSince(ctx, root, base); err != nil {
				failed[base] = true
			} else {
				changes[base] = changed
			}
		}
		if failed[base] {
			return true, false, nil
		}
		return true, reachStillHolds(reach, pkg, machine, changed), changed.elsewhere
	}
}

// CurrentTests is the one rule over records the landing and the re-test both read (one-rule-decides-what-runs): whether
// the test kept under key, of the package directory pkg in lane, passed at a commit since which nothing it executed or
// reads changed, for the checkout at root (its working tree, where a landing's candidate stands) against the results
// and reaches kept at kept (StillCurrent, ExecutedReach).
func CurrentTests(ctx context.Context, root, kept string, results map[string]plan.TestResult) func(lane, pkg, key string) bool {
	return StillCurrent(root, results, plan.CurrentDataDigest(), func(base string) ([]string, error) {
		listed, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", base)
		return strings.Fields(string(listed)), err
	}, ExecutedReach(ctx, root, kept))
}
