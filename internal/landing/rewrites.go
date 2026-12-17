package landing

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/gomodule"
	"overgo/internal/gosyntax"
	"overgo/internal/pathidentity"
	"overgo/internal/repoanalysis"
)

// testcheckPackage is, from a module's root, the package whose NoError says an error check in one call.
const testcheckPackage = "internal/testcheck"

// rewriteTests writes, in the test files the change wrote, what two of the repository's rules refuse and a program
// can write itself (fix-rewrites/do). An error check of three lines becomes one call of testcheck.NoError
// (oneCallChecks), and a test of a suite held to running in parallel begins with t.Parallel() where it neither
// changes the process's state nor says why it is serial (parallelFirst). Each rule stays as the count of what a
// program cannot write. On 2026-11-28 both forms were written by hand, refused by a dry run minutes later and written
// again; a file the stage rewrites is the stage's write, as one gofmt rewrites is.
func (l *landing) rewriteTests() error {
	module := gomodule.Declared(l.Repo)
	_, checks, err := pathidentity.Present(filepath.Join(l.Repo, filepath.FromSlash(testcheckPackage)))
	if err != nil {
		return err
	}
	for _, name := range l.paths {
		if !strings.HasSuffix(name, "_test.go") || slices.Contains(strings.Split(name, "/"), "testdata") {
			continue
		}
		file := filepath.Join(l.Repo, filepath.FromSlash(name))
		source, err := os.ReadFile(file)
		if errors.Is(err, fs.ErrNotExist) {
			continue // a file the change removed
		}
		if err != nil {
			return err
		}
		written := source
		if module != "" && checks && path.Dir(name) != testcheckPackage {
			if written, err = oneCallChecks(written, module+"/"+testcheckPackage); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			if written, err = mustCallValues(written, module+"/"+testcheckPackage); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
		if suite := slices.IndexFunc(repoanalysis.ParallelSuites, func(suite repoanalysis.ParallelSuite) bool { return path.Dir(suite.Pattern) == path.Dir(name) }); suite >= 0 {
			if held := repoanalysis.ParallelSuites[suite]; !slices.Contains(held.Bound, path.Base(name)) {
				if written, err = parallelFirst(written, held.Markers...); err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
			}
		}
		if bytes.Equal(written, source) {
			continue
		}
		if err := os.WriteFile(file, written, clioptions.PrivateFileMode); err != nil {
			return err
		}
	}
	return nil
}

type textWrite struct {
	from, to int
	text     string
}

func testcheckImportName(file *ast.File, testcheck string) (name string, imported bool) {
	name = path.Base(testcheck)
	for _, spec := range file.Imports {
		if gosyntax.ImportPath(spec) == testcheck {
			imported = true
			if spec.Name != nil {
				name = spec.Name.Name
			}
		}
	}
	return name, imported
}

// applyTextWrites writes each of writes into source and formats it, and says why the result is no Go source.
func applyTextWrites(source []byte, writes []textWrite) ([]byte, error) {
	// The last in the file is written first, so the places before it stand where they were read.
	slices.SortFunc(writes, func(a, b textWrite) int { return cmp.Compare(b.from, a.from) })
	written := slices.Clone(source)
	for _, each := range writes {
		written = slices.Concat(written[:each.from], []byte(each.text), written[each.to:])
	}
	formatted, err := format.Source(written)
	if err != nil {
		return nil, fmt.Errorf("the rewrite is no Go source: %w", err)
	}
	return formatted, nil
}

// oneCallChecks is a test file's source with each three-line error check (repoanalysis.ThreeLineChecks) said in one
// call of the package at testcheck, which the file is made to import. Left as written: a check whose init assigns an
// err declared before it, since the call would not assign it; and one with a comment inside it, which the call has no
// place for. A file that does not parse is an error, as the build would report it. An err that is no error but
// a pointer that implements one would be handed to the call as an interface that is never nil; the module's tests
// hold none (read 2026-11-29), and one that is no error at all does not compile.
func oneCallChecks(source []byte, testcheck string) ([]byte, error) {
	files := token.NewFileSet()
	file, err := parser.ParseFile(files, "", source, parser.ParseComments|parser.SkipObjectResolution)
	if err != nil {
		return nil, err
	}
	at := func(position token.Pos) int { return files.Position(position).Offset }
	name, imported := testcheckImportName(file, testcheck)
	var writes []textWrite
	for _, check := range repoanalysis.ThreeLineChecks(file) {
		if slices.ContainsFunc(file.Comments, func(group *ast.CommentGroup) bool { return group.Pos() >= check.Pos() && group.End() <= check.End() }) {
			continue
		}
		prefix := name + ".NoError(" + repoanalysis.FatalReceiver(check) + ", "
		if check.Init != nil {
			assign := check.Init.(*ast.AssignStmt)
			if assign.Tok != token.DEFINE {
				continue
			}
			// Leave the call in place. Its callbacks may have their own edits.
			value := assign.Rhs[0]
			writes = append(writes, textWrite{at(check.Pos()), at(value.Pos()), prefix},
				textWrite{at(value.End()), at(check.End()), ")"})
			continue
		}
		writes = append(writes, textWrite{at(check.Pos()), at(check.End()), prefix + "err)"})
	}
	if len(writes) == 0 || name == "_" || name == "." {
		return source, nil
	}
	if !imported {
		writes = append(writes, importOf(source, file, at, testcheck))
	}
	return applyTextWrites(source, writes)
}

// mustCallValues rewrites adjacent value-then-error-check pairs (v, err := f();
// testcheck.NoError(t, err)) into single-expression testcheck.Must calls when
// removing err leaves every surrounding declaration and reference valid. A file that does not parse is an error.
func mustCallValues(source []byte, testcheck string) ([]byte, error) {
	files := token.NewFileSet()
	file, err := parser.ParseFile(files, "", source, parser.ParseComments)
	if err != nil {
		return nil, err
	}
	name, imported := testcheckImportName(file, testcheck)
	if !imported || name == "_" || name == "." {
		return source, nil
	}
	at := func(position token.Pos) int { return files.Position(position).Offset }
	candidates := repoanalysis.ValueThenChecks(file, name)
	if len(candidates) == 0 {
		return source, nil
	}
	var pairs []repoanalysis.ValueThenCheck
	inPair := map[*ast.Ident]bool{}
	for _, pair := range candidates {
		if ident, ok := pair.Assign.Lhs[0].(*ast.Ident); ok && ident.Name == "_" {
			continue
		}
		if slices.ContainsFunc(file.Comments, func(group *ast.CommentGroup) bool {
			return group.Pos() >= pair.Assign.Pos() && group.End() <= pair.Check.End()
		}) {
			continue
		}
		pairs = append(pairs, pair)
		if lhsErr, ok := pair.Assign.Lhs[1].(*ast.Ident); ok {
			inPair[lhsErr] = true
		}
		if argErr, ok := pair.Call.Args[1].(*ast.Ident); ok {
			inPair[argErr] = true
		}
	}
	if len(pairs) == 0 {
		return source, nil
	}
	otherRefs := map[*ast.Object]int{}
	ast.Inspect(file, func(n ast.Node) bool {
		if ident, ok := n.(*ast.Ident); ok && ident.Obj != nil && !inPair[ident] {
			otherRefs[ident.Obj]++
		}
		return true
	})
	rewrittenDecl := map[*ast.Object]bool{}
	for _, pair := range pairs {
		if pair.Assign.Tok != token.DEFINE {
			continue
		}
		if lhsErr, ok := pair.Assign.Lhs[1].(*ast.Ident); ok && lhsErr.Obj != nil && otherRefs[lhsErr.Obj] == 0 {
			rewrittenDecl[lhsErr.Obj] = true
		}
	}
	var writes []textWrite
	for _, pair := range pairs {
		lhsErr, _ := pair.Assign.Lhs[1].(*ast.Ident)
		var errObj *ast.Object
		if lhsErr != nil {
			errObj = lhsErr.Obj
		}
		tok := "="
		if pair.Assign.Tok == token.DEFINE {
			if errObj != nil && otherRefs[errObj] > 0 {
				continue
			}
			if lhsIdent, ok := pair.Assign.Lhs[0].(*ast.Ident); ok && (lhsIdent.Obj == nil || lhsIdent.Obj.Pos() == lhsIdent.Pos()) {
				tok = ":="
			}
		} else if errObj != nil && !rewrittenDecl[errObj] && otherRefs[errObj] <= 1 {
			continue
		}
		// Only edit between expressions so nested checks keep their offsets.
		lhs, rhs, tb := pair.Assign.Lhs[0], pair.Assign.Rhs[0], pair.Call.Args[0]
		writes = append(writes,
			textWrite{at(lhs.End()), at(rhs.Pos()), " " + tok + " " + name + ".Must("},
			textWrite{at(rhs.End()), at(tb.Pos()), ")("},
			textWrite{at(tb.End()), at(pair.Check.End()), ")"})
	}
	if len(writes) == 0 {
		return source, nil
	}
	return applyTextWrites(source, writes)
}

// importOf is the write that makes a file import the package at imported: a line in the file's block of imports,
// after the last import of the same module where there is one and as a group of its own where there is none, or a
// block in place of a single import. gofmt, which follows, puts a group in order.
func importOf(source []byte, file *ast.File, at func(token.Pos) int, imported string) textWrite {
	module, _, _ := strings.Cut(imported, "/")
	line := strconv.Quote(imported)
	var block *ast.GenDecl
	for _, declaration := range file.Decls {
		if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && general.Tok == token.IMPORT {
			block = general
			break
		}
	}
	switch {
	case block == nil:
		return textWrite{at(file.Name.End()), at(file.Name.End()), "\n\nimport " + line}
	case !block.Lparen.IsValid():
		spec := block.Specs[0]
		return textWrite{at(block.Pos()), at(block.End()), "import (\n\t" + string(source[at(spec.Pos()):at(spec.End())]) + "\n\n\t" + line + "\n)"}
	}
	for _, v := range slices.Backward(block.Specs) {
		spec := v.(*ast.ImportSpec)
		if strings.HasPrefix(gosyntax.ImportPath(spec), module+"/") {
			return textWrite{at(spec.End()), at(spec.End()), "\n\t" + line}
		}
	}
	return textWrite{at(block.Rparen), at(block.Rparen), "\n\t" + line + "\n"}
}

// parallelFirst is a test file's source with t.Parallel() as the first line of each top-level test that does not
// begin in parallel (repoanalysis.SerialTests): one that changes the process's state, or opens with the serial mark
// and its reason, is left as it is. A file whose syntax cannot be read is its error.
func parallelFirst(source []byte, markers ...string) ([]byte, error) {
	serial, err := repoanalysis.SerialTests(string(source), markers...)
	if err != nil {
		return nil, err
	}
	var writes []textWrite
	for _, test := range serial {
		writes = append(writes, textWrite{test.Open, test.Open, "\n\tt.Parallel()"})
	}
	if len(writes) == 0 {
		return source, nil
	}
	return applyTextWrites(source, writes)
}
