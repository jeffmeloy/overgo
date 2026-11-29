package landing

import (
	"bytes"
	"cmp"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/clioptions"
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
	module := modulePath(l.Repo)
	_, missing := os.Stat(filepath.Join(l.Repo, filepath.FromSlash(testcheckPackage)))
	for _, name := range l.paths {
		if !strings.HasSuffix(name, "_test.go") || slices.Contains(strings.Split(name, "/"), "testdata") {
			continue
		}
		file := filepath.Join(l.Repo, filepath.FromSlash(name))
		source, err := os.ReadFile(file)
		if err != nil {
			continue // a file the change removed
		}
		written := source
		if module != "" && missing == nil && path.Dir(name) != testcheckPackage {
			written = oneCallChecks(written, module+"/"+testcheckPackage)
		}
		if suite := slices.IndexFunc(repoanalysis.ParallelSuites, func(suite repoanalysis.ParallelSuite) bool { return suite.Directory == path.Dir(name) }); suite >= 0 {
			if held := repoanalysis.ParallelSuites[suite]; !slices.Contains(held.Bound, path.Base(name)) {
				written = parallelFirst(written, held.Markers...)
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

// modulePath is the module the checkout at root declares, empty where it declares none.
func modulePath(root string) string {
	declared, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		return ""
	}
	for line := range strings.Lines(string(declared)) {
		if module, found := strings.CutPrefix(strings.TrimSpace(line), "module "); found {
			return strings.TrimSpace(module)
		}
	}
	return ""
}

// oneCallChecks is a test file's source with each three-line error check (repoanalysis.ThreeLineChecks) said in one
// call of the package at testcheck, which the file is made to import. Left as written: a check whose init assigns an
// err declared before it, since the call would not assign it; and one with a comment inside it, which the call has no
// place for. A file that does not parse is returned as it came, for the build to report. An err that is no error but
// a pointer that implements one would be handed to the call as an interface that is never nil; the module's tests
// hold none (read 2026-11-29), and one that is no error at all does not compile.
func oneCallChecks(source []byte, testcheck string) []byte {
	files := token.NewFileSet()
	file, err := parser.ParseFile(files, "", source, parser.ParseComments|parser.SkipObjectResolution)
	if err != nil {
		return source
	}
	at := func(position token.Pos) int { return files.Position(position).Offset }
	// The name the file calls the package by, its own where the file gives it one.
	name, imported := path.Base(testcheck), false
	for _, spec := range file.Imports {
		if imports, _ := strconv.Unquote(spec.Path.Value); imports == testcheck {
			imported = true
			if spec.Name != nil {
				name = spec.Name.Name
			}
		}
	}
	type write struct {
		from, to int
		text     string
	}
	var writes []write
	for _, check := range repoanalysis.ThreeLineChecks(file) {
		if slices.ContainsFunc(file.Comments, func(group *ast.CommentGroup) bool { return group.Pos() >= check.Pos() && group.End() <= check.End() }) {
			continue
		}
		value := "err"
		if check.Init != nil {
			assign := check.Init.(*ast.AssignStmt)
			if assign.Tok != token.DEFINE {
				continue
			}
			value = string(source[at(assign.Rhs[0].Pos()):at(assign.Rhs[0].End())])
		}
		writes = append(writes, write{at(check.Pos()), at(check.End()), name + ".NoError(" + repoanalysis.FatalReceiver(check) + ", " + value + ")"})
	}
	if len(writes) == 0 || name == "_" || name == "." {
		return source
	}
	if !imported {
		writes = append(writes, importOf(source, file, at, testcheck))
	}
	// The last in the file is written first, so the places before it stand where they were read.
	slices.SortFunc(writes, func(a, b write) int { return cmp.Compare(b.from, a.from) })
	written := slices.Clone(source)
	for _, each := range writes {
		written = slices.Concat(written[:each.from], []byte(each.text), written[each.to:])
	}
	formatted, err := format.Source(written)
	if err != nil {
		return source
	}
	return formatted
}

// importOf is the write that makes a file import the package at imported: a line in the file's block of imports,
// after the last import of the same module where there is one and as a group of its own where there is none, or a
// block in place of a single import. gofmt, which follows, puts a group in order.
func importOf(source []byte, file *ast.File, at func(token.Pos) int, imported string) struct {
	from, to int
	text     string
} {
	module, _, _ := strings.Cut(imported, "/")
	line := strconv.Quote(imported)
	var block *ast.GenDecl
	for _, declaration := range file.Decls {
		if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && general.Tok == token.IMPORT {
			block = general
			break
		}
	}
	type write = struct {
		from, to int
		text     string
	}
	switch {
	case block == nil:
		return write{at(file.Name.End()), at(file.Name.End()), "\n\nimport " + line}
	case !block.Lparen.IsValid():
		spec := block.Specs[0]
		return write{at(block.Pos()), at(block.End()), "import (\n\t" + string(source[at(spec.Pos()):at(spec.End())]) + "\n\n\t" + line + "\n)"}
	}
	for index := len(block.Specs) - 1; index >= 0; index-- {
		spec := block.Specs[index].(*ast.ImportSpec)
		if held, _ := strconv.Unquote(spec.Path.Value); strings.HasPrefix(held, module+"/") {
			return write{at(spec.End()), at(spec.End()), "\n\t" + line}
		}
	}
	return write{at(block.Rparen), at(block.Rparen), "\n\t" + line + "\n"}
}

// parallelFirst is a test file's source with t.Parallel() as the first line of each top-level test that does not
// begin in parallel (repoanalysis.SerialTests): one that changes the process's state, or opens with the serial mark
// and its reason, is left as it is.
func parallelFirst(source []byte, markers ...string) []byte {
	written := string(source)
	for _, name := range repoanalysis.SerialTests(written, markers...) {
		header := "\nfunc " + name + "(t *testing.T) {\n"
		written = strings.Replace(written, header, header+"\tt.Parallel()\n", 1)
	}
	return []byte(written)
}
