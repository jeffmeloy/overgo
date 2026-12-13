package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// unnamedErrorBranches are the lines of the if statements of a file whose condition compares an error with nil alone
// and whose body neither names that error nor fails loud: the failure becomes whatever the branch does instead, a
// built-in value, a skipped item or a silent return. An error is a name err or one ending in Err, as the tree names them;
// a branch that returns, wraps, tests (errors.Is) or says the error names it, and so does one whose condition asks more
// of it; one that returns an error of its own words from a function whose last result is an error, panics, or exits the
// process failing (exits), fails loud. A test file's branch is read as a test's (unnamedErrorBranch): one that returns,
// skips, continues, or names the error only to say it or to skip, passes the test on the failure it hides.
func unnamedErrorBranches(fset *token.FileSet, file *ast.File) []int {
	test := strings.HasSuffix(fset.Position(file.Package).Filename, "_test.go")
	packages := fileImports(file)
	var lines []int
	var stack []ast.Node
	ast.Inspect(file, func(node ast.Node) bool {
		if node == nil {
			stack = stack[:len(stack)-1]
			return true
		}
		if statement, isIf := node.(*ast.IfStmt); isIf && unnamedErrorBranch(statement, enclosingResults(stack), packages, test) && !carriedOut(stack, statement) {
			lines = append(lines, fset.Position(statement.Pos()).Line)
		}
		stack = append(stack, node)
		return true
	})
	return lines
}

// enclosingResults are the results of the innermost function stack holds, none outside one.
func enclosingResults(stack []ast.Node) *ast.FieldList {
	for _, s := range slices.Backward(stack) {
		switch typed := s.(type) {
		case *ast.FuncDecl:
			return typed.Type.Results
		case *ast.FuncLit:
			return typed.Type.Results
		}
	}
	return nil
}

// carriedOut says a branch stops what it is in with the error held in a variable declared outside it, which carries
// the error to what follows: a break out of the loop, switch or select it is in, or a bare return from a visitor's
// function literal that returns nothing (`if loopErr = step(); loopErr != nil { break }`, the loop's error answered after
// it). The error is carried only to a function that reads it after what the branch stops; one that goes on to return nil
// without reading it drops the error as surely as the branch would (SQA-775). An error declared within what the branch
// stops dies with it, and is no carried error.
func carriedOut(stack []ast.Node, statement *ast.IfStmt) bool {
	name, _ := comparedWithNil(statement.Cond, true)
	if name == "" || statement.Else != nil || len(statement.Body.List) != 1 {
		return false
	}
	scope := -1
	switch stop := statement.Body.List[0].(type) {
	case *ast.BranchStmt:
		if stop.Tok != token.BREAK || stop.Label != nil {
			return false
		}
		for index := len(stack) - 1; index >= 0 && scope < 0; index-- {
			switch stack[index].(type) {
			case *ast.ForStmt, *ast.RangeStmt, *ast.SwitchStmt, *ast.TypeSwitchStmt, *ast.SelectStmt:
				scope = index
			case *ast.FuncDecl, *ast.FuncLit:
				return false
			}
		}
	case *ast.ReturnStmt:
		for index := len(stack) - 1; index >= 0 && scope < 0; index-- {
			switch typed := stack[index].(type) {
			case *ast.FuncLit:
				if len(stop.Results) != 0 || typed.Type.Results != nil && len(typed.Type.Results.List) != 0 {
					return false
				}
				scope = index
			case *ast.FuncDecl:
				return false
			}
		}
	}
	return scope >= 0 && !declares(stack[scope], name) && readAfter(stack[:scope], name, stack[scope].End())
}

// readAfter says the innermost function outer holds reads name after end: names it anywhere but as the target of a
// plain assignment, which overwrites the error rather than answering it.
func readAfter(outer []ast.Node, name string, end token.Pos) bool {
	var body *ast.BlockStmt
	for _, node := range slices.Backward(outer) {
		switch typed := node.(type) {
		case *ast.FuncDecl:
			body = typed.Body
		case *ast.FuncLit:
			body = typed.Body
		}
		if body != nil {
			break
		}
	}
	read := false
	targets := map[*ast.Ident]bool{}
	ast.Inspect(body, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.AssignStmt:
			for _, target := range typed.Lhs {
				if identifier, isIdent := target.(*ast.Ident); isIdent {
					targets[identifier] = true
				}
			}
		case *ast.Ident:
			read = read || typed.Pos() >= end && typed.Name == name && !targets[typed]
		}
		return !read
	})
	return read
}

// declares says scope declares name: a variable or parameter it introduces, which does not outlive it.
func declares(scope ast.Node, name string) bool {
	declared := false
	ast.Inspect(scope, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.AssignStmt:
			if typed.Tok == token.DEFINE {
				for _, target := range typed.Lhs {
					identifier, isIdent := target.(*ast.Ident)
					declared = declared || isIdent && identifier.Name == name
				}
			}
		case *ast.ValueSpec:
			for _, identifier := range typed.Names {
				declared = declared || identifier.Name == name
			}
		case *ast.Field:
			for _, identifier := range typed.Names {
				declared = declared || identifier.Name == name
			}
		case *ast.RangeStmt:
			for _, target := range []ast.Expr{typed.Key, typed.Value} {
				identifier, isIdent := target.(*ast.Ident)
				declared = declared || typed.Tok == token.DEFINE && isIdent && identifier.Name == name
			}
		}
		return !declared
	})
	return declared
}

// unnamedErrorBranch says statement compares an error with nil and its body neither names it nor fails loud, in a
// function whose results are results: an error named alone in the condition (comparedWithNil), or a call's result
// anywhere in it, which leaves nothing to name (SQA-685: an unreadable record read as empty through an inline
// `if jsonfile.Decode(...) != nil` that the rule had not seen). Exiting the process failing fails loud too (exits). In a
// test, naming the error to say it or to skip answers nothing (unsaid), and failing the test answers it (testFailures),
// packages naming the packages the file imports, whose functions are no test's handle.
func unnamedErrorBranch(statement *ast.IfStmt, results *ast.FieldList, packages map[string]string, test bool) bool {
	name, call := comparedWithNil(statement.Cond, true)
	if name == "" && !call {
		return false
	}
	failure := &ast.Ident{Name: name}
	returnsError := false
	if results != nil && len(results.List) > 0 {
		last, isIdent := results.List[len(results.List)-1].Type.(*ast.Ident)
		returnsError = isIdent && last.Name == "error"
	}
	answered := false
	ast.Inspect(statement.Body, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.Ident:
			answered = answered || failure.Name != "" && typed.Name == failure.Name
		case *ast.ReturnStmt:
			if returnsError && len(typed.Results) > 0 {
				last, isIdent := typed.Results[len(typed.Results)-1].(*ast.Ident)
				answered = answered || !isIdent || last.Name != "nil"
			}
		case *ast.CallExpr:
			called, isIdent := typed.Fun.(*ast.Ident)
			answered = answered || isIdent && called.Name == "panic" || exits(typed, packages)
			if test {
				handle, method := testHandleCall(typed, packages)
				// An error's Error method, which takes nothing, says it and fails nothing.
				answered = answered || handle && slices.Contains(testFailures, method) && (len(typed.Args) > 0 || !strings.HasPrefix(method, "Error"))
				if !answered && unsaid(typed, packages) {
					return false
				}
			}
		case *ast.FuncLit:
			return false
		}
		return !answered
	})
	return !answered
}

// testSkips are the methods of a test's handle that skip it, and testSkipPackage the package whose functions skip a test
// by kind (testskip).
var testSkips = []string{"Skip", "Skipf", "SkipNow"}

const testSkipPackage = "overgo/internal/testskip"

// testHandleCall says call is a method of a value the file names, as a test's handle (t, b, tb), and not a function of
// a package it imports, and gives the method's name.
func testHandleCall(call *ast.CallExpr, packages map[string]string) (bool, string) {
	method, isMethod := call.Fun.(*ast.SelectorExpr)
	if !isMethod {
		return false, ""
	}
	receiver, isIdent := method.X.(*ast.Ident)
	if !isIdent {
		return false, method.Sel.Name
	}
	_, imported := packages[receiver.Name]
	return !imported, method.Sel.Name
}

// unsaid says call names what it is given only to say it or to skip a test, so an error it names is unanswered: a test
// handle's Log, Logf or skip (testSkips), a print of package fmt or log or a write to the standard output or error, or
// a function of package testskip.
func unsaid(call *ast.CallExpr, packages map[string]string) bool {
	method, isMethod := call.Fun.(*ast.SelectorExpr)
	if !isMethod {
		return false
	}
	if handle, name := testHandleCall(call, packages); handle {
		return name == "Log" || name == "Logf" || slices.Contains(testSkips, name)
	}
	switch receiver := method.X.(type) {
	case *ast.Ident:
		switch packages[receiver.Name] {
		case "fmt", "log":
			return strings.HasPrefix(method.Sel.Name, "Print") || strings.HasPrefix(method.Sel.Name, "Fprint")
		case strings.TrimPrefix(testSkipPackage, modulePrefix):
			return true
		}
	case *ast.SelectorExpr:
		stream, isIdent := receiver.X.(*ast.Ident)
		return isIdent && packages[stream.Name] == "os" && (receiver.Sel.Name == "Stdout" || receiver.Sel.Name == "Stderr")
	}
	return false
}

// exits says call is os.Exit with a status that is not 0: the process ends failing, as a test's helper process does
// when what it was started to do fails.
func exits(call *ast.CallExpr, packages map[string]string) bool {
	method, isMethod := call.Fun.(*ast.SelectorExpr)
	if !isMethod || method.Sel.Name != "Exit" || len(call.Args) != 1 {
		return false
	}
	receiver, isIdent := method.X.(*ast.Ident)
	status, literal := call.Args[0].(*ast.BasicLit)
	return isIdent && packages[receiver.Name] == "os" && (!literal || status.Value != "0")
}

// comparedWithNil finds in cond what it compares with nil and answers unnamed: an error named err or ending in Err that
// the whole condition compares with nil alone (a condition that asks more of it, as errors.Is, names it), and whether a
// call's result is compared with nil anywhere among conditions joined by && and ||. A call's result compared with nil
// is read as an error's, as it most often is; one that is not is named first (if found := f(); found != nil), and a
// context's Err() is no error to answer.
func comparedWithNil(cond ast.Expr, alone bool) (name string, call bool) {
	compared, isBinary := ast.Unparen(cond).(*ast.BinaryExpr)
	if !isBinary {
		return "", false
	}
	if compared.Op == token.LAND || compared.Op == token.LOR {
		_, left := comparedWithNil(compared.X, false)
		_, right := comparedWithNil(compared.Y, false)
		return "", left || right
	}
	against, isNil := compared.Y.(*ast.Ident)
	if compared.Op != token.NEQ || !isNil || against.Name != "nil" {
		return "", false
	}
	switch typed := ast.Unparen(compared.X).(type) {
	case *ast.CallExpr:
		// A context's Err says whether it is cancelled, a state to act on, not a failure to answer.
		method, isMethod := typed.Fun.(*ast.SelectorExpr)
		return "", !isMethod || method.Sel.Name != "Err" || len(typed.Args) != 0
	case *ast.Ident:
		if alone && (typed.Name == "err" || strings.HasSuffix(typed.Name, "Err")) {
			return typed.Name, false
		}
	}
	return "", false
}

// TestNoErrorFallsBackToABuiltInValue refuses an error branch a change adds that answers the error without naming it
// (implicit-invariants): a fallback hides the failure it answers, as CycleLanes' compiled-in list answered a lane whose
// packages could not be found on 2026-12-05, and RetestLanes dropped such a lane from the re-test. The branch returns
// or wraps the error, tests it for the case it means (errors.Is(err, fs.ErrNotExist)), or says it. The whole tree's
// count is logged, falling as each area is cleaned. A branch that refuses in words of its own, as one that leaves
// out git's words, which carry a person's name and address, fails loud and stands.
// namedAreas are the directories whose error branches have been read (implicit-invariants/rest-of-tree): the rule refuses
// every unnamed one there, not only an added one, so an area once read stays named. The list grows area by area until it
// holds the tree.
var namedAreas = []string{
	"cmd/evaluate", "cmd/loop", "cmd/loophook", "cmd/overgodb", "cmd/plan", "cmd/server", "cmd/validate",
	"internal/discovery", "internal/evaluation", "internal/inference", "internal/jinja", "internal/landing",
	"internal/latentimage", "internal/mediacapability", "internal/modeltest", "internal/overgodb",
	"internal/overgodbimport", "internal/overgodbtest", "internal/plan", "internal/processcontrol",
	"internal/repoanalysis", "internal/runrecord", "internal/scorecard", "internal/server", "internal/testevidence",
}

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
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	if got := unnamedErrorBranches(fset, parsed); !slices.Equal(got, []int{5, 21, 25}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the built-in return, the skipped item and the inline call's built-in return, 5, 21 and 25", got)
	}
	lines := readAddedLines(t, checkoutRoot)
	readWhole(t, checkoutRoot, lines, namedAreas...)
	total, added := scanGoFiles(t, checkoutRoot, lines, false, unnamedErrorBranches)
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
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	if got := unnamedErrorBranches(fset, parsed); !slices.Equal(got, []int{6, 16, 27}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the break whose error is returned as nil, the one whose error is overwritten and the visitor's return whose error is never read, 6, 16 and 27; a propagated error, a named absence and a break on no error are none", got)
	}
}
