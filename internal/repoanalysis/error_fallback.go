package repoanalysis

import (
	"go/ast"
	"go/token"
	"slices"
	"strings"
)

type errorBranch struct {
	line    int
	omitted string
}

// unansweredErrors lists the lines of the if statements of a file whose condition compares an error with nil alone
// and whose body neither names that error nor fails loud: the failure becomes whatever the branch does instead, a
// built-in value, a skipped item or a silent return. An error is a name err or one ending in Err, as the tree names them;
// a branch that returns, wraps, tests (errors.Is) or says the error names it, and so does one whose condition asks more
// of it; one that returns an error of its own words from a function whose last result is an error, panics, or exits the
// process failing (exits), fails loud. A test file's branch is read as a test's (unnamedErrorBranch): one that returns,
// skips, continues, or names the error only to say it or to skip, passes the test on the failure it hides.
func unansweredErrors(file *ast.File, test bool, line func(token.Pos) int) []errorBranch {
	packages := fileImports(file)
	var lines []errorBranch
	var stack []ast.Node
	ast.Inspect(file, func(node ast.Node) bool {
		if node == nil {
			stack = stack[:len(stack)-1]
			return true
		}
		if statement, isIf := node.(*ast.IfStmt); isIf {
			if missing, omitted := unnamedErrorBranch(statement, enclosingResults(stack), packages, test); missing && !carriedOut(stack, statement) {
				lines = append(lines, errorBranch{line(statement.Pos()), omitted})
			}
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
	if name == nil || statement.Else != nil {
		return false
	}
	if returnedNext(stack, statement, name) {
		return true
	}
	if len(statement.Body.List) != 1 {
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
func readAfter(outer []ast.Node, name *ast.Ident, end token.Pos) bool {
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
			read = read || typed.Pos() >= end && sameError(typed, name) && !targets[typed]
		}
		return !read
	})
	return read
}

// Compare the bindings the parser already resolved, so a nested declaration
// cannot either hide or answer an outer error of the same spelling.
func sameError(id, name *ast.Ident) bool {
	return name != nil && id.Name == name.Name && id.Obj == name.Obj
}

func declares(scope ast.Node, name *ast.Ident) bool {
	return name.Obj != nil && scope.Pos() <= name.Obj.Pos() && name.Obj.Pos() < scope.End()
}

// returnedNext accepts cleanup followed immediately by a return of the
// tested variable. A path that leaves the branch early can lose the error.
func returnedNext(stack []ast.Node, statement *ast.IfStmt, name *ast.Ident) bool {
	block, ok := stack[len(stack)-1].(*ast.BlockStmt)
	if !ok {
		return false
	}
	at := slices.Index(block.List, ast.Stmt(statement))
	if at < 0 || at+1 >= len(block.List) {
		return false
	}
	ret, ok := block.List[at+1].(*ast.ReturnStmt)
	if !ok || len(ret.Results) == 0 {
		return false
	}
	id, ok := ast.Unparen(ret.Results[len(ret.Results)-1]).(*ast.Ident)
	if !ok || !sameError(id, name) {
		return false
	}
	for node := range ast.Preorder(statement.Body) {
		switch node.(type) {
		case *ast.ReturnStmt, *ast.BranchStmt:
			return false
		}
	}
	return true
}

// unnamedErrorBranch says statement compares an error with nil and its body neither names it nor fails loud, in a
// function whose results are results: an error named alone in the condition (comparedWithNil), or a call's result
// anywhere in it, which leaves nothing to name (SQA-685: an unreadable record read as empty through an inline
// `if jsonfile.Decode(...) != nil` that the rule had not seen). Exiting the process failing fails loud too (exits). In a
// test, naming the error to say it or to skip answers nothing (unsaid), and failing the test answers it (testFailures),
// packages naming the packages the file imports, whose functions are no test's handle.
func unnamedErrorBranch(statement *ast.IfStmt, results *ast.FieldList, packages map[string]string, test bool) (bool, string) {
	returnsError := false
	if results != nil && len(results.List) > 0 {
		last, isIdent := results.List[len(results.List)-1].Type.(*ast.Ident)
		returnsError = isIdent && last.Name == "error"
	}
	if cond, ok := ast.Unparen(statement.Cond).(*ast.BinaryExpr); ok && cond.Op == token.LOR && returnsError && !test && len(statement.Body.List) > 0 {
		if _, ok := statement.Body.List[len(statement.Body.List)-1].(*ast.ReturnStmt); ok {
			if omitted := dropsJoinedName(cond, statement.Body, results); omitted != "" {
				return true, omitted
			}
		}
	}
	name, call := comparedWithNil(statement.Cond, true)
	if name == nil && !call {
		return false, ""
	}
	answered := false
	ast.Inspect(statement.Body, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.Ident:
			answered = answered || sameError(typed, name)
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
	return !answered, ""
}

// Check conventional error names while reading the changed source. The
// typed check also understands aliases, shadowing and assignment targets.
func dropsJoinedName(expr ast.Expr, body *ast.BlockStmt, results *ast.FieldList) string {
	if pair, ok := ast.Unparen(expr).(*ast.BinaryExpr); ok && pair.Op == token.LOR {
		if first := dropsJoinedName(pair.X, body, results); first != "" {
			return first
		}
		return dropsJoinedName(pair.Y, body, results)
	}
	name, _ := comparedWithNil(expr, true)
	if name == nil || declares(results, name) {
		return ""
	}
	for node := range ast.Preorder(body) {
		if id, ok := node.(*ast.Ident); ok && sameError(id, name) {
			return ""
		}
	}
	return name.Name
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
func comparedWithNil(cond ast.Expr, alone bool) (name *ast.Ident, call bool) {
	compared, isBinary := ast.Unparen(cond).(*ast.BinaryExpr)
	if !isBinary {
		return nil, false
	}
	if compared.Op == token.LAND || compared.Op == token.LOR {
		_, left := comparedWithNil(compared.X, false)
		_, right := comparedWithNil(compared.Y, false)
		return nil, left || right
	}
	against, isNil := compared.Y.(*ast.Ident)
	if compared.Op != token.NEQ || !isNil || against.Name != "nil" {
		return nil, false
	}
	switch typed := ast.Unparen(compared.X).(type) {
	case *ast.CallExpr:
		// A context's Err says whether it is cancelled, a state to act on, not a failure to answer.
		method, isMethod := typed.Fun.(*ast.SelectorExpr)
		return nil, !isMethod || method.Sel.Name != "Err" || len(typed.Args) != 0
	case *ast.Ident:
		if alone && (typed.Name == "err" || strings.HasSuffix(typed.Name, "Err")) {
			return typed, false
		}
	}
	return nil, false
}

// testFailures are the methods of a test's handle that fail it.
var testFailures = []string{"Error", "Errorf", "Fatal", "Fatalf", "Fail", "FailNow"}
