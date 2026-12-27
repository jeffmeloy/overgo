package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strings"
)

// ThreeLineChecks are the checks of a test file that say in three lines what testcheck.NoError says in one: an if
// whose condition is err != nil, with no else and no else-if before it, and whose body is t.Fatal(err), tb's or b's,
// bare or after a short declaration of err from one call. A replacement must preserve assignments
// to an outer err and comments inside the check. The module's tests are held to a count of them
// (TestATestChecksAnErrorInOneCall), and a commit's fix stage rewrites those of the files a change wrote
// (internal/landing, rewriteTests), so the form does not come back by hand.
func ThreeLineChecks(file *ast.File) []*ast.IfStmt {
	elseIf := map[*ast.IfStmt]bool{}
	var checks []*ast.IfStmt
	ast.Inspect(file, func(node ast.Node) bool {
		statement, isIf := node.(*ast.IfStmt)
		if !isIf {
			return true
		}
		if nested, isNested := statement.Else.(*ast.IfStmt); isNested {
			elseIf[nested] = true
		}
		if elseIf[statement] || statement.Else != nil || len(statement.Body.List) != 1 {
			return true
		}
		condition, isBinary := statement.Cond.(*ast.BinaryExpr)
		if !isBinary || condition.Op != token.NEQ || !isNamed(condition.X, "err") || !isNamed(condition.Y, "nil") {
			return true
		}
		if statement.Init != nil {
			assign, isAssign := statement.Init.(*ast.AssignStmt)
			if !isAssign || assign.Tok != token.DEFINE || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 || !isNamed(assign.Lhs[0], "err") {
				return true
			}
			if _, isCall := assign.Rhs[0].(*ast.CallExpr); !isCall {
				return true
			}
		}
		if FatalReceiver(statement) != "" && !slices.ContainsFunc(file.Comments, func(group *ast.CommentGroup) bool {
			return group.Pos() >= statement.Pos() && group.End() <= statement.End()
		}) {
			checks = append(checks, statement)
		}
		return true
	})
	return checks
}

// FatalReceiver names what a check's one statement calls Fatal(err) on, t, tb or b, and is empty where the statement
// is anything else.
func FatalReceiver(check *ast.IfStmt) string {
	expression, isExpression := check.Body.List[0].(*ast.ExprStmt)
	if !isExpression {
		return ""
	}
	call, isCall := expression.X.(*ast.CallExpr)
	if !isCall || len(call.Args) != 1 || !isNamed(call.Args[0], "err") {
		return ""
	}
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector || selector.Sel.Name != "Fatal" {
		return ""
	}
	for _, receiver := range []string{"t", "tb", "b"} {
		if isNamed(selector.X, receiver) {
			return receiver
		}
	}
	return ""
}

// ValueThenCheck is a pair of adjacent statements in a test block: an
// assignment that takes a call's value and err, followed by
// <testcheck>.NoError(t, err), which testcheck.Must says in one expression.
type ValueThenCheck struct {
	Assign *ast.AssignStmt
	Check  *ast.ExprStmt
	Call   *ast.CallExpr
}

// ValueThenChecks finds every value-then-check pair inside node using pkgName
// as the imported testcheck package identifier.
func ValueThenChecks(node ast.Node, pkgName string) []ValueThenCheck {
	var pairs []ValueThenCheck
	ast.Inspect(node, func(n ast.Node) bool {
		block, isBlock := n.(*ast.BlockStmt)
		if !isBlock {
			return true
		}
		for index := 0; index+1 < len(block.List); index++ {
			assign, isAssign := block.List[index].(*ast.AssignStmt)
			if !isAssign || len(assign.Lhs) != 2 || len(assign.Rhs) != 1 || !isNamed(assign.Lhs[1], "err") {
				continue
			}
			if _, isCall := assign.Rhs[0].(*ast.CallExpr); !isCall {
				continue
			}
			check, isExpression := block.List[index+1].(*ast.ExprStmt)
			if !isExpression {
				continue
			}
			call, isCall := check.X.(*ast.CallExpr)
			if !isCall || len(call.Args) != 2 || !isNamed(call.Args[1], "err") {
				continue
			}
			if selector, isSelector := call.Fun.(*ast.SelectorExpr); isSelector && isNamed(selector.X, pkgName) && selector.Sel.Name == "NoError" {
				pairs = append(pairs, ValueThenCheck{Assign: assign, Check: check, Call: call})
				index++
			}
		}
		return true
	})
	return pairs
}

func isNamed(expression ast.Expr, name string) bool {
	ident, isIdent := expression.(*ast.Ident)
	return isIdent && ident.Name == name
}

// ParallelSuite is a directory whose tests run in parallel: Go runs a suite's parallel tests only after every serial
// one, so each serial test adds its whole time to the suite's wall (TestSuitesRunInParallel).
type ParallelSuite struct {
	// Pattern selects the suite's Go tests, excluding nested fixtures.
	Pattern string
	// Markers, where any are given, are what a test's body holds for the suite to hold it; a suite with none holds
	// every test.
	Markers []string
	// Bound names test files an accepted proof pins by name or bytes, which keep their bytes.
	Bound []string
}

// ParallelSuites are the suites every control-plane commit pays for.
var ParallelSuites = []ParallelSuite{
	{Pattern: "internal/bookstudio/*_test.go"},
	{Pattern: "internal/landing/*_test.go"},
	{Pattern: "cmd/train/*_test.go"},
	{Pattern: "internal/plan/*_test.go"},
	{Pattern: "cmd/plan/*_test.go"},
	{Pattern: "internal/evaluation/*_test.go"},
	{Pattern: "internal/overgodb/*_test.go"},
	{Pattern: "internal/repoanalysis/*_test.go"},
	{Pattern: "internal/server/*_test.go"},
	{Pattern: "cmd/validate/*_test.go", Bound: []string{"verification_workflow_test.go"}},
	// The slowest host suites of the gate's test stage, serial until SQA-709: trainingworkflow 133-187 s.
	{Pattern: "internal/trainingworkflow/*_test.go"},
	{Pattern: "internal/loratrain/*_test.go"},
	// The browser tests of the page's own transport, which the webui lane runs side by side with internal/server's
	// (SQA-760).
	{Pattern: "internal/webuilane/*_test.go"},
}

// processGlobal marks a test body that changes state the whole test process shares, which Go allows only in a serial
// test.
var processGlobal = []string{"Setenv", "Chdir", "os.Stdout =", "os.Stderr =", "flag.CommandLine =", "os.Args ="}

// SerialMark opens a test that stays serial for a reason the body does not show, such as a helper that sets the
// process environment.
const SerialMark = "// Serial:"

// SerialTests are the top-level tests of a test file's source that do not begin by running in parallel, among those
// whose body holds every marker given (all tests when none is). A test that changes process-wide state, or opens with
// the serial mark and its reason, stays serial and is not among them.
func SerialTests(source string, markers ...string) ([]TopLevelTest, error) {
	tests, err := topLevelTests(source)
	if err != nil {
		return nil, err
	}
	var serial []TopLevelTest
	for _, test := range tests {
		absent := func(marker string) bool { return !strings.Contains(test.body, marker) }
		present := func(marker string) bool { return strings.Contains(test.body, marker) }
		if slices.ContainsFunc(markers, absent) || slices.ContainsFunc(processGlobal, present) || test.parallel() ||
			strings.HasPrefix(strings.TrimSpace(test.body), SerialMark) {
			continue
		}
		serial = append(serial, test)
	}
	return serial, nil
}

// ParallelTests are the top-level tests of a test file's source that run in parallel: each calls t.Parallel() at its
// own level. The web UI lane runs them side by side, each in a process of its own (internal/landing laneTestRuns).
func ParallelTests(source string) ([]string, error) {
	tests, err := topLevelTests(source)
	if err != nil {
		return nil, err
	}
	var parallel []string
	for _, test := range tests {
		if test.parallel() {
			parallel = append(parallel, test.Name)
		}
	}
	return parallel, nil
}

// TopLevelTest is a top-level test of a test file's source: its name, the offset just past its body's opening brace,
// where a line of its own goes first (internal/landing parallelFirst), and its body's text.
type TopLevelTest struct {
	Name string
	Open int
	body string
}

// parallel says the test calls t.Parallel() at its own level, though not on its first line: one that first serves a
// child process it starts itself (TestAReplayKeyNamesTheCodeThatComputesIt) goes parallel only after, and the rewrite
// that read it as serial gave it a second call, which panics.
func (test TopLevelTest) parallel() bool {
	return strings.HasPrefix(strings.TrimSpace(test.body), "t.Parallel()") || strings.Contains("\n"+test.body+"\n", "\n\tt.Parallel()\n")
}

// topLevelTests are the top-level tests a test file's source declares, read from its syntax: a function a string of the
// file spells out is none of them. Read as text, the gate's parallel rewrite had given each test of a rule's fixture, a
// raw string, a t.Parallel() of its own, moving every line the fixture pinned (measurements-leave-tests, 2026-12-09).
func topLevelTests(source string) ([]TopLevelTest, error) {
	files := token.NewFileSet()
	file, err := parser.ParseFile(files, "", source, parser.SkipObjectResolution)
	if err != nil {
		return nil, err
	}
	var tests []TopLevelTest
	for _, declaration := range file.Decls {
		function, isFunction := declaration.(*ast.FuncDecl)
		if !isFunction || function.Recv != nil || function.Body == nil || !strings.HasPrefix(function.Name.Name, "Test") || !takesTestingT(function) {
			continue
		}
		open, close := files.Position(function.Body.Lbrace).Offset+1, files.Position(function.Body.Rbrace).Offset
		tests = append(tests, TopLevelTest{Name: function.Name.Name, Open: open, body: source[open:close]})
	}
	return tests, nil
}

// takesTestingT says the function takes t *testing.T alone, as a test does.
func takesTestingT(function *ast.FuncDecl) bool {
	parameters := function.Type.Params.List
	if len(parameters) != 1 || len(parameters[0].Names) != 1 || parameters[0].Names[0].Name != "t" {
		return false
	}
	pointer, isPointer := parameters[0].Type.(*ast.StarExpr)
	if !isPointer {
		return false
	}
	selector, isSelector := pointer.X.(*ast.SelectorExpr)
	return isSelector && isNamed(selector.X, "testing") && selector.Sel.Name == "T"
}
