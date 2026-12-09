package repoanalysis

import (
	"go/ast"
	"go/token"
	"slices"
	"strings"
)

// ThreeLineChecks are the checks of a test file that say in three lines what testcheck.NoError says in one: an if
// whose condition is err != nil, with no else and no else-if before it, and whose body is t.Fatal(err), tb's or b's,
// bare or after an init that assigns err from one call. The module's tests are held to a count of them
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
			if !isAssign || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 || !isNamed(assign.Lhs[0], "err") {
				return true
			}
			if _, isCall := assign.Rhs[0].(*ast.CallExpr); !isCall {
				return true
			}
		}
		if FatalReceiver(statement) != "" {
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
// one, so each serial test adds its whole time to the suite's wall (internal/testutil TestSuitesRunInParallel).
type ParallelSuite struct {
	// Directory is the suite's, from the repository's root.
	Directory string
	// Markers, where any are given, are what a test's body holds for the suite to hold it; a suite with none holds
	// every test.
	Markers []string
	// Bound names test files an accepted proof pins by name or bytes, which keep their bytes.
	Bound []string
}

// ParallelSuites are the suites every control-plane commit pays for.
var ParallelSuites = []ParallelSuite{
	{Directory: "internal/plan"},
	{Directory: "cmd/plan"},
	{Directory: "internal/evaluation"},
	{Directory: "internal/overgodb"},
	{Directory: "internal/repoanalysis"},
	{Directory: "internal/server"},
	{Directory: "cmd/validate", Bound: []string{"verification_workflow_test.go"}},
	// The slowest host suites of the gate's test stage, serial until SQA-709: trainingworkflow 133-187 s.
	{Directory: "internal/trainingworkflow"},
	{Directory: "internal/loratrain"},
}

// processGlobal marks a test body that changes state the whole test process shares, which Go allows only in a serial
// test.
var processGlobal = []string{"Setenv", "Chdir", "os.Stdout =", "os.Stderr =", "flag.CommandLine =", "os.Args ="}

// SerialMark opens a test that stays serial for a reason the body does not show, such as a helper that sets the
// process environment.
const SerialMark = "// Serial:"

// SerialTests are the top-level tests of a test file's source that do not begin by running in parallel, among those
// whose body holds every marker given (all tests when none is). A test that changes process-wide state, or opens with
// the serial mark and its reason, stays serial and is not among them. The source is read as text, so no suite takes on
// a Go parser to be checked.
func SerialTests(source string, markers ...string) []string {
	var serial []string
	for _, test := range topLevelTests(source) {
		absent := func(marker string) bool { return !strings.Contains(test.body, marker) }
		present := func(marker string) bool { return strings.Contains(test.body, marker) }
		if slices.ContainsFunc(markers, absent) || slices.ContainsFunc(processGlobal, present) || test.parallel() ||
			strings.HasPrefix(strings.TrimSpace(test.body), SerialMark) {
			continue
		}
		serial = append(serial, test.name)
	}
	return serial
}

// ParallelTests are the top-level tests of a test file's source that run in parallel: each calls t.Parallel() at its
// own level. The web UI lane runs them side by side, each in a process of its own (internal/landing laneTestRuns).
func ParallelTests(source string) []string {
	var parallel []string
	for _, test := range topLevelTests(source) {
		if test.parallel() {
			parallel = append(parallel, test.name)
		}
	}
	return parallel
}

// topLevelTest is a top-level test of a test file's source, by its name and the body's text.
type topLevelTest struct{ name, body string }

// parallel says the test calls t.Parallel() at its own level, though not on its first line: one that first serves a
// child process it starts itself (TestAReplayKeyNamesTheCodeThatComputesIt) goes parallel only after, and the rewrite
// that read it as serial gave it a second call, which panics.
func (test topLevelTest) parallel() bool {
	return strings.HasPrefix(strings.TrimSpace(test.body), "t.Parallel()") || strings.Contains("\n"+test.body+"\n", "\n\tt.Parallel()\n")
}

// topLevelTests are the top-level tests a test file's source declares. The source is read as text, so no suite takes on
// a Go parser to be checked.
func topLevelTests(source string) []topLevelTest {
	var tests []topLevelTest
	for _, function := range strings.Split(source, "\nfunc ")[1:] {
		header, body, found := strings.Cut(function, "\n")
		if !found || !strings.HasPrefix(header, "Test") || !strings.HasSuffix(header, "(t *testing.T) {") {
			continue
		}
		body, _, _ = strings.Cut(body, "\n}\n")
		name, _, _ := strings.Cut(header, "(")
		tests = append(tests, topLevelTest{name: name, body: body})
	}
	return tests
}
