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
	{Directory: "cmd/validate", Bound: []string{"verification_workflow_test.go", "parity_vqa_recipe_verify_windows_test.go"}},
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
	for _, function := range strings.Split(source, "\nfunc ")[1:] {
		header, body, found := strings.Cut(function, "\n")
		if !found || !strings.HasPrefix(header, "Test") || !strings.HasSuffix(header, "(t *testing.T) {") {
			continue
		}
		body, _, _ = strings.Cut(body, "\n}\n")
		first := strings.TrimSpace(body)
		absent := func(marker string) bool { return !strings.Contains(body, marker) }
		present := func(marker string) bool { return strings.Contains(body, marker) }
		if slices.ContainsFunc(markers, absent) || slices.ContainsFunc(processGlobal, present) ||
			strings.HasPrefix(first, "t.Parallel()") || strings.HasPrefix(first, SerialMark) {
			continue
		}
		name, _, _ := strings.Cut(header, "(")
		serial = append(serial, name)
	}
	return serial
}
