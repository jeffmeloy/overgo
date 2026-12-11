package repoanalysis

import (
	"cmp"
	"fmt"
	"go/ast"
	"go/token"
	"maps"
	"path"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// statisticsImport is the package of the repository's statistical tests (the exact paired test, the grouped sign
// test, the binomial tail): a value one of its functions returns is a statistical reading.
const statisticsImport = "overgo/internal/tensorstats"

// measuredClock are the time package's functions that measure a duration.
var measuredClock = []string{"Since", "Until"}

// stopwatchImport is the package whose stopwatch measures a wall (processmeasure.NewStopwatch, read by its Elapsed),
// and workflowClockImport the package that times a workflow's sections (internal/workflowclock): a value either gives
// is a measured duration.
const (
	stopwatchImport     = "overgo/internal/processmeasure"
	workflowClockImport = "overgo/internal/workflowclock"
)

// testFailures are the methods of a test's handle that fail it.
var testFailures = []string{"Error", "Errorf", "Fatal", "Fatalf", "Fail", "FailNow"}

// reading names what a value of a test was read from: a statistical test's result, a measured duration, or two
// measured durations set against each other (their ratio or difference).
type reading int

const (
	statistic reading = iota
	duration
	relative
	readings
)

// calibratedNumber is a check of a test that fails it on a calibrated number: a statistical reading set against a level
// the test chose, or one measured duration against another.
type calibratedNumber struct {
	file, function string
	line           int
	measured       string
}

// carriers names, for each name, the parts of its value that carry a reading: the whole value (wholeValue) or a field
// of it by the field's name. A wall and a peak a timed run returns together are told apart by field.
type carriers map[string]map[string]bool

// wholeValue is the part that names a value as a whole.
const wholeValue = ""

// resultPart is the part that names the result in place index of a function of several results.
func resultPart(index int) string { return "#" + strconv.Itoa(index) }

// add records that part of name's value carries a reading, and says whether that is new.
func (held carriers) add(name, part string) bool {
	if name == "" || name == "_" || held[name][part] {
		return false
	}
	if held[name] == nil {
		held[name] = map[string]bool{}
	}
	held[name][part] = true
	return true
}

// size is how many parts of names carry a reading.
func (held carriers) size() int {
	total := 0
	for _, parts := range held {
		total += len(parts)
	}
	return total
}

// calibratedPackage is what one package's tests read, gathered over all its test files until nothing new is found: the
// parts of the results of its own functions, and the fields of its own types, that carry a reading, by reading; and
// the package's production levels, the constants and variables its non-test files declare.
type calibratedPackage struct {
	functions, types [readings]carriers
	levels           map[string]bool
}

// calibratedFile is one test file of a package and the names it imports the statistics, time, stopwatch and workflow
// clock packages by.
type calibratedFile struct {
	file          gosyntax.File
	syntax        *ast.File
	statistics    string
	clock         string
	stopwatch     string
	workflowClock string
}

// calibratedNumbers finds every check in the snapshot's test files that fails a test on a calibrated number. A
// statistical reading is any value one of the statistics package's functions returns, and whatever is computed from
// it or assigned under a condition on it; a check against it is refused unless every comparison of it in the check is
// against a level the package's production code declares, where the test proves the code applies its own level to the
// inputs the test scripted (internal/scorecard's decline test against pairedTail). A test of the statistics package
// itself calls its functions unqualified and reads none. A measured duration is time.Since's or time.Until's, a
// processmeasure stopwatch's or the workflow clock's, and what is computed from it, returned with it, by a function of
// the package or a local closure (in its place among several results), or held in a field of a value with it; a check
// that orders two measured durations, or compares their ratio or difference, is refused. Two durations equal or not are an accounting, the
// parts of a wall summing to it, and a duration against a fixed budget is no ratio, left to the owner's answer to
// no-budget-tests (288778cdc).
func calibratedNumbers(snapshot gosyntax.Snapshot) ([]calibratedNumber, error) {
	packages, tests, err := readCalibrated(snapshot)
	if err != nil {
		return nil, err
	}
	var found []calibratedNumber
	for directory, files := range tests {
		held := packages[directory]
		for _, file := range files {
			for _, function := range fileFunctions(file.syntax) {
				scope := held.read(file, function)
				ast.Inspect(function.Body, func(node ast.Node) bool {
					check, isIf := node.(*ast.IfStmt)
					if !isIf || !failsTheTest(check) {
						return true
					}
					if measured := scope.calibrated(check.Cond); measured != "" {
						found = append(found, calibratedNumber{file: file.file.Path, function: function.Name.Name, line: file.file.Line(check.Pos()), measured: measured})
					}
					return true
				})
			}
		}
	}
	slices.SortFunc(found, func(left, right calibratedNumber) int {
		return strings.Compare(fmt.Sprintf("%s:%09d", left.file, left.line), fmt.Sprintf("%s:%09d", right.file, right.line))
	})
	return found, nil
}

// readCalibrated reads what every package of the snapshot's tests reads (calibratedPackage), each settled over all its
// test files until nothing new is found, and the test files of each package, by directory: what TestNoTestAssertsACalibratedNumber
// reads a test's readings by.
func readCalibrated(snapshot gosyntax.Snapshot) (map[string]*calibratedPackage, map[string][]calibratedFile, error) {
	packages := map[string]*calibratedPackage{}
	tests := map[string][]calibratedFile{}
	for _, file := range snapshot.Files {
		if strings.Contains(file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, nil, fmt.Errorf("calibrated numbers: parse %s: %w", file.Path, err)
		}
		directory := path.Dir(file.Path)
		held := packages[directory]
		if held == nil {
			held = &calibratedPackage{levels: map[string]bool{}}
			for at := range readings {
				held.functions[at], held.types[at] = carriers{}, carriers{}
			}
			packages[directory] = held
		}
		if !file.Test {
			for _, declaration := range syntax.Decls {
				if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && (general.Tok == token.CONST || general.Tok == token.VAR) {
					for _, spec := range general.Specs {
						for _, name := range spec.(*ast.ValueSpec).Names {
							held.levels[name.Name] = true
						}
					}
				}
			}
			continue
		}
		tests[directory] = append(tests[directory], calibratedFile{file: file, syntax: syntax,
			statistics: importedAs(syntax, statisticsImport), clock: importedAs(syntax, "time"),
			stopwatch: importedAs(syntax, stopwatchImport), workflowClock: importedAs(syntax, workflowClockImport)})
	}
	for directory, files := range tests {
		held := packages[directory]
		for before := -1; before != held.size(); {
			before = held.size()
			for _, file := range files {
				for _, function := range fileFunctions(file.syntax) {
					held.read(file, function)
				}
			}
		}
	}
	return packages, tests, nil
}

// fileFunctions are the functions a file declares with a body.
func fileFunctions(syntax *ast.File) []*ast.FuncDecl {
	var functions []*ast.FuncDecl
	for _, declaration := range syntax.Decls {
		if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Body != nil {
			functions = append(functions, function)
		}
	}
	return functions
}

// importedAs is the name a file imports the package at importPath by, empty where it does not import it.
func importedAs(syntax *ast.File, importPath string) string {
	for name, imported := range importNames(syntax) {
		if imported == importPath {
			return name
		}
	}
	return ""
}

// importNames names each package a file imports by the name the file calls it.
func importNames(syntax *ast.File) map[string]string {
	names := map[string]string{}
	for _, spec := range syntax.Imports {
		imported, err := strconv.Unquote(spec.Path.Value)
		if err != nil {
			continue
		}
		name := path.Base(imported)
		if spec.Name != nil {
			name = spec.Name.Name
		}
		names[name] = imported
	}
	return names
}

// size is how many parts of the package's functions and types carry a reading, which grows until every test file is
// read.
func (held *calibratedPackage) size() int {
	total := 0
	for at := range readings {
		total += held.functions[at].size() + held.types[at].size()
	}
	return total
}

// calibratedScope is what one function of a test file reads: the parts of its local names' values that carry a
// reading, by reading, within the package's; and the parts of what each of its local closures returns that carry one,
// by the name the closure is assigned to (named).
type calibratedScope struct {
	held     *calibratedPackage
	file     calibratedFile
	locals   [readings]carriers
	closures [readings]carriers
	named    map[*ast.FuncLit]string
	closure  map[string]bool
}

// closureNames names each closure a function assigns to a local name, by that name.
func closureNames(body *ast.BlockStmt) map[*ast.FuncLit]string {
	named := map[*ast.FuncLit]string{}
	name := func(targets []*ast.Ident, values []ast.Expr) {
		if len(targets) != len(values) {
			return
		}
		for index, value := range values {
			if closure, isClosure := ast.Unparen(value).(*ast.FuncLit); isClosure {
				named[closure] = targets[index].Name
			}
		}
	}
	ast.Inspect(body, func(node ast.Node) bool {
		switch statement := node.(type) {
		case *ast.AssignStmt:
			var targets []*ast.Ident
			for _, target := range statement.Lhs {
				if local, isIdent := target.(*ast.Ident); isIdent {
					targets = append(targets, local)
				}
			}
			if len(targets) == len(statement.Lhs) {
				name(targets, statement.Rhs)
			}
		case *ast.ValueSpec:
			name(statement.Names, statement.Values)
		}
		return true
	})
	return named
}

// returned are the parts of what a call of name returns that carry a reading of the kind given: a local closure's, by
// the name it is assigned to, or else the package's function's of that name.
func (scope *calibratedScope) returned(name string, kind reading) map[string]bool {
	if scope.closure[name] {
		return scope.closures[kind][name]
	}
	return scope.held.functions[kind][name]
}

// read follows the readings through one function, its closures among it, until its names carry nothing new, adding
// to the package the parts of the function's result that carry a reading and the fields of the package's own types a
// value is built with one in. A closure's return is the closure's, not the function's: what a closure assigned to a
// local name returns is what a call of that name gives (SQA-753: a sampling closure's wall, set against another's, had
// read as nothing measured); a name declared of a type whose fields carry a reading carries them.
func (held *calibratedPackage) read(file calibratedFile, function *ast.FuncDecl) *calibratedScope {
	scope := &calibratedScope{held: held, file: file, named: closureNames(function.Body), closure: map[string]bool{}}
	for _, name := range scope.named {
		scope.closure[name] = true
	}
	for at := range readings {
		scope.locals[at], scope.closures[at] = carriers{}, carriers{}
	}
	for changed := true; changed; {
		changed = false
		// carry records the parts of values that flow into targets, by reading, every target taking the whole of a
		// reading its statement is governed by.
		carry := func(targets, values []ast.Expr, governed [readings]bool) {
			for at := range readings {
				for index, target := range targets {
					var parts map[string]bool
					switch {
					case len(values) == len(targets):
						parts = scope.parts(values[index], reading(at))
					case len(values) == 1:
						parts = scope.parts(values[0], reading(at))
						// A call of several results gives each target the result in its place.
						if _, isCall := ast.Unparen(values[0]).(*ast.CallExpr); isCall && !parts[wholeValue] {
							parts = map[string]bool{}
							if scope.parts(values[0], reading(at))[resultPart(index)] {
								parts[wholeValue] = true
							}
						}
					}
					if governed[at] {
						parts = map[string]bool{wholeValue: true}
					}
					for part := range parts {
						changed = scope.into(target, part, reading(at)) || changed
					}
				}
			}
		}
		// walk reads node inside the closure named, "" being the function's own body and "_" a closure no name holds.
		var walk func(node ast.Node, governed [readings]bool, closure string)
		walk = func(node ast.Node, governed [readings]bool, closure string) {
			ast.Inspect(node, func(inner ast.Node) bool {
				switch statement := inner.(type) {
				case *ast.FuncLit:
					walk(statement.Body, governed, cmp.Or(scope.named[statement], "_"))
					return false
				case *ast.AssignStmt:
					carry(statement.Lhs, statement.Rhs, governed)
				case *ast.ValueSpec:
					targets := make([]ast.Expr, len(statement.Names))
					for index, name := range statement.Names {
						targets[index] = name
						if declared, isIdent := statement.Type.(*ast.Ident); isIdent {
							for at := range readings {
								for part := range held.types[at][declared.Name] {
									changed = scope.locals[at].add(name.Name, part) || changed
								}
							}
						}
					}
					carry(targets, statement.Values, governed)
				case *ast.RangeStmt:
					if statement.Value != nil {
						for at := range readings {
							if scope.parts(statement.X, reading(at))[wholeValue] || governed[at] {
								changed = scope.into(statement.Value, wholeValue, reading(at)) || changed
							}
						}
					}
				case *ast.CompositeLit:
					// A type of the package's own a value is built of with a reading in a field carries it there,
					// wherever a value of it is declared: a timed arm a child process writes and its parent reads.
					if local, isLocal := statement.Type.(*ast.Ident); isLocal {
						for _, element := range statement.Elts {
							pair, isPair := element.(*ast.KeyValueExpr)
							key, isKey := ast.Expr(nil), false
							if isPair {
								key, isKey = pair.Key.(*ast.Ident)
							}
							for at := range readings {
								if isKey && len(scope.parts(pair.Value, reading(at))) > 0 {
									changed = held.types[at].add(local.Name, key.(*ast.Ident).Name) || changed
								}
							}
						}
					}
				case *ast.ReturnStmt:
					for at := range readings {
						for index, result := range statement.Results {
							parts := scope.parts(result, reading(at))
							// Of several results each carries by its place: a closure's bytes copied beside its wall.
							if len(statement.Results) > 1 && len(parts) > 0 {
								parts = map[string]bool{resultPart(index): true}
							}
							for part := range parts {
								switch {
								case closure == "" && function.Recv == nil:
									changed = held.functions[at].add(function.Name.Name, part) || changed
								case closure != "":
									changed = scope.closures[at].add(closure, part) || changed
								}
							}
						}
					}
				case *ast.IfStmt:
					// What is assigned under a condition on a statistic carries it: the level a test picks by a tail is
					// the tail's reading.
					if statement.Init != nil {
						walk(statement.Init, governed, closure)
					}
					inner := governed
					inner[statistic] = inner[statistic] || scope.carries(statement.Cond, statistic)
					walk(statement.Body, inner, closure)
					if statement.Else != nil {
						walk(statement.Else, inner, closure)
					}
					return false
				case *ast.CaseClause:
					inner := governed
					for _, expression := range statement.List {
						inner[statistic] = inner[statistic] || scope.carries(expression, statistic)
					}
					for _, body := range statement.Body {
						walk(body, inner, closure)
					}
					return false
				}
				return true
			})
		}
		walk(function.Body, [readings]bool{}, "")
	}
	return scope
}

// into records that part of a value carries a reading in the target it is assigned to: the name, the field of it
// written, or, through an index or a dereference, the whole of what the name holds. It says whether that is new.
func (scope *calibratedScope) into(target ast.Expr, part string, kind reading) bool {
	switch written := ast.Unparen(target).(type) {
	case *ast.Ident:
		return scope.locals[kind].add(written.Name, part)
	case *ast.SelectorExpr:
		if root, isIdent := ast.Unparen(written.X).(*ast.Ident); isIdent {
			return scope.locals[kind].add(root.Name, written.Sel.Name)
		}
		return scope.into(written.X, wholeValue, kind)
	case *ast.IndexExpr:
		return scope.into(written.X, wholeValue, kind)
	case *ast.StarExpr:
		return scope.into(written.X, wholeValue, kind)
	}
	return false
}

// parts are the parts of an expression's value that carry a reading of the kind given: those a name holds, the keyed
// fields of a value built of the package's own type with one, those a function of the package returns, or the whole of
// any other value that carries one.
func (scope *calibratedScope) parts(expression ast.Expr, kind reading) map[string]bool {
	switch value := ast.Unparen(expression).(type) {
	case *ast.Ident:
		return scope.locals[kind][value.Name]
	case *ast.CompositeLit:
		if _, isLocal := value.Type.(*ast.Ident); isLocal {
			parts := map[string]bool{}
			for _, element := range value.Elts {
				if pair, isPair := element.(*ast.KeyValueExpr); isPair {
					if key, isKey := pair.Key.(*ast.Ident); isKey && len(scope.parts(pair.Value, kind)) > 0 {
						parts[key.Name] = true
					}
				}
			}
			return parts
		}
	case *ast.CallExpr:
		if called, isIdent := value.Fun.(*ast.Ident); isIdent && len(scope.returned(called.Name, kind)) > 0 && !scope.makes(value, kind) {
			parts := maps.Clone(scope.returned(called.Name, kind))
			if slices.ContainsFunc(value.Args, func(argument ast.Expr) bool { return scope.carries(argument, kind) }) {
				parts[wholeValue] = true
			}
			return parts
		}
	}
	if scope.carries(expression, kind) {
		return map[string]bool{wholeValue: true}
	}
	return nil
}

// carries is whether an expression's value, as a whole, carries a reading of the kind given: a call that makes one or
// is computed from one, a name or field that holds one, or, for a relative reading, two measured durations divided or
// subtracted. A closure's body is its own.
func (scope *calibratedScope) carries(expression ast.Expr, kind reading) bool {
	switch value := ast.Unparen(expression).(type) {
	case *ast.Ident:
		return scope.locals[kind][value.Name][wholeValue]
	case *ast.SelectorExpr:
		// A field carries where the value it is read from carries it, as a whole or by that field.
		switch holder := ast.Unparen(value.X).(type) {
		case *ast.Ident:
			return scope.locals[kind][holder.Name][wholeValue] || scope.locals[kind][holder.Name][value.Sel.Name]
		case *ast.CallExpr:
			parts := scope.parts(holder, kind)
			return parts[wholeValue] || parts[value.Sel.Name]
		}
		return scope.carries(value.X, kind)
	case *ast.CallExpr:
		if scope.makes(value, kind) {
			return true
		}
		// A function a call gives is called with what it was given: testcheck.Must(clock.Elapsed())(t) is the wall.
		if given, isCall := ast.Unparen(value.Fun).(*ast.CallExpr); isCall && scope.carries(given, kind) {
			return true
		}
		if called, isIdent := value.Fun.(*ast.Ident); isIdent && scope.returned(called.Name, kind)[wholeValue] {
			return true
		}
		// A method's name is no field: its receiver and arguments are read, and a receiver a part of which carries a
		// reading gives it to what the method computes (a sampling's step, the median between its completed steps).
		if selector, isSelector := value.Fun.(*ast.SelectorExpr); isSelector && (scope.carries(selector.X, kind) || len(scope.parts(selector.X, kind)) > 0) {
			return true
		}
		return slices.ContainsFunc(value.Args, func(argument ast.Expr) bool { return scope.carries(argument, kind) })
	case *ast.BinaryExpr:
		if kind == relative && (value.Op == token.QUO || value.Op == token.SUB) && scope.carries(value.X, duration) && scope.carries(value.Y, duration) {
			return true
		}
		return scope.carries(value.X, kind) || scope.carries(value.Y, kind)
	case *ast.UnaryExpr:
		return scope.carries(value.X, kind)
	case *ast.StarExpr:
		return scope.carries(value.X, kind)
	case *ast.IndexExpr:
		return scope.carries(value.X, kind)
	case *ast.SliceExpr:
		return scope.carries(value.X, kind)
	case *ast.TypeAssertExpr:
		return scope.carries(value.X, kind)
	case *ast.CompositeLit:
		return slices.ContainsFunc(value.Elts, func(element ast.Expr) bool { return scope.carries(element, kind) })
	case *ast.KeyValueExpr:
		return scope.carries(value.Value, kind)
	}
	return false
}

// makes is whether a call makes a reading of the kind given: a statistics function's or a measured duration, time's
// (measuredClock), a stopwatch, whose Elapsed is one, or the workflow clock's.
func (scope *calibratedScope) makes(call *ast.CallExpr, kind reading) bool {
	function, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector {
		return false
	}
	owner, isIdent := function.X.(*ast.Ident)
	switch {
	case !isIdent:
		return false
	case kind == statistic:
		return scope.file.statistics != "" && owner.Name == scope.file.statistics
	case kind == duration:
		return scope.file.clock != "" && owner.Name == scope.file.clock && slices.Contains(measuredClock, function.Sel.Name) ||
			scope.file.stopwatch != "" && owner.Name == scope.file.stopwatch && function.Sel.Name == "NewStopwatch" ||
			scope.file.workflowClock != "" && owner.Name == scope.file.workflowClock
	}
	return false
}

// calibrated says what a check's condition sets against a level, empty where it is no calibrated number: a statistic
// compared with anything but a level the package's production code declares, or held as a bare condition; or two
// measured durations ordered, or their ratio or difference compared with anything.
func (scope *calibratedScope) calibrated(condition ast.Expr) string {
	measured := ""
	bare := scope.carries(condition, statistic)
	ast.Inspect(condition, func(node ast.Node) bool {
		comparison, isBinary := node.(*ast.BinaryExpr)
		if !isBinary || measured != "" {
			return measured == ""
		}
		switch comparison.Op {
		case token.LSS, token.LEQ, token.GTR, token.GEQ, token.EQL, token.NEQ:
		default:
			return true
		}
		for _, sides := range [][2]ast.Expr{{comparison.X, comparison.Y}, {comparison.Y, comparison.X}} {
			if scope.carries(sides[0], statistic) {
				bare = false
				if !scope.productionLevel(sides[1]) {
					measured = "a statistical reading against a level the test chose"
				}
			}
		}
		// Durations equal or unequal are an accounting, the parts of a wall summing to it; a speed is an order.
		ordered := comparison.Op != token.EQL && comparison.Op != token.NEQ
		switch {
		case measured != "" || !ordered:
		case scope.carries(comparison.X, duration) && scope.carries(comparison.Y, duration):
			measured = "one measured duration against another"
		case scope.carries(comparison.X, relative) || scope.carries(comparison.Y, relative):
			measured = "a ratio or difference of measured durations"
		}
		return measured == ""
	})
	if measured == "" && bare {
		measured = "a condition read from a statistical reading"
	}
	return measured
}

// productionLevel is whether an expression is a level the package's production code declares, by its name.
func (scope *calibratedScope) productionLevel(expression ast.Expr) bool {
	name, isIdent := ast.Unparen(expression).(*ast.Ident)
	return isIdent && scope.held.levels[name.Name]
}

// failsTheTest is whether a check's body, outside any closure, calls a method that fails a test.
func failsTheTest(check *ast.IfStmt) bool {
	fails := false
	ast.Inspect(check.Body, func(node ast.Node) bool {
		if _, isClosure := node.(*ast.FuncLit); isClosure || fails {
			return false
		}
		if call, isCall := node.(*ast.CallExpr); isCall {
			if selector, isSelector := call.Fun.(*ast.SelectorExpr); isSelector && slices.Contains(testFailures, selector.Sel.Name) {
				fails = true
			}
		}
		return !fails
	})
	return fails
}

// TestNoTestAssertsACalibratedNumber holds the rule that a test proves a contract on code, and a number about a model
// is a measurement: a test whose pass or fail compares a statistical reading against a level it chose (a tail
// probability, a rank correlation, a share of wins), or one measured duration against another, fails on the model's
// number, which moves with the model, its data and the machine, and is asked again whenever a change reaches the test.
// Such a reading belongs on the scorecard, a cell measured when the code it ran, its data or the machine changes and a
// decline judged against its own earlier readings by their noise (cmd/evaluate -build-judge-calibration, a judge's
// held-out cells; internal/latentvideo's upscale reading, read by cmd/evaluate -read-upscale-levels). Its fixture pins
// the syntax: a tail against a level the test declares, a tail that picks a value the test then checks, and two timed
// arms set against each other, and walls a local closure returns, a stopwatch read or the workflow clock gave set
// against each other (SQA-753: two MOSS speed tests had wrapped their samplings in closures the rule did not read
// through) are refused; a tail against a level the package's production code declares, which proves
// the code applies its own level, a duration against a fixed budget, the owner's no-budget-tests, and durations that
// must add up, an accounting, are not.
func TestNoTestAssertsACalibratedNumber(t *testing.T) {
	t.Parallel()
	fixtures := map[string]string{
		"p/levels.go": "package p\n\nconst ownLevel = 0.05\n",
		"p/p_test.go": `package p

import (
	"time"

	"overgo/internal/processmeasure"
	"overgo/internal/tensorstats"
	"overgo/internal/workflowclock"
)

const testLevel = 0.05

func TestTail(t *testing.T) {
	tail := tensorstats.ExactPairedBinary(wins, losses, ties).Tail
	if tail > testLevel {
		t.Errorf("tail %g", tail)
	}
	if tail <= ownLevel && filed == 0 {
		t.Errorf("not filed")
	}
}

func TestPicked(t *testing.T) {
	best := ""
	for _, level := range levels {
		test := tensorstats.ExactPairedBinary(1, 0, 0)
		if test.Tail <= testLevel {
			best = level
		}
	}
	if best == "" {
		t.Fatal("none")
	}
}

func timed(run func()) arm {
	started := time.Now()
	run()
	return arm{Seconds: time.Since(started).Seconds()}
}

func TestArms(t *testing.T) {
	alone, beside := timed(nil), timed(nil)
	if beside.Seconds > 1.5*alone.Seconds {
		t.Errorf("slower")
	}
	ratio := beside.Seconds / alone.Seconds
	if ratio > 2 {
		t.Errorf("slower")
	}
	if wall := time.Since(begun); wall > budget {
		t.Errorf("over budget")
	}
	if beside.Seconds != alone.Seconds+parts.Seconds {
		t.Errorf("unaccounted")
	}
}

func TestSampled(t *testing.T) {
	sample := func(steps int) drawn {
		clock := processmeasure.NewStopwatch()
		run(steps)
		return drawn{wall: time.Duration(testcheck.Must(clock.Elapsed())(t)), latent: latent()}
	}
	native := (sample(6).wall - sample(2).wall) / 4
	registers := (sample(6).wall - sample(2).wall) / 4
	if saved := native - registers; float64(saved) < 0.22*float64(native) {
		t.Errorf("saved too little")
	}
	two, six := sample(2), sample(6)
	if six.step() > two.step() {
		t.Errorf("slower")
	}
	if len(six.latent) != len(two.latent) {
		t.Errorf("unequal")
	}
	copied := func() (uint64, time.Duration) {
		started := time.Now()
		return placed(), time.Since(started)
	}
	moved, movedWall := copied()
	again, againWall := copied()
	if again*4 >= moved {
		t.Errorf("copied")
	}
	if againWall > movedWall {
		t.Errorf("slower")
	}
	timing, _, _ := workflowclock.MeasureAndAppend(sections)
	if timing.Runs[0].Milliseconds > timing.Runs[1].Milliseconds {
		t.Errorf("pass-1 slower")
	}
}
`,
	}
	snapshot := testcheck.Must(gosyntax.Snapshot{}.Overlay(func() map[string][]byte {
		contents := map[string][]byte{}
		for name, source := range fixtures {
			contents[name] = []byte(source)
		}
		return contents
	}()))(t)
	var lines []int
	for _, number := range testcheck.Must(calibratedNumbers(snapshot))(t) {
		lines = append(lines, number.line)
	}
	if want := []int{15, 31, 44, 48, 67, 71, 86, 90}; !slices.Equal(lines, want) {
		t.Fatalf("the fixture's calibrated numbers stand at lines %v, want %v: the tail against the test's level, the level a tail picked, the two timed arms by comparison and by ratio, "+
			"the walls a local closure returns, by difference, by a method of what it returns and by its place among several results (not the bytes beside them), "+
			"and the workflow clock's passes against each other", lines, want)
	}
	var refused []string
	for _, number := range testcheck.Must(calibratedNumbers(testcheck.Must(liveTree())(t)))(t) {
		refused = append(refused, fmt.Sprintf("%s:%d (%s) fails on %s", number.file, number.line, number.function, number.measured))
	}
	if len(refused) != 0 {
		t.Fatalf("tests fail on a calibrated number, a measurement of a model; make each a scorecard cell or a record its production reads (cmd/evaluate -build-judge-calibration, -read-upscale-levels), and keep in the test the contract the code holds:\n%s", strings.Join(refused, "\n"))
	}
}
