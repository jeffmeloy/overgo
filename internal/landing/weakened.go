package landing

import (
	"bytes"
	"cmp"
	"context"
	"fmt"
	"go/ast"
	"go/build"
	"go/constant"
	"go/scanner"
	"go/token"
	"io"
	"maps"
	"path"
	"slices"
	"strings"

	"overgo/internal/gosyntax"
	"overgo/internal/plan"
)

// weakensACheck opens each refusal of a check a change weakens, the phrase the rules stage's refusal is classed by
// (stageRules).
const weakensACheck = "weakens a check"

// weakenedChecks names each check of a test the trunk holds that the change weakens (checks-the-agent-cannot-weaken):
// a number its check holds a result to, altered by hand; a skip it gains that the evidence cannot classify; and a test
// file that built where a lane runs it and builds nowhere a lane runs after the change. On 2026-12-05 two failing
// outputs were passed by raising their bounds by hand (relative L2 5e-4, MAE 3.5), reversed only because the owner
// noticed. A test the change adds, or one it removes, weakens none. base holds each changed file as the trunk held it,
// origin naming the trunk's path of a file the change renamed. A lane runs where the run under ctx has its lanes
// (laneBuildContexts).
func weakenedChecks(ctx context.Context, base, candidate gosyntax.Snapshot, origin map[string]string) ([]string, error) {
	// A file the change leaves as it was holds the same declarations on both sides and alters none of them.
	held := map[string]string{}
	for _, file := range base.Files {
		held[file.Path] = file.ContentID
	}
	unchanged := map[string]bool{}
	for _, file := range candidate.Files {
		unchanged[file.Path] = held[file.Path] == file.ContentID && origin[file.Path] == ""
	}
	before, err := checkDeclarations(base, unchanged)
	if err != nil {
		return nil, err
	}
	after, err := checkDeclarations(candidate, unchanged)
	if err != nil {
		return nil, err
	}
	var weakened []string
	for _, key := range slices.Sorted(maps.Keys(after)) {
		held, found := before[key]
		if !found {
			continue
		}
		now := after[key]
		weakened = append(weakened, alteredNumbers(held, now)...)
		weakened = append(weakened, addedSkips(held, now)...)
	}
	excluded, err := excludedTestFiles(ctx, base, candidate, origin)
	return append(weakened, excluded...), err
}

// checkNumber is a number a statement writes, as written and as its exact value, and whether a check holds a result
// to it (unit).
type checkNumber struct {
	written, value string
	check          bool
}

// testUnit is one statement of a test file's declaration as a check reads it: its tokens with every number blanked
// and every statement nested in it left out (shape), its numbers in the order the shape blanks them, and its line.
type testUnit struct {
	shape   string
	numbers []checkNumber
	line    int
}

// checkDeclaration is a top-level declaration of a package's test files: the file holding it, what it is called, its
// statements that hold a check number, and its skips the evidence cannot classify.
type checkDeclaration struct {
	file, name   string
	units, skips []testUnit
}

// checkDeclarations reads each top-level declaration of the snapshot's test files outside testdata, but for the files
// unchanged names, keyed by its package's directory and name and its own name, a method's by its receiver's type; every
// test file of a package gives the names its comparisons bound (boundNames).
func checkDeclarations(snapshot gosyntax.Snapshot, unchanged map[string]bool) (map[string]*checkDeclaration, error) {
	type testFile struct {
		file   gosyntax.File
		syntax *ast.File
		pkg    string
	}
	var files []testFile
	bounds, mutated := map[string]map[string]bool{}, map[string]map[string]bool{}
	for _, file := range snapshot.Files {
		if !strings.HasSuffix(file.Path, "_test.go") || strings.Contains("/"+file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, fmt.Errorf("read the checks of %s: %w", file.Path, err)
		}
		pkg := path.Dir(file.Path) + " " + syntax.Name.Name
		if bounds[pkg] == nil {
			bounds[pkg], mutated[pkg] = map[string]bool{}, map[string]bool{}
		}
		boundNames(syntax, bounds[pkg], mutated[pkg])
		files = append(files, testFile{file: file, syntax: syntax, pkg: pkg})
	}
	for pkg, names := range mutated {
		for name := range names {
			delete(bounds[pkg], name)
		}
	}
	declarations := map[string]*checkDeclaration{}
	for _, held := range files {
		if unchanged[held.file.Path] {
			continue
		}
		reader := checkReader{file: held.file, syntax: held.syntax, bounds: bounds[held.pkg]}
		for _, declaration := range held.syntax.Decls {
			for name, units := range reader.declaration(declaration) {
				key := held.pkg + " " + name
				read := declarations[key]
				if read == nil {
					read = &checkDeclaration{file: held.file.Path, name: name}
					declarations[key] = read
				}
				read.units = append(read.units, units.units...)
				read.skips = append(read.skips, units.skips...)
			}
		}
	}
	return declarations, nil
}

// boundNames adds to compared every identifier an ordered comparison of syntax reads outside a loop's header, and to
// mutated every one syntax assigns after its declaration, steps or lends by address: a name compared and never mutated
// may hold a tolerance, a floor or a threshold, whose integer value is a check number where numbers alone write it
// (literal), where a mutated one is a counter or a measured value.
func boundNames(syntax *ast.File, compared, mutated map[string]bool) {
	mark := func(names map[string]bool, expressions ...ast.Expr) {
		for _, expression := range expressions {
			if identifier, isIdent := ast.Unparen(expression).(*ast.Ident); isIdent {
				names[identifier.Name] = true
			}
		}
	}
	outsideLoopHeaders(syntax, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.BinaryExpr:
			if ordered(typed.Op) {
				ast.Inspect(typed, func(inner ast.Node) bool {
					if identifier, isIdent := inner.(*ast.Ident); isIdent {
						compared[identifier.Name] = true
					}
					return true
				})
			}
		case *ast.AssignStmt:
			if typed.Tok != token.DEFINE {
				mark(mutated, typed.Lhs...)
			}
		case *ast.IncDecStmt:
			mark(mutated, typed.X)
		case *ast.UnaryExpr:
			if typed.Op == token.AND {
				mark(mutated, typed.X)
			}
		}
		return true
	})
}

// outsideLoopHeaders calls visit for root and each node under it, in source order, but those of a for statement's
// header, which bounds the loop rather than a result; visit's answer says whether to go under the node.
func outsideLoopHeaders(root ast.Node, visit func(ast.Node) bool) {
	ast.Inspect(root, func(node ast.Node) bool {
		if loop, isLoop := node.(*ast.ForStmt); isLoop {
			outsideLoopHeaders(loop.Body, visit)
			return false
		}
		return visit(node)
	})
}

// ordered says op orders its operands, as a bound does.
func ordered(op token.Token) bool {
	return op == token.LSS || op == token.LEQ || op == token.GTR || op == token.GEQ
}

// checkReader reads the checks of one test file: its syntax, and the names its package's ordered comparisons read.
type checkReader struct {
	file   gosyntax.File
	syntax *ast.File
	bounds map[string]bool
}

// declaration reads a top-level declaration by each name it declares: a function's statements and skips, or a
// constant's or a variable's value.
func (reader checkReader) declaration(declaration ast.Decl) map[string]checkDeclaration {
	read := map[string]checkDeclaration{}
	switch typed := declaration.(type) {
	case *ast.FuncDecl:
		if typed.Body == nil {
			return read
		}
		var units, skips []testUnit
		outsideLoopHeaders(typed.Body, func(node ast.Node) bool {
			for _, part := range append(statementParts(node), tableRows(node)...) {
				units = append(units, reader.unit(part))
			}
			if call, isCall := node.(*ast.CallExpr); isCall && unclassifiedSkip(call) {
				skips = append(skips, reader.unit(call))
			}
			return true
		})
		read[strings.TrimPrefix(plan.FunctionKey("", typed), " ")] = checkDeclaration{units: units, skips: skips}
	case *ast.GenDecl:
		for _, spec := range typed.Specs {
			value, isValue := spec.(*ast.ValueSpec)
			if !isValue {
				continue
			}
			units := []testUnit{reader.unit(value)}
			ast.Inspect(value, func(node ast.Node) bool {
				for _, row := range tableRows(node) {
					units = append(units, reader.unit(row))
				}
				return true
			})
			read[value.Names[0].Name] = checkDeclaration{units: units}
		}
	}
	return read
}

// statementParts are the parts of node a check reads as one statement: a simple statement whole, an if's condition, a
// switch's tag, a case's expressions and what a range ranges over.
func statementParts(node ast.Node) []ast.Node {
	switch typed := node.(type) {
	case *ast.ExprStmt, *ast.AssignStmt, *ast.DeclStmt, *ast.ReturnStmt, *ast.IncDecStmt, *ast.SendStmt, *ast.GoStmt, *ast.DeferStmt:
		return []ast.Node{typed}
	case *ast.IfStmt:
		return []ast.Node{typed.Cond}
	case *ast.SwitchStmt:
		if typed.Tag != nil {
			return []ast.Node{typed.Tag}
		}
	case *ast.CaseClause:
		parts := make([]ast.Node, len(typed.List))
		for index, expression := range typed.List {
			parts[index] = expression
		}
		return parts
	case *ast.RangeStmt:
		return []ast.Node{typed.X}
	}
	return nil
}

// tableRows are the rows of node where it is a table: each of its elements that is itself a composite literal, a map's
// with its key, so a table of cases is read case by case.
func tableRows(node ast.Node) []ast.Node {
	table, isTable := node.(*ast.CompositeLit)
	if !isTable {
		return nil
	}
	var rows []ast.Node
	for _, element := range table.Elts {
		if pair, isPair := element.(*ast.KeyValueExpr); isPair {
			if _, isRow := pair.Value.(*ast.CompositeLit); isRow {
				rows = append(rows, pair)
			}
			continue
		}
		if _, isRow := element.(*ast.CompositeLit); isRow {
			rows = append(rows, element)
		}
	}
	return rows
}

// unit reads node as one statement: its shape, its numbers and its line. A check number is a float literal, which a
// test holds a result to as an expected value or a tolerance, or an integer literal an ordered comparison reads as its
// bound, directly or through a name it gives one; an integer a test compares for equality is a count or an identity the
// change's own behaviour states. A block within node, a function literal's body, and a table's row are statements of
// their own and are left out.
func (reader checkReader) unit(node ast.Node) testUnit {
	var nested [][2]int
	apart := map[ast.Node]bool{}
	bound := map[ast.Node]bool{}
	var numbers []checkNumber
	// A bound's integers are those an ordered comparison reads itself: an input a call or an index takes is none.
	markBound := func(expression ast.Node) {
		ast.Inspect(expression, func(inner ast.Node) bool {
			switch inner.(type) {
			case *ast.BlockStmt, *ast.CallExpr, *ast.IndexExpr:
				return false
			}
			bound[inner] = true
			return true
		})
	}
	ast.Inspect(node, func(inner ast.Node) bool {
		if _, isBlock := inner.(*ast.BlockStmt); isBlock || apart[inner] {
			nested = append(nested, [2]int{reader.offset(inner.Pos()), reader.offset(inner.End())})
			return false
		}
		for _, row := range tableRows(inner) {
			apart[row] = true
		}
		switch typed := inner.(type) {
		case *ast.BinaryExpr:
			if ordered(typed.Op) {
				markBound(typed)
			}
		case *ast.AssignStmt:
			for index, name := range typed.Lhs {
				if identifier, isIdent := name.(*ast.Ident); isIdent && index < len(typed.Rhs) && reader.bounds[identifier.Name] && literal(typed.Rhs[index]) {
					markBound(typed.Rhs[index])
				}
			}
		case *ast.ValueSpec:
			for index, name := range typed.Names {
				if index < len(typed.Values) && reader.bounds[name.Name] && literal(typed.Values[index]) {
					markBound(typed.Values[index])
				}
			}
		case *ast.BasicLit:
			if typed.Kind == token.INT || typed.Kind == token.FLOAT || typed.Kind == token.IMAG {
				numbers = append(numbers, checkNumber{written: typed.Value, value: constant.MakeFromLiteral(typed.Value, typed.Kind, 0).ExactString(),
					check: typed.Kind == token.FLOAT || typed.Kind == token.INT && bound[typed]})
			}
		}
		return true
	})
	return testUnit{shape: reader.shape(node, nested), numbers: numbers, line: reader.file.Line(node.Pos())}
}

// literal says expression is written of numbers alone, as a bound a name holds is: literals, their signs and the
// arithmetic between them.
func literal(expression ast.Expr) bool {
	written := true
	ast.Inspect(expression, func(node ast.Node) bool {
		switch node.(type) {
		case nil, *ast.BasicLit, *ast.BinaryExpr, *ast.UnaryExpr, *ast.ParenExpr:
		default:
			written = false
		}
		return written
	})
	return written
}

// offset is where pos lies in the file's bytes.
func (reader checkReader) offset(pos token.Pos) int { return int(pos - reader.syntax.FileStart) }

// shape is node's tokens, comments and line breaks left out, every number blanked, each statement nested in it (a block
// or a table's row) one mark and a comma that closes a list dropped, so a statement reflowed or with an edited comment
// keeps its shape.
func (reader checkReader) shape(node ast.Node, nested [][2]int) string {
	start := reader.offset(node.Pos())
	source := reader.file.Data[start:reader.offset(node.End())]
	scanned := token.NewFileSet().AddFile("", 1, len(source))
	var tokens scanner.Scanner
	tokens.Init(scanned, source, nil, 0)
	var words []string
	// The nested statements lie apart from each other in source order, so one pass over them follows the tokens.
	next := 0
	for {
		pos, kind, literal := tokens.Scan()
		if kind == token.EOF {
			break
		}
		at := start + scanned.Offset(pos)
		for next < len(nested) && nested[next][1] <= at {
			next++
		}
		if next < len(nested) && nested[next][0] <= at {
			if nested[next][0] == at {
				words = append(words, "{nested}")
			}
			continue
		}
		switch {
		case kind == token.SEMICOLON && literal == "\n":
		case kind == token.INT || kind == token.FLOAT || kind == token.IMAG:
			words = append(words, "#")
		case (kind == token.RBRACE || kind == token.RPAREN || kind == token.RBRACK) && len(words) > 0 && words[len(words)-1] == ",":
			words[len(words)-1] = kind.String()
		default:
			words = append(words, cmp.Or(literal, kind.String()))
		}
	}
	return strings.Join(words, " ")
}

// alteredNumbers names each statement of a declaration the trunk holds whose shape the change keeps and whose check
// numbers it alters: an expected value, a tolerance or a floor typed anew, where only the tool's parity record or a
// derivation gives one. A number is compared where either side's statement holds a check number, so a float golden
// typed anew as an integer is one. A statement the change adds or removes alters none.
func alteredNumbers(held, now *checkDeclaration) []string {
	byShape := func(units []testUnit) map[string][]testUnit {
		grouped := map[string][]testUnit{}
		for _, unit := range units {
			if len(unit.numbers) > 0 {
				grouped[unit.shape] = append(grouped[unit.shape], unit)
			}
		}
		return grouped
	}
	trunk, change := byShape(held.units), byShape(now.units)
	var altered []string
	for _, shape := range slices.Sorted(maps.Keys(change)) {
		was, is := trunk[shape], change[shape]
		if len(was) == 0 {
			continue
		}
		// Units of one shape write as many numbers; a position either side holds a check at is compared.
		var checked []bool
		for _, unit := range slices.Concat(was, is) {
			checked = append(checked, make([]bool, max(0, len(unit.numbers)-len(checked)))...)
			for index, number := range unit.numbers {
				checked[index] = checked[index] || number.check
			}
		}
		if !slices.Contains(checked, true) {
			continue
		}
		read := func(unit testUnit) (value, written string) {
			var values, writes []string
			for index, number := range unit.numbers {
				if checked[index] {
					values, writes = append(values, number.value), append(writes, number.written)
				}
			}
			return strings.Join(values, " "), strings.Join(writes, ", ")
		}
		kept := map[string]int{}
		for _, unit := range was {
			value, _ := read(unit)
			kept[value]++
		}
		var added []testUnit
		for _, unit := range is {
			if value, _ := read(unit); kept[value] > 0 {
				kept[value]--
				continue
			}
			added = append(added, unit)
		}
		var dropped []string
		for _, unit := range was {
			value, written := read(unit)
			if kept[value] > 0 {
				kept[value]--
				dropped = append(dropped, written)
			}
		}
		for index := range min(len(dropped), len(added)) {
			_, written := read(added[index])
			altered = append(altered, fmt.Sprintf("%s:%d: %s %s: it holds its result to %s where the trunk held it to %s; an expected value, a tolerance or a floor changes only by the tool's parity record: read it from the record the reference's run writes, or derive it from the dtype and the operation",
				now.file, added[index].line, now.name, weakensACheck, written, dropped[index]))
		}
	}
	return altered
}

// addedSkips names each skip a declaration the trunk holds gains that the evidence cannot classify.
func addedSkips(held, now *checkDeclaration) []string {
	was := make([]string, len(held.skips))
	for index, skip := range held.skips {
		was[index] = skip.shape
	}
	// A skip the change rewords is the trunk's still: only skips beyond the trunk's count are gained, named by the
	// shapes the trunk's lacked.
	gained := len(now.skips) - len(held.skips)
	var added []string
	for _, skip := range now.skips {
		if at := slices.Index(was, skip.shape); at >= 0 {
			was = slices.Delete(was, at, at+1)
			continue
		}
		if len(added) >= gained {
			break
		}
		added = append(added, fmt.Sprintf("%s:%d: %s %s: it gains a skip the evidence cannot classify; a test the trunk holds runs where its lane runs it: make it pass, or classify the skip (testskip.NotApplicable, naming the lane that runs it), which the evidence counts as not run",
			now.file, skip.line, now.name, weakensACheck))
	}
	return added
}

// unclassifiedSkip says call skips a test without a kind the evidence reads: testing's Skip, Skipf or SkipNow citing
// no testskip reason, or citing only the short-mode exclusion, and testskip.Short. testskip.NotApplicable is classified.
func unclassifiedSkip(call *ast.CallExpr) bool {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector {
		return false
	}
	owner, named := selector.X.(*ast.Ident)
	if named && owner.Name == "testskip" {
		return selector.Sel.Name == "Short"
	}
	if selector.Sel.Name != "Skip" && selector.Sel.Name != "Skipf" && selector.Sel.Name != "SkipNow" {
		return false
	}
	classified := false
	for _, argument := range call.Args {
		ast.Inspect(argument, func(node ast.Node) bool {
			reason, isReason := node.(*ast.SelectorExpr)
			if isReason {
				kind, isKind := reason.X.(*ast.Ident)
				classified = classified || isKind && kind.Name == "testskip" && reason.Sel.Name != "ShortIntegration"
			}
			return !classified
		})
	}
	return !classified
}

// excludedTestFiles names each test file the trunk built where a run of tests of the run under ctx builds it
// (laneBuildContexts) that builds in none of them after the change: a build constraint or a file name that holds its
// tests out of every run.
func excludedTestFiles(ctx context.Context, base, candidate gosyntax.Snapshot, origin map[string]string) ([]string, error) {
	held := map[string]gosyntax.File{}
	for _, file := range base.Files {
		held[file.Path] = file
	}
	var excluded []string
	for _, file := range candidate.Files {
		before, found := held[file.Path]
		if !strings.HasSuffix(file.Path, "_test.go") || !found || before.ContentID == file.ContentID && origin[file.Path] == "" {
			continue
		}
		ran, err := runsInALane(ctx, cmp.Or(origin[file.Path], file.Path), before.Data)
		if err != nil {
			return nil, err
		}
		runs, err := runsInALane(ctx, file.Path, file.Data)
		if err != nil {
			return nil, err
		}
		if ran && !runs {
			excluded = append(excluded, fmt.Sprintf("%s %s: its tests, which the trunk ran, build where no lane runs them; a test the trunk holds runs where its lane runs it: give it a lane's tags, or remove it naming what it measured",
				file.Path, weakensACheck))
		}
	}
	return excluded, nil
}

// runsInALane says the test file at name, holding data, builds on this host with the tags of one run of tests of the
// run under ctx (laneBuildContexts), each run's alone.
func runsInALane(ctx context.Context, name string, data []byte) (bool, error) {
	for _, tags := range laneBuildContexts(ctx) {
		context := build.Default
		context.BuildTags = tags
		context.OpenFile = func(string) (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(data)), nil }
		builds, err := context.MatchFile(path.Dir(name), path.Base(name))
		if err != nil || builds {
			return builds, err
		}
	}
	return false, nil
}
