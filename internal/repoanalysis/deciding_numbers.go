package repoanalysis

import (
	"cmp"
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"maps"
	"math"
	"path"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"overgo/internal/gosyntax"
)

// The places where a number decides behaviour, as syntax finds them. The census names each in its shape count and its
// refusals.
const (
	// numberTimer is the duration a timer or a context's deadline waits (timerCalls), in tests as in production.
	numberTimer = "timer"
	// numberElapsed is the bound an elapsed duration is compared with: time.Since, time.Until, or a difference of times.
	numberElapsed = "elapsed"
	// numberWindow is an age or a window: the duration production code moves a time by (Add, AddDate).
	numberWindow = "window"
	// numberDuration is any other duration production code gives a field, a call, a variable or a result: a timeout
	// field, a cost copied from a run.
	numberDuration = "duration"
	// numberCap is the bound of a counter in a loop that can end before it, or in a branch that leaves a loop: an
	// attempt, invocation or retry cap.
	numberCap = "cap"
	// numberFlag is a numeric flag's default.
	numberFlag = "flag_default"
	// numberThreshold is a float bound production code compares a value with.
	numberThreshold = "threshold"
	// numberTolerance is a float bound a test compares a result with: a tolerance, a floor or a threshold.
	numberTolerance = "tolerance"
)

// numberCures say, by place, what a number without provenance becomes.
var numberCures = map[string]string{
	numberTimer:     "wait on the event or process it stands for under the caller's cancellation, or take the caller's duration",
	numberElapsed:   "wait on the event or process it stands for, or take the caller's duration",
	numberWindow:    "start it from the event that opens it, or take the caller's span",
	numberDuration:  "derive it from its inputs or read it from the record it was measured or decided in",
	numberCap:       "end the loop on the outcome it waits for, or bound it by an input",
	numberFlag:      "default to zero, none, or to a value the command reads from a record",
	numberThreshold: "derive it from the operation and its inputs, or read it from the record it was measured or decided in",
	numberTolerance: "derive it from the dtype and the operation, or read the reference's recorded spread",
}

// timerCalls are the calls that bind a wait or a delay to a duration.
var timerCalls = map[string]map[string]bool{
	"context": {"WithTimeout": true, "WithTimeoutCause": true, "WithDeadline": true, "WithDeadlineCause": true},
	"time":    {"After": true, "Sleep": true, "NewTimer": true, "AfterFunc": true, "Tick": true, "NewTicker": true},
}

// timeUnits are the time package's durations, units a count multiplies: alone, each is a count of one.
var timeUnits = map[string]bool{"Nanosecond": true, "Microsecond": true, "Millisecond": true, "Second": true, "Minute": true, "Hour": true}

// numericTypes are Go's predeclared numeric types, whose call is a conversion that keeps its operand's provenance.
var numericTypes = map[string]bool{
	"int": true, "int8": true, "int16": true, "int32": true, "int64": true, "uint": true, "uint8": true, "uint16": true,
	"uint32": true, "uint64": true, "uintptr": true, "float32": true, "float64": true, "byte": true, "rune": true,
}

// reportingPackages are the packages whose calls say a number rather than act on it.
var reportingPackages = map[string]bool{"fmt": true, "log": true, "slog": true, "errors": true, "strconv": true}

// reportingMethods are the methods that say a number, or round it for saying, rather than act on it.
var reportingMethods = map[string]bool{
	"Errorf": true, "Logf": true, "Fatalf": true, "Skipf": true, "Printf": true, "Sprintf": true, "Fprintf": true,
	"Error": true, "Log": true, "Fatal": true, "Skip": true, "Round": true, "Truncate": true, "String": true,
}

// decidingNumber is a number at a place that decides behaviour whose provenance the source does not say: a literal, a
// time unit or a constant the source fixes, reaching the place with no input, record or definition behind it.
type decidingNumber struct {
	class    string
	file     string
	line     int
	function string
	flag     flagDefault
	// written are where its numbers without provenance are written: the place itself, or a constant's declaration.
	written []lineSite
	// value is the shape of the place's own expression (writtenValue), in which 2e-3 and 0.002 are one value: what a
	// change must keep for the number to be one it moved (refusedNumbers).
	value string
}

// numberReading is what the census reads of an expression a place takes: whether an input reaches it (a parameter, a
// field, a flag, a call's result, as a measured value read from its record and an owner's decision read from theirs
// do), whether a definition fixes part of it (zero, iota, a constant of the language, the OS or a protocol, the
// compiler's sizes) or a format's count does (formatCount), whether a time unit or a float takes part, and where each
// number the source fixes without provenance is written.
type numberReading struct {
	input, definition, count, unit, float bool
	bare, units                           []lineSite
}

// join is the reading of an expression built of both readings' expressions.
func (reading numberReading) join(other numberReading) numberReading {
	return numberReading{
		input: reading.input || other.input, definition: reading.definition || other.definition,
		count: reading.count || other.count, unit: reading.unit || other.unit, float: reading.float || other.float,
		bare: append(slices.Clip(reading.bare), other.bare...), units: append(slices.Clip(reading.units), other.units...),
	}
}

// unproven says where the numbers are written that leave the reading without provenance: none when an input reaches
// it (derived, measured or decided) or a definition fixes it, else its fixed literals and constants, or the units it
// counts; a definitions package's count is no count of a unit, and a one alone is a singleton.
func (reading numberReading) unproven() []lineSite {
	switch {
	case reading.input:
		return nil
	case len(reading.bare) > 0:
		return reading.bare
	case reading.definition, reading.count && !reading.unit:
		return nil
	}
	return reading.units
}

// censusFile is one parsed Go file as the census reads it.
type censusFile struct {
	path, dir string
	test      bool
	file      gosyntax.File
	syntax    *ast.File
	// imports maps each import's name in the file to its path.
	imports map[string]string
}

func (file *censusFile) site(pos token.Pos) lineSite {
	return lineSite{file: file.path, line: file.file.Line(pos)}
}

// censusName is a package-level name: a constant, a variable's initialiser, a function without parameters or a type.
type censusName struct {
	file     *censusFile
	constant bool
	// value is the constant's or the variable's expression, a repeated constant's taken from the spec above it.
	value    ast.Expr
	function *ast.FuncDecl
	typeName bool
}

// numberCensus is the tree's package-level names by directory and the facts its readings share.
type numberCensus struct {
	module string
	// packages holds each directory's package-level names.
	packages map[string]map[string]censusName
	// definitions are the module's definitions packages: a package whose code declares constants and nothing but
	// constants and their types.
	definitions map[string]bool
	// bound are the package-level names, by directory and name (layoutKey), a test function of their own package reads:
	// a definitions package's constant is a definition only where its tests bind it to what it states (formatCount).
	bound map[string]bool
	// decided are the constants of the decided package, by directory and name (layoutKey), that cite the decision they
	// are and the landing that recorded its answer: the owner's decision, which TestADecidedNumberIsTheAnswerItsCommitHolds
	// holds to that answer, and no definition a test need bind.
	decided map[string]bool
	// layouts are the package-level constants, by directory and name, that the module's code lays memory out by: an
	// array type's length, a width the format it stores fixes.
	layouts map[string]bool
	// specValues gives every constant spec its expressions, a spec without values repeating the one above it.
	specValues map[*ast.ValueSpec][]ast.Expr
	// mutated are the variables assigned, stepped or lent after their declaration: inputs wherever they are read.
	mutated map[*ast.Object]bool
	// following are the declarations a reading is inside, so a reading that reaches its own declaration ends.
	following map[ast.Node]bool
	// helperTolerances are, by function (helperKey), the indexes of the float parameters a test helper holds a measured
	// value to: the tolerance each call of it gives (toleranceHelpers).
	helperTolerances map[string][]int
}

// follow reads what a declaration gives a name: a reading that reaches the declaration it is inside, as a function
// returning its own call does, is an input.
func (census *numberCensus) follow(declaration ast.Node, read func() numberReading) numberReading {
	if census.following[declaration] {
		return numberReading{input: true}
	}
	census.following[declaration] = true
	defer delete(census.following, declaration)
	return read()
}

// decidingNumbers lists every number at a place that decides behaviour (numberClasses) whose provenance the source
// does not say, in the snapshot's Go files outside testdata, module naming the module the files' imports belong to.
func decidingNumbers(snapshot gosyntax.Snapshot, module string, imports ...gosyntax.File) ([]decidingNumber, error) {
	census, files, err := readNumberCensus(snapshot, module, imports...)
	if err != nil {
		return nil, err
	}
	var found []decidingNumber
	for _, file := range files {
		found = append(found, census.scan(file)...)
	}
	slices.SortFunc(found, func(left, right decidingNumber) int {
		return cmp.Or(strings.Compare(left.file, right.file), cmp.Compare(left.line, right.line), strings.Compare(left.class, right.class))
	})
	return found, nil
}

// readNumberCensus indexes the snapshot's Go files outside testdata for the census: their package-level names, the
// definitions packages, the layouts, the names tests bind and the tolerance helpers. Direct imports supply
// context but only files in the snapshot are returned for scanning.
func readNumberCensus(snapshot gosyntax.Snapshot, module string, imports ...gosyntax.File) (*numberCensus, []*censusFile, error) {
	census := &numberCensus{
		module: module, packages: map[string]map[string]censusName{}, definitions: map[string]bool{}, bound: map[string]bool{},
		decided: map[string]bool{},
		layouts: map[string]bool{}, specValues: map[*ast.ValueSpec][]ast.Expr{}, mutated: map[*ast.Object]bool{},
		following: map[ast.Node]bool{}, helperTolerances: map[string][]int{},
	}
	var files []*censusFile
	declares := map[string]map[token.Token]bool{}
	selected := 0
	for i, file := range append(slices.Clip(snapshot.Files), imports...) {
		if strings.Contains("/"+file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, nil, fmt.Errorf("deciding numbers: parse %s: %w", file.Path, err)
		}
		read := &censusFile{path: file.Path, dir: path.Dir(file.Path), test: file.Test, file: file, syntax: syntax, imports: map[string]string{}}
		for _, spec := range syntax.Imports {
			imported := gosyntax.ImportPath(spec)
			name := path.Base(imported)
			if spec.Name != nil {
				name = spec.Name.Name
			}
			read.imports[name] = imported
		}
		files = append(files, read)
		if i < len(snapshot.Files) {
			selected = len(files)
		}
		census.index(read, declares)
	}
	for dir, kinds := range declares {
		census.definitions[dir] = kinds[token.CONST] && !kinds[token.FUNC] && !kinds[token.VAR]
	}
	census.toleranceHelpers(files)
	return census, files[:selected], nil
}

// index records a file's package-level names, its constant specs' expressions, the variables it changes after their
// declaration, the constants its code (outside tests) lays an array out by, the names its test functions bind
// (bind), and the kinds of declaration its package's code makes.
func (census *numberCensus) index(file *censusFile, declares map[string]map[token.Token]bool) {
	names := census.packages[file.dir]
	if names == nil {
		names = map[string]censusName{}
		census.packages[file.dir] = names
	}
	mutate := func(target ast.Expr, unless ast.Node) {
		if name, isIdent := ast.Unparen(target).(*ast.Ident); isIdent && name.Obj != nil && name.Obj.Decl != unless {
			census.mutated[name.Obj] = true
		}
	}
	ast.Inspect(file.syntax, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.GenDecl:
			if typed.Tok != token.CONST {
				break
			}
			var above []ast.Expr
			for _, spec := range typed.Specs {
				values := spec.(*ast.ValueSpec)
				if len(values.Values) > 0 {
					above = values.Values
				}
				census.specValues[values] = above
				census.cite(file, typed, values)
			}
		case *ast.AssignStmt:
			for _, target := range typed.Lhs {
				mutate(target, typed)
			}
		case *ast.ArrayType:
			if !file.test {
				census.layOut(file, typed.Len)
			}
		case *ast.IncDecStmt:
			mutate(typed.X, nil)
		case *ast.UnaryExpr:
			if typed.Op == token.AND {
				mutate(typed.X, nil)
			}
		case *ast.RangeStmt:
			if typed.Tok == token.ASSIGN {
				mutate(typed.Key, nil)
				mutate(typed.Value, nil)
			}
		}
		return true
	})
	kinds := declares[file.dir]
	if kinds == nil {
		kinds = map[token.Token]bool{}
		declares[file.dir] = kinds
	}
	for _, declaration := range file.syntax.Decls {
		switch typed := declaration.(type) {
		case *ast.FuncDecl:
			census.bind(file, typed)
			kinds[token.FUNC] = kinds[token.FUNC] || !file.test
			if typed.Recv == nil && typed.Type.Params.NumFields() == 0 && typed.Type.Results.NumFields() == 1 {
				names[typed.Name.Name] = censusName{file: file, function: typed}
			}
		case *ast.GenDecl:
			kinds[typed.Tok] = kinds[typed.Tok] || !file.test
			for _, spec := range typed.Specs {
				switch spec := spec.(type) {
				case *ast.TypeSpec:
					names[spec.Name.Name] = censusName{file: file, typeName: true}
				case *ast.ValueSpec:
					values := spec.Values
					if typed.Tok == token.CONST {
						values = census.specValues[spec]
					}
					for index, name := range spec.Names {
						entry := censusName{file: file, constant: typed.Tok == token.CONST}
						if len(values) == len(spec.Names) {
							entry.value = values[index]
						}
						names[name.Name] = entry
					}
				}
			}
		}
	}
}

// cite records a constant spec of the decided package's code that cites the decision it is (decidedCitationOf): the owner's
// decision, as its readers take it.
func (census *numberCensus) cite(file *censusFile, declaration *ast.GenDecl, spec *ast.ValueSpec) {
	if file.test || file.dir != decidedDir {
		return
	}
	groups := []*ast.CommentGroup{spec.Doc, spec.Comment}
	if len(declaration.Specs) == 1 {
		groups = append(groups, declaration.Doc)
	}
	if _, _, cited := decidedCitationOf(groups...); cited {
		for _, name := range spec.Names {
			census.decided[layoutKey(file.dir, name.Name)] = true
		}
	}
}

// bind records the package-level names a test function of a test file compares with what they state, read from its own
// package: a name its package declares in another file, or one its external test package selects from the package, read
// in a comparison's operands (a constant held to the reference it states, as roundoff's test holds each roundoff to
// the gap above one). A name only said (a log's argument), a test elsewhere, and a helper that is no test function,
// bind nothing.
func (census *numberCensus) bind(file *censusFile, function *ast.FuncDecl) {
	rest, isTest := strings.CutPrefix(function.Name.Name, "Test")
	if first, _ := utf8.DecodeRuneInString(rest); !file.test || !isTest || function.Recv != nil || function.Body == nil || unicode.IsLower(first) {
		return
	}
	ast.Inspect(function.Body, func(node ast.Node) bool {
		if comparison, isBinary := node.(*ast.BinaryExpr); isBinary && slices.Contains(comparisonOperators, comparison.Op) {
			census.bindCompared(file, comparison)
			return false
		}
		return true
	})
}

// comparisonOperators are the operators that hold one value to another.
var comparisonOperators = []token.Token{token.EQL, token.NEQ, token.LSS, token.LEQ, token.GTR, token.GEQ}

// bindCompared records the package-level names of file's own package that a comparison of one of its test functions
// reads (bind).
func (census *numberCensus) bindCompared(file *censusFile, comparison *ast.BinaryExpr) {
	ast.Inspect(comparison, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.SelectorExpr:
			pkg, isIdent := typed.X.(*ast.Ident)
			if !isIdent || pkg.Obj != nil {
				return true
			}
			if dir, inModule := census.moduleDir(file.imports[pkg.Name]); inModule && dir == file.dir {
				census.bound[layoutKey(dir, typed.Sel.Name)] = true
			}
			return false
		case *ast.Ident:
			if typed.Obj == nil {
				census.bound[layoutKey(file.dir, typed.Name)] = true
			}
		}
		return true
	})
}

// layOut records the package-level constant an array's length names, by where it is declared: the file's package, or
// a package of the module it imports. A length computed from it, or a constant local to a function, is no layout.
func (census *numberCensus) layOut(file *censusFile, length ast.Expr) {
	switch typed := ast.Unparen(length).(type) {
	case *ast.Ident:
		if typed.Obj == nil || typed.Obj.Kind == ast.Con && file.syntax.Scope.Lookup(typed.Name) == typed.Obj {
			census.layouts[layoutKey(file.dir, typed.Name)] = true
		}
	case *ast.SelectorExpr:
		if pkg, isIdent := typed.X.(*ast.Ident); isIdent && pkg.Obj == nil {
			if dir, inModule := census.moduleDir(file.imports[pkg.Name]); inModule {
				census.layouts[layoutKey(dir, typed.Sel.Name)] = true
			}
		}
	}
}

func layoutKey(dir, name string) string { return dir + "." + name }

// formatCount says a package-level constant of dir is a format's count: its package is a definitions package and a
// test function there binds it to what it states (bind), or the module's code lays an array out by it.
func (census *numberCensus) formatCount(dir, name string) bool {
	return census.definitions[dir] && census.bound[layoutKey(dir, name)] || census.layouts[layoutKey(dir, name)]
}

// read is the provenance of expression as file writes it, following names to where their numbers are written.
func (census *numberCensus) read(file *censusFile, expression ast.Expr) numberReading {
	switch typed := expression.(type) {
	case *ast.BasicLit:
		switch typed.Kind {
		case token.INT, token.FLOAT, token.IMAG:
			value := constant.MakeFromLiteral(typed.Value, typed.Kind, 0)
			reading := numberReading{float: typed.Kind == token.FLOAT}
			switch {
			case value.Kind() == constant.Unknown:
				reading.bare = []lineSite{file.site(typed.Pos())}
			case constant.Sign(value) == 0:
				// Zero is none.
				reading.definition = true
			case constant.Compare(value, token.EQL, constant.MakeInt64(1)):
				// One is a singleton, and a unit's count of one where a unit takes part (unproven).
			default:
				reading.bare = []lineSite{file.site(typed.Pos())}
			}
			return reading
		case token.CHAR:
			return numberReading{definition: true}
		}
		return numberReading{input: true}
	case *ast.ParenExpr:
		return census.read(file, typed.X)
	case *ast.UnaryExpr:
		if typed.Op == token.SUB || typed.Op == token.ADD || typed.Op == token.XOR {
			return census.read(file, typed.X)
		}
		return numberReading{input: true}
	case *ast.BinaryExpr:
		return census.read(file, typed.X).join(census.read(file, typed.Y))
	case *ast.CallExpr:
		return census.readCall(file, typed)
	case *ast.SelectorExpr:
		pkg, isIdent := typed.X.(*ast.Ident)
		if !isIdent || pkg.Obj != nil {
			return numberReading{input: true}
		}
		imported, isImport := file.imports[pkg.Name]
		switch {
		case !isImport:
			return numberReading{input: true}
		case imported == "time" && timeUnits[typed.Sel.Name]:
			return numberReading{unit: true, units: []lineSite{file.site(typed.Pos())}}
		}
		if dir, inModule := census.moduleDir(imported); inModule {
			return census.readName(dir, typed.Sel.Name)
		}
		// A constant of the language, the OS or a protocol: the module did not choose it.
		return numberReading{definition: true}
	case *ast.Ident:
		return census.readIdent(file, typed)
	}
	return numberReading{input: true}
}

// readCall reads a call: a conversion keeps its operand's provenance, a unit made a plain number being the unit's
// definition, min and max join their operands', unsafe's sizes are definitions, a call of a function without parameters
// is what it returns, and any other call's result is an input (a measured value's reader, a recorded decision's, or a
// computation over its arguments).
func (census *numberCensus) readCall(file *censusFile, call *ast.CallExpr) numberReading {
	if census.conversion(file, call) {
		reading := census.read(file, call.Args[0])
		if numeric, isIdent := call.Fun.(*ast.Ident); isIdent && numericTypes[numeric.Name] {
			// A millisecond made a plain number is its nanoseconds.
			reading.float = reading.float || strings.HasPrefix(numeric.Name, "float")
			reading.definition, reading.units = reading.definition || len(reading.units) > 0, nil
		}
		return reading
	}
	switch fun := call.Fun.(type) {
	case *ast.Ident:
		if fun.Obj == nil && (fun.Name == "min" || fun.Name == "max") && !census.packageDeclares(file.dir, fun.Name) {
			reading := numberReading{}
			for _, argument := range call.Args {
				reading = reading.join(census.read(file, argument))
			}
			return reading
		}
		named, known := census.declared(file, fun)
		return census.readFunction(named, known, call)
	case *ast.SelectorExpr:
		pkg, isIdent := fun.X.(*ast.Ident)
		if !isIdent || pkg.Obj != nil {
			break
		}
		if file.imports[pkg.Name] == "unsafe" {
			return numberReading{definition: true}
		}
		if dir, inModule := census.moduleDir(file.imports[pkg.Name]); inModule {
			named, known := census.packages[dir][fun.Sel.Name]
			return census.readFunction(named, known, call)
		}
	}
	return numberReading{input: true}
}

// conversion says a call converts its one operand to a type: a numeric type, time.Duration or a type of the module.
func (census *numberCensus) conversion(file *censusFile, call *ast.CallExpr) bool {
	if len(call.Args) != 1 {
		return false
	}
	switch fun := call.Fun.(type) {
	case *ast.Ident:
		named, known := census.declared(file, fun)
		return fun.Obj == nil && numericTypes[fun.Name] || known && named.typeName
	case *ast.SelectorExpr:
		pkg, isIdent := fun.X.(*ast.Ident)
		if !isIdent || pkg.Obj != nil {
			return false
		}
		imported := file.imports[pkg.Name]
		dir, inModule := census.moduleDir(imported)
		return imported == "time" && fun.Sel.Name == "Duration" || inModule && census.packages[dir][fun.Sel.Name].typeName
	case *ast.ParenExpr, *ast.ArrayType:
		return true
	}
	return false
}

// moduleDir is the directory of an import path of the module, as the snapshot names it.
func (census *numberCensus) moduleDir(imported string) (string, bool) {
	return strings.CutPrefix(imported, census.module+"/")
}

// readFunction reads a call of a module function without parameters: what its returns are.
func (census *numberCensus) readFunction(named censusName, known bool, call *ast.CallExpr) numberReading {
	if !known || named.function == nil || named.function.Body == nil || len(call.Args) != 0 {
		return numberReading{input: true}
	}
	return census.follow(named.function, func() numberReading {
		reading, returns := numberReading{}, 0
		ast.Inspect(named.function.Body, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.FuncLit:
				return false
			case *ast.ReturnStmt:
				returns++
				if len(typed.Results) != 1 {
					reading.input = true
					return false
				}
				reading = reading.join(census.read(named.file, typed.Results[0]))
			}
			return true
		})
		if returns == 0 {
			return numberReading{input: true}
		}
		return reading
	})
}

// packageDeclares says the package in dir declares name.
func (census *numberCensus) packageDeclares(dir, name string) bool {
	_, declared := census.packages[dir][name]
	return declared
}

// declared finds a name a file uses where it is declared: in the file itself, else among its package's files.
func (census *numberCensus) declared(file *censusFile, ident *ast.Ident) (censusName, bool) {
	if ident.Obj != nil {
		switch decl := ident.Obj.Decl.(type) {
		case *ast.FuncDecl:
			if decl.Recv == nil && decl.Type.Params.NumFields() == 0 && decl.Type.Results.NumFields() == 1 {
				return censusName{file: file, function: decl}, true
			}
		case *ast.TypeSpec:
			return censusName{file: file, typeName: true}, true
		}
		return censusName{}, false
	}
	named, known := census.packages[file.dir][ident.Name]
	return named, known
}

// readIdent reads a name: iota is a definition, a constant or a variable is what it was given where it is declared, and
// a variable changed after it, a parameter, a result, a range's value or a name declared nowhere the census reads is an
// input.
func (census *numberCensus) readIdent(file *censusFile, ident *ast.Ident) numberReading {
	if ident.Name == "iota" && ident.Obj == nil {
		return numberReading{definition: true}
	}
	if ident.Obj == nil {
		return census.readName(file.dir, ident.Name)
	}
	if ident.Obj.Kind == ast.Var && census.mutated[ident.Obj] {
		return numberReading{input: true}
	}
	switch decl := ident.Obj.Decl.(type) {
	case *ast.ValueSpec:
		values := decl.Values
		if ident.Obj.Kind == ast.Con {
			own := !file.test && file.syntax.Scope.Lookup(ident.Name) == ident.Obj
			if own && census.decided[layoutKey(file.dir, ident.Name)] {
				return numberReading{input: true}
			}
			if own && census.formatCount(file.dir, ident.Name) {
				return numberReading{count: true}
			}
			values = census.specValues[decl]
		}
		index := slices.IndexFunc(decl.Names, func(name *ast.Ident) bool { return name.Name == ident.Name })
		if index < 0 || len(values) != len(decl.Names) {
			return numberReading{input: true}
		}
		return census.follow(values[index], func() numberReading { return census.read(file, values[index]) })
	case *ast.AssignStmt:
		if decl.Tok != token.DEFINE || len(decl.Lhs) != len(decl.Rhs) {
			return numberReading{input: true}
		}
		index := slices.IndexFunc(decl.Lhs, func(name ast.Expr) bool {
			named, isIdent := name.(*ast.Ident)
			return isIdent && named.Name == ident.Name
		})
		if index < 0 {
			return numberReading{input: true}
		}
		return census.follow(decl.Rhs[index], func() numberReading { return census.read(file, decl.Rhs[index]) })
	}
	return numberReading{input: true}
}

// readName reads a package-level constant or variable of the module's package in dir: a format's constant (formatCount)
// is its count, and any other is what it was given; a variable declared without a value, a function and a type are
// inputs.
func (census *numberCensus) readName(dir, name string) numberReading {
	named, known := census.packages[dir][name]
	switch {
	case !known || named.function != nil || named.typeName:
		return numberReading{input: true}
	case named.constant && !named.file.test && census.decided[layoutKey(dir, name)]:
		// The owner's decision, read from the landing that recorded it.
		return numberReading{input: true}
	case named.constant && !named.file.test && census.formatCount(dir, name):
		return numberReading{count: true}
	case named.value == nil:
		return numberReading{input: true}
	}
	return census.follow(named.value, func() numberReading { return census.read(named.file, named.value) })
}

// censusWalk is one file's walk: the function it is in, the loops around it and the expressions a place has taken.
type censusWalk struct {
	census   *numberCensus
	file     *censusFile
	function string
	// loops are the enclosing loops' counters: the names each increments or decrements.
	loops []map[string]bool
	// bubbles are the spans of testing/synctest bubbles, whose clock is simulated.
	bubbles [][2]token.Pos
	taken   map[ast.Expr]bool
	found   []decidingNumber
}

// scan lists a file's deciding numbers without provenance.
func (census *numberCensus) scan(file *censusFile) []decidingNumber {
	walk := &censusWalk{census: census, file: file, taken: map[ast.Expr]bool{}}
	ast.Inspect(file.syntax, func(node ast.Node) bool {
		if call, isCall := node.(*ast.CallExpr); isCall && simulatedClock(call) {
			walk.bubbles = append(walk.bubbles, [2]token.Pos{call.Pos(), call.End()})
		}
		return true
	})
	for _, declaration := range file.syntax.Decls {
		function, _ := declaration.(*ast.FuncDecl)
		walk.function = authorityFunctionName(function)
		walk.node(declaration)
	}
	return walk.found
}

// node walks node, keeping the loops around each place.
func (walk *censusWalk) node(node ast.Node) {
	ast.Inspect(node, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.ForStmt:
			if inner == node {
				return true
			}
			walk.loop(typed)
			return false
		case *ast.RangeStmt:
			if inner == node {
				return true
			}
			walk.rangeLoop(typed)
			return false
		case *ast.CallExpr:
			walk.call(typed)
		case *ast.BinaryExpr:
			walk.comparison(typed)
		case *ast.IfStmt:
			walk.branch(typed)
		case *ast.CompositeLit:
			for _, element := range typed.Elts {
				if pair, isPair := element.(*ast.KeyValueExpr); isPair {
					element = pair.Value
				}
				walk.duration(element)
			}
		case *ast.AssignStmt:
			if typed.Tok != token.DEFINE {
				for _, value := range typed.Rhs {
					walk.duration(value)
				}
			}
		case *ast.ReturnStmt:
			for _, value := range typed.Results {
				walk.duration(value)
			}
		}
		return true
	})
}

// loop walks a for statement: a counter its post statement steps, compared in its condition with a bound, is capped
// by that bound where the body can leave before it.
func (walk *censusWalk) loop(loop *ast.ForStmt) {
	counters := steppedNames(loop.Body)
	if loop.Post != nil {
		for name := range steppedNames(loop.Post) {
			counters[name] = true
		}
	}
	if loop.Cond != nil && leavesEarly(loop.Body) {
		for _, compared := range conjuncts(loop.Cond) {
			if bound, found := boundOf(compared, counters); found {
				walk.place(numberCap, bound)
			}
		}
	}
	walk.loops = append(walk.loops, counters)
	for _, part := range []ast.Node{loop.Init, loop.Cond, loop.Post, loop.Body} {
		if part != nil {
			walk.node(part)
		}
	}
	walk.loops = walk.loops[:len(walk.loops)-1]
}

// rangeLoop walks a range statement: a range over a fixed count is capped by it where the body can leave before it.
func (walk *censusWalk) rangeLoop(loop *ast.RangeStmt) {
	if reading := walk.census.read(walk.file, loop.X); !reading.input && leavesEarly(loop.Body) {
		walk.place(numberCap, loop.X)
	}
	walk.loops = append(walk.loops, steppedNames(loop.Body))
	walk.node(loop.X)
	walk.node(loop.Body)
	walk.loops = walk.loops[:len(walk.loops)-1]
}

// branch reads an if statement inside a loop: a counter the loop steps, compared with a bound in a branch that leaves
// the loop, is capped by that bound.
func (walk *censusWalk) branch(statement *ast.IfStmt) {
	if len(walk.loops) == 0 || !leavesEarly(statement.Body) {
		return
	}
	counters := map[string]bool{}
	for _, loop := range walk.loops {
		for name := range loop {
			counters[name] = true
		}
	}
	for _, compared := range conjuncts(statement.Cond) {
		if bound, found := boundOf(compared, counters); found {
			walk.place(numberCap, bound)
		}
	}
}

// call reads a call's places: a timer's duration, a time moved by a duration, a numeric flag's default, and any other
// duration production code gives an argument.
func (walk *censusWalk) call(call *ast.CallExpr) {
	if duration, timer := timerDuration(call); timer && !walk.inBubble(call.Pos()) {
		walk.place(numberTimer, shifted(duration))
	}
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if isSelector && !walk.file.test {
		switch name := selector.Sel.Name; {
		case name == "Add" && len(call.Args) == 1 && walk.census.read(walk.file, call.Args[0]).unit:
			walk.place(numberWindow, call.Args[0])
		case name == "AddDate":
			for _, argument := range call.Args {
				walk.place(numberWindow, argument)
			}
		case numericFlag(call, selector):
			if number := walk.place(numberFlag, call.Args[flagDefiners[name][1]+1]); number != nil {
				number.flag = defaultOfFlag(walk.file.file, walk.file.syntax, call, name)
			}
		}
	}
	if !reportingCall(call) && !walk.census.conversion(walk.file, call) {
		for _, argument := range call.Args {
			walk.duration(argument)
		}
	}
	if walk.file.test {
		for _, index := range walk.census.helperTolerances[walk.census.calleeKey(walk.file, call)] {
			if index < len(call.Args) {
				walk.place(numberTolerance, call.Args[index])
			}
		}
	}
}

// comparison reads a comparison's places: the bound a measured value (one an input reaches) is held to, an elapsed
// duration's, or a float bound, a test's tolerance or production's threshold.
func (walk *censusWalk) comparison(compared *ast.BinaryExpr) {
	if compared.Op != token.LSS && compared.Op != token.LEQ && compared.Op != token.GTR && compared.Op != token.GEQ {
		return
	}
	for _, sides := range [][2]ast.Expr{{compared.X, compared.Y}, {compared.Y, compared.X}} {
		measured, bound := sides[0], sides[1]
		if walk.taken[bound] {
			continue
		}
		reading := walk.census.read(walk.file, bound)
		switch {
		case !walk.census.read(walk.file, measured).input:
			// Two fixed numbers compared hold nothing to a bound.
		case elapsed(measured, reading.unit):
			walk.place(numberElapsed, bound)
		case reading.float && walk.file.test:
			walk.place(numberTolerance, bound)
		case reading.float:
			walk.place(numberThreshold, bound)
		}
	}
	walk.duration(compared.X)
	walk.duration(compared.Y)
}

// duration places a duration production code gives a field, a call, a variable, a result or a comparison, where no
// place more particular has taken it.
func (walk *censusWalk) duration(expression ast.Expr) {
	if walk.file.test || walk.taken[expression] {
		return
	}
	if reading := walk.census.read(walk.file, expression); reading.unit && len(reading.unproven()) > 0 {
		walk.place(numberDuration, expression)
	}
}

// writtenValue is expression's shape: its operators, calls and selected names in the order they stand, each number in
// its exact form, and a blank for every other name. A renamed variable or another spelling of a number keeps it; a unit,
// an operand order or a sign does not.
func writtenValue(expression ast.Expr) string {
	var shape []string
	for node := range ast.Preorder(expression) {
		switch node := node.(type) {
		case *ast.ParenExpr:
		case *ast.Ident:
			shape = append(shape, "_")
		case *ast.SelectorExpr:
			shape = append(shape, "."+node.Sel.Name)
		case *ast.BinaryExpr:
			shape = append(shape, node.Op.String())
		case *ast.UnaryExpr:
			shape = append(shape, "unary"+node.Op.String())
		case *ast.BasicLit:
			if node.Kind == token.INT || node.Kind == token.FLOAT {
				shape = append(shape, constant.MakeFromLiteral(node.Value, node.Kind, 0).ExactString())
			} else {
				shape = append(shape, node.Value)
			}
		default:
			shape = append(shape, fmt.Sprintf("%T", node))
		}
	}
	return strings.Join(shape, " ")
}

// place records the number a place takes when it has no provenance, and marks it taken.
func (walk *censusWalk) place(class string, expression ast.Expr) *decidingNumber {
	if walk.taken[expression] {
		return nil
	}
	walk.taken[expression] = true
	if written := walk.census.read(walk.file, expression).unproven(); len(written) > 0 {
		written = slices.Clone(written)
		slices.SortFunc(written, func(left, right lineSite) int {
			return cmp.Or(strings.Compare(left.file, right.file), cmp.Compare(left.line, right.line))
		})
		written = slices.Compact(written)
		value := writtenValue(expression)
		// writtenValue erases names. Keep an indirect bound distinct from
		// another constant, including one under the same import alias.
		here := lineSite{walk.file.path, walk.file.file.Line(expression.Pos())}
		if len(written) == 1 && written[0] != here {
			value = fmt.Sprintf("%s:%s:%s", written[0].file, walk.function, types.ExprString(expression))
		}
		walk.found = append(walk.found, decidingNumber{
			class: class, file: here.file, line: here.line, function: walk.function, written: written, value: value,
		})
		// The number is placed once: no place within it takes it again.
		ast.Inspect(expression, func(node ast.Node) bool {
			if inner, isExpr := node.(ast.Expr); isExpr {
				walk.taken[inner] = true
			}
			return true
		})
		return &walk.found[len(walk.found)-1]
	}
	return nil
}

func (walk *censusWalk) inBubble(pos token.Pos) bool {
	return slices.ContainsFunc(walk.bubbles, func(span [2]token.Pos) bool { return span[0] <= pos && pos < span[1] })
}

// simulatedClock reports a call that runs its function under the testing/synctest bubble's simulated clock.
func simulatedClock(call *ast.CallExpr) bool {
	selector, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	pkg, ok := selector.X.(*ast.Ident)
	return ok && pkg.Name == "synctest" && (selector.Sel.Name == "Test" || selector.Sel.Name == "Run")
}

// timerDuration returns the duration argument of a timer call.
func timerDuration(call *ast.CallExpr) (ast.Expr, bool) {
	selector, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return nil, false
	}
	pkg, ok := selector.X.(*ast.Ident)
	if !ok || !timerCalls[pkg.Name][selector.Sel.Name] {
		return nil, false
	}
	switch {
	case pkg.Name == "context" && len(call.Args) >= 2:
		return call.Args[1], true
	case pkg.Name == "time" && len(call.Args) >= 1:
		return call.Args[0], true
	}
	return nil, false
}

// shifted is the duration a deadline moves a time by (now.Add(d)), else the expression itself.
func shifted(expression ast.Expr) ast.Expr {
	if call, isCall := expression.(*ast.CallExpr); isCall && len(call.Args) == 1 {
		if selector, isSelector := call.Fun.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "Add" {
			return call.Args[0]
		}
	}
	return expression
}

// numericFlag says a call defines a numeric flag (flagDefiners) with its default among its arguments.
func numericFlag(call *ast.CallExpr, selector *ast.SelectorExpr) bool {
	name := selector.Sel.Name
	shape, defines := flagDefiners[name]
	numeric := strings.HasPrefix(name, "Int") || strings.HasPrefix(name, "Uint") || strings.HasPrefix(name, "Float") || strings.HasPrefix(name, "Duration")
	if !defines || !numeric || len(call.Args) != shape[0] {
		return false
	}
	label, isLiteral := call.Args[shape[1]].(*ast.BasicLit)
	return isLiteral && label.Kind == token.STRING
}

// flagDefault identifies the same option across a move between functions or
// between flag.Int and FlagSet.IntVar. Keep the exact default expression.
type flagDefault struct{ file, kind, name, value string }

func defaultOfFlag(file gosyntax.File, syntax *ast.File, call *ast.CallExpr, method string) flagDefault {
	index := flagDefiners[method][1]
	value := call.Args[index+1]
	return flagDefault{file.Path, strings.TrimSuffix(method, "Var"), gosyntax.Unquoted(call.Args[index].(*ast.BasicLit)),
		string(file.Data[value.Pos()-syntax.FileStart : value.End()-syntax.FileStart])}
}

// reportingCall says a call says its arguments rather than acting on them.
func reportingCall(call *ast.CallExpr) bool {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector {
		return false
	}
	pkg, isIdent := selector.X.(*ast.Ident)
	return reportingMethods[selector.Sel.Name] || isIdent && pkg.Obj == nil && reportingPackages[pkg.Name]
}

// elapsed says an expression is a duration that has elapsed: it calls time.Since or time.Until, names a value one
// gave it, or is a difference of times (a Sub) compared with a duration.
func elapsed(expression ast.Expr, againstDuration bool) bool {
	found := false
	ast.Inspect(expression, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.CallExpr:
			if selector, isSelector := typed.Fun.(*ast.SelectorExpr); isSelector {
				found = found || isNamed(selector.X, "time") && (selector.Sel.Name == "Since" || selector.Sel.Name == "Until") ||
					againstDuration && selector.Sel.Name == "Sub" && len(typed.Args) == 1
			}
		case *ast.Ident:
			if typed.Obj != nil {
				if assigned, isAssign := typed.Obj.Decl.(*ast.AssignStmt); isAssign && len(assigned.Lhs) == len(assigned.Rhs) {
					for index, name := range assigned.Lhs {
						if isNamed(name, typed.Name) && assigned.Rhs[index] != expression {
							found = found || elapsed(assigned.Rhs[index], againstDuration)
						}
					}
				}
			}
		case *ast.FuncLit:
			return false
		}
		return !found
	})
	return found
}

// conjuncts are the comparisons a condition joins with &&.
func conjuncts(condition ast.Expr) []*ast.BinaryExpr {
	compared, isBinary := ast.Unparen(condition).(*ast.BinaryExpr)
	switch {
	case !isBinary:
		return nil
	case compared.Op == token.LAND:
		return append(conjuncts(compared.X), conjuncts(compared.Y)...)
	}
	return []*ast.BinaryExpr{compared}
}

// boundOf is what a comparison holds a counter to: the side other than the counter's.
func boundOf(compared *ast.BinaryExpr, counters map[string]bool) (ast.Expr, bool) {
	switch compared.Op {
	case token.LSS, token.LEQ, token.GTR, token.GEQ, token.EQL, token.NEQ:
	default:
		return nil, false
	}
	if counter, isIdent := ast.Unparen(compared.X).(*ast.Ident); isIdent && counters[counter.Name] {
		return compared.Y, true
	}
	if counter, isIdent := ast.Unparen(compared.Y).(*ast.Ident); isIdent && counters[counter.Name] {
		return compared.X, true
	}
	return nil, false
}

// steppedNames are the names a statement steps by ++, --, += or -=, outside the functions it declares.
func steppedNames(statement ast.Node) map[string]bool {
	names := map[string]bool{}
	ast.Inspect(statement, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.FuncLit:
			return false
		case *ast.IncDecStmt:
			if name, isIdent := typed.X.(*ast.Ident); isIdent {
				names[name.Name] = true
			}
		case *ast.AssignStmt:
			if typed.Tok == token.ADD_ASSIGN || typed.Tok == token.SUB_ASSIGN {
				for _, target := range typed.Lhs {
					if name, isIdent := target.(*ast.Ident); isIdent {
						names[name.Name] = true
					}
				}
			}
		}
		return true
	})
	return names
}

// leavesEarly says a block can leave the loop it stands in: a return, a goto, a panic, a labelled break or continue,
// or a break that no inner loop, switch or select takes.
func leavesEarly(block ast.Node) bool {
	leaves := false
	var visit func(node ast.Node, inner bool)
	visit = func(node ast.Node, inner bool) {
		ast.Inspect(node, func(child ast.Node) bool {
			if leaves || child == nil {
				return false
			}
			switch typed := child.(type) {
			case *ast.FuncLit:
				return false
			case *ast.ReturnStmt:
				leaves = true
			case *ast.BranchStmt:
				leaves = typed.Tok == token.GOTO || typed.Label != nil && typed.Tok != token.FALLTHROUGH || typed.Tok == token.BREAK && !inner
			case *ast.CallExpr:
				leaves = isNamed(typed.Fun, "panic")
			case *ast.ForStmt, *ast.RangeStmt, *ast.SwitchStmt, *ast.TypeSwitchStmt, *ast.SelectStmt:
				if child != node {
					visit(child, true)
					return false
				}
			}
			return !leaves
		})
	}
	visit(block, false)
	return leaves
}

// toleranceHelpers finds the test helpers that take a tolerance: a function without a receiver, of a file that imports
// testing or is a test, that judges (judges), whose float parameter is the bound a comparison holds another value to, or is handed on as
// another such helper's tolerance. Each call a test makes of one places the argument it gives that parameter.
func (census *numberCensus) toleranceHelpers(files []*censusFile) {
	type helper struct {
		key    string
		file   *censusFile
		body   *ast.BlockStmt
		params map[*ast.Object]int
	}
	var helpers []helper
	for _, file := range files {
		if !file.test && !slices.Contains(slices.Collect(maps.Values(file.imports)), "testing") {
			continue
		}
		for _, declaration := range file.syntax.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Recv != nil || function.Body == nil || !judges(file, function.Type) {
				continue
			}
			params, index := map[*ast.Object]int{}, 0
			for _, field := range function.Type.Params.List {
				kind, isIdent := field.Type.(*ast.Ident)
				float := isIdent && (kind.Name == "float64" || kind.Name == "float32")
				for _, name := range field.Names {
					if float && name.Obj != nil {
						params[name.Obj] = index
					}
					index++
				}
				if len(field.Names) == 0 {
					index++
				}
			}
			if len(params) > 0 {
				helpers = append(helpers, helper{key: helperKey(file.dir, function.Name.Name), file: file, body: function.Body, params: params})
			}
		}
	}
	for changed := true; changed; {
		changed = false
		for _, helper := range helpers {
			for object, index := range helper.params {
				if !slices.Contains(census.helperTolerances[helper.key], index) && census.boundOnly(helper.file, helper.body, object, helper.params) {
					census.helperTolerances[helper.key] = append(census.helperTolerances[helper.key], index)
					changed = true
				}
			}
		}
	}
}

// boundOnly says a helper's parameter is a tolerance: every use of it is a bound, in arithmetic alone, a comparison
// holds a side with as many of the helper's parameters or more to, an argument another helper takes as its tolerance,
// or an argument a report says; and it has a use of the first two kinds. A value the helper judges is used otherwise:
// called, indexed or subtracted from its reference inside a call.
func (census *numberCensus) boundOnly(file *censusFile, body *ast.BlockStmt, param *ast.Object, params map[*ast.Object]int) bool {
	count := func(expression ast.Expr) int {
		found := 0
		ast.Inspect(expression, func(node ast.Node) bool {
			if name, isIdent := node.(*ast.Ident); isIdent && name.Obj != nil {
				if _, isParam := params[name.Obj]; isParam {
					found++
				}
			}
			return true
		})
		return found
	}
	bounds, other := 0, 0
	var stack []ast.Node
	ast.Inspect(body, func(node ast.Node) bool {
		if node == nil {
			stack = stack[:len(stack)-1]
			return false
		}
		stack = append(stack, node)
		name, isIdent := node.(*ast.Ident)
		if !isIdent || name.Obj != param {
			return true
		}
		child := ast.Node(name)
		for depth := len(stack) - 2; depth >= 0; depth-- {
			switch typed := stack[depth].(type) {
			case *ast.ParenExpr, *ast.UnaryExpr:
				child = typed
				continue
			case *ast.BinaryExpr:
				switch typed.Op {
				case token.LSS, token.LEQ, token.GTR, token.GEQ:
					side, against := typed.X, typed.Y
					if child != typed.X {
						side, against = typed.Y, typed.X
					}
					if count(side) <= max(count(against), 1) {
						bounds++
						return true
					}
				case token.ADD, token.SUB, token.MUL, token.QUO:
					child = typed
					continue
				}
			case *ast.CallExpr:
				at := slices.IndexFunc(typed.Args, func(argument ast.Expr) bool { return argument == child })
				if at >= 0 && slices.Contains(census.helperTolerances[census.calleeKey(file, typed)], at) {
					bounds++
					return true
				}
				if at >= 0 && reportingCall(typed) {
					return true
				}
			}
			break
		}
		other++
		return true
	})
	return bounds > 0 && other == 0
}

// judges says a function judges a result: it takes the test (testing.TB, *testing.T or *testing.B) or answers a bool
// alone. A test's own port of a computation, taking an epsilon or a floor and answering values, is no judge.
func judges(file *censusFile, function *ast.FuncType) bool {
	if results := function.Results; results != nil && len(results.List) == 1 && len(results.List[0].Names) <= 1 && isNamed(results.List[0].Type, "bool") {
		return true
	}
	for _, field := range function.Params.List {
		kind := field.Type
		if star, isStar := kind.(*ast.StarExpr); isStar {
			kind = star.X
		}
		if selector, isSelector := kind.(*ast.SelectorExpr); isSelector {
			if pkg, isIdent := selector.X.(*ast.Ident); isIdent && file.imports[pkg.Name] == "testing" && (selector.Sel.Name == "TB" || selector.Sel.Name == "T" || selector.Sel.Name == "B") {
				return true
			}
		}
	}
	return false
}

// helperKey names a package-level function by its package's directory.
func helperKey(dir, name string) string { return dir + "." + name }

// calleeKey names the package-level function of the module a call calls (helperKey), or nothing.
func (census *numberCensus) calleeKey(file *censusFile, call *ast.CallExpr) string {
	callee := call.Fun
	switch generic := callee.(type) {
	case *ast.IndexExpr:
		callee = generic.X
	case *ast.IndexListExpr:
		callee = generic.X
	}
	switch typed := callee.(type) {
	case *ast.Ident:
		if typed.Obj == nil {
			return helperKey(file.dir, typed.Name)
		}
		if _, isFunction := typed.Obj.Decl.(*ast.FuncDecl); isFunction {
			return helperKey(file.dir, typed.Name)
		}
	case *ast.SelectorExpr:
		if pkg, isIdent := typed.X.(*ast.Ident); isIdent && pkg.Obj == nil {
			if dir, inModule := census.moduleDir(file.imports[pkg.Name]); inModule {
				return helperKey(dir, typed.Sel.Name)
			}
		}
	}
	return ""
}

// refusedNumbers checks new uses and edited definitions. A moved flag keeps
// its default once. A change to a constant it reads still counts. A fold moves
// a number onto a line the diff calls added: a number written at its own place
// is one the change moved, not wrote, while its file holds no more places of
// that class writing that value than before held there. A changed value is new.
func refusedNumbers(found, before []decidingNumber, added addedLineSet, base gosyntax.Snapshot) ([]string, error) {
	type held struct{ file, class, value string }
	spare := map[held]int{}
	for _, number := range before {
		spare[held{number.file, number.class, number.value}]++
	}
	for _, number := range found {
		spare[held{number.file, number.class, number.value}]--
	}
	previous := map[flagDefault]int{}
	touched := map[string]bool{}
	for _, number := range found {
		if number.class == numberFlag {
			previous[number.flag]--
			if added.has(number.file, number.line) {
				touched[number.file] = true
			}
		}
	}
	for _, file := range base.Files {
		if !touched[file.Path] {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		for node := range ast.Preorder(syntax) {
			call, ok := node.(*ast.CallExpr)
			if !ok {
				continue
			}
			if selector, ok := call.Fun.(*ast.SelectorExpr); ok && numericFlag(call, selector) {
				previous[defaultOfFlag(file, syntax, call, selector.Sel.Name)]++
			}
		}
	}
	var refused []string
	for _, number := range found {
		here := lineSite{number.file, number.line}
		if number.class != numberFlag && spare[held{number.file, number.class, number.value}] >= 0 &&
			len(number.written) == 1 && (number.written[0] == here || !added.has(number.written[0].file, number.written[0].line)) {
			continue
		}
		kept := number.class == numberFlag && previous[number.flag] >= 0
		if !kept && added.has(number.file, number.line) || slices.ContainsFunc(number.written, func(site lineSite) bool {
			return (!kept || site.file != number.file || site.line != number.line) && added.has(site.file, site.line)
		}) {
			refused = append(refused, numberRefusal(number))
		}
	}
	return slices.Compact(refused), nil
}

const numberDefinition = "Alternatively, take it from a definition such as zero, a language, OS or protocol constant, a tested constant in a definitions package, or an array width."

// numberRefusal says a number has no provenance, where it is written, and what it becomes.
func numberRefusal(number decidingNumber) string {
	written := make([]string, len(number.written))
	for index, site := range number.written {
		written[index] = fmt.Sprintf("%s:%d", site.file, site.line)
	}
	return fmt.Sprintf("%s:%d: the %s number in %s has no provenance (written at %s), edit: %s",
		number.file, number.line, number.class, number.function, strings.Join(written, ", "), numberCures[number.class])
}

// decidedDir is the package of the numbers the owner decides. Each constant there cites, in its comment, the decision
// it is and the landing that recorded the decision's answer ("decided <decision> at <commit>"): an answered decision
// leaves the plan at the next landing, which records its question and answer in its message (landing's plan section).
const decidedDir = "internal/decided"

// decidedCitation opens the comment line by which a decided constant names its decision and the landing recording it.
const decidedCitation = "decided"

// decidedCitationOf reads a decided constant's comment for its citation: the decision and the commit of the line
// "decided <decision> at <commit>", and false where no line is one.
func decidedCitationOf(groups ...*ast.CommentGroup) (decision, commit string, cited bool) {
	for _, group := range groups {
		if group == nil {
			continue
		}
		for line := range strings.Lines(group.Text()) {
			if words := strings.Fields(line); len(words) == 4 && words[0] == decidedCitation && words[2] == "at" {
				return words[1], words[3], true
			}
		}
	}
	return "", "", false
}

// roundoffHome is the package that alone writes a float format's unit roundoff or machine epsilon (roundoff.F32,
// roundoff.F64 and their epsilons), a package of constants alone, so the census reads them as definitions: production's
// derived bounds and the tests' rounding bounds read them there.
const roundoffHome = "internal/roundoff"

// writtenRoundoffs lists, as file:line, each place outside roundoffHome and testdata that writes a float format's unit
// roundoff or machine epsilon: a literal equal to 2^-24 or 2^-23 once rounded to float32, or to 2^-53 or 2^-52, or
// math.Nextafter32(1, 2) - 1 and math.Nextafter(1, 2) - 1.
func writtenRoundoffs(snapshot gosyntax.Snapshot) ([]lineSite, error) {
	epsilon := func(literal *ast.BasicLit) bool {
		if literal.Kind != token.FLOAT {
			return false
		}
		value, _ := constant.Float64Val(constant.MakeFromLiteral(literal.Value, literal.Kind, 0))
		narrow := float64(float32(value))
		return narrow == math.Ldexp(1, -24) || narrow == math.Ldexp(1, -23) || value == math.Ldexp(1, -53) || value == math.Ldexp(1, -52)
	}
	nextAboveOne := func(expression ast.Expr) bool {
		call, isCall := ast.Unparen(expression).(*ast.CallExpr)
		if !isCall || len(call.Args) != 2 {
			return false
		}
		selector, isSelector := call.Fun.(*ast.SelectorExpr)
		if !isSelector || !isNamed(selector.X, "math") || selector.Sel.Name != "Nextafter" && selector.Sel.Name != "Nextafter32" {
			return false
		}
		first, isFirst := call.Args[0].(*ast.BasicLit)
		second, isSecond := call.Args[1].(*ast.BasicLit)
		return isFirst && isSecond && first.Value == "1" && second.Value == "2"
	}
	one := func(expression ast.Expr) bool {
		literal, isLiteral := ast.Unparen(expression).(*ast.BasicLit)
		return isLiteral && literal.Value == "1"
	}
	var sites []lineSite
	for _, file := range snapshot.Files {
		if strings.Contains("/"+file.Path, "/testdata/") || path.Dir(file.Path) == roundoffHome {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, fmt.Errorf("written roundoffs: parse %s: %w", file.Path, err)
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.BasicLit:
				if epsilon(typed) {
					sites = append(sites, lineSite{file.Path, file.Line(typed.Pos())})
				}
			case *ast.BinaryExpr:
				if typed.Op == token.SUB && nextAboveOne(typed.X) && one(typed.Y) {
					sites = append(sites, lineSite{file.Path, file.Line(typed.Pos())})
				}
			}
			return true
		})
	}
	return slices.Compact(sites), nil
}

// flagDefiners are the flag package's definitions a command's flag is declared by, with the number of arguments each
// takes and the place of the flag's name among them.
var flagDefiners = map[string][2]int{
	"Bool": {3, 0}, "String": {3, 0}, "Int": {3, 0}, "Int64": {3, 0}, "Uint": {3, 0}, "Uint64": {3, 0}, "Float64": {3, 0},
	"Duration": {3, 0}, "Func": {3, 0}, "BoolFunc": {3, 0}, "Var": {3, 1}, "BoolVar": {4, 1}, "StringVar": {4, 1},
	"IntVar": {4, 1}, "Int64Var": {4, 1}, "UintVar": {4, 1}, "Uint64Var": {4, 1}, "Float64Var": {4, 1},
	"DurationVar": {4, 1}, "TextVar": {4, 1},
}
