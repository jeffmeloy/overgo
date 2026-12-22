package repoanalysis

import (
	"bytes"
	"cmp"
	"fmt"
	"go/ast"
	"go/format"
	"go/token"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"overgo/internal/gosyntax"
)

type goStyleKind string

const (
	goStyleFormat      goStyleKind = "format"
	goStyleInitialism  goStyleKind = "initialism"
	goStyleGetter      goStyleKind = "getter"
	goStyleNamedResult goStyleKind = "named-result"
	goStyleNakedReturn goStyleKind = "naked-return"
	goStyleErrorText   goStyleKind = "error-text"
	goStyleImportAlias goStyleKind = "import-alias"
)

type goStyleFinding struct {
	Kind   goStyleKind
	File   string
	Line   int
	Symbol string
	Detail string
}

type goStyleReport struct {
	Source   string
	Excluded int
	Findings []goStyleFinding
}

// ValidateGoStyleDelta rejects objective findings introduced by candidate.
func ValidateGoStyleDelta(candidate, baseline gosyntax.Snapshot) error {
	current, err := goStyleCensus(candidate)
	if err != nil {
		return err
	}
	prior, err := goStyleCensus(baseline)
	if err != nil {
		return err
	}
	known := make(map[goStyleFinding]bool, len(prior.Findings))
	for _, finding := range prior.Findings {
		known[finding.key()] = true
	}
	var parts []string
	for _, finding := range current.Findings {
		if !known[finding.key()] {
			parts = append(parts, fmt.Sprintf("%s:%d:%s:%s (%s; edit: %s)", finding.File, finding.Line, finding.Kind, finding.Symbol, finding.Detail, finding.edit()))
		}
	}
	if len(parts) == 0 {
		return nil
	}
	return fmt.Errorf("new Go style findings: %s", strings.Join(parts, ", "))
}

// edit is the change that clears the finding, a command where one does.
func (f goStyleFinding) edit() string {
	switch f.Kind {
	case goStyleFormat:
		return "gofmt -w " + f.File
	case goStyleGetter:
		return "rename " + f.Symbol + " to " + strings.TrimPrefix(f.Symbol, "Get")
	case goStyleInitialism:
		bad := strings.TrimPrefix(f.Detail, "noncanonical initialism ")
		return "rename " + f.Symbol + " to " + strings.Replace(f.Symbol, bad, strings.ToUpper(bad), 1)
	case goStyleImportAlias:
		return "import " + f.Symbol + " under one name in the package, or with none"
	case goStyleErrorText:
		return "open the error text with a small letter"
	case goStyleNamedResult:
		return "drop the result names " + f.Symbol + " leaves unused"
	default:
		return "return " + f.Symbol + "'s results by value"
	}
}

func goStyleCensus(snapshot gosyntax.Snapshot) (goStyleReport, error) {
	report := goStyleReport{Source: snapshot.Identity()}
	aliases := map[string]map[string]goStyleFinding{}
	for _, source := range snapshot.Files {
		generated, err := source.Generated()
		if err != nil {
			return goStyleReport{}, err
		}
		if generated {
			report.Excluded++
			continue
		}
		file, err := source.Syntax()
		if err != nil {
			return goStyleReport{}, err
		}
		if formatted, err := format.Source(source.Data); err != nil || !bytes.Equal(formatted, source.Data) {
			report.add(source, goStyleFormat, file.Package, file.Name.Name, "source differs from gofmt")
		}
		inspectStyleFile(&report, source, file, aliases)
	}
	appendInconsistentNames(&report, aliases, goStyleImportAlias, "import alias")
	slices.SortFunc(report.Findings, func(a, b goStyleFinding) int {
		return cmp.Or(cmp.Compare(a.File, b.File), cmp.Compare(a.Line, b.Line), cmp.Compare(a.Kind, b.Kind), cmp.Compare(a.Symbol, b.Symbol))
	})
	return report, nil
}

func (f goStyleFinding) key() goStyleFinding {
	f.Line = 0
	return f
}

func inspectStyleFile(
	report *goStyleReport,
	source gosyntax.File,
	file *ast.File,
	aliases map[string]map[string]goStyleFinding,
) {
	for _, imported := range file.Imports {
		if imported.Name == nil || imported.Name.Name == "_" || imported.Name.Name == "." {
			continue
		}
		path := gosyntax.ImportPath(imported)
		rememberStyleName(aliases, path, imported.Name.Name, report.finding(source, goStyleImportAlias, imported.Pos(), path, imported.Name.Name))
	}
	for _, declaration := range file.Decls {
		switch value := declaration.(type) {
		case *ast.FuncDecl:
			inspectStyleFunction(report, source, value)
		case *ast.GenDecl:
			if !source.Test {
				inspectStyleDeclaration(report, source, value)
			}
		}
	}
}

func inspectStyleFunction(report *goStyleReport, source gosyntax.File, function *ast.FuncDecl) {
	name := function.Name.Name
	if getterMethod(function) {
		report.add(source, goStyleGetter, function.Name.Pos(), name, "getter prefix obscures the result noun")
	}
	if bad := nonCanonicalInitialism(name); bad != "" {
		report.add(source, goStyleInitialism, function.Name.Pos(), name, "noncanonical initialism "+bad)
	}
	if function.Body == nil {
		return
	}
	used := map[string]bool{}
	for node := range ast.Preorder(function.Body) {
		if identifier, ok := node.(*ast.Ident); ok {
			used[identifier.Name] = true
		}
	}
	ast.Inspect(function.Body, func(node ast.Node) bool {
		switch value := node.(type) {
		case *ast.FuncLit:
			return false
		case *ast.ReturnStmt:
			if len(value.Results) == 0 && function.Type.Results != nil {
				report.add(source, goStyleNakedReturn, value.Pos(), name, "function uses a naked return")
			}
		case *ast.CallExpr:
			inspectErrorText(report, source, value, name)
		}
		return true
	})
	if function.Type.Results != nil {
		for _, result := range function.Type.Results.List {
			for _, resultName := range result.Names {
				if resultName.Name == "result" && !used[resultName.Name] {
					report.add(source, goStyleNamedResult, resultName.Pos(), name, "named result is unused by the function body")
				}
			}
		}
	}
}

func inspectStyleDeclaration(report *goStyleReport, source gosyntax.File, declaration *ast.GenDecl) {
	for _, specification := range declaration.Specs {
		var names []*ast.Ident
		switch value := specification.(type) {
		case *ast.TypeSpec:
			names = []*ast.Ident{value.Name}
		case *ast.ValueSpec:
			names = value.Names
		}
		for _, name := range names {
			if bad := nonCanonicalInitialism(name.Name); bad != "" {
				report.add(source, goStyleInitialism, name.Pos(), name.Name, "noncanonical initialism "+bad)
			}
		}
	}
}

func inspectErrorText(report *goStyleReport, source gosyntax.File, call *ast.CallExpr, scope string) {
	selector, ok := call.Fun.(*ast.SelectorExpr)
	if !ok || len(call.Args) == 0 || (selector.Sel.Name != "New" && selector.Sel.Name != "Errorf") {
		return
	}
	packageName, ok := selector.X.(*ast.Ident)
	if !ok || packageName.Name != "errors" && packageName.Name != "fmt" {
		return
	}
	literal, ok := call.Args[0].(*ast.BasicLit)
	if !ok || literal.Kind != token.STRING {
		return
	}
	text, err := strconv.Unquote(literal.Value)
	if err != nil || text == "" {
		return
	}
	first, _ := utf8.DecodeRuneInString(text)
	if unicode.IsUpper(first) && !technicalErrorPrefix(text) {
		report.add(source, goStyleErrorText, literal.Pos(), scope, "error text starts with a capital letter")
	}
}

func technicalErrorPrefix(text string) bool {
	word := strings.Fields(text)[0]
	uppercase := 0
	for _, value := range word {
		if unicode.IsUpper(value) {
			uppercase++
		} else if unicode.IsDigit(value) {
			return true
		}
	}
	return uppercase > 1
}

func appendInconsistentNames(report *goStyleReport, groups map[string]map[string]goStyleFinding, kind goStyleKind, label string) {
	for _, names := range groups {
		if len(names) < 2 {
			continue
		}
		for name, finding := range names {
			finding.Kind = kind
			finding.Detail = fmt.Sprintf("%s %q differs within one owner", label, name)
			report.Findings = append(report.Findings, finding)
		}
	}
}

func rememberStyleName(groups map[string]map[string]goStyleFinding, owner, name string, finding goStyleFinding) {
	if groups[owner] == nil {
		groups[owner] = map[string]goStyleFinding{}
	}
	groups[owner][name] = finding
}

func (r *goStyleReport) add(source gosyntax.File, kind goStyleKind, position token.Pos, symbol, detail string) {
	r.Findings = append(r.Findings, r.finding(source, kind, position, symbol, detail))
}

func (r goStyleReport) finding(source gosyntax.File, kind goStyleKind, position token.Pos, symbol, detail string) goStyleFinding {
	return goStyleFinding{Kind: kind, File: source.Path, Line: source.Line(position), Symbol: symbol, Detail: detail}
}

func nonCanonicalInitialism(name string) string {
	for _, value := range []string{"Id", "Url", "Http", "Json", "Api", "Cpu", "Gpu", "Cuda", "Gguf"} {
		remaining := name
		for {
			_, after, found := strings.Cut(remaining, value)
			if !found {
				break
			}
			next, _ := utf8.DecodeRuneInString(after)
			if after == "" || !unicode.IsLower(next) {
				return value
			}
			remaining = after
		}
	}
	return ""
}

func getterMethod(function *ast.FuncDecl) bool {
	name := function.Name.Name
	if function.Recv == nil || !ast.IsExported(name) || !strings.HasPrefix(name, "Get") || len(name) == len("Get") {
		return false
	}
	suffix, _ := utf8.DecodeRuneInString(name[len("Get"):])
	if !unicode.IsUpper(suffix) {
		return false
	}
	if function.Type.Params != nil && len(function.Type.Params.List) != 0 {
		return false
	}
	return function.Type.Results != nil && len(function.Type.Results.List) != 0
}

func authorityFunctionName(function *ast.FuncDecl) string {
	if function == nil {
		return "<file>"
	}
	return gosyntax.FunctionName(function)
}
