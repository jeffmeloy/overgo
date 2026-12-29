package repoanalysis

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/token"
	"io"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"overgo/internal/gosyntax"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/worklease"
)

// The tracked document census answers, for every document the repository
// tracks, why it is tracked: which packages name it, embed it or write it, and
// which documents name it in their own text. Both namings are measured -- from
// syntax, and from the text of the documents -- and neither alone is enough: a
// specification that lists its evidence files is read by a tool that then
// opens each one, and no source literal ever names them. A document is kept
// only by what is measured, never by a classification of it: one that nothing
// reads cannot pass as kept, so no ledger of documents is needed.

// TrackedDocument is one document's measured naming.
type TrackedDocument struct {
	Path    string   `json:"path"`
	Writers []string `json:"writers,omitempty"`
	Readers []string `json:"readers,omitempty"`
	// Tests are the readers among Readers whose tests alone name it, whose reads compile into their own test binary.
	Tests []string `json:"tests,omitempty"`
	// Unbound are the packages whose Go reads a directory above it by a name the census cannot follow (computedReads),
	// so what reads it is not known from its readers, and UnboundTests those of them whose every such read is made by
	// their tests, which compile into their own test binary alone.
	Unbound      []string `json:"unbound,omitempty"`
	UnboundTests []string `json:"unbound_tests,omitempty"`
	// ReferencedBy are the documents whose text names this one.
	ReferencedBy []string `json:"referenced_by,omitempty"`
	// TestDeclarations are, for each test reader whose literal and computed reads all lie in declarations, the
	// names of those declarations: the code a change to it reaches, where a read outside any declaration, a //go:embed
	// line, leaves the package's tests unattributed and absent here.
	TestDeclarations map[string][]string `json:"test_declarations,omitempty"`
	// ProductionDeclarations identifies the production declarations that name this document or open it through a recorder.
	// An unattributed or computed read still covers the package.
	ProductionDeclarations map[string][]string `json:"production_declarations,omitempty"`
}

// documentNames groups the names in one declaration or an unattributed embed.
type documentNames struct {
	names, declarations []string
}

// entryDocuments are the documents a person opens first.
var entryDocuments = []string{"README.md", "skill.md", "SECURITY.md"}

// licensesRoot holds the license notices the repository carries.
const licensesRoot = "licenses/"

// WorkRecords name documents they are about -- ones a row will delete among
// them -- without reading any, so their text keeps nothing.
var WorkRecords = []string{"docs/plan.json", "docs/sqa_findings.json", "docs/api_manifest.json"}

// embedDirective opens a go:embed line; the patterns after it are read.
const embedDirective = "//go:embed "

// fileWriterCalls are the lower-case prefixes of a function that puts a file
// on disk, whichever package owns it: a call counts only when its arguments
// name a document.
var fileWriterCalls = []string{"write", "create", "openfile", "replace", "compareandswap", "outputgenerated"}

// documentsRoot and fixturesRoot are checkout roots whose bare names
// identify no individual document.
const documentsRoot, fixturesRoot = "docs", "fixtures"

// modulePrefix turns an import path of this module into a package directory.
const modulePrefix = "overgo/"

// fileNameRunes are the characters a file name continues through.
const fileNameRunes = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."

// fileNameBytes says, for each byte, whether it is one of fileNameRunes.
var fileNameBytes = sync.OnceValue(func() (table [256]bool) {
	for _, character := range []byte(fileNameRunes) {
		table[character] = true
	}
	return table
})

// TrackedDocumentCensus measures which packages name, embed or write each
// document.
func TrackedDocumentCensus(snapshot gosyntax.Snapshot, documents []string) ([]TrackedDocument, error) {
	census := make([]TrackedDocument, len(documents))
	for index, document := range documents {
		census[index].Path = document
	}
	// A test that opens a document reads it as surely as a tool does, so its
	// literals name documents; it is never the tool that generates one, so
	// what it writes -- a golden file it refreshes -- makes no writer. A test
	// names a file or a pattern, never a directory: it joins a directory to a
	// file name from its own table, the file name is what it reads, and the
	// directory alone would pass off every stray beneath it as read; where it
	// computes the name instead, what it reads is unbound (computedReads). A go:embed pattern, a test's as a package's, reads
	// what it matches, relative to its package.
	packages, goPackages := map[string][]*ast.File{}, map[string]bool{}
	literals, tested := map[string][]documentNames{}, map[string][]documentNames{}
	constantsByPackage := map[string]pathConstants{}
	for _, file := range snapshot.Files {
		pkg := path.Dir(file.Path)
		goPackages[pkg] = true
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		owner := pkg + "." + syntax.Name.Name
		if constantsByPackage[owner] == nil {
			constantsByPackage[owner] = pathConstants{}
		}
		for name, object := range syntax.Scope.Objects {
			if _, repeated := constantsByPackage[owner][name]; repeated {
				// Build variants need not assign the same value.
				constantsByPackage[owner][name] = nil
			} else if object.Kind == ast.Con {
				constantsByPackage[owner][name] = object
			}
		}
	}
	finders, err := rootFinders(snapshot)
	links, linkErr := testLinks(snapshot)
	if err = errors.Join(err, linkErr); err != nil {
		return nil, err
	}
	// A read by a name the census cannot follow is unbound in the package whose process makes it: one beneath the package's
	// own directory, which production code makes in the directory of whichever test runs it, in every package whose
	// test binary links that code (links); one from the checkout's root in the package that makes it.
	unbound := map[string]map[computedRead][]string{}
	record := func(pkg string, read computedRead, declarations []string) {
		if unbound[pkg] == nil {
			unbound[pkg] = map[computedRead][]string{}
		}
		recordDeclarations(unbound[pkg], read, declarations)
	}
	for _, file := range snapshot.Files {
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		pkg := path.Dir(file.Path)
		flow := nameFlow{pkg: pkg, imports: fileImports(syntax), finders: finders, constants: constantsByPackage[pkg+"."+syntax.Name.Name]}
		collect := func(node ast.Node, declarations []string) []string {
			for _, read := range flow.computedReads(node, file.Test, goPackages) {
				read.test = file.Test
				if read.relative {
					if !file.Test {
						for _, runner := range links[pkg] {
							other := read
							other.directory, other.test = path.Join(runner, read.directory), true
							record(runner, other, nil)
						}
					}
					read.directory = path.Join(pkg, read.directory)
				}
				record(pkg, read, declarations)
			}
			return flow.constants.stringLiterals(node)
		}
		var embedded []string
		for _, group := range syntax.Comments {
			for _, comment := range group.List {
				if patterns, found := strings.CutPrefix(comment.Text, embedDirective); found {
					for pattern := range strings.FieldsSeq(patterns) {
						embedded = append(embedded, path.Join(pkg, pattern))
					}
				}
			}
		}
		byPackage := literals
		if file.Test {
			byPackage = tested
		} else {
			packages[pkg] = append(packages[pkg], syntax)
		}
		for _, declaration := range syntax.Decls {
			declarations := declarationNames(declaration)
			read := collect(declaration, declarations)
			if file.Test {
				read = slices.DeleteFunc(read, func(name string) bool {
					return path.Ext(name) == "" && !strings.ContainsRune(name, '*') && contentDigest(name) == ""
				})
			}
			if len(read) > 0 {
				byPackage[pkg] = append(byPackage[pkg], documentNames{names: read, declarations: declarations})
			}
		}
		if len(embedded) > 0 {
			byPackage[pkg] = append(byPackage[pkg], documentNames{names: embedded})
		}
	}
	constants, index := packageStrings(packages), newDocumentIndex(documents)
	for pkg := range goPackages {
		// Reuse the same literal index for production and test code.
		declarations := func(uses []documentNames) map[int][]string {
			declared, hits := map[int][]string{}, map[int]bool{}
			for _, use := range uses {
				clear(hits)
				for _, name := range use.names {
					index.named(pkg, name, hits)
				}
				for at := range hits {
					recordDeclarations(declared, at, use.declarations)
				}
			}
			return declared
		}
		calls := func(writing bool) map[int][]string {
			var uses []documentNames
			for _, syntax := range packages[pkg] {
				uses = append(uses, documentArguments(pkg, syntax, constants, writing)...)
			}
			return declarations(uses)
		}
		writes, reads := calls(true), map[int]bool{}
		production := declarations(literals[pkg])
		for at := range production {
			reads[at] = true
		}
		for at := range writes {
			census[at].Writers = append(census[at].Writers, pkg)
			// A path declaration alone makes no reader. An embed reads the file even if it is generated.
			if len(production[at]) != 0 {
				delete(reads, at)
			}
		}
		// A recorder can also open the same file (SQA-842). Only packages
		// writing a document need this second scan to distinguish the uses.
		// Keep the calling declaration too. A path imported from a different
		// package need not occur among this package's literals.
		if len(writes) != 0 {
			for at, names := range calls(false) {
				reads[at] = true
				recordDeclarations(production, at, names)
			}
		}
		for at := range reads {
			if names := production[at]; len(names) != 0 {
				if census[at].ProductionDeclarations == nil {
					census[at].ProductionDeclarations = map[string][]string{}
				}
				census[at].ProductionDeclarations[pkg] = names
			}
		}
		for at, names := range declarations(tested[pkg]) {
			if !reads[at] {
				census[at].Tests = append(census[at].Tests, pkg)
			}
			census[at].addTestReads(pkg, names)
			reads[at] = true
		}
		for at := range reads {
			census[at].Readers = append(census[at].Readers, pkg)
		}
	}
	// A package that reads the whole checkout reads every document; where it reads one by a name the census follows too,
	// it is in that one's reach already wherever its read runs: its tests run a read of its tests, and its importers' a
	// read of its production code where it reads the document there too. Such a read leaves no reader unknown.
	walked, production := make([]bool, len(census)), make([]bool, len(census))
	var touched []int
	for pkg, computed := range unbound {
		declared := map[int][]string{}
		for read, names := range computed {
			index.beneath(read.directory, func(at int) {
				doc := &census[at]
				if production[at] || !strings.HasSuffix(doc.Path, read.suffix) || read.direct && path.Dir(doc.Path) != read.directory {
					return
				}
				if read.directory == wholeCheckout && slices.Contains(doc.Readers, pkg) && (read.test || !slices.Contains(doc.Tests, pkg)) {
					// The package is already known, but a different declaration may
					// read this file through the checkout walk.
					if read.test {
						doc.addTestReads(pkg, names)
					} else {
						delete(doc.ProductionDeclarations, pkg)
					}
					return
				}
				if read.test {
					recordDeclarations(declared, at, names)
				}
				if !walked[at] {
					walked[at] = true
					touched = append(touched, at)
				}
				production[at] = !read.test
			})
		}
		for _, at := range touched {
			doc := &census[at]
			doc.Unbound = append(doc.Unbound, pkg)
			if !production[at] {
				doc.UnboundTests = append(doc.UnboundTests, pkg)
				doc.addTestReads(pkg, declared[at])
			}
			walked[at], production[at] = false, false
		}
		touched = touched[:0]
	}
	for index := range census {
		for _, packages := range []*[]string{&census[index].Writers, &census[index].Readers, &census[index].Tests, &census[index].Unbound, &census[index].UnboundTests} {
			slices.Sort(*packages)
		}
	}
	return census, nil
}

// recordDeclarations accumulates distinct paths to one reader. An
// unattributed read dominates and one read may cover several documents.
func recordDeclarations[K comparable](byKey map[K][]string, key K, names []string) {
	if previous, held := byKey[key]; !held || len(names) == 0 {
		byKey[key] = names
	} else if len(previous) != 0 {
		byKey[key] = slices.Concat(previous, names)
	}
}

// addTestReads combines direct and computed reads. Missing attribution
// on any path requires the reader's entire test package.
func (doc *TrackedDocument) addTestReads(pkg string, names []string) {
	if doc.TestDeclarations == nil {
		doc.TestDeclarations = map[string][]string{}
	}
	recordDeclarations(doc.TestDeclarations, pkg, names)
}

// declarationNames are the names a package-level declaration declares, as a change to what it names
// reaches the tests that name them: a function's, and a method's with its receiver's type, and each name a general
// declaration declares.
func declarationNames(declaration ast.Decl) (names []string) {
	switch typed := declaration.(type) {
	case *ast.FuncDecl:
		return []string{gosyntax.FunctionName(typed)}
	case *ast.GenDecl:
		for _, spec := range typed.Specs {
			switch spec := spec.(type) {
			case *ast.ValueSpec:
				for _, name := range spec.Names {
					names = append(names, name.Name)
				}
			case *ast.TypeSpec:
				names = append(names, spec.Name.Name)
			}
		}
	}
	return names
}

// computedRead is where a package reads documents by a name the census cannot follow: every document beneath
// directory whose path ends in suffix (any, where it is empty), the directory a path from the reading package's own
// where it is relative and from the checkout's root otherwise, wholeCheckout naming the root itself; test says a test
// makes the read. A direct listing reaches only immediate children.
type computedRead struct {
	directory, suffix      string
	relative, test, direct bool
}

// wholeCheckout is the directory of a read from the checkout's root by a wholly computed name: every document. No
// path joins to it, so no read of a directory a path names is taken for it.
const wholeCheckout = ""

// goModule is the file that marks the checkout's root: a function that returns a directory it finds holding it
// returns the root (rootFinders).
const goModule = "go.mod"

// rootFinders measures, over snapshot, the functions that return the checkout's root, as "<package directory>.<name>":
// those whose first result is a directory they join to goModule.
func rootFinders(snapshot gosyntax.Snapshot) (map[string]bool, error) {
	finders := map[string]bool{}
	for _, file := range snapshot.Files {
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		for _, declaration := range syntax.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			marked, returned := map[*ast.Object]bool{}, map[*ast.Object]bool{}
			ast.Inspect(function.Body, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.CallExpr:
					if !joins(typed) || len(typed.Args) != 2 {
						return true
					}
					name, isLiteral := stringLiteral(typed.Args[1])
					if directory, isIdent := typed.Args[0].(*ast.Ident); isIdent && directory.Obj != nil && isLiteral && name == goModule {
						marked[directory.Obj] = true
					}
				case *ast.ReturnStmt:
					if len(typed.Results) > 0 {
						if result, isIdent := typed.Results[0].(*ast.Ident); isIdent && result.Obj != nil {
							returned[result.Obj] = true
						}
					}
				}
				return true
			})
			name := path.Dir(file.Path) + "." + function.Name.Name
			for object := range marked {
				finders[name] = finders[name] || returned[object]
			}
		}
	}
	return finders, nil
}

// testLinks are, for each package of snapshot, the other packages whose test binary links it: through their tests'
// imports and their own, and the production imports those reach.
func testLinks(snapshot gosyntax.Snapshot) (map[string][]string, error) {
	imports, tests, packages := map[string][]string{}, map[string][]string{}, map[string]bool{}
	for _, file := range snapshot.Files {
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		pkg := path.Dir(file.Path)
		packages[pkg] = true
		for _, imported := range fileImports(syntax) {
			if file.Test {
				tests[pkg] = append(tests[pkg], imported)
			} else {
				imports[pkg] = append(imports[pkg], imported)
			}
		}
	}
	links := map[string][]string{}
	for pkg := range packages {
		for imported := range linked(slices.Concat(imports[pkg], tests[pkg]), imports) {
			if imported != pkg {
				links[imported] = append(links[imported], pkg)
			}
		}
	}
	return links, nil
}

// linked are the packages from, and every package their production code imports, to the end.
func linked(from []string, imports map[string][]string) map[string]bool {
	seen := map[string]bool{}
	for pending := from; len(pending) > 0; {
		pkg := pending[0]
		pending = pending[1:]
		if !seen[pkg] {
			seen[pkg] = true
			pending = append(pending, imports[pkg]...)
		}
	}
	return seen
}

// fileImports maps each package syntax imports by the name it is used by to its import path, a package of this module's
// as its directory.
func fileImports(syntax *ast.File) map[string]string {
	imports := map[string]string{}
	for _, spec := range syntax.Imports {
		imported := gosyntax.ImportPath(spec)
		imported = strings.TrimPrefix(imported, modulePrefix)
		local := path.Base(imported)
		if spec.Name != nil {
			local = spec.Name.Name
		}
		imports[local] = imported
	}
	return imports
}

// computedReads are the places a file of pkg reads by a name the census cannot follow, each directory as a path from the
// package's directory and, where production code spells it as one or a join roots it in a computed path, from the
// repository's root: a literal that names a directory, as os.ReadDir("testdata"), filepath.WalkDir and a variable
// holding it read it; the literal arguments of a path join that a computed one follows, as filepath.Join("testdata",
// row.name+".json") and filepath.Join(root, "internal", name, "doc.go"), reading what ends in the literals after it; the
// directory a path-like literal carries before a name it is concatenated with or formats, as "testdata/" + name +
// ".json" and "testdata/%s.json", reading what ends in the literal after the last computed part; such a name with an
// extension and no directory, which resolves in the package's directory as a test runs; and "." handed to a function
// that reads a directory. A literal that spells a document's whole path, or a join of literals alone, names
// that document, and the census follows it (stringLiterals), as it follows a literal of production code that names a
// directory, whose reader reads every document beneath it. A literal of dots and slashes alone is a check of a path,
// and one that names a directory holding Go (goPackages) names its package, as an import path or a go test pattern does:
// a read of either goes through a join or a directory reader.
func (flow nameFlow) computedReads(node ast.Node, test bool, goPackages map[string]bool) (reads []computedRead) {
	pkg := flow.pkg
	add := func(name, suffix string, rooted bool) {
		if name = strings.TrimSuffix(name, "/"); name == "" || name == "." {
			return
		}
		reads = append(reads, computedRead{directory: path.Clean(name), suffix: suffix, relative: true})
		root, _, _ := strings.Cut(path.Clean(name), "/")
		if rooted || !test && strings.Contains(name, "/") || root == fixturesRoot || root == documentsRoot || root == assetsRoot {
			reads = append(reads, computedRead{directory: path.Clean(name), suffix: suffix})
		}
	}
	// computed is where a name made from the path-like literal it starts with and the one it ends with is read: beneath
	// the first's directory, or where the name has an extension and no directory, beneath the package's own, which a
	// test runs in and so reads such a name from, its package's code too.
	computed := func(prefix, suffix string) {
		if at := strings.LastIndex(prefix, "/"); at >= 0 {
			add(prefix[:at], suffix, false)
		} else if path.Ext(suffix) == suffix && suffix != "." && suffix != "" {
			reads = append(reads, computedRead{directory: ".", suffix: suffix, relative: true})
		}
	}
	consumed, joined := map[ast.Expr]bool{}, map[ast.Expr]bool{}
	ast.Inspect(node, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.ImportSpec:
			return false
		case *ast.CallExpr:
			if joins(typed) {
				var runs [][]string
				computes := []bool{}
				for _, argument := range typed.Args {
					value, isLiteral := flow.constants.value(argument)
					if isLiteral && len(computes) > 0 && !computes[len(computes)-1] {
						runs[len(runs)-1] = append(runs[len(runs)-1], value)
					} else {
						runs, computes = append(runs, []string{value}), append(computes, !isLiteral)
					}
					consumed[argument] = true
					for _, part := range concatenated(argument) {
						consumed[part] = true
					}
				}
				// Each run of literals a computed argument follows is read beneath, of what ends in the literals that end
				// the join; a run that ends a join after a computed argument is a path from that one.
				suffix := ""
				if last := len(runs) - 1; last > 0 && !computes[last] {
					suffix = "/" + path.Join(runs[last]...)
				} else if last >= 0 && computes[last] {
					parts := concatenated(typed.Args[len(typed.Args)-1])
					for _, part := range slices.Backward(parts) {
						value, literal := flow.constants.value(part)
						if !literal {
							break
						}
						suffix = value + suffix
					}
				}
				for at, run := range runs {
					switch {
					case computes[at]:
					case at < len(runs)-1:
						add(path.Join(run...), suffix, at > 0)
					case at > 0 && !(strings.HasPrefix(run[0], "./") && goPackages[path.Join(run...)]):
						add(path.Join(run...), "", true)
					}
				}
				// The checkout's root, as literals that climb to it or a computed name holding it, joined to names all
				// computed, none from a literal, a parameter or a declaration of a package, reads anything in the
				// checkout that ends in the literal completing the last.
				if len(runs) > 0 && len(typed.Args) > len(runs[0]) {
					climbs, rest := !computes[0] && path.Join(pkg, path.Join(runs[0]...)) == ".", typed.Args[len(runs[0]):]
					if (climbs || computes[0] && flow.root(typed.Args[0])) && !slices.ContainsFunc(rest, flow.bound) {
						parts := concatenated(rest[len(rest)-1])
						ending, _ := stringLiteral(parts[len(parts)-1])
						reads = append(reads, computedRead{directory: wholeCheckout, suffix: ending})
					}
				}
			}
			if selector, isSelector := typed.Fun.(*ast.SelectorExpr); isSelector && slices.Contains(directoryReaders, selector.Sel.Name) {
				for _, argument := range typed.Args {
					if value, ok := flow.constants.value(argument); ok && (path.Clean(value) == "." || selector.Sel.Name == "ReadDir") {
						consumed[argument] = true
						reads = append(reads, computedRead{directory: path.Clean(value), relative: true, direct: selector.Sel.Name == "ReadDir"})
					}
				}
			}
		case *ast.BinaryExpr:
			parts := concatenated(typed)
			if typed.Op != token.ADD || joined[typed] || !slices.ContainsFunc(parts, func(part ast.Expr) bool { _, isLiteral := flow.constants.value(part); return !isLiteral }) {
				return true
			}
			// The chain's own links are read with it, not again as a chain of their own.
			for link := typed.X; ; {
				if paren, isParen := link.(*ast.ParenExpr); isParen {
					link = paren.X
					continue
				}
				inner, isChain := link.(*ast.BinaryExpr)
				if !isChain || inner.Op != token.ADD {
					break
				}
				joined[inner], link = true, inner.X
			}
			prefix, suffix, computes, paths := "", "", false, true
			for _, part := range parts {
				value, isLiteral := flow.constants.value(part)
				if !isLiteral {
					computes, suffix = true, ""
					continue
				}
				consumed[part], paths = true, paths && pathLike(value)
				if !computes {
					prefix += value
				} else {
					suffix += value
				}
			}
			if paths && (!consumed[typed] || strings.Contains(prefix, "/")) {
				computed(prefix, suffix)
			}
		case *ast.BasicLit:
			value, isLiteral := stringLiteral(typed)
			switch {
			case !isLiteral || consumed[typed] || !pathLike(value) || strings.Trim(value, "./") == "":
			case strings.Contains(value, "%"):
				format, _, _ := strings.Cut(value, "%")
				verb := strings.TrimLeftFunc(value[strings.LastIndex(value, "%"):], func(r rune) bool { return !unicode.IsLetter(r) })
				_, size := utf8.DecodeRuneInString(verb)
				computed(format, verb[size:])
			case !test && strings.ContainsAny(value, "./"):
			default:
				if directory := path.Join(pkg, value); !goPackages[directory] {
					reads = append(reads, computedRead{directory: directory})
				}
			}
		}
		return true
	})
	return reads
}

// nameFlow follows where a name a file of pkg reads by comes from: imports are the file's, by the name it uses each by,
// and finders the functions that return the checkout's root (rootFinders).
type nameFlow struct {
	pkg       string
	imports   map[string]string
	finders   map[string]bool
	constants pathConstants
}

// given is the expression a local name was declared with, and whether the name holds its first value: a call that
// returns several, or a range, gives each of the names it declares.
func given(name *ast.Ident) (value ast.Expr, first, found bool) {
	if name.Obj == nil {
		return nil, false, false
	}
	var targets, values []ast.Expr
	switch declaration := name.Obj.Decl.(type) {
	case *ast.AssignStmt:
		targets, values = declaration.Lhs, declaration.Rhs
	case *ast.ValueSpec:
		for _, target := range declaration.Names {
			targets = append(targets, target)
		}
		values = declaration.Values
	}
	for at, target := range targets {
		if declared, isIdent := target.(*ast.Ident); isIdent && declared.Name == name.Name {
			switch len(values) {
			case len(targets):
				return values[at], true, true
			case 1:
				return values[0], at == 0, true
			}
			return nil, false, false
		}
	}
	return nil, false, false
}

// root says expression holds the checkout's root: a literal that climbs from the package's directory to it, a call of a
// function that returns it (rootFinders), or a name declared with either.
func (flow nameFlow) root(expression ast.Expr) bool {
	switch typed := ast.Unparen(expression).(type) {
	case *ast.BasicLit:
		value, isLiteral := stringLiteral(typed)
		return isLiteral && value != "" && path.Join(flow.pkg, value) == "."
	case *ast.CallExpr:
		switch callee := typed.Fun.(type) {
		case *ast.Ident:
			return flow.finders[flow.pkg+"."+callee.Name]
		case *ast.SelectorExpr:
			owner, isIdent := callee.X.(*ast.Ident)
			return isIdent && owner.Obj == nil && flow.finders[flow.imports[owner.Name]+"."+callee.Sel.Name]
		}
	case *ast.Ident:
		value, first, found := given(typed)
		return found && first && flow.root(value)
	}
	return false
}

// bound says the census follows the name expression makes from where it is written: it is made with a literal that
// could spell a path, a parameter a caller names it by, or a declaration of a package; a computed name a literal
// completes is a stem whose caller's literal names no document.
func (flow nameFlow) bound(expression ast.Expr) bool {
	switch typed := ast.Unparen(expression).(type) {
	case *ast.BasicLit:
		// An empty one, as an empty composite, declares a name filled where the census does not follow it.
		value, isLiteral := stringLiteral(typed)
		return isLiteral && (value == "" || strings.Trim(value, "./") != "" && strings.Trim(value, fileNameRunes+"/%*") == "")
	case *ast.BinaryExpr:
		parts := concatenated(typed)
		for at, part := range parts {
			if _, isLiteral := stringLiteral(part); isLiteral && slices.ContainsFunc(parts[:at], func(made ast.Expr) bool { _, isLiteral := stringLiteral(made); return !isLiteral }) {
				return false
			}
		}
		return slices.ContainsFunc(parts, flow.bound)
	case *ast.Ident:
		if typed.Obj == nil {
			return true
		}
		if parameter, isParameter := typed.Obj.Decl.(*ast.Field); isParameter {
			switch parameter.Type.(type) {
			case *ast.Ident, *ast.ArrayType, *ast.MapType, *ast.Ellipsis:
				return true
			}
			return false
		}
		value, _, found := given(typed)
		return !found || flow.bound(value)
	case *ast.CallExpr:
		if slices.ContainsFunc(typed.Args, flow.bound) {
			return true
		}
		switch callee := typed.Fun.(type) {
		case *ast.CallExpr:
			return flow.bound(callee)
		case *ast.SelectorExpr:
			owner, isIdent := callee.X.(*ast.Ident)
			return !(isIdent && owner.Obj == nil) && flow.bound(callee.X)
		}
	case *ast.SelectorExpr:
		owner, isIdent := typed.X.(*ast.Ident)
		return isIdent && owner.Obj == nil || flow.bound(typed.X)
	case *ast.UnaryExpr:
		return flow.bound(typed.X)
	case *ast.IndexExpr:
		return flow.bound(typed.X)
	case *ast.StarExpr:
		return flow.bound(typed.X)
	case *ast.CompositeLit:
		return len(typed.Elts) == 0 || slices.ContainsFunc(typed.Elts, flow.bound)
	case *ast.KeyValueExpr:
		return flow.bound(typed.Key) || flow.bound(typed.Value)
	}
	return false
}

// directoryReaders are the functions, whatever package owns them, that read a directory they are handed: "." handed to
// one reads the package's own.
var directoryReaders = []string{"ReadDir", "WalkDir", "Walk", "Glob", "DirFS"}

// pathLike says a literal could spell a path or a part of one: file name characters, slashes and formatting verbs,
// and nothing a sentence holds.
func pathLike(value string) bool {
	return value != "" && strings.Trim(value, fileNameRunes+"/%") == ""
}

// joins says call is filepath.Join or path.Join.
func joins(call *ast.CallExpr) bool {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector || selector.Sel.Name != "Join" {
		return false
	}
	owner, isIdent := selector.X.(*ast.Ident)
	return isIdent && (owner.Name == "filepath" || owner.Name == "path")
}

// stringLiteral is the value of expression where it is a string literal.
func stringLiteral(expression ast.Expr) (string, bool) {
	literal, isLiteral := expression.(*ast.BasicLit)
	if !isLiteral || literal.Kind != token.STRING {
		return "", false
	}
	value, err := strconv.Unquote(literal.Value)
	return value, err == nil
}

// concatenated are the operands of a chain of + in order, a parenthesized chain's among them.
func concatenated(expression ast.Expr) []ast.Expr {
	switch typed := expression.(type) {
	case *ast.ParenExpr:
		return concatenated(typed.X)
	case *ast.BinaryExpr:
		if typed.Op == token.ADD {
			return append(concatenated(typed.X), concatenated(typed.Y)...)
		}
	}
	return []ast.Expr{expression}
}

// pathConstants holds the package's string constants for paths built across files.
// A local declaration shadows the package name even when its value is unknown.
type pathConstants map[string]*ast.Object

func (constants pathConstants) value(expr ast.Expr) (string, bool) {
	switch typed := ast.Unparen(expr).(type) {
	case *ast.Ident:
		id := *typed
		if id.Obj == nil {
			id.Obj = constants[id.Name]
		}
		if id.Obj != nil && id.Obj.Kind == ast.Con {
			if value, _, found := given(&id); found {
				return stringLiteral(value)
			}
		}
	case *ast.BinaryExpr:
		if typed.Op == token.ADD {
			left, l := constants.value(typed.X)
			right, r := constants.value(typed.Y)
			return left + right, l && r
		}
	}
	return stringLiteral(expr)
}

// stringLiterals returns the string literals beneath node that could name a
// document: a path, a pattern or a file name, and the path a call of
// filepath.Join or path.Join spells by the literals it ends with, as a test
// that joins the checkout's root to "docs", "verification" and a file's name
// reads that file. Import paths name packages.
func (constants pathConstants) stringLiterals(node ast.Node) (names []string) {
	ast.PreorderStack(node, nil, func(node ast.Node, stack []ast.Node) bool {
		switch typed := node.(type) {
		case *ast.ImportSpec:
			return false
		case *ast.CallExpr:
			if joined := constants.joinedLiterals(typed); strings.Contains(joined, "/") {
				names = append(names, joined)
			}
		case *ast.BinaryExpr:
			if value, ok := constants.value(typed); ok && strings.Contains(value, "/") {
				names = append(names, value)
			}
		case *ast.BasicLit:
			if typed.Kind == token.STRING {
				// A literal compared with a status path classifies the name.
				// Keep actual reads nested inside either operand.
				if len(stack) != 0 {
					if op, ok := stack[len(stack)-1].(*ast.BinaryExpr); ok && (op.Op == token.EQL || op.Op == token.NEQ) {
						return false
					}
				}
				if value := gosyntax.Unquoted(typed); strings.ContainsAny(value, "./") || contentDigest(value) != "" {
					names = append(names, value)
				}
			}
		}
		return true
	})
	return names
}

// joinedLiterals is the path a call of filepath.Join or path.Join spells by the string literals it ends with, joined
// by slashes; nothing for any other call or one that ends in no literal.
func (constants pathConstants) joinedLiterals(call *ast.CallExpr) string {
	if !joins(call) {
		return ""
	}
	var parts []string
	for _, argument := range slices.Backward(call.Args) {
		value, isLiteral := constants.value(argument)
		if !isLiteral {
			break
		}
		parts = append([]string{value}, parts...)
	}
	// Keep a relative Go package pattern as written. Cleaning away
	// its leading dot would turn a package import into a subtree read.
	if len(parts) == 1 {
		return parts[0]
	}
	return path.Join(parts...)
}

// packageStrings maps each package-level constant or variable, as
// "<package directory>.<name>", to the string literals of its value: a
// document's path is declared once and written somewhere else by that name.
func packageStrings(packages map[string][]*ast.File) map[string][]string {
	constants := map[string][]string{}
	for pkg, files := range packages {
		for _, syntax := range files {
			for _, declaration := range syntax.Decls {
				general, isGeneral := declaration.(*ast.GenDecl)
				if !isGeneral {
					continue
				}
				for _, spec := range general.Specs {
					value, isValue := spec.(*ast.ValueSpec)
					for index := 0; isValue && index < min(len(value.Names), len(value.Values)); index++ {
						constants[pkg+"."+value.Names[index].Name] = pathConstants(nil).stringLiterals(value.Values[index])
					}
				}
			}
		}
	}
	return constants
}

// documentArguments returns names passed to file writers or, when writing
// is false, to calls outside writers that may read the document. A name
// reaches the call as a literal, as a package-level name of this package or an
// imported one, or as a local variable assigned from either; each top-level
// declaration starts with no locals, so one function's variable is not
// another's.
func documentArguments(pkg string, syntax *ast.File, constants map[string][]string, writing bool) (uses []documentNames) {
	imports := fileImports(syntax)
	for _, declaration := range syntax.Decls {
		var arguments []string
		locals := map[string][]string{}
		resolve := func(node ast.Node) (names []string) {
			ast.Inspect(node, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.SelectorExpr:
					if owner, isIdent := typed.X.(*ast.Ident); isIdent {
						names = append(names, constants[imports[owner.Name]+"."+typed.Sel.Name]...)
					}
				case *ast.Ident:
					names = append(append(names, locals[typed.Name]...), constants[pkg+"."+typed.Name]...)
				}
				return true
			})
			return append(names, pathConstants(nil).stringLiterals(node)...)
		}
		ast.Inspect(declaration, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.AssignStmt:
				for index := 0; index < min(len(typed.Lhs), len(typed.Rhs)); index++ {
					target, isIdent := typed.Lhs[index].(*ast.Ident)
					if !isIdent {
						continue
					}
					// Each name once: a variable assigned from itself in a
					// loop would otherwise double what it carries every time.
					carried := append(locals[target.Name], resolve(typed.Rhs[index])...)
					slices.Sort(carried)
					locals[target.Name] = slices.Compact(carried)
				}
			case *ast.CallExpr:
				if callsFileWriter(typed.Fun, imports) != writing {
					// A path constructed only for a write is no read.
					return writing
				}
				if !writing && joins(typed) {
					return false
				}
				for _, argument := range typed.Args {
					arguments = append(arguments, resolve(argument)...)
				}
			}
			return true
		})
		if len(arguments) != 0 {
			uses = append(uses, documentNames{names: arguments, declarations: declarationNames(declaration)})
		}
	}
	return uses
}

// callsFileWriter reports whether the callee is named as a file writer is: a
// function of this package or of an imported one. A method is not one -- a
// stream that is written to takes bytes that may mention a document, never
// the path of one.
func callsFileWriter(callee ast.Expr, imports map[string]string) bool {
	name := ""
	switch typed := callee.(type) {
	case *ast.Ident:
		name = typed.Name
	case *ast.SelectorExpr:
		if owner, isIdent := typed.X.(*ast.Ident); isIdent && imports[owner.Name] != "" {
			name = typed.Sel.Name
		}
	}
	name = strings.ToLower(name)
	return slices.ContainsFunc(fileWriterCalls, func(prefix string) bool { return strings.HasPrefix(name, prefix) })
}

// scopedBasename reports whether pkg may name document by its bare file name
// alone: a file living beneath pkg's own directory (such as pkg/testdata/ or
// //go:embed), or a content-addressed file whose stem is a 64-hex SHA-256
// digest. Other documents, fixtures included, require a path that resolves to
// them.
func scopedBasename(pkg, document string) bool {
	return strings.HasPrefix(document, pkg+"/") || contentDigest(document) != ""
}

// manifestExtensions are the structured data document extensions whose text
// references represent machine-read manifests (such as fixture JSON naming raw
// golden tensors), as opposed to human prose links (.md, .txt, .svg).
var manifestExtensions = []string{".json", ".jsonl"}

// documentIndex finds the documents a literal of a package names by looking them up, where the census had tested
// every document against every literal of every package (ratchet-review: that census took 9 s of each whole-tree check
// and of each landing that read it). A literal names a document by its repository path, by a pattern it matches, by a
// directory above it, or -- for fixtures, package-local files, and SHA-256 content-addressed files -- by its bare file
// name; a document whose path a literal carries from a boundary on, as a sentence may carry it, is named too.
type documentIndex struct {
	// documents are the documents by their place in the census, paths the same in order, and at each one's place.
	documents, paths []string
	at               map[string]int
	addressed        []bool
	// bases and digests are the documents by their file name and by the digest they are named by; segments those with
	// a directory by their first segment, where a carried path starts; and plain those a segment cannot find, which
	// every literal is searched for.
	bases, digests, segments map[string][]int
	plain                    []int
}

// newDocumentIndex indexes documents, each by its place in the census.
func newDocumentIndex(documents []string) documentIndex {
	index := documentIndex{documents: documents, paths: slices.Sorted(slices.Values(documents)), at: map[string]int{}, addressed: make([]bool, len(documents)),
		bases: map[string][]int{}, digests: map[string][]int{}, segments: map[string][]int{}}
	for at, document := range documents {
		index.at[document] = at
		index.bases[path.Base(document)] = append(index.bases[path.Base(document)], at)
		if digest := contentDigest(document); digest != "" {
			index.addressed[at] = true
			index.digests[digest] = append(index.digests[digest], at)
		}
		segment, _, nested := strings.Cut(document, "/")
		if !nested || strings.Trim(segment, fileNameRunes) != "" {
			index.plain = append(index.plain, at)
			continue
		}
		index.segments[segment] = append(index.segments[segment], at)
	}
	return index
}

// carried adds to into the places of the documents whose paths text carries from a boundary on (carriesPath): where
// the run of file name characters at a boundary is a document's first segment, and wherever a document no segment
// indexes is found.
func (index documentIndex) carried(text string, into map[int]bool) {
	names := fileNameBytes()
	for from := range len(text) {
		if from > 0 && names[text[from-1]] {
			continue
		}
		end := from
		for end < len(text) && names[text[end]] {
			end++
		}
		for _, at := range index.segments[text[from:end]] {
			if strings.HasPrefix(text[from:], index.documents[at]) {
				into[at] = true
			}
		}
	}
	for _, at := range index.plain {
		if carriesPath(text, index.documents[at]) {
			into[at] = true
		}
	}
}

// named adds to into the places of the documents name, a literal of pkg, names.
func (index documentIndex) named(pkg, name string, into map[int]bool) {
	for _, at := range index.digests[name] {
		into[at] = true
	}
	for _, at := range index.bases[name] {
		if scopedBasename(pkg, index.documents[at]) {
			into[at] = true
		}
	}
	if at, held := index.at[path.Join(pkg, name)]; held {
		into[at] = true
	}
	index.carried(name, into)
	if strings.ContainsRune(name, '*') {
		// A bare glob names files in the package. Only a qualified
		// path can also name files relative to the checkout.
		patterns := []string{path.Join(pkg, name)}
		if strings.ContainsRune(name, '/') && name != patterns[0] {
			patterns = append(patterns, name)
		}
		for _, pattern := range patterns {
			for document, at := range index.at {
				if matched, err := path.Match(pattern, document); matched && !errors.Is(err, path.ErrBadPattern) {
					into[at] = true
				}
			}
		}
	}
	switch directory := strings.TrimSuffix(name, "/"); directory {
	case wholeCheckout, documentsRoot, fixturesRoot, ".github":
		// Git status classifiers name these roots without opening their contents.
	default:
		index.beneath(directory, func(at int) { into[at] = true })
	}
}

// beneath visits only the indexed subtree. A walk never opens a digest-named file.
func (index documentIndex) beneath(directory string, visit func(int)) {
	prefix := directory
	if directory != wholeCheckout {
		prefix += "/"
	}
	for _, document := range index.paths[sort.SearchStrings(index.paths, prefix):] {
		if !strings.HasPrefix(document, prefix) {
			break
		}
		if at := index.at[document]; !index.addressed[at] {
			visit(at)
		}
	}
}

// hexDigits are the characters a digest written in a text continues through.
const hexDigits = "0123456789abcdefABCDEF"

// contentDigest returns the SHA-256 a document is named by, its file name
// without the extension, or nothing when it is named otherwise. Such a file
// is opened by a name computed from the store or written in a record, never
// by a walk of its directory, so the directory reads none: one that its last
// record stops naming is left unread, and refused.
func contentDigest(document string) string {
	name := strings.TrimSuffix(path.Base(document), path.Ext(document))
	if len(name) != hex.EncodedLen(sha256.Size) || strings.Trim(name, hexDigits) != "" {
		return ""
	}
	return name
}

// carriesPath reports whether text carries the path starting at a boundary: a
// sentence may carry it, the tail of another file's name may not.
func carriesPath(text, document string) bool {
	for from := 0; ; {
		at := strings.Index(text[from:], document)
		if at < 0 {
			return false
		}
		if at += from; at == 0 || !strings.ContainsRune(fileNameRunes, rune(text[at-1])) {
			return true
		}
		from = at + len(document)
	}
}

// textDocuments are the extensions of a document whose text can name another.
var textDocuments = []string{".json", ".jsonl", ".md", ".txt", ".svg"}

// DocumentReferences records, on each document, the documents whose text names
// it: by its repository path, or by its path from the naming document's own
// directory, as a link in a report is written. Source syntax cannot see this
// channel -- a specification that lists its evidence files is read by a tool
// that then opens every file it lists -- so a document is read when code names
// it or when a document that is read names it. A document named by the digest
// of its bytes is named by a text that carries the digest, however it writes
// the rest: a record binds an output by its identity and never by a path.
func DocumentReferences(census []TrackedDocument, read func(document string) ([]byte, error)) error {
	referrers := make([]string, len(census))
	for at, document := range census {
		referrers[at] = document.Path
	}
	return referencesOnto(referrers, census, read)
}

// externalModelFile recognizes a bare name only when every occurrence belongs
// to a model inventory or pinned citation. Keep mixed and ambiguous references
// attached to the checkout. Relative paths are resolved separately.
func externalModelFile(content []byte, name string) (bool, error) {
	if strings.Contains(name, "/") {
		return false, nil
	}
	validDigest := func(digest string) bool {
		return len(digest) == hex.EncodedLen(sha256.Size) && strings.Trim(digest, hexDigits) == ""
	}
	pinned := func(source, revision, digest string) bool {
		return strings.HasPrefix(source, "https://") && worklease.ValidCommit(revision) && validDigest(digest)
	}
	// Count decoded keys and values, including repeated keys. An escape in
	// a prompt is harmless, but an escaped second path may be local.
	mentions := bytes.Count(content, []byte(name))
	if bytes.ContainsRune(content, '\\') {
		mentions = 0
		decoder := json.NewDecoder(bytes.NewReader(content))
		for {
			token, err := decoder.Token()
			if err == io.EOF {
				break
			}
			if err != nil {
				return false, err
			}
			if text, ok := token.(string); ok {
				mentions += strings.Count(text, name)
			}
		}
	}
	if bytes.HasPrefix(bytes.TrimSpace(content), []byte("[")) {
		var registry []struct {
			Repository string `json:"source_repository"`
			Commit     string `json:"source_commit"`
			License    struct{ Path, Artifact string }
		}
		if err := json.Unmarshal(content, &registry); err != nil {
			return false, err
		}
		for _, model := range registry {
			if digest, file := strings.CutPrefix(model.License.Artifact, "file:sha256:"); file && model.License.Path == name && pinned(model.Repository, model.Commit, digest) {
				mentions--
			}
		}
		return mentions == 0, nil
	}
	if mentions != 1 {
		return false, nil
	}
	var inventory struct {
		Directory string `json:"model_dir"`
		Members   []struct {
			Name  string
			Bytes *int64
		} `json:"model_files"`
		Source, Revision string
		ModelSource      struct{ Repository, Commit string } `json:"model_source"`
		Files            json.RawMessage
	}
	if err := json.Unmarshal(content, &inventory); err != nil {
		return false, err
	}
	if dir := inventory.Directory; strings.HasPrefix(dir, "models/") && path.Clean(dir) == dir {
		for _, member := range inventory.Members {
			if member.Name == name && member.Bytes != nil && *member.Bytes >= 0 {
				return true, nil
			}
		}
	}
	if source, rest, ok := strings.Cut(inventory.Source, " at "); ok && strings.HasPrefix(source, "https://") {
		commit, citation, _ := strings.Cut(rest, ", ")
		if worklease.ValidCommit(commit) && (citation == name || strings.HasPrefix(citation, name+",")) {
			return true, nil
		}
	}
	if bytes.HasPrefix(inventory.Files, []byte("{")) {
		var files map[string]string
		if err := json.Unmarshal(inventory.Files, &files); err != nil {
			return false, err
		}
		if !worklease.ValidCommit(inventory.Revision) || files[name] == "" {
			return false, nil
		}
		for _, digest := range files {
			if !validDigest(digest) {
				return false, nil
			}
		}
		return true, nil
	}
	if len(inventory.Files) == 0 {
		return false, nil
	}
	var files []struct{ Path, SHA256, Artifact string }
	if err := json.Unmarshal(inventory.Files, &files); err != nil {
		return false, err
	}
	for _, file := range files {
		if file.Path != name {
			continue
		}
		source, revision, digest := inventory.Source, inventory.Revision, file.SHA256
		if id, recorded := strings.CutPrefix(file.Artifact, "file:sha256:"); recorded {
			source, revision, digest = inventory.ModelSource.Repository, inventory.ModelSource.Commit, id
		}
		return pinned(source, revision, digest), nil
	}
	return false, nil
}

// referencesOnto records on each of targets the documents of referrers whose text names it (DocumentReferences).
func referencesOnto(referrers []string, targets []TrackedDocument, read func(document string) ([]byte, error)) error {
	documents := make([]string, len(targets))
	for at, document := range targets {
		documents[at] = document.Path
	}
	index := newDocumentIndex(documents)
	for _, referrer := range referrers {
		if !slices.Contains(textDocuments, path.Ext(referrer)) {
			continue
		}
		content, err := read(referrer)
		if err != nil {
			return fmt.Errorf("document references: %w", err)
		}
		// A document named by its digest is named where a run of the text's hexadecimal digits is the digest whole, as an
		// output identity, a path or a file name carries it, a longer run that holds it being another number; any other
		// by its path, or by its path from the referrer's directory beneath it.
		text, directory := string(content), path.Dir(referrer)+"/"
		digests, paths := map[int]bool{}, map[int]bool{}
		for _, run := range strings.FieldsFunc(text, func(r rune) bool { return !strings.ContainsRune(hexDigits, r) }) {
			for _, at := range index.digests[run] {
				digests[at] = true
			}
		}
		index.carried(text, paths)
		if path.Ext(referrer) == ".json" && (strings.HasPrefix(referrer, fixturesRoot+"/") || Testdata(referrer) || strings.HasSuffix(referrer, "_source.json")) {
			for at := range paths {
				external, err := externalModelFile(content, targets[at].Path)
				if err != nil {
					// A malformed example or a different schema is still searched as text.
					_, syntax := errors.AsType[*json.SyntaxError](err)
					_, otherShape := errors.AsType[*json.UnmarshalTypeError](err)
					if !syntax && !otherShape && !errors.Is(err, io.ErrUnexpectedEOF) {
						return fmt.Errorf("document references: %s: %w", referrer, err)
					}
				}
				if external {
					delete(paths, at)
				}
			}
		}
		if directory != "./" {
			for _, target := range index.paths[sort.SearchStrings(index.paths, directory):] {
				relative, beneath := strings.CutPrefix(target, directory)
				if !beneath {
					break
				}
				if carriesPath(text, relative) {
					paths[index.at[target]] = true
				}
			}
		}
		for at := range targets {
			target := targets[at].Path
			if target == referrer {
				continue
			}
			if index.addressed[at] && digests[at] || !index.addressed[at] && paths[at] {
				targets[at].ReferencedBy = append(targets[at].ReferencedBy, referrer)
			}
		}
	}
	return nil
}

// DocumentReach is what reads one document, as the census proves it (DocumentReaches): the packages whose production
// code reads it, directly or through a structured data manifest that names it, and those whose tests read it too; the
// packages that may read it by a name the census cannot follow (Unbound); and whether they are all its readers (Proven).
type DocumentReach struct {
	Production, Tests []string
	// Unbound are the packages that may read it though the census cannot show they do: those whose Go reads a directory
	// above it, or above a manifest it is read through, by a name the census cannot follow, and those that read a prose
	// document naming it, which a tool may follow. UnboundTests are those of them whose every such read is their tests',
	// which reaches their tests alone.
	Unbound, UnboundTests []string
	// Proven says no package reads it, nor any manifest it is read through, by a directory it reads unbound (Unbound), and
	// no document a package reads other than through a manifest names it (prose a tool may follow): a change to it
	// reaches its readers alone, none where nothing reads it. Where it is false, what reads it is not known.
	Proven bool
	// TestDeclarations are, for each test reader whose reads of it, and of every manifest it is read through, the census
	// finds in its test files' declarations, the names of those declarations (TrackedDocument.TestDeclarations); a
	// reader the census cannot attribute so is absent.
	TestDeclarations map[string][]string
	// ProductionDeclarations attributes direct and manifest reads to their declarations.
	ProductionDeclarations map[string][]string
}

// DocumentReaches returns, for each tracked document in census, what reads it (DocumentReach). The lanes' reach and the
// re-test's kept passes read a changed document's readers here, and fixture hygiene their union (DocumentReaders).
func DocumentReaches(census []TrackedDocument) map[string]DocumentReach {
	byPath := map[string]TrackedDocument{}
	for _, document := range census {
		byPath[document.Path] = document
	}
	reaches := map[string]DocumentReach{}
	for _, document := range census {
		reaches[document.Path] = reachOf(byPath, document.Path)
	}
	return reaches
}

// reachOf is what reads the document at path among byPath, following the manifests that name it (DocumentReach).
func reachOf(byPath map[string]TrackedDocument, document string) DocumentReach {
	seen, pending := map[string]bool{document: true}, []string{document}
	production, tests, unbound := map[string]bool{}, map[string]bool{}, map[string]bool{}
	declared, productionReads := map[string][]string{}, map[string][]string{}
	// A possible read through a prose link runs in the same binary as
	// the read of the prose. Only production reads reach importers.
	unboundProduction := map[string]bool{}
	possible := func(readers, testOnly []string) {
		for _, reader := range readers {
			unbound[reader] = true
			unboundProduction[reader] = unboundProduction[reader] || !slices.Contains(testOnly, reader)
		}
	}
	indirect := func(named TrackedDocument) {
		possible(named.Unbound, named.UnboundTests)
		for reader, names := range named.TestDeclarations {
			recordDeclarations(declared, reader, names)
		}
		for _, reader := range slices.Concat(named.Tests, named.UnboundTests) {
			if len(named.TestDeclarations[reader]) == 0 {
				declared[reader] = nil
			}
		}
	}
	for len(pending) > 0 {
		named := byPath[pending[0]]
		pending = pending[1:]
		indirect(named)
		for _, reader := range named.Readers {
			if !slices.Contains(named.Tests, reader) {
				production[reader] = true
				recordDeclarations(productionReads, reader, named.ProductionDeclarations[reader])
				continue
			}
			tests[reader] = true
		}
		for _, referrer := range named.ReferencedBy {
			if seen[referrer] || slices.Contains(WorkRecords, referrer) {
				continue
			}
			if !slices.Contains(manifestExtensions, path.Ext(referrer)) {
				// A bare basename in prose, such as README.md naming the
				// bill of materials, supplies no path to a checkout reader.
				// Keep direct, computed and manifest reads of root files.
				if path.Dir(document) == "." {
					continue
				}
				prose := byPath[referrer]
				// Reading an entry document as text (for example, counting
				// doctrine lines) does not consume its linked pages or examples.
				// Keep link checks, directory walks and explicit reads.
				if slices.Contains(entryDocuments, referrer) && (path.Ext(named.Path) == ".md" || strings.HasPrefix(named.Path, assetsRoot+"/")) {
					prose.Readers = prose.Tests
					for reader := range prose.TestDeclarations {
						unbound[reader] = true
					}
				}
				possible(prose.Readers, prose.Tests)
				indirect(prose)
				continue
			}
			seen[referrer] = true
			pending = append(pending, referrer)
		}
	}
	// A computed production read can bypass any of the named declarations.
	for reader, unknown := range unboundProduction {
		if unknown {
			delete(productionReads, reader)
		}
	}
	for reader := range declared {
		if production[reader] {
			tests[reader] = true
		}
	}
	for _, declarations := range []map[string][]string{declared, productionReads} {
		for reader, names := range declarations {
			if len(names) == 0 {
				delete(declarations, reader)
			} else {
				declarations[reader] = slices.Compact(slices.Sorted(slices.Values(names)))
			}
		}
	}
	unboundTests := slices.DeleteFunc(slices.Sorted(maps.Keys(unbound)), func(reader string) bool { return unboundProduction[reader] })
	return DocumentReach{Production: slices.Sorted(maps.Keys(production)), Tests: slices.Sorted(maps.Keys(tests)),
		Unbound: slices.Sorted(maps.Keys(unbound)), UnboundTests: unboundTests, Proven: len(unbound) == 0, TestDeclarations: declared, ProductionDeclarations: productionReads}
}

// AbsentReach returns what reads one document the checkout no longer holds, against census, the
// checkout's: the packages of snapshot that still name it, and the documents of census whose text names it, which
// fail where they are read. A deleted document's readers are those of the tree that held it, and a moved one's those of
// both trees: what named it there and names it no longer changed with it, and is judged as a change of its own.
func AbsentReach(snapshot gosyntax.Snapshot, census []TrackedDocument, absent string, read func(document string) ([]byte, error)) (DocumentReach, error) {
	measured, err := TrackedDocumentCensus(snapshot, []string{absent})
	if err != nil {
		return DocumentReach{}, err
	}
	referrers := make([]string, len(census))
	for at, document := range census {
		referrers[at] = document.Path
	}
	if err := referencesOnto(referrers, measured, read); err != nil {
		return DocumentReach{}, err
	}
	byPath := map[string]TrackedDocument{}
	for _, document := range slices.Concat(census, measured) {
		byPath[document.Path] = document
	}
	return reachOf(byPath, absent), nil
}

// DocumentPath says the census measures a file at the slash path name, as documentPathspecs select it: one it does
// not, as a kernel's module or a compiled source, is read by nothing it knows of, held or not, and proves nothing.
func DocumentPath(name string) bool {
	return Testdata(name) || slices.ContainsFunc(documentPathspecs, func(spec string) bool {
		if extension, isExtension := strings.CutPrefix(spec, "*"); isExtension {
			return path.Ext(name) == extension
		}
		return strings.HasPrefix(name, spec+"/")
	})
}

// DocumentReaders returns, for each tracked document in census, the packages
// that read it directly or read a structured data manifest (.json/.jsonl,
// excluding WorkRecords) whose text names it (SQA-544): its DocumentReach's
// readers, production and test alike. Prose mentions inside markdown or text
// files lend no code reader. Fixture hygiene consumes it.
func DocumentReaders(census []TrackedDocument) map[string][]string {
	readers := map[string][]string{}
	for document, reach := range DocumentReaches(census) {
		readers[document] = slices.Compact(slices.Sorted(slices.Values(slices.Concat(reach.Production, reach.Tests))))
	}
	return readers
}

// LiveDocuments returns the documents something reads: an entry document or a
// license notice a person opens, one a package reads (directly or through a
// structured data manifest, via DocumentReaders) or writes, and -- to a fixed
// point -- one that a live document other than a work record names.
func LiveDocuments(census []TrackedDocument) map[string]bool {
	readers := DocumentReaders(census)
	live := map[string]bool{}
	for grew := true; grew; {
		grew = false
		for _, document := range census {
			if live[document.Path] {
				continue
			}
			if slices.Contains(entryDocuments, document.Path) || strings.HasPrefix(document.Path, licensesRoot) ||
				len(document.Writers)+len(readers[document.Path]) > 0 ||
				slices.ContainsFunc(document.ReferencedBy, func(referrer string) bool {
					return live[referrer] && !slices.Contains(WorkRecords, referrer)
				}) {
				live[document.Path], grew = true, true
			}
		}
	}
	return live
}

// CheckoutDocuments measures the census of the checkout at root: every
// document it tracks or would track if added, with the packages of its
// source and the documents that name each. A commit's checks and a listing of
// what the checkout holds read the same measure through it.
func CheckoutDocuments(ctx context.Context, root string) ([]TrackedDocument, error) {
	snapshot, err := CensusSource(root)
	if err != nil {
		return nil, err
	}
	return DocumentsFromSource(ctx, root, snapshot)
}

// DocumentsFromSource measures the checkout's document readers in an existing Go snapshot.
func DocumentsFromSource(ctx context.Context, root string, snapshot gosyntax.Snapshot) ([]TrackedDocument, error) {
	documents, err := TrackedDocuments(ctx, root)
	if err != nil {
		return nil, err
	}
	census, err := TrackedDocumentCensus(snapshot, documents)
	if err != nil {
		return nil, err
	}
	return census, DocumentReferences(census, func(document string) ([]byte, error) {
		return os.ReadFile(filepath.Join(root, filepath.FromSlash(document)))
	})
}

// CensusSource is the Go of the checkout at root the census reads names in: every file beneath internal and cmd but
// those beneath a testdata directory, which the go tool builds into no package and the census measures as data
// (Testdata), a parser's fixture that does not parse among them, whose failure to parse had failed the whole census.
func CensusSource(root string) (gosyntax.Snapshot, error) {
	snapshot, err := gosyntax.DiscoverGo(root, "internal", "cmd")
	snapshot.Files = slices.DeleteFunc(snapshot.Files, func(file gosyntax.File) bool { return Testdata(file.Path) })
	return snapshot, err
}

// assetsRoot holds the media samples the README shows, each named by the
// digest of its bytes.
const assetsRoot = "assets"

// documentPathspecs select what the census covers: documents by their
// extension wherever they are, compressed archives among them, which a reader
// opens by name as it opens a page, everything beneath docs, beneath
// fixtures and beneath assets whatever it is: a golden tensor and a sample are
// held to a reader as a page is; and every file beneath a testdata directory
// (testdataPattern), whatever its kind.
var documentPathspecs = []string{"*.json", "*.md", "*.txt", "*.jsonl", "*.gz", documentsRoot, fixturesRoot, assetsRoot, testdataPattern}

// testdataPattern selects every file beneath a testdata directory (Testdata), as git reads a pathspec, its wildcards
// spanning directories.
const testdataPattern = "*/testdata/*"

// Testdata says whether the slash path name lies beneath a testdata directory, which the go tool builds into no
// package: a file there is data some test reads, a Go file and a model, a template or a capture script alike, and the
// census measures each (testdataPattern), so a change to it reaches the tests that read it, never the importers of the
// package it lies beneath. 25 tracked files beneath testdata had no extension the census measured (10 chat templates, 4
// grammars, 3 pictures, 2 C++ reference sources, 2 Arrow tables, a model, a capture script, a Go fixture and an export
// template), and a change to one, the Euler capture internal/routedlm/testdata/sensenova_euler_step_oracle.py at
// e9d7a1d53, ran 8 cmd/evaluate tests again that executed nothing it changed.
func Testdata(name string) bool {
	return strings.Contains("/"+name, "/testdata/")
}

// TrackedDocuments lists the documents of the checkout at root: what git
// tracks and what it would track if added, so a stray document is measured
// before it is committed.
func TrackedDocuments(ctx context.Context, root string) ([]string, error) {
	return checkoutFiles(ctx, root, documentPathspecs)
}

// checkoutFiles lists what the checkout at root holds of the pathspecs: what
// git tracks and what it would track if added.
func checkoutFiles(ctx context.Context, root string, pathspecs []string) ([]string, error) {
	var output, failure bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "git", Args: append([]string{"-C", root, "ls-files", "-co", "--exclude-standard", "--"}, pathspecs...),
		Stdout: &output, Stderr: &failure,
	})
	if err != nil {
		return nil, fmt.Errorf("tracked documents: git ls-files: %w", err)
	}
	if receipt.ExitCode != 0 {
		return nil, fmt.Errorf("tracked documents: git ls-files: exit=%d: %s", receipt.ExitCode, strings.TrimSpace(failure.String()))
	}
	// The index still lists a document the checkout has deleted and not yet
	// committed; the census measures what the checkout holds.
	var documents []string
	for line := range strings.Lines(output.String()) {
		if document := strings.TrimSpace(line); document != "" {
			_, held, err := pathidentity.Present(filepath.Join(root, filepath.FromSlash(document)))
			if err != nil {
				return nil, err
			}
			if held {
				documents = append(documents, document)
			}
		}
	}
	slices.Sort(documents)
	return slices.Compact(documents), nil
}
