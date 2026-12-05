package landing

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/build"
	"go/format"
	"go/parser"
	"go/token"
	"io"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/gosource"
	"overgo/internal/repoanalysis"
)

// taggedTestsInfo describes the Test* functions declared in files of a package
// that build only under a lane's tags.
type taggedTestsInfo struct {
	tests   []string
	hasInit bool
}

// taggedTestFunctions returns the Test* functions declared in *_test.go files
// of pkgPattern that build only when tags are active, along with whether any
// such file declares an init function.
func taggedTestFunctions(repo, pkgPattern string, tags []string) (taggedTestsInfo, error) {
	dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkgPattern, "./")))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return taggedTestsInfo{}, err
	}
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tags, nil
	var info taggedTestsInfo
	fset := token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		with, matchErr := withTags.MatchFile(dir, entry.Name())
		if matchErr != nil || !with {
			continue
		}
		without, baseErr := withoutTags.MatchFile(dir, entry.Name())
		if baseErr != nil || without {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, filepath.Join(dir, entry.Name()), nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return taggedTestsInfo{}, parseErr
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Recv != nil || fn.Name == nil {
				continue
			}
			if fn.Name.Name == "init" {
				info.hasInit = true
				continue
			}
			if strings.HasPrefix(fn.Name.Name, "Test") && fn.Name.Name != "TestMain" {
				info.tests = append(info.tests, fn.Name.Name)
			}
		}
	}
	slices.Sort(info.tests)
	info.tests = slices.Compact(info.tests)
	return info, nil
}

// fileDecls holds canonical formatted representations of top-level Go
// declarations for AST-level change classification. Methods and non-function
// declarations are counted by formatted body so inserting a new function above
// an unchanged declaration does not trigger a spurious broad fallback.
type fileDecls struct {
	funcs        map[string]string
	methods      map[string]int
	nonFuncs     map[string]int
	blankImports map[string]bool
	hasLinkname  bool
}

// parseFileDecls parses one Go source buffer into its top-level declaration
// maps, ignoring comments, formatting, and declaration order.
func parseFileDecls(src []byte) (fileDecls, error) {
	result := fileDecls{
		funcs:        map[string]string{},
		methods:      map[string]int{},
		nonFuncs:     map[string]int{},
		blankImports: map[string]bool{},
	}
	if bytes.Contains(src, []byte("//go:linkname")) {
		result.hasLinkname = true
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", src, parser.SkipObjectResolution)
	if err != nil {
		return fileDecls{}, err
	}
	for _, imp := range file.Imports {
		if imp.Name != nil && imp.Name.Name == "_" {
			unquoted, _ := strconv.Unquote(imp.Path.Value)
			result.blankImports[unquoted] = true
		}
	}
	var buf bytes.Buffer
	formatNode := func(node any) string {
		buf.Reset()
		_ = format.Node(&buf, fset, node)
		return buf.String()
	}
	for _, decl := range file.Decls {
		switch typed := decl.(type) {
		case *ast.FuncDecl:
			formatted := formatNode(typed)
			if typed.Recv == nil {
				name := typed.Name.Name
				if name == "init" || name == "TestMain" {
					result.nonFuncs["special:"+formatted]++
				} else {
					result.funcs[name] = formatted
				}
			} else {
				result.methods[formatted]++
			}
		case *ast.GenDecl:
			if typed.Tok == token.IMPORT {
				continue
			}
			result.nonFuncs["gen:"+formatNode(typed)]++
		}
	}
	return result, nil
}

// changedFileSymbols compares a Go file's base and current bytes and reports
// the named package-level functions that changed. Any change to a method,
// var/const/type, init/TestMain, blank import, or go:linkname sets broad=true.
func changedFileSymbols(baseBytes, currBytes []byte, currExists bool) (funcs []string, broad bool) {
	var base, curr fileDecls
	var err error
	if len(baseBytes) > 0 {
		base, err = parseFileDecls(baseBytes)
		if err != nil || base.hasLinkname {
			return nil, true
		}
	} else {
		base = fileDecls{funcs: map[string]string{}, methods: map[string]int{}, nonFuncs: map[string]int{}, blankImports: map[string]bool{}}
	}
	if currExists && len(currBytes) > 0 {
		curr, err = parseFileDecls(currBytes)
		if err != nil || curr.hasLinkname {
			return nil, true
		}
	} else {
		curr = fileDecls{funcs: map[string]string{}, methods: map[string]int{}, nonFuncs: map[string]int{}, blankImports: map[string]bool{}}
	}
	if !maps.Equal(base.blankImports, curr.blankImports) ||
		!maps.Equal(base.methods, curr.methods) ||
		!maps.Equal(base.nonFuncs, curr.nonFuncs) {
		return nil, true
	}
	seen := map[string]bool{}
	for name, body := range curr.funcs {
		if base.funcs[name] != body {
			seen[name] = true
		}
	}
	for name := range base.funcs {
		if _, ok := curr.funcs[name]; !ok {
			seen[name] = true
		}
	}
	return slices.Sorted(maps.Keys(seen)), false
}

// parsedDecl summarizes the identifier and imported-package selector
// references inside one top-level declaration of a Go file.
type parsedDecl struct {
	name          string
	isFunc        bool
	isEscalating  bool
	isTaggedTest  bool
	spawnsProcess bool
	idents        map[string]bool
	selectors     map[string]map[string]bool // importPath -> symbol names
	dotIdents     map[string]bool            // importPaths imported with "."
}

// collectDeclRefs walks node and records all unqualified identifiers and
// selector references against fileImports (localName -> importPath).
func collectDeclRefs(node ast.Node, fileImports map[string]string, dotImports []string) (idents map[string]bool, selectors map[string]map[string]bool, spawns bool) {
	idents = map[string]bool{}
	selectors = map[string]map[string]bool{}
	ast.Inspect(node, func(n ast.Node) bool {
		switch expr := n.(type) {
		case *ast.SelectorExpr:
			if ident, ok := expr.X.(*ast.Ident); ok {
				if importPath, imported := fileImports[ident.Name]; imported {
					if selectors[importPath] == nil {
						selectors[importPath] = map[string]bool{}
					}
					selectors[importPath][expr.Sel.Name] = true
					if (importPath == "os/exec" && (expr.Sel.Name == "Command" || expr.Sel.Name == "CommandContext")) ||
						(strings.HasSuffix(importPath, "/internal/processcontrol") && expr.Sel.Name == "Run") {
						spawns = true
					}
					return false
				}
			}
		case *ast.Ident:
			idents[expr.Name] = true
		}
		return true
	})
	_ = dotImports
	return idents, selectors, spawns
}

// parsePackageDecls parses the given Go files in repo and returns top-level
// declarations separated by whether they belong to the package itself or an
// external "_test" package. pkgNames maps known module import paths to their
// declared package names when different from path.Base.
func parsePackageDecls(repo string, files []string, taggedSet map[string]bool, pkgNames map[string]string) (ownPkgName string, own, ext []parsedDecl, err error) {
	fset := token.NewFileSet()
	for _, rel := range files {
		full := filepath.Join(repo, filepath.FromSlash(rel))
		parsed, parseErr := parser.ParseFile(fset, full, nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return "", nil, nil, parseErr
		}
		isExternal := strings.HasSuffix(parsed.Name.Name, "_test")
		if !isExternal && ownPkgName == "" {
			ownPkgName = parsed.Name.Name
		}
		fileImports := map[string]string{}
		var dotImports []string
		for _, imp := range parsed.Imports {
			importPath, _ := strconv.Unquote(imp.Path.Value)
			if imp.Name != nil {
				switch imp.Name.Name {
				case "_":
					continue
				case ".":
					dotImports = append(dotImports, importPath)
					continue
				default:
					fileImports[imp.Name.Name] = importPath
					continue
				}
			}
			localName := pkgNames[importPath]
			if localName == "" {
				localName = path.Base(importPath)
			}
			fileImports[localName] = importPath
		}
		dotSet := map[string]bool{}
		for _, d := range dotImports {
			dotSet[d] = true
		}
		for _, decl := range parsed.Decls {
			switch typed := decl.(type) {
			case *ast.FuncDecl:
				idents, selectors, spawns := collectDeclRefs(typed, fileImports, dotImports)
				entry := parsedDecl{
					idents:        idents,
					selectors:     selectors,
					dotIdents:     dotSet,
					spawnsProcess: spawns,
				}
				if typed.Recv == nil && typed.Name != nil {
					entry.name = typed.Name.Name
					if entry.name == "init" || entry.name == "TestMain" {
						entry.isEscalating = true
					} else {
						entry.isFunc = true
						entry.isTaggedTest = taggedSet[rel] && strings.HasPrefix(entry.name, "Test")
					}
				} else {
					entry.isEscalating = true
				}
				if isExternal {
					ext = append(ext, entry)
				} else {
					own = append(own, entry)
				}
			case *ast.GenDecl:
				if typed.Tok == token.IMPORT {
					continue
				}
				idents, selectors, spawns := collectDeclRefs(typed, fileImports, dotImports)
				entry := parsedDecl{
					isEscalating:  true,
					idents:        idents,
					selectors:     selectors,
					dotIdents:     dotSet,
					spawnsProcess: spawns,
				}
				if isExternal {
					ext = append(ext, entry)
				} else {
					own = append(own, entry)
				}
			}
		}
	}
	return ownPkgName, own, ext, nil
}

// propagateDecls runs a fixed-point over decls starting from seedFuncs and
// incoming imported symbols, returning the affected function names and whether
// any escalating declaration (method, init, TestMain, var/const/type) was hit.
func propagateDecls(decls []parsedDecl, seedFuncs map[string]bool, incoming map[string]map[string]bool) (affected map[string]bool, escalated bool) {
	affected = maps.Clone(seedFuncs)
	if affected == nil {
		affected = map[string]bool{}
	}
	referencesIncoming := func(d parsedDecl) bool {
		for importPath, syms := range incoming {
			if len(syms) == 0 {
				continue
			}
			for sym := range d.selectors[importPath] {
				if syms[sym] {
					return true
				}
			}
			if d.dotIdents[importPath] {
				for sym := range syms {
					if d.idents[sym] {
						return true
					}
				}
			}
		}
		return false
	}
	for _, d := range decls {
		if referencesIncoming(d) {
			if d.isEscalating {
				escalated = true
			} else if d.isFunc {
				affected[d.name] = true
			}
		}
	}
	changed := true
	for changed {
		changed = false
		for _, d := range decls {
			hit := false
			for name := range affected {
				if d.idents[name] {
					hit = true
					break
				}
			}
			if !hit {
				continue
			}
			if d.isEscalating {
				if !escalated {
					escalated = true
					changed = true
				}
			} else if d.isFunc && !affected[d.name] {
				affected[d.name] = true
				changed = true
			}
		}
	}
	return affected, escalated
}

// narrowTaggedLanePackages maps each reached package of a tagged lane to the
// exact sorted list of tagged-only Test* functions that can reach changedPaths.
// Packages with zero reached tagged tests are omitted; a nil slice value means
// all tests in the package must run (e.g., when a tagged test file declares
// init). When symbol narrowing cannot prove a narrower set, it falls back
// soundly to all tagged-only tests of the reached packages.
func narrowTaggedLanePackages(
	repo string,
	readBase func(relPath string) ([]byte, bool),
	changedPaths []string,
	tags string,
	reachedPackages []string,
	selection gosource.BuildSelection,
) (map[string][]string, error) {
	tagList := strings.Split(tags, ",")
	allTagged := map[string]taggedTestsInfo{}
	for _, pkg := range reachedPackages {
		info, err := taggedTestFunctions(repo, pkg, tagList)
		if err != nil {
			return nil, err
		}
		if len(info.tests) > 0 || info.hasInit {
			allTagged[pkg] = info
		}
	}
	addAll := func(dst map[string][]string, pkg string, info taggedTestsInfo) {
		if info.hasInit {
			dst[pkg] = nil
		} else if len(info.tests) > 0 {
			dst[pkg] = slices.Clone(info.tests)
		}
	}
	fallbackAll := func() map[string][]string {
		out := map[string][]string{}
		for _, pkg := range reachedPackages {
			if info, ok := allTagged[pkg]; ok {
				addAll(out, pkg, info)
			}
		}
		return out
	}
	if readBase == nil || len(allTagged) == 0 {
		return fallbackAll(), nil
	}

	// Build directory -> importPath and importPath -> directory/files maps from selection.
	dirToImport := map[string]string{}
	importToDir := map[string]string{}
	prodFiles := map[string][]string{}
	testFiles := map[string][]string{}
	for file, importPath := range selection.Packages {
		dir := path.Dir(file)
		dirToImport[dir] = importPath
		importToDir[importPath] = dir
	}
	for file, active := range selection.Files {
		if !active || !strings.HasSuffix(file, ".go") {
			continue
		}
		dir := path.Dir(file)
		importPath, ok := dirToImport[dir]
		if !ok {
			continue
		}
		if strings.HasSuffix(file, "_test.go") {
			testFiles[importPath] = append(testFiles[importPath], file)
		} else {
			prodFiles[importPath] = append(prodFiles[importPath], file)
		}
	}
	for importPath := range prodFiles {
		slices.Sort(prodFiles[importPath])
	}
	for importPath := range testFiles {
		slices.Sort(testFiles[importPath])
	}

	// Classify each changed path into per-package symbol seeds or broad markers.
	broadProd := map[string]bool{}
	broadTest := map[string]bool{}
	seedProd := map[string]map[string]bool{}
	seedTest := map[string]map[string]bool{}
	nonGoFiles := []string{}
	for _, rel := range changedPaths {
		if rel == "go.mod" || rel == "go.sum" {
			return fallbackAll(), nil
		}
		if slices.Contains(repoanalysis.WorkRecords, rel) {
			continue
		}
		if !strings.HasSuffix(rel, ".go") {
			// A non-Go file inside a package directory (embedded config, testdata)
			// conservatively broadens that package; external files (e.g. README.md
			// or fixtures/) are matched against literal references below.
			foundPkg := ""
			for parent := path.Dir(rel); ; parent = path.Dir(parent) {
				if imp, ok := dirToImport[parent]; ok {
					foundPkg = imp
					break
				}
				if parent == "." || parent == "/" {
					break
				}
			}
			if foundPkg != "" {
				broadProd[foundPkg] = true
			} else {
				nonGoFiles = append(nonGoFiles, rel)
			}
			continue
		}
		dir := path.Dir(rel)
		importPath, ok := dirToImport[dir]
		if !ok {
			// Changed Go file outside this build selection's closure: cannot affect
			// any package in reachedPackages unless it's a deleted file in a dir.
			continue
		}
		isTest := strings.HasSuffix(rel, "_test.go")
		if isTest && !selection.Files[rel] {
			continue
		}
		baseBytes, _ := readBase(rel)
		currBytes, readErr := os.ReadFile(filepath.Join(repo, filepath.FromSlash(rel)))
		funcs, broad := changedFileSymbols(baseBytes, currBytes, readErr == nil)
		if broad {
			if isTest {
				broadTest[importPath] = true
			} else {
				broadProd[importPath] = true
			}
			continue
		}
		for _, fn := range funcs {
			if isTest {
				if seedTest[importPath] == nil {
					seedTest[importPath] = map[string]bool{}
				}
				seedTest[importPath][fn] = true
			} else {
				if seedProd[importPath] == nil {
					seedProd[importPath] = map[string]bool{}
				}
				seedProd[importPath][fn] = true
			}
		}
	}

	// For external non-Go files (e.g. fixtures/ or README.md), broaden any
	// reached package whose tagged test files reference the path; for production
	// files, only broaden non-markdown files (markdown docs like README.md are
	// checked by untagged doc tests unless a tagged test explicitly reads them).
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tagList, nil
	isTaggedFile := func(rel string) bool {
		fileDir := filepath.Join(repo, filepath.FromSlash(path.Dir(rel)))
		base := path.Base(rel)
		with, _ := withTags.MatchFile(fileDir, base)
		without, _ := withoutTags.MatchFile(fileDir, base)
		return with && !without
	}
	if len(nonGoFiles) > 0 {
		for _, pkg := range reachedPackages {
			dir := strings.TrimPrefix(pkg, "./")
			importPath, ok := dirToImport[dir]
			if !ok {
				continue
			}
			for _, file := range slices.Concat(prodFiles[importPath], testFiles[importPath]) {
				isTest := strings.HasSuffix(file, "_test.go")
				if isTest && !isTaggedFile(file) {
					continue
				}
				raw, readErr := os.ReadFile(filepath.Join(repo, filepath.FromSlash(file)))
				if readErr != nil {
					broadTest[importPath] = true
					break
				}
				for _, doc := range nonGoFiles {
					if !isTest && strings.HasSuffix(doc, ".md") {
						continue
					}
					if bytes.Contains(raw, []byte(doc)) {
						broadTest[importPath] = true
						break
					}
				}
				if broadTest[importPath] {
					break
				}
			}
		}
	}

	// Collect all module packages in topological order (deps before dependents),
	// using BuildDependencies (production-only closure) so a package's test-only
	// imports never poison broadProd for downstream importers of that package.
	inSelection := map[string]bool{}
	for imp := range importToDir {
		inSelection[imp] = true
	}
	depsOf := func(imp string) []string {
		raw, ok := selection.BuildDependencies[imp]
		if !ok {
			raw = selection.Dependencies[imp]
		}
		var out []string
		for _, dep := range raw {
			dep, _, _ = strings.Cut(dep, " [")
			if inSelection[dep] && dep != imp {
				out = append(out, dep)
			}
		}
		return out
	}
	visited := map[string]bool{}
	var order []string
	var visit func(imp string)
	visit = func(imp string) {
		if visited[imp] {
			return
		}
		visited[imp] = true
		for _, dep := range depsOf(imp) {
			visit(dep)
		}
		order = append(order, imp)
	}
	for _, imp := range slices.Sorted(maps.Keys(inSelection)) {
		visit(imp)
	}

	// Propagate production symbol reach bottom-up across packages.
	pkgNames := map[string]string{}
	exportedAffected := map[string]map[string]bool{}
	prodAffected := map[string]map[string]bool{}
	for _, imp := range order {
		if broadProd[imp] {
			continue
		}
		incoming := map[string]map[string]bool{}
		for _, dep := range depsOf(imp) {
			if broadProd[dep] {
				broadProd[imp] = true
				break
			}
			if len(exportedAffected[dep]) > 0 {
				incoming[dep] = exportedAffected[dep]
			}
		}
		if broadProd[imp] || (len(incoming) == 0 && len(seedProd[imp]) == 0) {
			continue
		}
		name, own, _, err := parsePackageDecls(repo, prodFiles[imp], nil, pkgNames)
		if err != nil {
			return fallbackAll(), nil
		}
		if name != "" {
			pkgNames[imp] = name
		}
		affected, escalated := propagateDecls(own, seedProd[imp], incoming)
		if escalated {
			broadProd[imp] = true
			continue
		}
		prodAffected[imp] = affected
		for sym := range affected {
			if ast.IsExported(sym) {
				if exportedAffected[imp] == nil {
					exportedAffected[imp] = map[string]bool{}
				}
				exportedAffected[imp][sym] = true
			}
		}
	}

	// Determine the exact tagged-only tests reached in each candidate package.
	result := map[string][]string{}
	for _, pkg := range reachedPackages {
		info, ok := allTagged[pkg]
		if !ok {
			continue
		}
		dir := strings.TrimPrefix(pkg, "./")
		imp, ok := dirToImport[dir]
		if !ok {
			addAll(result, pkg, info)
			continue
		}
		testBroad := broadProd[imp] || broadTest[imp]
		incoming := map[string]map[string]bool{}
		broadTestDeps := map[string]bool{}
		if !testBroad {
			for _, dep := range depsOf(imp) {
				if broadProd[dep] {
					testBroad = true
					break
				}
				if len(exportedAffected[dep]) > 0 {
					incoming[dep] = exportedAffected[dep]
				}
			}
		}
		if !testBroad {
			for _, dep := range slices.Concat(selection.Dependencies[imp], selection.Dependencies[imp+".test"]) {
				dep, _, _ = strings.Cut(dep, " [")
				if !inSelection[dep] || dep == imp {
					continue
				}
				if broadProd[dep] {
					broadTestDeps[dep] = true
				}
				if len(exportedAffected[dep]) > 0 {
					incoming[dep] = exportedAffected[dep]
				}
			}
		}
		if testBroad {
			addAll(result, pkg, info)
			continue
		}
		if len(incoming) == 0 && len(broadTestDeps) == 0 && len(prodAffected[imp]) == 0 && len(seedTest[imp]) == 0 {
			continue
		}

		taggedSet := map[string]bool{}
		for _, rel := range testFiles[imp] {
			if isTaggedFile(rel) {
				taggedSet[rel] = true
			}
		}
		// If a tagged test file directly imports a broad test-only dependency
		// (or an import whose production closure contains one), mark that
		// package broad; untagged test files importing one do not poison
		// unrelated tagged tests unless a tagged test calls them.
		if len(broadTestDeps) > 0 {
			fset := token.NewFileSet()
			importsBroad := func(rel string) bool {
				parsed, parseErr := parser.ParseFile(fset, filepath.Join(repo, filepath.FromSlash(rel)), nil, parser.ImportsOnly)
				if parseErr != nil {
					return true
				}
				for _, spec := range parsed.Imports {
					imported, _ := strconv.Unquote(spec.Path.Value)
					if broadTestDeps[imported] {
						return true
					}
					for _, td := range depsOf(imported) {
						if broadTestDeps[td] {
							return true
						}
					}
				}
				return false
			}
			for rel := range taggedSet {
				if importsBroad(rel) {
					testBroad = true
					break
				}
			}
			if !testBroad {
				for _, rel := range testFiles[imp] {
					if taggedSet[rel] || !importsBroad(rel) {
						continue
					}
					parsed, parseErr := parser.ParseFile(fset, filepath.Join(repo, filepath.FromSlash(rel)), nil, parser.SkipObjectResolution)
					if parseErr != nil {
						testBroad = true
						break
					}
					for _, decl := range parsed.Decls {
						switch typed := decl.(type) {
						case *ast.FuncDecl:
							if typed.Recv == nil && typed.Name != nil && typed.Name.Name != "init" && typed.Name.Name != "TestMain" {
								if seedTest[imp] == nil {
									seedTest[imp] = map[string]bool{}
								}
								seedTest[imp][typed.Name.Name] = true
							} else {
								testBroad = true
							}
						}
					}
				}
			}
			if testBroad {
				addAll(result, pkg, info)
				continue
			}
		}
		allFiles := slices.Concat(prodFiles[imp], testFiles[imp])
		pkgName, own, ext, err := parsePackageDecls(repo, allFiles, taggedSet, pkgNames)
		if err != nil {
			addAll(result, pkg, info)
			continue
		}

		ownSeed := maps.Clone(seedProd[imp])
		if ownSeed == nil {
			ownSeed = map[string]bool{}
		}
		for fn := range prodAffected[imp] {
			ownSeed[fn] = true
		}
		for fn := range seedTest[imp] {
			ownSeed[fn] = true
		}
		// In package main, if main() is affected, any declaration that spawns a
		// subprocess could execute this command binary.
		if pkgName == "main" {
			affectedOwn, escalated := propagateDecls(own, ownSeed, incoming)
			if escalated {
				addAll(result, pkg, info)
				continue
			}
			if affectedOwn["main"] {
				for _, d := range own {
					if d.spawnsProcess && d.isFunc {
						ownSeed[d.name] = true
					}
				}
			}
		}

		affectedOwn, ownEscalated := propagateDecls(own, ownSeed, incoming)
		extIncoming := maps.Clone(incoming)
		if extIncoming == nil {
			extIncoming = map[string]map[string]bool{}
		}
		if len(exportedAffected[imp]) > 0 {
			extIncoming[imp] = exportedAffected[imp]
		}
		extSeed := maps.Clone(seedTest[imp])
		if pkgName == "main" && affectedOwn["main"] {
			for _, d := range ext {
				if d.spawnsProcess && d.isFunc {
					if extSeed == nil {
						extSeed = map[string]bool{}
					}
					extSeed[d.name] = true
				}
			}
		}
		affectedExt, extEscalated := propagateDecls(ext, extSeed, extIncoming)
		if ownEscalated || extEscalated {
			addAll(result, pkg, info)
			continue
		}
		var reached []string
		for _, testName := range info.tests {
			if affectedOwn[testName] || affectedExt[testName] {
				reached = append(reached, testName)
			}
		}
		if len(reached) > 0 {
			result[pkg] = reached
		}
	}
	return result, nil
}

// testEventLogger streams top-level run, pass, and fail lines from go test
// -json output onto log as tests execute, so long card lanes report progress.
type testEventLogger struct {
	lane string
	log  io.Writer
	buf  bytes.Buffer
}

// Write parses complete JSON lines from p and emits progress lines to log.
func (w *testEventLogger) Write(p []byte) (int, error) {
	if w.log == nil {
		return len(p), nil
	}
	w.buf.Write(p)
	for {
		data := w.buf.Bytes()
		newline := bytes.IndexByte(data, '\n')
		if newline < 0 {
			break
		}
		line := bytes.TrimSpace(data[:newline])
		w.buf.Next(newline + 1)
		if len(line) == 0 {
			continue
		}
		var event struct {
			Action  string  `json:"Action"`
			Package string  `json:"Package"`
			Test    string  `json:"Test"`
			Elapsed float64 `json:"Elapsed"`
		}
		if json.Unmarshal(line, &event) != nil || event.Test == "" || strings.Contains(event.Test, "/") {
			continue
		}
		switch event.Action {
		case "run":
			fmt.Fprintf(w.log, "land: %s: run %s %s\n", w.lane, event.Package, event.Test)
		case "pass", "fail":
			fmt.Fprintf(w.log, "land: %s: %s %s %s (%.1fs)\n", w.lane, event.Action, event.Package, event.Test, event.Elapsed)
		}
	}
	return len(p), nil
}
