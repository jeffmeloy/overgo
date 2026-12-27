package landing

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/repoanalysis"
	"overgo/internal/textcheck"
)

// rules compares the changed files with HEAD: no new style finding, no new
// legacy form go fix leaves, and no check of a test HEAD holds weakened
// (weakenedChecks), no import across a boundary of the module's graph (sourceRules) and no kernel file its manifest
// does not hold (kernelManifest). A CUDA-gated test is no refusal: the cuda lane
// finds every package that holds one (cudaLanePackages). Each refusal prints
// the edit that clears it. It reads the candidate (checkOut), and names an
// ignored document the checkout holds outside its homes (strayDocuments)
// without refusing. When the plan carries a campaign baseline, it prints
// current size vs baseline as pressure without refusing (SQA-595).
func (l *landing) rules(ctx context.Context) error {
	candidate, base, err := l.changedSource(ctx)
	if err != nil {
		return err
	}
	origin := map[string]string{}
	for _, entry := range l.entries {
		if entry.OriginalPath != "" {
			origin[entry.Path] = entry.OriginalPath
		}
	}
	weakened, err := weakenedChecks(ctx, base, candidate, origin)
	findings := []error{repoanalysis.ValidateGoStyleDelta(candidate, base), err}
	for _, finding := range append(newLegacyForms(base, candidate), weakened...) {
		findings = append(findings, errors.New(finding))
	}
	findings = append(findings, l.sourceRules(ctx, candidate, base), l.kernelManifest(ctx), l.noteStrays(ctx))
	if err := errors.Join(findings...); err != nil {
		return err
	}
	baselineNote := ""
	if l.advanced.Baseline != nil {
		if size, err := plan.MeasureCampaignSize(l.stageRoot()); err != nil {
			baselineNote = "; vs baseline: unmeasured (" + err.Error() + ")"
		} else {
			baselineNote = "; vs baseline: " + size.FormatDelta(*l.advanced.Baseline)
		}
	}
	outside, err := l.outsideGo(ctx)
	if err != nil {
		return err
	}
	l.details["rules"] = fmt.Sprintf("record schemas %+d, %s%s",
		recordSchemas(candidate)-recordSchemas(base), outside, baselineNote)
	return nil
}

func (l *landing) noteStrays(ctx context.Context) error {
	strays, err := strayDocuments(ctx, l.Repo)
	if err != nil || len(strays) == 0 {
		return err
	}
	named, err := rows(l.Ref)
	if err != nil {
		return err
	}
	row := PlanOnlyRef
	if len(named) > 0 {
		row = named[0].item
	}
	fmt.Fprintln(l.Log, "land: "+strayNote(strays, row))
	return nil
}

// recordSchemas counts the record schemas a snapshot's production files name:
// the strings that open with overgo and close with a version after a dot or a
// slash, as overgo.recipe-lifecycle.v1 and overgo/decision/v1 do.
func recordSchemas(snapshot gosyntax.Snapshot) (named int) {
	for _, file := range snapshot.Files {
		syntax, err := file.Syntax()
		if file.Test || err != nil {
			continue
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			if literal, ok := node.(*ast.BasicLit); ok && literal.Kind == token.STRING {
				name := strings.Trim(literal.Value, "\"`")
				version, found := strings.CutPrefix(name[strings.LastIndexAny(name, "./")+1:], "v")
				if found && textcheck.Only(version, textcheck.Digits) && strings.HasPrefix(name, "overgo") {
					named++
				}
			}
			return true
		})
	}
	return named
}

// Where the device kernels are written, the word that opens each of their
// entry points, and the mark of a kernel file that is generated output and not
// written code.
const (
	kernelSources   = "kernels/cuda/"
	kernelEntry     = "__global__"
	generatedKernel = "_generated"
	// rootFixtures is the repository's own fixture directory, counted as a package's testdata is.
	rootFixtures = "fixtures/"
)

// kernelManifestTool is the command that holds the kernel manifest to the kernel sources, the compiled modules and the
// host's bindings, and kernelFiles are the places of the files it reads, the tool's own among them.
const kernelManifestTool = "cmd/kernel-manifest"

var kernelFiles = []string{"kernels", "internal/cuda/kernel", kernelManifestTool}

// kernelManifest asks the kernel manifest's own check of a change to a file it reads (kernelFiles), in the candidate. A
// stale manifest, and a normalization row it does not name rounded, were met only in the test stage, 23 to 49 seconds
// in, three times from 2026-12-21 (SQA-976); the tool answers in under a second. A change to none of its files asks
// nothing, and neither does a tree that holds no such tool.
func (l *landing) kernelManifest(ctx context.Context) error {
	if !slices.ContainsFunc(l.paths, func(name string) bool { return plan.Lists(kernelFiles, name) }) {
		return nil
	}
	_, present, err := pathidentity.Present(filepath.Join(l.stageRoot(), filepath.FromSlash(kernelManifestTool)))
	if err != nil || !present {
		return err
	}
	_, err = l.runIn(ctx, l.stageRoot(), nil, "go", "run", "./"+kernelManifestTool)
	return err
}

// outsideGo says what a change adds outside Go source: lines of device kernel
// source and kernel entry points, and fixture files with their bytes, the
// generators kept beside them among them. A file HEAD lacks, or the tree no
// longer holds, counts as empty.
func (l *landing) outsideGo(ctx context.Context) (string, error) {
	var lines, entryPoints, fixtures, fixtureBytes int
	for _, entry := range l.entries {
		kernel := strings.HasPrefix(entry.Path, kernelSources) && !strings.Contains(entry.Path, generatedKernel)
		if !kernel && !strings.HasPrefix(entry.Path, rootFixtures) && !strings.Contains("/"+entry.Path, "/testdata/") {
			continue
		}
		// A file the base does not hold was added, and one the stage does not hold removed.
		before, was, err := gitauthority.Blob(ctx, l.Repo, l.builtOn()+":"+cmp.Or(entry.OriginalPath, entry.Path))
		if err != nil {
			return "", err
		}
		after, err := os.ReadFile(filepath.Join(l.stageRoot(), filepath.FromSlash(entry.Path)))
		held := err == nil
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
		if kernel {
			lines += bytes.Count(after, []byte("\n")) - bytes.Count(before, []byte("\n"))
			entryPoints += bytes.Count(after, []byte(kernelEntry)) - bytes.Count(before, []byte(kernelEntry))
			continue
		}
		if was {
			fixtures--
		}
		if held {
			fixtures++
		}
		fixtureBytes += len(after) - len(before)
	}
	return fmt.Sprintf("CUDA source %+d lines and %+d entry points, fixtures %+d files and %+d bytes", lines, entryPoints, fixtures, fixtureBytes), nil
}

// changedSource is every Go file of the changed packages as the tree holds
// them, and the same packages with each changed file as HEAD held it: a
// package-level rule sees the whole package, not the files a change touched.
func (l *landing) changedSource(ctx context.Context) (gosyntax.Snapshot, gosyntax.Snapshot, error) {
	directories := map[string]bool{}
	before := map[string][]byte{}
	for _, entry := range l.entries {
		if !strings.HasSuffix(entry.Path, ".go") {
			continue
		}
		directories[path.Dir(entry.Path)] = true
		// A renamed file's base is what HEAD held at its old path; a file the change adds is absent from the base, and
		// any other the base holds.
		if entry.IndexStatus == "?" || entry.IndexStatus == "A" || entry.WorktreeStatus == "A" {
			before[entry.Path] = nil
			continue
		}
		data, err := gitauthority.Query(ctx, l.Repo, "show", l.builtOn()+":"+cmp.Or(entry.OriginalPath, entry.Path))
		if err != nil {
			return gosyntax.Snapshot{}, gosyntax.Snapshot{}, err
		}
		before[entry.Path] = data
	}
	candidate, err := l.packageSource(directories)
	if err != nil {
		return gosyntax.Snapshot{}, gosyntax.Snapshot{}, err
	}
	base, err := candidate.Overlay(before)
	return candidate, base, err
}

// packageSource loads the Go files of the named packages in the candidate.
func (l *landing) packageSource(directories map[string]bool) (gosyntax.Snapshot, error) {
	var names []string
	for directory := range directories {
		entries, err := os.ReadDir(filepath.Join(l.stageRoot(), filepath.FromSlash(directory)))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return gosyntax.Snapshot{}, err
		}
		for _, entry := range entries {
			if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".go") {
				names = append(names, path.Join(directory, entry.Name()))
			}
		}
	}
	return gosyntax.LoadGo(l.stageRoot(), names)
}

// newLegacyForms names the forms go fix does not rewrite that a changed
// file gained: sort.Slice where slices.SortFunc serves. sync.Once is none: sync.OnceFunc and sync.OnceValue panic
// again on every call after a recovered panic, where a later Once.Do returns (SQA-498). An if that falls back from an
// empty value is not one: cmp.Or evaluates its fallback even when it is not
// needed, and a fallback that indexes or dereferences can panic there.
func newLegacyForms(base, candidate gosyntax.Snapshot) []string {
	before := legacyFormCounts(base)
	var findings []string
	for key, count := range legacyFormCounts(candidate) {
		if count > before[key] {
			findings = append(findings, key)
		}
	}
	slices.Sort(findings)
	return findings
}

// legacyFormCounts counts each legacy form by file and enclosing
// declaration.
func legacyFormCounts(snapshot gosyntax.Snapshot) map[string]int {
	counts := map[string]int{}
	for _, file := range snapshot.Files {
		syntax, err := file.Syntax()
		if generated, _ := file.Generated(); err != nil || generated {
			continue
		}
		imports := map[string]string{}
		for _, spec := range syntax.Imports {
			importPath := gosyntax.ImportPath(spec)
			name := path.Base(importPath)
			if spec.Name != nil {
				name = spec.Name.Name
			}
			imports[name] = importPath
		}
		for _, declaration := range syntax.Decls {
			scope := "package"
			if function, ok := declaration.(*ast.FuncDecl); ok {
				scope = function.Name.Name
			}
			ast.Inspect(declaration, func(node ast.Node) bool {
				if form := legacyForm(node, imports); form != "" {
					counts["new "+form+" in "+file.Path+" "+scope]++
				}
				return true
			})
		}
	}
	return counts
}

// legacyForm names the legacy form node is, if any.
func legacyForm(node ast.Node, imports map[string]string) string {
	selector, ok := node.(*ast.SelectorExpr)
	if !ok {
		return ""
	}
	qualifier, ok := selector.X.(*ast.Ident)
	if !ok {
		return ""
	}
	switch imports[qualifier.Name] + "." + selector.Sel.Name {
	case "sort.Slice", "sort.SliceStable":
		return "sort." + selector.Sel.Name + " (use slices.SortFunc or slices.SortStableFunc)"
	}
	return ""
}

// startCaptures are the package variables read as the process starts by intent, each with why its first use is too
// late, by file and name.
var startCaptures = map[string]string{
	"internal/dataroot/test_reach.go liveRoot": "the data root this process was started with: a test's t.Setenv changes the setting after, so read at its first use it would name a fixture's root",
}

// checkInitializers reports state that runs at process start. The whole-tree
// check also accounts for the intended captures across all packages.
func checkInitializers(name string, file *ast.File, line func(token.Pos) int, captured map[string]bool) error {
	var findings []error
	for _, declaration := range file.Decls {
		general, ok := declaration.(*ast.GenDecl)
		if !ok || general.Tok != token.VAR {
			continue
		}
		for _, single := range specsKeyedAlone(general) {
			if !effectful(single, file) {
				continue
			}
			names := strings.Join(declaredNames(single), ", ")
			key := name + " " + names
			if _, intended := startCaptures[key]; !intended {
				findings = append(findings, fmt.Errorf("%s:%d: %s runs the module's code as its package initializes, edit: use sync.OnceValue at first use, plain data or a constant", name, line(single.Pos()), names))
			} else if captured != nil {
				captured[key] = true
			}
		}
	}
	return errors.Join(findings...)
}

// sourceRules checks the changed packages and supplies their direct imports
// for resolving definitions and tolerance helpers in the number census.
func (l *landing) sourceRules(ctx context.Context, candidate, base gosyntax.Snapshot) error {
	if len(candidate.Files)+len(base.Files) == 0 {
		return nil
	}
	imports := map[string]bool{}
	var findings []error
	for _, file := range candidate.Files {
		if strings.Contains("/"+file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return err
		}
		if !file.Test {
			if err := checkInitializers(file.Path, syntax, file.Line, nil); err != nil {
				findings = append(findings, err)
			}
		}
		for _, spec := range syntax.Imports {
			if dir, local := strings.CutPrefix(gosyntax.ImportPath(spec), "overgo/"); local && filepath.IsLocal(dir) {
				imports[dir] = true
			}
		}
	}
	for _, file := range candidate.Files {
		delete(imports, path.Dir(file.Path))
	}
	dependencies, err := l.packageSource(imports)
	if err != nil {
		return errors.Join(append(findings, err)...)
	}
	delta := repoanalysis.ValidateSourceDelta(ctx, l.Repo, l.stageRoot(), l.builtOn(), l.candidate, candidate, base, dependencies)
	return errors.Join(append(findings, delta)...)
}
