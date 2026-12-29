package landing

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/scanner"
	"go/token"
	"go/types"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/repoanalysis"
)

const webuiStatic = "internal/server/webui_static.go"

// codeChanges are what changed in a checkout's Go code between two commits, as a pass's reach reads it: the functions
// whose declaration changed, the package directories whose package-level declarations, files or data files changed
// (every function of which counts as changed), the package directories whose test code changed beyond its tests' own
// functions (every test of which a change reaches, coverage leaving test code out), the tests whose own function alone
// changed (testEntries, by directory and name), the Go files whose edit reaches no package whole (narrow: a test file
// with the tests whose own functions it changed, and any Go file whose edit is only comments and layout, with none),
// every changed path, and the paths outside any package, which the record of what each lane reads decides
// (StillHolds).
type codeChanges struct {
	// caseBody identifies an edit confined to one dispatch arm. It can
	// predict the next counter but cannot make a result stand.
	caseBody string
	// Only edits to existing assets can use a previous cache inventory.
	webuiModified                                  []string
	methodSetChanged                               bool
	functions, packages, testPackages, testEntries map[string]bool
	narrow                                         map[string][]string
	paths, elsewhere                               []string
	// packageLevel are the paths of the changes that run whether or not a recorded function of their package runs: an
	// init, a variable computed as the package initializes, cgo, a file a build compiles beside its Go, a directive,
	// and an import that links or drops a package that runs code as it initializes (startupChanged). A pass that executed
	// none of the package's functions is reached by them still where its test imports the package, which its lane's
	// package reach decides (SQA-667). Any other change of a package is judged by what each pass executed alone: a data
	// file, an embedded one, an import that runs nothing as it initializes (SQA-740), and a changed constant, variable or
	// type, whose users are found by name (nameUsers).
	packageLevel []string
}

// wholePaths are the changed paths that reach every test of a package: all but a Go file whose edit is narrower
// (narrow).
func (c codeChanges) wholePaths() []string {
	return slices.DeleteFunc(slices.Clone(c.paths), func(path string) bool {
		_, narrow := c.narrow[path]
		return narrow
	})
}

// silent says path is a Go file whose edit is only comments and layout, which changes no test.
func (c codeChanges) silent(path string) bool {
	tests, narrow := c.narrow[path]
	return narrow && len(tests) == 0
}

// treeAt is the checkout at root as the commit at holds it, or its working tree, where a landing's candidate stands,
// where at is empty; reads keeps what it has read of it, where the tree was made to keep it (newTreeAt), and readers is
// the census of what reads the checkout's documents (census.proven), shared where its taker hands it one.
type treeAt struct {
	ctx      context.Context
	root, at string
	reads    *treeReads
	readers  census
	// A caller needing every result can reject a base as soon as a direct
	// edit reaches any required result. Partial changes never award credit.
	reject func(base string, direct codeChanges) bool
}

// treeReads is what has been read of a tree, each file, directory listing (a commit's Go files by directory, listed
// once), set of test declarations, package's imports, binary's closure and package's startup read once however many
// changed files and bases ask for it (SQA-686: each changed file had listed, read and parsed its test directory again,
// for each base, some 44 s of every working-tree judgment).
type treeReads struct {
	mu           sync.Mutex
	files        map[string]treeRead[[]byte]
	syntax       map[string]treeRead[*ast.File]
	matches      map[string]treeRead[[]byte]
	promotion    map[string]treeRead[promotion]
	edits        map[string]treeRead[fileEdit]
	listings     map[string]treeRead[[]string]
	committed    map[string]treeRead[map[string][]string]
	declarations map[string]treeRead[testIndex]
	imports      map[string]treeRead[[]string]
	closures     map[string]treeRead[map[string]bool]
	starts       map[string]treeRead[bool]
}

// treeRead is one thing read of a tree and the error reading it gave.
type treeRead[T any] struct {
	value T
	err   error
}

// newTreeAt is the tree at root as the commit at holds it, its working tree where at is empty, keeping what is read of
// it.
func newTreeAt(ctx context.Context, root, at string) treeAt {
	return treeAt{ctx: ctx, root: root, at: at, readers: checkoutCensus(root), reads: &treeReads{files: map[string]treeRead[[]byte]{}, listings: map[string]treeRead[[]string]{},
		syntax: map[string]treeRead[*ast.File]{}, matches: map[string]treeRead[[]byte]{}, promotion: map[string]treeRead[promotion]{}, edits: map[string]treeRead[fileEdit]{},
		committed: map[string]treeRead[map[string][]string]{}, declarations: map[string]treeRead[testIndex]{},
		imports: map[string]treeRead[[]string]{}, closures: map[string]treeRead[map[string]bool]{}, starts: map[string]treeRead[bool]{}}}
}

// kept is what read gives under key in reads, read once where the tree keeps its reads.
func kept[T any](tree treeAt, reads func(*treeReads) map[string]treeRead[T], key string, read func() (T, error)) (T, error) {
	if tree.reads == nil {
		return read()
	}
	tree.reads.mu.Lock()
	got, done := reads(tree.reads)[key]
	tree.reads.mu.Unlock()
	if !done {
		got.value, got.err = read()
		tree.reads.mu.Lock()
		reads(tree.reads)[key] = got
		tree.reads.mu.Unlock()
	}
	return got.value, got.err
}

// read is the file at the slash path of the tree.
func (tree treeAt) read(path string) ([]byte, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]byte] { return reads.files }, path, func() ([]byte, error) {
		if tree.at == "" {
			return os.ReadFile(filepath.Join(tree.root, filepath.FromSlash(path)))
		}
		return gitauthority.Query(tree.ctx, tree.root, "show", tree.at+":"+path)
	})
}

// syntax is the immutable syntax of the file in this tree. Every base inspects the same target.
// Readers that need comments or token positions keep their own declaration differences (edit).
func (tree treeAt) syntax(file string) (*ast.File, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[*ast.File] { return reads.syntax }, file, func() (*ast.File, error) {
		source, err := tree.read(file)
		if err != nil {
			return nil, err
		}
		return parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
	})
}

// prefetch reads the files at the slash paths of a tree a commit holds in one git process (gitauthority.Objects), so
// each read of them after is kept; a path the commit lacks is read, when asked, as git says. The working tree reads its
// files from disk, and fetches nothing.
func (tree treeAt) prefetch(paths []string) error {
	if tree.at == "" || tree.reads == nil {
		return nil
	}
	tree.reads.mu.Lock()
	var names []string
	for _, path := range paths {
		if _, read := tree.reads.files[path]; !read {
			names = append(names, tree.at+":"+path)
		}
	}
	tree.reads.mu.Unlock()
	objects, err := gitauthority.Objects(tree.ctx, tree.root, names)
	if err != nil {
		return err
	}
	tree.reads.mu.Lock()
	defer tree.reads.mu.Unlock()
	for name, content := range objects {
		tree.reads.files[strings.TrimPrefix(name, tree.at+":")] = treeRead[[]byte]{value: content}
	}
	return nil
}

// goFiles are the slash paths of the Go files the tree holds in directory: a commit's, as one listing of its whole tree
// says them, which a binary's closure reads for each of its packages (closure).
func (tree treeAt) goFiles(directory string) ([]string, error) {
	if tree.at != "" {
		listed, err := kept(tree, func(reads *treeReads) map[string]treeRead[map[string][]string] { return reads.committed }, "", func() (map[string][]string, error) {
			names, err := gitauthority.Query(tree.ctx, tree.root, "ls-tree", "-r", "--name-only", tree.at)
			byDirectory := map[string][]string{}
			for name := range strings.FieldsSeq(string(names)) {
				if strings.HasSuffix(name, ".go") {
					byDirectory[path.Dir(name)] = append(byDirectory[path.Dir(name)], name)
				}
			}
			return byDirectory, err
		})
		return listed[directory], err
	}
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]string] { return reads.listings }, directory, func() ([]string, error) {
		var listed []string
		found, err := filepath.Glob(filepath.Join(tree.root, filepath.FromSlash(directory), "*.go"))
		for _, file := range found {
			listed = append(listed, path.Join(directory, filepath.Base(file)))
		}
		return listed, err
	})
}

// testFiles are the slash paths of the test files the tree holds in directory.
func (tree treeAt) testFiles(directory string) ([]string, error) {
	files, err := tree.goFiles(directory)
	return slices.DeleteFunc(slices.Clone(files), func(file string) bool { return !strings.HasSuffix(file, "_test.go") }), err
}

// testingLinks holds, for each tree's root, the packages every test binary of the tree links (testingLinksIn), each
// listed once a process.
var testingLinks sync.Map

// testingLinksIn are the packages every test binary of the tree at root links, testing and what it imports, as the
// package graph lists them in that root (gosource.ListGraph): an import of one runs nothing a test binary did not run.
// They are listed in the tree's own root: listed in this process's folder, a fixture landing's test started go on this
// module, so go test kept each such test's package, and its cached pass, under the identity of the whole tree
// (SQA-721).
func testingLinksIn(root string) (map[string]bool, error) {
	links, _ := testingLinks.LoadOrStore(root, sync.OnceValues(func() (map[string]bool, error) {
		listed, err := gosource.ListGraph(context.Background(), root, false, "testing")
		if err != nil {
			return nil, err
		}
		links := map[string]bool{}
		for _, pkg := range listed {
			links[pkg.ImportPath] = true
			for _, dependency := range pkg.Deps {
				links[dependency] = true
			}
		}
		return links, nil
	}))
	return links.(func() (map[string]bool, error))()
}

// changesSince reads what changed in tree since base: up to its commit, or to its working tree.
func changesSince(tree treeAt, base string) (codeChanges, error) {
	edits, err := compareFiles(tree, base, true)
	if err != nil {
		return codeChanges{}, err
	}
	changes := edits.code
	baseTree, named, packages, methods := edits.base, edits.named, edits.packages, edits.methods
	if tree.reject != nil && tree.reject(base, changes) {
		return codeChanges{}, errors.New("a required test is reached directly")
	}
	elsewhere, packageLevel, err := changes.dataChanges(baseTree, tree, edits.data, named, packages)
	if err != nil {
		return codeChanges{}, err
	}
	changes.elsewhere, changes.packageLevel = append(changes.elsewhere, elsewhere...), append(changes.packageLevel, packageLevel...)
	changedMethods, err := methodSetChanges(baseTree, tree, methods[0], methods[1], named)
	if err != nil {
		return codeChanges{}, err
	}
	changes.methodSetChanged = len(changedMethods) > 0
	if changes.methodSetChanged {
		packageLevel, err := changes.methodSetUsers(tree, gomodule.Declared(tree.root), changedMethods, named, packages)
		if err != nil {
			return codeChanges{}, err
		}
		changes.packageLevel = append(changes.packageLevel, packageLevel...)
	}
	for directory, names := range named {
		if len(names) == 0 {
			delete(named, directory)
		}
	}
	if len(named) > 0 {
		packageLevel, err := changes.nameUsers(tree, gomodule.Declared(tree.root), named, packages)
		if err != nil {
			return codeChanges{}, err
		}
		changes.packageLevel = append(changes.packageLevel, packageLevel...)
	}
	return changes, nil
}

// fileChanges records direct edits before following their users. Signatures
// are compared across the whole package so a move within it changes nothing.
type fileChanges struct {
	code     codeChanges
	base     treeAt
	data     []string
	named    map[string][]string
	packages map[string]string
	methods  [2]map[string]map[string]string
}

// compareFiles classifies edits in both trees. Only the retest needs to follow
// changed declarations and data to their users.
func compareFiles(tree treeAt, base string, traceReaders bool) (fileChanges, error) {
	arguments := []string{"diff", "--name-status", "--no-renames", base}
	if tree.at != "" {
		arguments = append(arguments, tree.at)
	}
	ctx, root := tree.ctx, tree.root
	baseTree := newTreeAt(ctx, root, base)
	listed, err := gitauthority.Query(ctx, root, arguments...)
	if err != nil {
		return fileChanges{}, err
	}
	changes := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{},
		testEntries: map[string]bool{}, narrow: map[string][]string{}}
	// The Go files the change touches are read from each commit in one process each, not one each (SQA-686).
	var touched []string
	for line := range strings.Lines(string(listed)) {
		if _, path, found := strings.Cut(strings.TrimSpace(line), "\t"); found && strings.HasSuffix(path, ".go") {
			touched = append(touched, path)
		}
	}
	if err := errors.Join(baseTree.prefetch(touched), tree.prefetch(touched)); err != nil {
		return fileChanges{}, err
	}
	// named are the package-level names changed in each package directory, packages each directory's package name, and
	// data the changed files that are no Go (dataChanges).
	named, packages := map[string][]string{}, map[string]string{}
	methods := [2]map[string]map[string]string{{}, {}}
	var data []string
	webuiWhole := false
	for line := range strings.Lines(string(listed)) {
		status, path, found := strings.Cut(strings.TrimSpace(line), "\t")
		if !found {
			continue
		}
		changes.paths = append(changes.paths, path)
		if name, asset := strings.CutPrefix(path, "internal/server/webui/"); asset {
			if status != "M" {
				webuiWhole = true
			}
			changes.webuiModified = append(changes.webuiModified, name)
		} else if path == webuiStatic {
			webuiWhole = true
		}
		directory := filepath.ToSlash(filepath.Dir(path))
		// A file beneath a testdata directory, Go among them, is data no package compiles (repoanalysis.Testdata).
		if repoanalysis.Testdata(path) {
			data = append(data, path)
			continue
		}
		// An added or deleted Go file is read as a changed one against an empty file for the side that lacks it, so a
		// file of comments and a package clause reaches nothing, and its functions, helpers, declarations, imports and
		// directives reach what a change to them would (SQA-666).
		sides := func() (before, after []byte, err error) {
			if status != "A" {
				if before, err = baseTree.read(path); err != nil {
					return nil, nil, err
				}
			}
			if status != "D" {
				after, err = tree.read(path)
			}
			return before, after, err
		}
		read := status == "M" || status == "A" || status == "D"
		switch {
		case traceReaders && read && strings.HasSuffix(path, ".s") && compiledByName(path):
			before, after, err := sides()
			if err != nil {
				return fileChanges{}, err
			}
			names, err := tree.assemblyChanges(baseTree, path, before, after, packages)
			if err != nil {
				return fileChanges{}, err
			}
			if len(names) != 0 {
				named[directory] = append(named[directory], names...)
			} else {
				data = append(data, path)
			}
		case strings.HasSuffix(path, "_test.go") && read:
			before, after, err := sides()
			if err != nil {
				return fileChanges{}, err
			}
			tests, whole, err := changedTests(baseTree, tree, path, before, after, traceReaders)
			if err != nil {
				return fileChanges{}, err
			}
			if whole {
				changes.testPackages[directory] = true
				continue
			}
			changes.narrow[path] = tests
			for _, test := range tests {
				changes.testEntries[directory+" "+test] = true
			}
		case strings.HasSuffix(path, "_test.go"):
			changes.testPackages[directory] = true
		case strings.HasSuffix(path, ".go") && read:
			before, after, err := sides()
			if err != nil {
				return fileChanges{}, err
			}
			edit, err := tree.edit(path, before, after)
			if err != nil {
				return fileChanges{}, err
			}
			changed, names, imports, packageLevel := edit.functions, edit.names, edit.imports, edit.packageLevel
			// For a file verdict a changed declaration already rules out a
			// silent edit. Only test reach needs its import and method effects.
			if !traceReaders && (len(changed) != 0 || len(names) != 0 || packageLevel) {
				continue
			}
			for side, signatures := range edit.methods {
				if methods[side][directory] == nil {
					methods[side][directory] = map[string]string{}
				}
				maps.Copy(methods[side][directory], signatures)
			}
			packages[directory] = cmp.Or(packages[directory], edit.pkg)
			if len(imports) > 0 && !packageLevel {
				if packageLevel, err = startupChanged(baseTree, tree, path, imports); err != nil {
					return fileChanges{}, err
				}
			}
			if len(changed) == 0 && len(names) == 0 && !packageLevel {
				changes.narrow[path] = nil
			}
			for _, key := range changed {
				changes.functions[key] = true
			}
			if edit.caseBody != "" {
				changes.caseBody = edit.caseBody
			}
			if packageLevel {
				changes.packages[directory] = true
				changes.packageLevel = append(changes.packageLevel, path)
			}
			named[directory] = append(named[directory], names...)
		case strings.HasSuffix(path, ".go"):
			changes.packages[directory] = true
			changes.packageLevel = append(changes.packageLevel, path)
		default:
			data = append(data, path)
		}
	}
	if webuiWhole {
		changes.webuiModified = nil
	}
	return fileChanges{code: changes, base: baseTree, data: data, named: named, packages: packages, methods: methods}, nil
}

// Assembly stubs have no coverage counters. Follow both versions through their
// Go callers, or just the appended leaves if the old file is unchanged and
// no other assembly or header names them.
func (tree treeAt) assemblyChanges(base treeAt, file string, before, after []byte, packages map[string]string) ([]string, error) {
	var appended string
	if tail, ok := bytes.CutPrefix(after, before); ok && bytes.HasSuffix(before, []byte("\n")) {
		if bytes.IndexByte(tail, '#') >= 0 {
			return nil, nil
		}
		appended, after = string(tail), tail
	}
	dir := path.Dir(file)
	old, err := base.localAssembly(dir, before, appended, packages)
	if err != nil || before != nil && len(old) == 0 {
		return nil, err
	}
	now, err := tree.localAssembly(dir, after, "", packages)
	if err != nil || after != nil && len(now) == 0 {
		return nil, err
	}
	if appended == "" {
		// A leaf may itself be called by assembly, which has no Go coverage.
		// Check both trees so a removed or renamed caller cannot hide it.
		if refs, err := base.assemblyReferences(file, old); err != nil || refs {
			return nil, err
		}
		now = slices.Concat(old, now)
	} else {
		for _, name := range now {
			if slices.Contains(old, name) {
				return nil, nil
			}
		}
	}
	if refs, err := tree.assemblyReferences(file, now); err != nil || refs {
		return nil, err
	}
	return now, nil
}

func (tree treeAt) assemblyReferences(file string, names []string) (bool, error) {
	if len(names) == 0 {
		return false, nil
	}
	args := []string{"grep", "-l", "-F"}
	if tree.at == "" {
		args = append(args, "--untracked")
	}
	for _, name := range names {
		args = append(args, "-e", name)
	}
	if tree.at != "" {
		args = append(args, tree.at)
	}
	refs, err := gitauthority.Matches(tree.ctx, tree.root, append(args, "--", "*.s", "*.h", ":(exclude,literal)"+file)...)
	return len(refs) != 0, err
}

// assemblyLeaves accepts macros only in the byte-identical prefix of an
// append, before its first TEXT, with no use in the appended source.
func assemblyLeaves(source, appended string) []string {
	var names []string
	var continuation, returned bool
	for line := range strings.Lines(source) {
		code, _, _ := strings.Cut(line, "//")
		code = strings.TrimSpace(code)
		if strings.Contains(code, "/*") || strings.Contains(code, "CALL") || strings.Contains(code, "JMP") || strings.Contains(code, "(PC)") {
			return nil
		}
		if definition, ok := strings.CutPrefix(code, "#define "); ok || continuation {
			if appended == "" || len(names) != 0 || code == "" || strings.ContainsAny(definition, "#·") || strings.Contains(definition, "SB") {
				return nil
			}
			if ok {
				name, _, _ := strings.Cut(strings.Fields(definition)[0], "(")
				if continuation || !token.IsIdentifier(name) || strings.Contains(appended, name) {
					return nil
				}
			}
			continuation = strings.HasSuffix(code, "\\")
			continue
		}
		if code == "" || code == "#include \"textflag.h\"" && len(names) == 0 {
			continue
		}
		if strings.ContainsAny(code, "#;\\") {
			return nil
		}
		fields := strings.Fields(code)
		switch fields[0] {
		case "TEXT":
			if len(fields) < 2 || len(names) != 0 && !returned || strings.Count(code, "SB") != 1 {
				return nil
			}
			symbol, _, ok := strings.Cut(fields[1], "(SB),")
			name, private := strings.CutPrefix(symbol, "·")
			if !ok || !private || !token.IsIdentifier(name) || slices.Contains(names, name) {
				return nil
			}
			names = append(names, name)
		case "DATA", "GLOBL", "BL", "BLR", "JAL", "JALR":
			return nil
		default:
			if len(names) == 0 || strings.Contains(code, "SB") || strings.Contains(code, "·") {
				return nil
			}
		}
		returned = code == "RET"
	}
	if !returned {
		return nil
	}
	return names
}

// Only package functions declared by a Go stub have callers nameUsers can trace.
func (tree treeAt) localAssembly(directory string, source []byte, appended string, packages map[string]string) ([]string, error) {
	names := assemblyLeaves(string(source), appended)
	if len(names) == 0 {
		return nil, nil
	}
	files, err := tree.goFiles(directory)
	if err != nil {
		return nil, err
	}
	if err := tree.prefetch(files); err != nil {
		return nil, err
	}
	stubs := map[string]bool{}
	for _, file := range files {
		if strings.HasSuffix(file, "_test.go") {
			continue
		}
		parsed, err := tree.syntax(file)
		if err != nil {
			return nil, err
		}
		for _, decl := range parsed.Decls {
			if f, ok := decl.(*ast.FuncDecl); ok && f.Recv == nil && f.Body == nil {
				stubs[f.Name.Name] = true
				packages[directory] = cmp.Or(packages[directory], parsed.Name.Name)
			}
		}
	}
	for _, name := range names {
		if !stubs[name] {
			return nil, nil
		}
	}
	return names, nil
}

// dataChanges marks in c what a change to each file of paths, none of them Go, reaches, and says the paths beneath no
// package, which the lanes' reads decide (elsewhere), and those a package compiles, which change it at its level. A file
// a build of its directory's package compiles by its name (assembly, C, a .syso: compiledByName) changes the package as
// its Go would. Any other is data, read through what names it: a file a //go:embed directive of a package above it
// fills variables with is read through them, which change as a constant does, by name (embedders, named, nameUsers); one
// whose readers the document census proves changes them alone, as the lanes' reach reads it (census.proven), and one in a
// directory of no Go beneath a package that the census measures changes what may read it (census.known); any other
// of a package's directory that nothing embeds is read by a name the package's code makes, so the package changes
// (packages); and the declarations whose string literals spell its name read it by path wherever they are
// (literalReaders), as latentimage's model tests read modelrecipe's moss_ultra_import.json. The module's files (go.mod,
// go.sum) reach every lane (SQA-740: every non-Go file of a Go package had changed it at its level, owing each test whose
// binary links the package: 163 browser tests for a kernel's PTX none of them executed, and 163 for a reading
// latentvideo embeds, which every one of them executed some function of and none read).
func (c codeChanges) dataChanges(base, tree treeAt, paths []string, named map[string][]string, packages map[string]string) (elsewhere, packageLevel []string, err error) {
	var held []string
	helpers := testHelpers{}
	for _, name := range paths {
		directory := path.Dir(name)
		if moduleFile(name) {
			elsewhere = append(elsewhere, name)
			continue
		}
		testdata := repoanalysis.Testdata(name)
		goDirectory, err := holdsGo(base, tree, directory)
		if err != nil {
			return nil, nil, err
		}
		if goDirectory && compiledByName(name) && !testdata {
			c.packages[directory] = true
			packageLevel = append(packageLevel, name)
			continue
		}
		embedding, err := embedders(base, tree, name)
		if err != nil {
			return nil, nil, err
		}
		// No package compiles testdata or files outside Go directories. Include
		// computed readers even for fixtures outside the package tree.
		if len(embedding) == 0 {
			readers := tree.readers.proven
			if testdata || !goDirectory {
				readers = tree.readers.known
			}
			if reach, known := readers(name); known {
				level, err := c.readBy(tree, reach, named, packages)
				if err != nil {
					return nil, nil, err
				}
				packageLevel = append(packageLevel, level...)
				continue
			}
			if testdata || !goDirectory {
				elsewhere = append(elsewhere, name)
				continue
			}
			c.packages[directory] = true
		}
		for owner, filled := range embedding {
			helpers.add(owner, filled.tests...)
			if len(filled.names) > 0 {
				named[owner] = append(named[owner], filled.names...)
				packages[owner] = cmp.Or(packages[owner], filled.pkg)
			}
		}
		held = append(held, name)
	}
	if err := c.owe(tree, helpers); err != nil {
		return nil, nil, err
	}
	read, err := c.literalReaders(tree, held, named, packages)
	return elsewhere, append(packageLevel, read...), err
}

// holdsGo says either tree holds Go files in directory.
func holdsGo(base, tree treeAt, directory string) (bool, error) {
	before, err := base.goFiles(directory)
	if err != nil {
		return false, err
	}
	after, err := tree.goFiles(directory)
	return len(before)+len(after) > 0, err
}

// compiledByName says a build of its directory's package on this machine compiles the file at the slash path name by its
// name and extension alone, as go/build chooses Go, assembly, C and .syso files, whatever build lines it holds: no test
// and nothing under testdata (gosource.Unlisted). It reads no tree, so it judges a file either tree holds alike: one
// the change deletes or renames away as well as one it adds or edits.
func compiledByName(name string) bool {
	if !gosource.Unlisted(name) {
		return false
	}
	context := build.Default
	context.OpenFile = func(string) (io.ReadCloser, error) { return io.NopCloser(strings.NewReader("")), nil }
	matched, err := context.MatchFile(path.Dir(name), path.Base(name))
	return err == nil && matched
}

// embedding is what the //go:embed directives of one package directory fill with a file: its variables' names, those
// its test files declare (tests), and its package's name.
type embedding struct {
	names, tests []string
	pkg          string
}

// embedders are, by package directory, the variables a //go:embed directive of either tree fills with the file at the
// slash path name, read in the Go files of each directory above it that holds any.
func embedders(base, tree treeAt, name string) (map[string]embedding, error) {
	filled := map[string]embedding{}
	for directory := path.Dir(name); ; directory = path.Dir(directory) {
		for _, side := range []treeAt{base, tree} {
			files, err := side.goFiles(directory)
			if err != nil {
				return nil, err
			}
			if err := side.prefetch(files); err != nil {
				return nil, err
			}
			for _, file := range files {
				source, err := side.read(file)
				if err != nil {
					return nil, err
				}
				if !bytes.Contains(source, []byte(embedDirective)) {
					continue
				}
				parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution|parser.ParseComments)
				if err != nil {
					return nil, err
				}
				for _, declaration := range parsed.Decls {
					general, isGeneral := declaration.(*ast.GenDecl)
					if !isGeneral {
						continue
					}
					for _, spec := range general.Specs {
						if !slices.ContainsFunc(embedLines(general, spec), func(line string) bool { return embeds(line, directory, name) }) {
							continue
						}
						held := filled[directory]
						if strings.HasSuffix(file, "_test.go") {
							held.tests = append(held.tests, declaredNames(&ast.GenDecl{Tok: general.Tok, Specs: []ast.Spec{spec}})...)
						} else {
							held.names = append(held.names, declaredNames(&ast.GenDecl{Tok: general.Tok, Specs: []ast.Spec{spec}})...)
							held.pkg = parsed.Name.Name
						}
						filled[directory] = held
					}
				}
			}
		}
		if directory == "." {
			return filled, nil
		}
	}
}

// embedDirective opens a //go:embed line, whose patterns name what fills the variable below it.
const embedDirective = "//go:embed"

// embedLines are the //go:embed lines above the variable spec of general declares: those above the spec, and above
// general where it declares that one alone.
func embedLines(general *ast.GenDecl, spec ast.Spec) []string {
	value, isValue := spec.(*ast.ValueSpec)
	if general.Tok != token.VAR || !isValue {
		return nil
	}
	groups := []*ast.CommentGroup{value.Doc}
	if !general.Lparen.IsValid() {
		groups = append(groups, general.Doc)
	}
	var lines []string
	for _, group := range groups {
		if group == nil {
			continue
		}
		for _, comment := range group.List {
			if strings.HasPrefix(comment.Text, embedDirective) {
				lines = append(lines, comment.Text)
			}
		}
	}
	return lines
}

// embeds says the //go:embed line of a package in directory fills its variable with the file at the slash path name
// beneath directory: one of its patterns matches the file, or a directory above it whose files it embeds.
func embeds(line, directory, name string) bool {
	relative := name
	if directory != "." {
		relative = strings.TrimPrefix(name, directory+"/")
	}
	for pattern := range strings.FieldsSeq(strings.TrimPrefix(line, embedDirective)) {
		// A pattern that does not read, which go build refuses, is taken to embed, as what cannot be placed reaches.
		if strings.HasPrefix(pattern, `"`) || strings.HasPrefix(pattern, "`") {
			unquoted, err := strconv.Unquote(pattern)
			if errors.Is(err, strconv.ErrSyntax) {
				return true
			}
			pattern = unquoted
		}
		pattern = strings.TrimPrefix(pattern, "all:")
		for candidate := relative; candidate != "."; candidate = path.Dir(candidate) {
			matched, err := path.Match(pattern, candidate)
			if matched || errors.Is(err, path.ErrBadPattern) {
				return true
			}
		}
	}
	return false
}

// literalReaders marks in c what reads the files of paths by their names: the declarations of the tree's Go files whose
// string literals spell a file's base name, wherever they are, as nameUsers marks those that name a changed name
// (usersIn), the names of those followed in turn joining named; it says the files changed at their package's level.
func (c codeChanges) literalReaders(tree treeAt, paths []string, named map[string][]string, packages map[string]string) (packageLevel []string, err error) {
	if len(paths) == 0 {
		return nil, nil
	}
	bases := make([]string, len(paths))
	for index, name := range paths {
		bases[index] = path.Base(name)
	}
	// spells says nodes hold a string literal that spells a base name.
	spells := func(nodes ...ast.Node) bool {
		found := false
		for _, node := range nodes {
			ast.Inspect(node, func(node ast.Node) bool {
				if literal, isLiteral := node.(*ast.BasicLit); isLiteral && literal.Kind == token.STRING {
					text, err := strconv.Unquote(literal.Value)
					found = found || err == nil && slices.ContainsFunc(bases, func(base string) bool { return strings.Contains(text, base) })
				}
				return !found
			})
		}
		return found
	}
	helpers := testHelpers{}
	err = eachGoFileHolding(tree, "-F", bases, func(file string, parsed *ast.File) {
		directory := path.Dir(file)
		follow, level := c.usersIn(file, parsed, spells, func(names ...string) { helpers.add(directory, names...) })
		if level {
			packageLevel = append(packageLevel, file)
		}
		if len(follow) > 0 {
			named[directory] = append(named[directory], follow...)
			packages[directory] = cmp.Or(packages[directory], parsed.Name.Name)
		}
	})
	if err != nil {
		return nil, err
	}
	return packageLevel, c.owe(tree, helpers)
}

// eachGoFileHolding hands each Go file of the module at tree that holds one of patterns, as git grep finds them by
// match (-w a word, -F a fixed string), parsed, to visit.
func eachGoFileHolding(tree treeAt, match string, patterns []string, visit func(file string, parsed *ast.File)) error {
	if len(patterns) == 0 {
		return nil
	}
	patterns = slices.Compact(slices.Sorted(slices.Values(patterns)))
	key := match + "\x00" + strings.Join(patterns, "\x00")
	listed, err := kept(tree, func(reads *treeReads) map[string]treeRead[[]byte] { return reads.matches }, key, func() ([]byte, error) {
		arguments := []string{"grep", "-l", match}
		for _, pattern := range patterns {
			arguments = append(arguments, "-e", pattern)
		}
		if tree.at != "" {
			arguments = append(arguments, tree.at)
		}
		return gitauthority.Matches(tree.ctx, tree.root, append(arguments, "--", "*.go")...)
	})
	if err != nil {
		return err
	}
	var files []string
	for line := range strings.Lines(string(listed)) {
		files = append(files, strings.TrimPrefix(strings.TrimSpace(line), tree.at+":"))
	}
	if err := tree.prefetch(files); err != nil {
		return err
	}
	for _, file := range files {
		parsed, err := tree.syntax(file)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		visit(file, parsed)
	}
	return nil
}

// fileEdit holds only the differences and method signatures, not the syntax of historical files.
type fileEdit struct {
	caseBody                  string
	functions, names, imports []string
	packageLevel              bool
	methods                   [2]map[string]string
	pkg                       string
}

// edit compares the same file versions once across bases. Each target path has one immutable after
// image, so the path and the exact earlier source identify the pair, including additions and deletions.
func (tree treeAt) edit(file string, before, after []byte) (fileEdit, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[fileEdit] { return reads.edits }, file+"\x00"+string(before), func() (edit fileEdit, err error) {
		edit.functions, edit.names, edit.imports, edit.packageLevel, err = changedDeclarations(file, before, after)
		if err != nil || strings.HasSuffix(file, "_test.go") {
			return edit, err
		}
		var arms [2]map[string]*ast.CaseClause
		for side, source := range [][]byte{before, after} {
			if len(source) == 0 {
				continue
			}
			fset := token.NewFileSet()
			parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution)
			if err != nil {
				return edit, err
			}
			edit.pkg = parsed.Name.Name
			edit.methods[side] = methodSets(file, source, fset, parsed)
			if len(edit.functions) == 1 && len(edit.names) == 0 && len(edit.imports) == 0 && !edit.packageLevel {
				for _, decl := range parsed.Decls {
					if fn, ok := decl.(*ast.FuncDecl); ok && plan.FunctionKey(file, fn) == edit.functions[0] {
						arms[side] = plan.DispatchCases(fn)
					}
				}
			}
		}
		// A fresh FileSet starts at 1. Require identical bytes outside
		// the same body, including its label and every switch guard.
		for name, a := range arms[0] {
			if b := arms[1][name]; b != nil && bytes.Equal(before[:a.Colon], after[:b.Colon]) && bytes.Equal(before[a.End()-1:], after[b.End()-1:]) {
				edit.caseBody = edit.functions[0] + " case " + name
				break
			}
		}
		return edit, nil
	})
}

// changedDeclarations are the functions of file whose declaration differs between before and after, read as their
// tokens so comments and layout change nothing; the package-level names whose declaration differs, a constant, a type
// or a variable whose initializer computes nothing, a variable's //go:embed lines among it, whose change reaches what
// names them (nameUsers); the import paths one side holds and the other not, which change its package at its level only
// where they link or drop a package that runs code as it initializes (startupChanged), an alias or a layout of them
// changing nothing; and whether the file changed at its package's level, as init, a variable whose initializer runs the
// module's code (effectful), or a comment the toolchain reads as code (a //go: directive such as //go:build, a
// // +build line, or the cgo preamble with its #cgo lines above import "C") does, any of which changes what every
// function of the package does (SQA-659: a cgo preamble every recorded test executes, and 50 //go:embed directives, kept
// passes current).
func changedDeclarations(file string, before, after []byte) (functions, names, imports []string, packageLevel bool, err error) {
	type declarations struct {
		functions, named map[string]string
		imports          map[string]bool
		others           []string
	}
	read := func(source []byte) (declarations, error) {
		read := declarations{functions: map[string]string{}, named: map[string]string{}, imports: map[string]bool{}}
		if len(source) == 0 {
			return read, nil
		}
		fset := token.NewFileSet()
		parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution|parser.ParseComments)
		if err != nil {
			return read, err
		}
		scoped := map[*ast.Comment]bool{}
		for _, declaration := range parsed.Decls {
			var tokens strings.Builder
			tokens.WriteString(declarationTokens(fset, source, declaration))
			if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Name.Name != "init" {
				if function.Doc != nil {
					for _, comment := range function.Doc.List {
						switch comment.Text {
						case "//go:noescape", "//go:nosplit", "//go:noinline", "//go:norace", "//go:uintptrescapes":
							scoped[comment] = true
							tokens.WriteString(" " + comment.Text)
						}
					}
				}
				// Stubs have no coverage. Only free functions can be traced by bare name.
				switch {
				case function.Body == nil && function.Recv != nil:
					read.others = append(read.others, tokens.String())
				case function.Body == nil:
					read.named[function.Name.Name] = tokens.String()
				default:
					read.functions[plan.FunctionKey(file, function)] = tokens.String()
				}
				continue
			}
			general, isGeneral := declaration.(*ast.GenDecl)
			if isGeneral && general.Tok == token.IMPORT {
				for _, spec := range general.Specs {
					read.imports[gosyntax.ImportPath(spec.(*ast.ImportSpec))] = true
				}
				read.others = append(read.others, cgoPreambles(general)...)
				continue
			}
			if isGeneral {
				// Each spec of a grouped declaration is keyed alone, so one added or changed reaches what names it and
				// not what names its neighbours; a constant group whose values follow their order (iota, or a spec
				// that repeats the one above it) is one key (SQA-700: one lock name added to processlock's group made
				// 941 of 1,076 recorded lane tests owed).
				for _, single := range specsKeyedAlone(general) {
					specTokens := tokens.String()
					if single != general {
						specTokens = general.Tok.String() + " " + declarationTokens(fset, source, single)
					}
					if effectful(single, parsed) {
						read.others = append(read.others, specTokens)
						continue
					}
					// A variable's //go:embed lines are its value, read as a constant's is by what names it.
					read.named[strings.Join(declaredNames(single), " ")] = strings.Join(slices.Concat([]string{specTokens}, embedLines(general, single.Specs[0])), " ")
				}
				continue
			}
			read.others = append(read.others, tokens.String())
		}
		// The build line of a file one side lacks gates that file alone, whose declarations are all changed already.
		gatesItself := len(before) == 0 || len(after) == 0
		for _, group := range parsed.Comments {
			for _, comment := range group.List {
				if scoped[comment] || strings.HasPrefix(comment.Text, "//go:generate ") || strings.HasPrefix(comment.Text, "//go:generate\t") {
					continue
				}
				constraint := strings.HasPrefix(comment.Text, "//go:build") || strings.HasPrefix(comment.Text, "// +build")
				directive := strings.HasPrefix(comment.Text, "//go:") && !strings.HasPrefix(comment.Text, embedDirective)
				if (directive || constraint) && !(constraint && gatesItself) {
					read.others = append(read.others, comment.Text)
				}
			}
		}
		slices.Sort(read.others)
		return read, nil
	}
	old, err := read(before)
	if err != nil {
		return nil, nil, nil, false, err
	}
	now, err := read(after)
	if err != nil {
		return nil, nil, nil, false, err
	}
	differ := func(old, now map[string]string) (keys []string) {
		for key, text := range now {
			if old[key] != text {
				keys = append(keys, key)
			}
		}
		for key := range old {
			if _, kept := now[key]; !kept {
				keys = append(keys, key)
			}
		}
		return keys
	}
	for _, declared := range differ(old.named, now.named) {
		names = append(names, strings.Fields(declared)...)
	}
	for importPath := range now.imports {
		if !old.imports[importPath] {
			imports = append(imports, importPath)
		}
	}
	for importPath := range old.imports {
		if !now.imports[importPath] {
			imports = append(imports, importPath)
		}
	}
	slices.Sort(imports)
	return differ(old.functions, now.functions), names, imports, !slices.Equal(old.others, now.others), nil
}

// specsKeyedAlone are the declarations a general declaration's specs are keyed by: one for each spec, or the whole
// declaration where it is a constant group whose values follow their order (a spec that names iota or repeats the
// expression above it).
func specsKeyedAlone(general *ast.GenDecl) []*ast.GenDecl {
	ordered := general.Tok == token.CONST && slices.ContainsFunc(general.Specs, func(spec ast.Spec) bool {
		value := spec.(*ast.ValueSpec)
		follows := len(value.Values) == 0
		for _, expression := range value.Values {
			ast.Inspect(expression, func(node ast.Node) bool {
				if identifier, isIdentifier := node.(*ast.Ident); isIdentifier && identifier.Name == "iota" {
					follows = true
				}
				return !follows
			})
		}
		return follows
	})
	if ordered {
		return []*ast.GenDecl{general}
	}
	alone := make([]*ast.GenDecl, len(general.Specs))
	for index, spec := range general.Specs {
		alone[index] = &ast.GenDecl{Tok: general.Tok, TokPos: spec.Pos(), Specs: []ast.Spec{spec}}
	}
	return alone
}

// pureConstructors are the calls, by import path and name, that a variable's initializer makes acting on nothing as its
// package initializes: a sentinel error, a value made once, at its first use, whose users read it by name, the
// standard library's functions that compute a value from their arguments alone, and a command-line flag's declaration,
// which the standard library keeps and whose value is read through the variable, by name. Code of the module's own
// runs at every test binary's start, so every test is recorded executing it and an edit to it owes them all
// (lazy-package-state); in a test file it makes any change it names owe its whole test package.
var pureConstructors = map[string][]string{
	"errors": {"New"}, "flag": {"Bool", "Duration", "Int", "String"}, "fmt": {"Errorf"},
	"hash/crc32": {"MakeTable"}, "math": {"Erfc", "Sqrt"},
	"net/netip": {"MustParsePrefix"}, "path/filepath": {"FromSlash", "Join"}, "reflect": {"TypeFor", "TypeOf"},
	"regexp": {"MustCompile"}, "slices": {"Index"}, "strings": {"Fields", "NewReplacer", "Repeat", "Split"},
	"sync": {"OnceFunc", "OnceValue", "OnceValues"},
}

// pureBuiltins are the builtins that compute a value from their arguments alone.
var pureBuiltins = []string{"append", "cap", "complex", "imag", "len", "make", "max", "min", "new", "real"}

// pureConstruction says call, in a file importing each package as imports names it, runs none of the module's code: one
// of pureConstructors, a pure builtin, or a conversion.
func pureConstruction(call *ast.CallExpr, imports map[string]string) bool {
	function := call.Fun
	// A generic call names its type arguments, one (sync.OnceValue[T]) or more (sync.OnceValues[A, B], SQA-700).
	switch generic := function.(type) {
	case *ast.IndexExpr:
		function = generic.X
	case *ast.IndexListExpr:
		function = generic.X
	}
	for paren, isParen := function.(*ast.ParenExpr); isParen; paren, isParen = function.(*ast.ParenExpr) {
		function = paren.X
	}
	switch typed := function.(type) {
	case *ast.ArrayType, *ast.ChanType, *ast.FuncType, *ast.InterfaceType, *ast.MapType, *ast.StarExpr:
		return true
	case *ast.Ident:
		switch types.Universe.Lookup(typed.Name).(type) {
		case *types.TypeName:
			return true
		case *types.Builtin:
			return slices.Contains(pureBuiltins, typed.Name)
		}
	case *ast.SelectorExpr:
		owner, isIdentifier := typed.X.(*ast.Ident)
		return isIdentifier && slices.Contains(pureConstructors[imports[owner.Name]], typed.Sel.Name)
	}
	return false
}

// importNames maps each name file refers to an imported package by to the package's import path.
func importNames(file *ast.File) map[string]string {
	names := map[string]string{}
	for _, spec := range file.Imports {
		quoted := gosyntax.ImportPath(spec)
		name := path.Base(quoted)
		if spec.Name != nil {
			name = spec.Name.Name
		}
		names[name] = quoted
	}
	return names
}

// effectful says a general declaration of file acts as its package initializes, or for every function of it, so its
// change reaches every test of an importing package: an import, or a variable whose initializer calls the module's
// code (pureConstruction). A function it builds runs when it is called, by what reads the variable, which names it.
func effectful(general *ast.GenDecl, file *ast.File) bool {
	if general.Tok == token.IMPORT {
		return true
	}
	if general.Tok != token.VAR {
		return false
	}
	imports := importNames(file)
	return slices.ContainsFunc(general.Specs, func(spec ast.Spec) bool {
		computes := false
		for _, expression := range spec.(*ast.ValueSpec).Values {
			ast.Inspect(expression, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.FuncLit:
					return false
				case *ast.CallExpr:
					computes = computes || !pureConstruction(typed, imports)
				}
				return !computes
			})
		}
		return computes
	})
}

// declaredNames are the names a constant, type or variable declaration declares.
func declaredNames(general *ast.GenDecl) (names []string) {
	for _, spec := range general.Specs {
		switch typed := spec.(type) {
		case *ast.ValueSpec:
			for _, name := range typed.Names {
				names = append(names, name.Name)
			}
		case *ast.TypeSpec:
			names = append(names, typed.Name.Name)
		}
	}
	return names
}

// nameUsers marks in c what names the package-level names changed in each package directory of the module at
// tree: a function that names one, in its package or by its package's name where its file imports it, counts as
// changed, which what each test executed then judges; a test function that names one is owed alone, and other test
// code that does makes its package's tests owed; and a declaration that names one changes its own names in turn, until
// none is new. A file that holds a name as a word is read, as git grep finds it (package-level-uses: a change of a
// package's declarations had made owed every test of every package that imports it, though most named nothing
// changed).
func (c codeChanges) nameUsers(tree treeAt, module string, changed map[string][]string, packages map[string]string) (packageLevel []string, err error) {
	pending, seen := changed, map[string]bool{}
	// Follow API changes first so a second route through private storage
	// cannot hide one. Only unchanged structs reached via their private
	// fields start the layout-only pass.
	storage := map[string][]string{}
	layoutOnly := false
	// helpers are the names of each directory's test declarations that name a changed name (testsNaming).
	helpers := testHelpers{}
	for len(pending) > 0 || len(storage) > 0 {
		// Keep opaque structs separate even when one holds another.
		opaque := len(pending) == 0
		if opaque {
			pending, storage, layoutOnly = storage, map[string][]string{}, true
		}
		var words []string
		for directory, names := range pending {
			for _, name := range names {
				seen[directory+" "+name] = true
				words = append(words, name)
			}
		}
		next := map[string][]string{}
		err := eachGoFileHolding(tree, "-w", words, func(file string, parsed *ast.File) {
			directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
			if !test && packages[directory] == "" {
				packages[directory] = parsed.Name.Name
			}
			// The names a file sees: its own package's bare, and an imported package's by the name it is imported as.
			bare := map[string]bool{}
			if parsed.Name.Name == packages[directory] {
				for _, name := range pending[directory] {
					bare[name] = true
				}
			}
			qualified := map[string]map[string]bool{}
			for _, imported := range parsed.Imports {
				target := gosyntax.ImportPath(imported)
				directory, inModule := strings.CutPrefix(target, module+"/")
				if !inModule || len(pending[directory]) == 0 {
					continue
				}
				local := cmp.Or(packages[directory], path.Base(directory))
				if imported.Name != nil {
					local = imported.Name.Name
				}
				for _, name := range pending[directory] {
					if local == "." {
						bare[name] = true
						continue
					}
					if qualified[local] == nil {
						qualified[local] = map[string]bool{}
					}
					qualified[local][name] = true
				}
			}
			if len(bare) == 0 && len(qualified) == 0 {
				return
			}
			names := func(nodes ...ast.Node) bool {
				found := false
				var look func(node ast.Node) bool
				look = func(node ast.Node) bool {
					switch typed := node.(type) {
					case *ast.SelectorExpr:
						if packaged, isIdent := typed.X.(*ast.Ident); isIdent && qualified[packaged.Name][typed.Sel.Name] {
							found = true
						}
						ast.Inspect(typed.X, look)
						return false
					case *ast.Ident:
						found = found || bare[typed.Name]
					}
					return !found
				}
				for _, node := range nodes {
					if body, ok := node.(*ast.StructType); ok && layoutOnly {
						for _, field := range body.Fields.List {
							if visibleField(field) || !handlePointer(field, qualified) {
								ast.Inspect(field, look)
							}
						}
						continue
					}
					if signature, ok := node.(*ast.FuncType); ok && opaque && signature.TypeParams == nil {
						if body, ok := nodes[len(nodes)-1].(*ast.BlockStmt); ok {
							for _, field := range slices.Concat(fieldsOf(signature.Params), fieldsOf(signature.Results)) {
								if !handlePointer(field, qualified) || !forwardsHandle(parsed, signature, body, field) {
									ast.Inspect(field, look)
								}
							}
							continue
						}
					}
					ast.Inspect(node, look)
				}
				return found
			}
			follow, level := c.usersIn(file, parsed, names, func(names ...string) { helpers.add(directory, names...) })
			if level {
				packageLevel = append(packageLevel, file)
			}
			for _, name := range follow {
				if !seen[directory+" "+name] {
					if ast.IsExported(name) && opaqueStruct(parsed, name) {
						storage[directory] = append(storage[directory], name)
					} else {
						next[directory] = append(next[directory], name)
					}
				}
			}
		})
		if err != nil {
			return nil, err
		}
		pending = next
	}
	return packageLevel, c.owe(tree, helpers)
}

// An unchanged declaration with only private, named fields exposes none
// of the storage reached through those fields to its importers.
func opaqueStruct(file *ast.File, name string) bool {
	body := declaredStruct(file, name)
	return body != nil && !slices.ContainsFunc(body.Fields.List, visibleField)
}

func declaredStruct(file *ast.File, name string) *ast.StructType {
	for _, group := range file.Decls {
		gen, ok := group.(*ast.GenDecl)
		if !ok || gen.Tok != token.TYPE {
			continue
		}
		for _, spec := range gen.Specs {
			decl := spec.(*ast.TypeSpec)
			if decl.Name.Name == name && !decl.Assign.IsValid() {
				body, _ := decl.Type.(*ast.StructType)
				return body
			}
		}
	}
	return nil
}

func visibleField(field *ast.Field) bool {
	return len(field.Names) == 0 || slices.ContainsFunc(field.Names, (*ast.Ident).IsExported)
}

// A pointer has the same layout whatever the pointee stores.
func handlePointer(field *ast.Field, qualified map[string]map[string]bool) bool {
	ptr, ok := field.Type.(*ast.StarExpr)
	if !ok {
		return false
	}
	ref, ok := ptr.X.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	pkg, ok := ref.X.(*ast.Ident)
	return ok && qualified[pkg.Name][ref.Sel.Name]
}

// A constructor can store a handle in a known private field of the same
// pointer type. Keep unknown destinations, including interfaces.
func handleStores(file *ast.File, value ast.Expr, result, pointer string, allowed map[ast.Expr]bool) {
	addr, ok := value.(*ast.UnaryExpr)
	if !ok || addr.Op != token.AND {
		return
	}
	lit, ok := addr.X.(*ast.CompositeLit)
	if !ok || result != "*"+types.ExprString(lit.Type) {
		return
	}
	holder := declaredStruct(file, gosyntax.ReceiverType(lit.Type))
	if holder == nil {
		return
	}
	for _, member := range holder.Fields.List {
		if visibleField(member) || types.ExprString(member.Type) != pointer {
			continue
		}
		for _, item := range lit.Elts {
			pair, ok := item.(*ast.KeyValueExpr)
			if ok && slices.ContainsFunc(member.Names, func(id *ast.Ident) bool { return id.Name == types.ExprString(pair.Key) }) {
				allowed[pair.Key], allowed[pair.Value] = true, true
			}
		}
	}
}

// The body is still checked for explicit value uses. An argument, alias,
// dereference or other unknown use of the pointer can expose its storage.
func forwardsHandle(file *ast.File, signature *ast.FuncType, body *ast.BlockStmt, field *ast.Field) bool {
	var returned ast.Expr
	if signature.Results.NumFields() == 1 && len(body.List) == 1 {
		if ret, ok := body.List[0].(*ast.ReturnStmt); ok && len(ret.Results) == 1 {
			returned = ret.Results[0]
		}
	}
	if slices.Contains(fieldsOf(signature.Results), field) {
		// Only a direct return rules out an escape through an inferred local.
		if sel, ok := returned.(*ast.SelectorExpr); ok {
			returned = sel.X
		}
		_, direct := returned.(*ast.Ident)
		return direct
	}
	allowed := map[ast.Expr]bool{}
	if returned != nil {
		result, pointer := types.ExprString(signature.Results.List[0].Type), types.ExprString(field.Type)
		if result == pointer {
			allowed[returned] = true
		} else {
			handleStores(file, returned, result, pointer, allowed)
		}
	}
	for node := range ast.Preorder(body) {
		switch use := node.(type) {
		case *ast.FuncLit:
			return false
		case *ast.BinaryExpr:
			if use.Op == token.EQL || use.Op == token.NEQ {
				allowed[use.X], allowed[use.Y] = true, true
			}
		case *ast.CallExpr:
			// Executed methods are reached by their own receiver.
			if method, ok := use.Fun.(*ast.SelectorExpr); ok {
				allowed[method.X] = true
			}
		case *ast.Ident:
			if !allowed[use] && slices.ContainsFunc(field.Names, func(id *ast.Ident) bool { return id.Name == use.Name }) {
				return false
			}
		}
	}
	return true
}

// usersIn marks in c the declarations of the Go file file, parsed, whose code mentions says names something changed: a
// function counts as changed; a test function, or a test method's receiver, is a test helper (help), whose tests
// testsNaming finds; test code that acts as its package initializes makes its package's tests owed; a declaration that
// acts as its package initializes changes what every function of its package reads, named or not, as a change to it
// there would (changedDeclarations), so the package changes at its level (level, SQA-681: a registration that read a
// changed constant left the tests of its package's registry current); and any other declaration's names change in turn
// (follow).
func (c codeChanges) usersIn(file string, parsed *ast.File, mentions func(nodes ...ast.Node) bool, help func(names ...string)) (follow []string, level bool) {
	directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
	for _, declaration := range parsed.Decls {
		switch typed := declaration.(type) {
		case *ast.FuncDecl:
			parts := []ast.Node{typed.Type}
			if typed.Recv != nil {
				parts = append(parts, typed.Recv)
			}
			if typed.Body != nil {
				parts = append(parts, typed.Body)
			}
			switch {
			case !mentions(parts...):
			case test:
				help(gosyntax.FunctionName(typed))
			default:
				c.functions[plan.FunctionKey(file, typed)] = true
			}
		case *ast.GenDecl:
			var parts []ast.Node
			for _, spec := range typed.Specs {
				switch spec := spec.(type) {
				case *ast.ValueSpec:
					if spec.Type != nil {
						parts = append(parts, spec.Type)
					}
					for _, value := range spec.Values {
						parts = append(parts, value)
					}
				case *ast.TypeSpec:
					if spec.TypeParams != nil {
						parts = append(parts, spec.TypeParams)
					}
					parts = append(parts, spec.Type)
				}
			}
			switch {
			case typed.Tok == token.IMPORT || !mentions(parts...):
			case test && effectful(typed, parsed):
				c.testPackages[directory] = true
			case test:
				help(declaredNames(typed)...)
			case effectful(typed, parsed):
				c.packages[directory] = true
				level = true
			default:
				follow = append(follow, declaredNames(typed)...)
			}
		}
	}
	return follow, level
}

// testHelpers are, by package directory, the names of test declarations a change reaches, whose tests testsNaming
// finds (owe).
type testHelpers map[string]map[string]bool

// add holds names among directory's helpers.
func (helpers testHelpers) add(directory string, names ...string) {
	if len(names) == 0 {
		return
	}
	if helpers[directory] == nil {
		helpers[directory] = map[string]bool{}
	}
	for _, name := range names {
		helpers[directory][name] = true
	}
}

// owe marks in c the tests whose code names a test helper of helpers, or every test of a package where its TestMain,
// an init or a variable computed as the package initializes does (testsNaming).
func (c codeChanges) owe(tree treeAt, helpers testHelpers) error {
	for directory, names := range helpers {
		tests, whole, err := testsNaming(tree, directory, names)
		if err != nil {
			return err
		}
		if whole {
			c.testPackages[directory] = true
		}
		for _, test := range tests {
			c.testEntries[directory+" "+test] = true
		}
	}
	return nil
}

// cgoPreambles are the comments above import "C" in an import declaration, the cgo preamble whose C code and #cgo
// lines build into the package, each comment as written.
func cgoPreambles(imports *ast.GenDecl) []string {
	var preambles []string
	for _, spec := range imports.Specs {
		imported, isImport := spec.(*ast.ImportSpec)
		if !isImport || imported.Path.Value != `"C"` {
			continue
		}
		for _, doc := range []*ast.CommentGroup{imports.Doc, imported.Doc} {
			if doc == nil {
				continue
			}
			for _, comment := range doc.List {
				preambles = append(preambles, "cgo "+comment.Text)
			}
		}
	}
	return preambles
}

// changedTests are the tests of the test file file an edit between before and after changes, and whether it reaches
// every test of its package instead (SQA-666, test-helper-reach): a test file's comments and layout change no test; a
// changed or deleted Test, Benchmark, Fuzz or Example function changes that test; a changed helper, method, type or
// other declaration changes the test functions whose code names it, through the declarations that name it in turn, as
// a test another runs by its name changes the one that runs it, since coverage records no test code a test runs; and a
// change TestMain, an init or a variable computed as the package initializes names, a changed TestMain, a directive, or
// an import that links or drops a package that runs code as it initializes (startupChanged) changes them all. A changed helper had owed every test of its package:
// one added beside a fixture's tests ran 28 tagged model tests of cmd/validate that named nothing of it, 8m39s on the card.
func changedTests(base, tree treeAt, file string, before, after []byte, traceReaders bool) (tests []string, whole bool, err error) {
	edit, err := tree.edit(file, before, after)
	functions, names, imports, packageLevel := edit.functions, edit.names, edit.imports, edit.packageLevel
	if err != nil || packageLevel {
		return nil, true, err
	}
	changed := map[string]bool{}
	for _, name := range names {
		changed[name] = true
	}
	for _, key := range functions {
		_, name, _ := strings.Cut(key, " ")
		// One changed test proves the file is not silent. Only full reach
		// needs the other tests that name it and the effects of imports.
		if !traceReaders && !strings.Contains(name, ".") && testFunction(name) {
			return []string{name}, false, nil
		}
		changed[name] = true
	}
	if len(imports) > 0 {
		if starts, err := startupChanged(base, tree, file, imports); err != nil || starts {
			return nil, true, err
		}
	}
	// A removed fixture type no longer identifies its methods in the new
	// tree. Looking them up there would charge every use of a selector
	// with the same spelling, even a field. Follow the old readers first,
	// then include any new tests that run those readers by name.
	directory := path.Dir(file)
	removed := map[string]bool{}
	for name := range changed {
		if !strings.Contains(name, ".") {
			continue
		}
		index, err := testDeclarations(tree, directory)
		if err != nil {
			return nil, true, err
		}
		if !index.methods[name] {
			removed[name] = true
			delete(changed, name)
		}
	}
	if len(removed) > 0 {
		readers, all, err := testsNaming(base, directory, removed)
		if err != nil || all {
			return nil, all, err
		}
		for _, reader := range readers {
			changed[reader] = true
		}
	}
	return testsNaming(tree, directory, changed)
}

// testsNaming are the test functions of the test files the tree holds in directory that changed names, or whose code
// names one, through the declarations that name one in turn, and whether a change reaches every test of the package
// instead: TestMain, an init or a variable computed as the package initializes names one. A changed test helper and a
// test helper naming a changed name of the code alike are judged so (changedTests, nameUsers).
func testsNaming(tree treeAt, directory string, changed map[string]bool) (tests []string, whole bool, err error) {
	if changed["TestMain"] || changed["init"] {
		return nil, true, nil
	}
	if len(changed) == 0 {
		return nil, false, nil
	}
	index, err := testDeclarations(tree, directory)
	if err != nil {
		return nil, true, err
	}
	for name := range changed {
		if receiver, method, ok := strings.Cut(name, "."); ok && receiver != "" {
			delete(changed, name)
			for _, reader := range index.method(receiver, method) {
				changed[reader] = true
			}
		}
	}
	for grew := true; grew; {
		grew = false
		for _, declaration := range index.declarations {
			if !slices.ContainsFunc(declaration.uses, func(name string) bool { return changed[name] }) {
				continue
			}
			if declaration.whole {
				return nil, true, nil
			}
			for _, name := range declaration.names {
				grew = grew || !changed[name]
				changed[name] = true
			}
		}
	}
	for name := range changed {
		if testFunction(name) {
			tests = append(tests, name)
		}
	}
	slices.Sort(tests)
	return tests, false, nil
}

// testDeclaration is a package-level declaration of a test file: the names it declares (a method's with its
// receiver's type), the identifiers and selectors it uses and the test names its strings spell
// (SQA-671), and whether its change or a change it names reaches every test of the package (TestMain, init, a variable
// computed as the package initializes).
type testDeclaration struct {
	names, uses []string
	whole       bool
}

// testIndex holds the test declarations and the receiver types defined in tests.
type testIndex struct {
	fixtures     map[string]bool
	methods      map[string]bool
	declarations []testDeclaration
}

// method tracks a fixture through its type, including uses through interfaces.
// A production constructor can hide its return type from the calling test,
// so follow selectors on production receivers. An exported method may
// also be called implicitly, as when a test passes a Stringer to testing.
func (index testIndex) method(receiver, method string) []string {
	if index.fixtures[receiver] {
		return []string{receiver}
	}
	if token.IsExported(method) {
		return []string{receiver, "." + method}
	}
	return []string{"." + method}
}

// testDeclarations indexes all test files together, once per package and tree.
func testDeclarations(tree treeAt, directory string) (testIndex, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[testIndex] { return reads.declarations }, directory, func() (testIndex, error) {
		return readTestDeclarations(tree, directory)
	})
}

// readTestDeclarations collects fixture types before resolving methods in sibling files.
func readTestDeclarations(tree treeAt, directory string) (testIndex, error) {
	files, err := tree.testFiles(directory)
	if err != nil {
		return testIndex{}, err
	}
	if err := tree.prefetch(files); err != nil {
		return testIndex{}, err
	}
	index := testIndex{fixtures: map[string]bool{}, methods: map[string]bool{}}
	for _, file := range files {
		parsed, err := tree.syntax(file)
		if err != nil {
			return testIndex{}, err
		}
		for _, declaration := range parsed.Decls {
			if group, ok := declaration.(*ast.GenDecl); ok && group.Tok == token.TYPE {
				for _, name := range declaredNames(group) {
					index.fixtures[name] = true
				}
			}
		}
	}
	for _, file := range files {
		parsed, err := tree.syntax(file)
		if err != nil {
			return testIndex{}, err
		}
		for _, declaration := range parsed.Decls {
			var read testDeclaration
			used := map[string]bool{}
			use := func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.Ident:
					used[typed.Name] = true
				case *ast.SelectorExpr:
					used["."+typed.Sel.Name] = true
				case *ast.BasicLit:
					if typed.Kind == token.STRING {
						for _, word := range strings.FieldsFunc(gosyntax.Unquoted(typed), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' }) {
							if testFunction(word) {
								used[word] = true
							}
						}
					}
				}
				return true
			}
			switch typed := declaration.(type) {
			case *ast.FuncDecl:
				read.names = []string{typed.Name.Name}
				read.whole = typed.Recv == nil && (typed.Name.Name == "TestMain" || typed.Name.Name == "init")
				if typed.Recv != nil {
					name := gosyntax.FunctionName(typed)
					index.methods[name] = true
					if receiver, method, ok := strings.Cut(name, "."); ok {
						read.names = index.method(receiver, method)
					}
				}
				ast.Inspect(typed.Type, use)
				if typed.Body != nil {
					ast.Inspect(typed.Body, use)
				}
			case *ast.GenDecl:
				if typed.Tok == token.IMPORT {
					continue
				}
				read.names, read.whole = declaredNames(typed), effectful(typed, parsed)
				ast.Inspect(typed, use)
			}
			read.uses = slices.Sorted(maps.Keys(used))
			index.declarations = append(index.declarations, read)
		}
	}
	return index, nil
}

// testFunction says name is a function go test runs on its own: Test, Benchmark, Fuzz or Example and what follows,
// which begins with no lower-case letter; TestMain, which runs them all, is none.
func testFunction(name string) bool {
	for _, prefix := range []string{"Test", "Benchmark", "Fuzz", "Example"} {
		if rest, found := strings.CutPrefix(name, prefix); found && name != "TestMain" {
			first, _ := utf8.DecodeRuneInString(rest)
			return rest == "" || !unicode.IsLower(first)
		}
	}
	return false
}

// declarationTokens is a declaration of source as its tokens, a space between each, without its comments or layout.
func declarationTokens(fset *token.FileSet, source []byte, declaration ast.Node) string {
	from, to := fset.Position(declaration.Pos()).Offset, fset.Position(declaration.End()).Offset
	text := source[from:to]
	var scan scanner.Scanner
	scan.Init(token.NewFileSet().AddFile("", -1, len(text)), text, nil, 0)
	var tokens []string
	for {
		_, kind, literal := scan.Scan()
		if kind == token.EOF {
			break
		}
		// The scanner inserts a semicolon where a line ends; a declaration laid out on more lines reads the same.
		if kind == token.SEMICOLON && literal == "\n" {
			continue
		}
		if literal == "" {
			literal = kind.String()
		}
		tokens = append(tokens, literal)
	}
	return strings.Join(tokens, " ")
}

// reachStillHolds says a pass of a test in the package directory pkg, whose reach is reach, holds across changes: no
// function it executed changed, no package it executed code of changed beyond its functions, and no test code of its own
// package changed beyond other tests' own functions; the machine it ran on, whether it started a process, a change to its
// own function (testEntries) and the paths outside any package are left to the caller (executedReach, CurrentTestsAt).
func reachStillHolds(reach plan.TestReach, pkg string, changes codeChanges) bool {
	return len(executionChanges(reach, pkg, changes)) == 0
}

func executionChanges(reach plan.TestReach, pkg string, changes codeChanges) []string {
	var reasons []string
	if changes.testPackages[strings.TrimPrefix(pkg, "./")] {
		reasons = append(reasons, "test package changed, "+pkg)
	}
	const open = webuiStatic + " openWebUI"
	for function := range reach.Functions() {
		// An older or incomplete profile may name only the handler.
		if function == webuiStatic+" serveWebUIAssets" && changes.functions[open] && !reach.Ran(open) {
			reasons = append(reasons, "WebUI assets changed, incomplete coverage of "+open)
		}
		if len(changes.packages) > 0 {
			file, _, _ := strings.Cut(function, " ")
			if directory := filepath.ToSlash(filepath.Dir(file)); changes.packages[directory] && !slices.Contains(reasons, "package changed, "+directory) {
				reasons = append(reasons, "package changed, "+directory)
			}
		}
		if changes.functions[function] {
			// openWebUI returns the embedded subtree. A covered server
			// test observes that filesystem down to each file. Keep every
			// other reader and any change to openWebUI itself in force.
			if function == open && len(changes.webuiModified) > 0 &&
				!slices.ContainsFunc(changes.webuiModified, func(name string) bool { return !slices.Contains(reach.UnopenedWebUI, name) }) {
				continue
			}
			reasons = append(reasons, "function changed, "+function)
		}
	}
	slices.Sort(reasons)
	return slices.Compact(reasons)
}

// StillHolds says whether a result kept under key, a test of pkg in lane, or the lane itself run whole (pkg empty),
// still says what the test does, a pass or a failure alike: one whose commit's changes, as diff reads them, reach neither
// the package nor, for a lane run whole, the lane (the package reach of every lane, discovered once), and whose data
// holds: each path it kept as read holds as it did, none for a test that cannot read the data (plan.DataHeld), and one
// that kept no reads holds where its recorded external data digest matches dataDigest's when that is non-empty (SQA-315,
// SQA-631), read only for such a result (SQA-744). A test with no result, a yield, a declared inapplicability another
// lane kept, a changed external data root, a data root whose digest cannot be read, and a commit whose changes diff
// cannot read never hold (lanes-record). Where judge
// answers for a test (the reach its run kept: the machine it ran on, and what it executed, retries-keep-passes), its
// answer replaces package reach for the code, and
// the changed paths it names, outside any package or changing one at its level, are read by the lane's reach as before;
// where it does not, it says why (ReachFallback), which the judgment of the result then names.
// Its lanes' reach is discovered with the document census readers gives, nil taking one of its own (discover).
func StillHolds(ctx context.Context, root string, results map[string]plan.TestResult, dataDigest func() (string, error), diff func(base string) ([]string, error), judge ReachJudge, readers census) func(lane, pkg, key string) Standing {
	return holdsOver(lanesIndexed(ctx, root, readers, nil), root, results, matchingData(dataDigest), diff, judge, readers)
}

// laneIndex is every lane a test can belong to, the cycle's and the gate's, by name, with their package reach.
type laneIndex struct {
	lanes   map[string]lane
	reaches func(lane, []string) reach
	// tags are every lane's build tags, by which a lane the index lacks is read (reachedBy).
	tags string
}

// lanesIndexed is the lane index of the checkout at root, its reach discovered with the document census readers gives,
// once however often it is asked (SQA-661: the fallback knew only the cycle's lanes, called the others' tests current,
// and discovered the reach again for every commit a pass was kept at).
func lanesIndexed(ctx context.Context, root string, readers census, all []lane) func() (laneIndex, error) {
	return sync.OnceValues(func() (laneIndex, error) {
		if all == nil {
			var err error
			all, err = lanesOf(ctx, root)
			if err != nil {
				return laneIndex{}, err
			}
		}
		named := map[string]lane{}
		for _, candidate := range all {
			named[candidate.name] = candidate
		}
		reaches, err := discover(root, readers, all...)
		return laneIndex{lanes: named, reaches: reaches, tags: everyTag(all)}, err
	})
}

// everyTag is every build tag of the lanes of table, as an index keeps them (laneIndex).
func everyTag(table []lane) string {
	var tags []string
	for _, candidate := range table {
		tags = append(tags, strings.Split(candidate.tags, ",")...)
	}
	return strings.Join(slices.Compact(slices.Sorted(slices.Values(slices.DeleteFunc(tags, func(tag string) bool { return tag == "" })))), ",")
}

// A dataCheck names the input that invalidated the result, or returns an empty string.
type dataCheck func(plan.TestResult) string

func (check dataCheck) holds(result plan.TestResult) bool { return check(result) == "" }

// matchingData checks the same input snapshot for every result in a query.
// A stat, a listing and a covered child's subtree bind different evidence.
func matchingData(dataDigest func() (string, error)) dataCheck {
	type dataPath struct {
		path, kind string
	}
	digests := map[dataPath]string{}
	type oldStamp struct {
		digest  string
		changed time.Time
	}
	older := map[dataPath]oldStamp{}
	return func(result plan.TestResult) string {
		if result.Reads == nil {
			digest, err := dataDigest()
			if err != nil {
				return "unknown, data digest unavailable, " + err.Error()
			}
			if digest != "" && result.DataDigest != digest {
				return "data digest changed"
			}
			return ""
		}
		for path, held := range result.Reads {
			kind, _, _ := strings.Cut(held, ":")
			at := dataPath{path, kind}
			digest, read := digests[at]
			if !read {
				digest = plan.HeldReadDigest(path, held)
				digests[at] = digest
			}
			if digest != held {
				old, ok := older[at]
				if !ok {
					old.digest, old.changed = plan.PreviousRead(path, held)
					older[at] = old
				}
				if old.digest != held || !fsatomic.ChangedBefore(old.changed, result.Ended.Add(-result.Wall)) {
					return "data changed, " + path
				}
			}
		}
		return ""
	}
}

// holdsOver is StillHolds over the lane index index gives.
func holdsOver(index func() (laneIndex, error), root string, results map[string]plan.TestResult, dataChange dataCheck, diff func(base string) ([]string, error), judge ReachJudge, readers census) func(lane, pkg, key string) Standing {
	// reachedPaths is what paths reach, and why they reach every package where they or the lanes' index cannot be read.
	type reachedPaths struct {
		decided func(pkg string) string
		unread  ReachFallback
	}
	reached := map[[3]string]reachedPaths{}
	// reachedBy says which packages of lane the paths reach, read once for each commit and lane (and kind of paths); the
	// empty package asks whether they reach the lane at all; no path is read as reaching nothing without a discovery,
	// whatever the lane. A package its lane does not own, as a result kept under a lane before its packages moved to
	// another holds, and a lane the index
	// lacks, as a retired lane's (the real-data lane's, SQA-707) and a result kept with none are, is the package's own: the paths reach it where they
	// enter its test closure built with every lane's tags, which hold each lane's code (SQA-679: such a result had
	// read as reached by every change, the plan's among them, and a failure kept so as owed even at the trunk's HEAD).
	// Paths that cannot be read reach every package, so its tests run, and why is the result's fallback.
	reachedBy := func(commit, laneName, kind string, paths func() ([]string, error)) reachedPaths {
		at := [3]string{commit, laneName, kind}
		if decided, read := reached[at]; read {
			return decided
		}
		listed, err := paths()
		if err != nil {
			reached[at] = reachedPaths{unread: ReachFallback("the paths changed since its commit cannot be read, so they reach every package: " + err.Error())}
			return reached[at]
		}
		if len(listed) == 0 {
			reached[at] = reachedPaths{decided: func(string) string { return "" }}
			return reached[at]
		}
		known, indexErr := index()
		if indexErr != nil {
			reached[at] = reachedPaths{unread: ReachFallback("the lanes' index cannot be read, so the changed paths reach every package: " + indexErr.Error())}
			return reached[at]
		}
		var decided func(string) string
		candidate, indexed := known.lanes[laneName]
		{
			got, owns := reach{}, map[string]string{}
			if indexed {
				got = known.reaches(candidate, listed)
			}
			decided = func(pkg string) string {
				if indexed && (pkg == "" || candidate.owns(strings.TrimPrefix(pkg, "./"))) {
					if got.by == "" {
						return ""
					}
					if pkg == "" || len(got.packages) == 0 {
						return "lane reached by " + got.by
					}
					if path := got.byPackage[pkg]; path != "" {
						return "package reached by " + path
					}
					return ""
				}
				if pkg == "" {
					return "unknown, lane absent from index"
				}
				if held, read := owns[pkg]; read {
					return held
				}
				own := lane{name: "the package " + pkg, tags: known.tags, packages: []string{pkg}}
				reaches, err := discover(root, readers, own)
				why := ""
				if err != nil {
					why = "unknown, cannot read package reach, " + err.Error()
				} else if by := reaches(own, listed).by; by != "" {
					why = "package reached by " + by
				}
				owns[pkg] = why
				return why
			}
		}
		reached[at] = reachedPaths{decided: decided}
		return reached[at]
	}
	return func(lane, pkg, key string) Standing {
		// A declared inapplicability is the lane's that kept it, under its switches and on its machine: another lane's,
		// or one kept by no lane, says nothing of what the test does here (SQA-768: the models lane's run of a journey
		// without the journeys' switch held for the model-journey lane, which then owed 4 of its 5 tests).
		result, held := results[key]
		verdict := func(due string, fallback ReachFallback) Standing {
			return Standing{Holds: due == "", Failed: result.Failed, Due: due, Fallback: fallback}
		}
		switch {
		case !held:
			return verdict("unknown, no previous result", "")
		case result.Yielded:
			return verdict("previous run yielded", "")
		case result.Commit == "":
			return verdict("unknown, no result commit", "")
		case result.Inapplicable && result.Lane != lane:
			return verdict("inapplicability recorded outside this lane", "")
		case lane == "webui" && result.Lane == "" && len(result.Reads) == 0:
			return verdict("unknown, no browser runtime record", "")
		}
		if why := dataChange(result); why != "" {
			return verdict(why, "")
		}
		var fallback ReachFallback
		var elsewhere []string
		if judge != nil && pkg != "" {
			var impact codeImpact
			fallback, impact, elsewhere = judge(pkg, key, result)
			if fallback == "" && (impact.due != "" || len(elsewhere) == 0) {
				got := verdict(impact.due, "")
				got.Overlap, got.MissedCase = impact.overlap, impact.missed
				return got
			}
		}
		base, _, _ := sinceStood(diff, result)
		var reached reachedPaths
		if fallback == "" && len(elsewhere) != 0 {
			reached = reachedBy(base, lane, "elsewhere", func() ([]string, error) { return elsewhere, nil })
		} else {
			reached = reachedBy(base, lane, "all", func() ([]string, error) { return diff(base) })
		}
		if reached.unread != "" {
			return verdict("unknown, "+string(reached.unread), cmp.Or(fallback, reached.unread))
		}
		return verdict(reached.decided(pkg), fallback)
	}
}

// ReachJudge answers, for a test of pkg kept under key whose result is result, why the reach its run kept does not
// decide it (fallback, its lane's package reach judging it instead), none where it does; why code or machine changes require
// another run, if any, and which changed paths its lane's reach decides: those outside any
// package, left to the lane's reads, and those that changed a package at its level, which reach the test where its test
// imports the package (SQA-667).
type ReachJudge func(pkg, key string, result plan.TestResult) (fallback ReachFallback, impact codeImpact, elsewhere []string)

// ReachFallback is why a kept result's lane judges it by its package reach rather than by what its run executed: the
// reach its run kept is missing, kept at another commit than the result, started a process whose code its coverage could
// not read, or names no function. Each names its reason where the re-test runs the test (selection-cleanup: 26 lane tests
// fell back without a word and cost the re-test 43.9 h over 318 commits).
type ReachFallback string

// The reasons a result falls back to its lane's package reach (reachFallback).
const (
	fallbackNoRecord     ReachFallback = "no record of what its run executed"
	fallbackStale        ReachFallback = "its record of what it executed was kept at another commit than its result"
	fallbackSpawns       ReachFallback = "it started a process whose code its coverage could not read"
	fallbackNamesNothing ReachFallback = "its record names no function it executed"
)

// reachFallback is why the reach kept for a result (recorded where one is) does not decide it, none where it does.
func reachFallback(reach plan.TestReach, recorded bool, result plan.TestResult) ReachFallback {
	switch {
	case !recorded:
		return fallbackNoRecord
	case reach.Commit != result.Commit:
		return fallbackStale
	case reach.Spawns:
		return fallbackSpawns
	// A record that names no function and starts no process names what ran nowhere: a run cut short, by a binary built
	// before its writer refused one, or one that ran no code of the module (SQA-678), a declared inapplicability's as any
	// result's: one whose coverage was read names its guard and its declaration (SQA-817).
	case len(reach.Executed) == 0:
		return fallbackNamesNothing
	}
	return ""
}

// RanOnHost reports whether a matching pass ran module code without entering CUDA.
// Package initialization alone (including cuBLAS workspace setup) shows no test work.
// Missing function keys cannot rule out device work.
func RanOnHost(reach plan.TestReach, result plan.TestResult, machine string) bool {
	if !result.Passed() || reach.Machine != machine || reachFallback(reach, reach.Commit != "", result) != "" {
		return false
	}
	seen, ran := 0, false
	for key := range reach.Functions() {
		seen++
		if strings.HasSuffix(key, " init") {
			continue
		}
		if strings.HasPrefix(key, "internal/cuda/") {
			return false
		}
		ran = true
	}
	return ran && seen == len(reach.Executed)
}

// executedReach is the ReachJudge of the records kept at kept, over the changes since each result's commit as changes
// reads them. A result holds only on the machine its run kept with its reach: one whose reach names another machine
// holds nothing, whatever commit that reach was kept at, and neither does an inapplicability that kept no reach at its
// commit, which names no machine (SQA-769: a spawning test's reach and one naming nothing were judged by package reach
// alone, and an inapplicable result kept none, so a driver, CUDA toolkit or cuDNN change owed none of the 24 spawning
// tests, every journey among them, nor the 4 inapplicable ones; SQA-835: a reach of another commit was judged by package
// reach on any machine). A spawning mark or a reach naming nothing kept at another commit than its result holds nothing
// either: the run that passed kept no reach of its own, and a mark kept before its child's code was read (SQA-812), or a
// record of a run cut short, would otherwise stand over every later pass, so the test runs again, covered, its run
// probing a mark anew (plan.StillSpawns). A reach that names what its run executed and started no process judges the
// code by it; any other result is judged by its lane's package reach.
func executedReach(changes func(base string) (codeChanges, error), kept processlock.Trunk) (ReachJudge, error) {
	reaches, err := plan.ReadTestReach(kept)
	if err != nil {
		return nil, err
	}
	return recordedReach(changes, reaches, plan.MachineIdentity()), nil
}

const budgetReplay = "overgo/cmd/validate TestCompositeRecipeMemoryBudgets"

// stillDraws binds each historical comparison to the test that executes
// its renderer. The lane refreshes only that test when its execution expires.
// Replaying a saved draw never refreshes its partner.
var stillDraws = map[string]struct {
	functions, replays []string
}{
	"overgo/cmd/evaluate TestLiveFlowDraws": {
		[]string{"internal/latentimage/klein_draw.go KleinDenoiser.Draw", "internal/latentimage/zimage_draw.go turboSession.Draw"},
		[]string{
			budgetReplay,
			"overgo/cmd/evaluate TestEncoderStageShareAgainstBaseline",
			"overgo/cmd/evaluate TestPackedHeldoutQuality",
			"overgo/cmd/evaluate TestFlux2Klein4BReferenceAndQualityVerdict",
			"overgo/cmd/evaluate TestKleinGenerationParity",
			"overgo/cmd/evaluate TestFlux2Klein4BFirstRender",
			"overgo/cmd/evaluate TestFlux2Klein4BMatchedVerdict",
			"overgo/cmd/evaluate TestKleinResidentDraws",
			"overgo/cmd/evaluate TestZImageTurboNative",
			"overgo/cmd/evaluate TestZImageTurboReferenceParity",
			"overgo/cmd/evaluate TestZImageTurboParity",
		}},
	"overgo/internal/latentimage TestCPUOffloadStaysWithinVRAMAndMatchesResident": {
		[]string{"internal/latentimage/zimage_draw.go turboSession.Draw", "internal/graphruntime/block_stream.go BlockStreamer.ForEachBlock", "internal/graphruntime/block_stream.go BlockStreamer.Park", "internal/graphruntime/block_stream.go BlockStreamer.Resume"},
		[]string{budgetReplay, "overgo/cmd/evaluate TestZImageTurboReferenceParity"}},
	"overgo/internal/latentimage TestZImageCappedCaptionChange": {
		[]string{"internal/devicebudget/devicebudget.go Bound", "internal/latentimage/zimage_draw.go turboSession.Draw", "internal/latentimage/zimage_denoiser.go turboSession.newZImageDenoiser"}, []string{budgetReplay}},
	"overgo/internal/server TestModelsRunFromTheirOwnFiles": {
		[]string{"internal/devicebudget/devicebudget.go Bound", "internal/inference/runner_generation.go Runner.Generate"}, []string{budgetReplay}},
	"overgo/internal/mediacapability TestFL2VACompiledGeneration": {
		[]string{
			"internal/mediacapability/video_cuda.go latentVideoGeneration",
			"internal/latentvideo/fl2va_text.go fl2vaTextStream.encode",
			"internal/latentimage/h3_qwen_vision.go h3QwenStream.vision",
			"internal/latentvideo/fl2va_generate.go FL2VAOutput.sample",
			"internal/latentvideo/fl2va_vae.go FL2VAOutput.decodeVideo",
			"internal/latentvideo/fl2va_audio.go audioDecoder.bigVGAN",
			"internal/latentvideo/fl2va_clip.go FL2VAOutput.mux",
		},
		[]string{"overgo/cmd/evaluate TestVideoOffloadStaysWithinVRAMAndMatchesResident"}},
	"overgo/internal/latentvideo TestFL2VAStreamedVelocity": {
		[]string{"internal/latentvideo/fl2va_stream.go fl2vaDiT.prepareStream", "internal/latentvideo/fl2va_stream.go fl2vaDiT.execute", "internal/graphruntime/block_stream.go BlockStreamer.ForEachBlock"},
		[]string{"overgo/cmd/evaluate TestVideoOffloadStaysWithinVRAMAndMatchesResident"}},
	"overgo/internal/mediacapability TestServedKleinEdit": {
		[]string{"internal/latentimage/klein_draw.go KleinDenoiser.prepareFlow", "internal/latentimage/klein_reference.go kleinReferenceLatent"},
		[]string{"overgo/cmd/evaluate TestKleinEditParity", "overgo/cmd/evaluate TestKleinReferenceRender"}},
	"overgo/cmd/evaluate TestZImageInitialPicture": {
		[]string{"internal/latentimage/zimage_draw.go turboSession.Draw", "internal/latentimage/klein_reference.go encodeFluxPictures"}, []string{"overgo/cmd/evaluate TestZImageTurboParity"}},
	"overgo/cmd/evaluate TestBookStudioZImage": {
		[]string{"internal/latentimage/zimage_draw.go turboSession.Draw"}, []string{"overgo/cmd/evaluate TestBookStudioTurboNative"}},
	"overgo/cmd/evaluate TestBookStudioFluxDraws": {
		[]string{"internal/latentimage/fluxdev_draw.go fluxDevSession.Draw", "internal/latentimage/klein_reference.go encodeFluxPictures"}, []string{"overgo/cmd/evaluate TestFluxDevParity"}},
	"overgo/cmd/evaluate TestAvatarSchedulingTradeoff": {
		[]string{"internal/latentvideo/realita.go realitaConditioning.stream", "internal/latentvideo/realita_video.go RealitaVideoDecoder.Push"},
		[]string{"overgo/cmd/evaluate TestAvatarEngineComparison"}},
	"overgo/cmd/evaluate TestH3LiveDraw": {
		[]string{"internal/latentimage/h3_draw.go DrawH3", "internal/latentimage/h3_vae.go h3Encode"}, []string{"overgo/cmd/evaluate TestH3StillNative"}},
	"overgo/internal/mediacapability TestFrozenKreaGeneration": {
		[]string{"internal/latentimage/runtime_cuda.go Generator.integrate"}, []string{"overgo/cmd/evaluate TestKreaTurboParity"}},
	"overgo/internal/latentimage TestMOSSGenerationCheckpoint": {
		[]string{"internal/latentimage/generator_rotary_gpu.go Generator.integrateRotary"}, []string{"overgo/cmd/evaluate TestMOSSImageParity"}},
	"overgo/internal/sensenovarecipe TestFrozenSenseNovaGeneration": {
		[]string{"internal/sensenovarecipe/runtime_cuda.go Generator.integrate"}, []string{"overgo/cmd/evaluate TestSenseNovaInfographicNative"}},
}

// runMismatch rules out a result before any comparison of the candidate source.
func runMismatch(key string, reach plan.TestReach, recorded bool, machine string, result plan.TestResult) string {
	draw, live := stillDraws[key]
	requireDraw := live && result.Passed()
	if !recorded {
		if result.Inapplicable || requireDraw {
			return "unknown, no execution record"
		}
		return ""
	}
	if reach.Machine != machine {
		if reach.Machine == "" || machine == "" {
			return "unknown, machine identity unavailable"
		}
		return "machine changed"
	}
	if requireDraw {
		if fallback := reachFallback(reach, recorded, result); fallback != "" {
			return "unknown, " + string(fallback)
		}
		if !reach.Ran(draw.functions...) {
			return "unknown, required renderer execution unconfirmed"
		}
	} else if reach.Commit != result.Commit && (result.Inapplicable || reach.Spawns || len(reach.Executed) == 0) {
		return "unknown, stale execution record"
	}
	return ""
}

func recordedReach(changes func(base string) (codeChanges, error), reaches map[string]plan.TestReach, machine string) ReachJudge {
	return func(pkg, key string, result plan.TestResult) (ReachFallback, codeImpact, []string) {
		reach, recorded := reaches[key]
		if why := runMismatch(key, reach, recorded, machine, result); why != "" {
			return "", codeImpact{due: why}, nil
		}
		if fallback := reachFallback(reach, recorded, result); fallback != "" {
			return fallback, codeImpact{}, nil
		}
		// A pass whose changes since cannot be read holds nothing.
		_, changed, err := sinceStood(changes, result)
		return judgeChanges(reach, pkg, key, changed, err)
	}
}

// judgedBy names the program that judges: the digest of its executable, which every change to the rule it runs, or to
// anything linked beside it, changes. A program go run builds carries no stamp of its commit, so it is the same program
// until such a change. It names none where the executable cannot be read, saying so once, and then no judgment is
// taken as evidence or kept as any.
var judgedBy = sync.OnceValue(func() string {
	digest, err := programDigest()
	if err != nil {
		fmt.Fprintf(os.Stderr, "land: this program cannot be read to name what judged, so no kept evidence is read or kept: %v\n", err)
		return ""
	}
	return digest
})

// programDigest is the SHA-256 of the running program's executable.
func programDigest() (string, error) {
	name, err := os.Executable()
	if err != nil {
		return "", err
	}
	program, err := os.ReadFile(name)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(program)
	return hex.EncodeToString(digest[:]), nil
}

// judgedFrom is the tree a kept result's changes are read from: the one this program last found it still holding at
// (plan.StoodAt), else the commit it ran at. A result that held from its commit to that tree, and holds from that tree
// to this one, is one nothing it executed or reads changed for across both, so each judgment reads the changes since
// the last alone. Evidence another program kept is none: a rule corrected since judges from the result's own commit.
func judgedFrom(result plan.TestResult) string { return result.JudgedFrom(judgedBy()) }

// sinceStood reads, by read, the changes a kept result is judged across, and names the base they are read since: the
// tree it stood at (judgedFrom), and its own commit where that tree's changes cannot be read, as those of a tree git
// has pruned cannot. Evidence that cannot be read is none, and no reason to run the test: a candidate's tree is held
// by no commit, the commit it landed as holding the plan's advance besides.
func sinceStood[T any](read func(base string) (T, error), result plan.TestResult) (base string, changed T, err error) {
	base = judgedFrom(result)
	if changed, err = read(base); err != nil && base != result.Commit {
		base = result.Commit
		changed, err = read(base)
	}
	return base, changed, err
}

type codeImpact struct {
	due, missed string
	overlap     bool
}

func judgeChanges(reach plan.TestReach, pkg, key string, changed codeChanges, err error) (ReachFallback, codeImpact, []string) {
	if err != nil {
		return "", codeImpact{due: "unknown, cannot read changes, " + err.Error()}, nil
	}
	reasons := executionChanges(reach, pkg, changed)
	if len(reasons) > 0 {
		_, test, _ := strings.Cut(key, " ")
		if changed.testEntries[strings.TrimPrefix(pkg, "./")+" "+test] {
			reasons = append(reasons, "test changed, "+test)
		}
	}
	impact := codeImpact{due: strings.Join(reasons, " | "), overlap: len(reasons) > 1}
	if changed.caseBody != "" && len(reasons) == 1 && len(changed.functions) == 1 && len(changed.packageLevel) == 0 && len(changed.testPackages) == 0 && reach.MissedCase(changed.caseBody) {
		impact.missed = changed.caseBody
	}
	return "", impact, changed.buildPaths()
}

func (changed codeChanges) buildPaths() []string {
	return slices.Concat(changed.elsewhere, changed.packageLevel)
}

// holdsAcross is the one judgment of a run's reach across changes, a lane test's of the package directory pkg
// (executedReach) and a cycle cell's, of none (ExecutionHolds): whether nothing it executed changed (reachStillHolds), and
// the changed paths what the run built decides, those outside any package and those that changed a package at its level.
func holdsAcross(reach plan.TestReach, pkg string, changed codeChanges) (bool, []string) {
	return reachStillHolds(reach, pkg, changed), changed.buildPaths()
}

// ExecutionHolds judges a cycle cell's reach, what a covered run of its command executed (plan.CommandReach), by the rule
// a lane test's is judged by (holdsAcross): whether it holds across what changed in the Go code of the checkout at root
// from base to the commit at, its working tree where at is empty, and the changed paths the closure of the command's
// build decides (built): every package-level change, an init, a variable computed as its package initializes, cgo,
// untraced assembly, a package directive, an import that runs code as it initializes, and every path outside a package. A changed
// constant, type, embedded or literal-named data file is read through the functions that use it, and a deleted or added
// Go file as a changed one, as for a lane test. Changes that cannot be read are the error, and the caller runs the cell.
// Each tree and base is read once.
func ExecutionHolds(ctx context.Context, root string) func(at, base string, reach plan.TestReach) (holds bool, built []string, err error) {
	trees := map[string]func(base string) (codeChanges, error){}
	return func(at, base string, reach plan.TestReach) (bool, []string, error) {
		changes, read := trees[at]
		if !read {
			changes = changesAt(newTreeAt(ctx, root, at))
			trees[at] = changes
		}
		changed, err := changes(base)
		if err != nil {
			return false, nil, err
		}
		holds, built := holdsAcross(reach, "", changed)
		return holds, built, nil
	}
}

// changesAt reads the changes since each base in tree once (changesSince).
func changesAt(tree treeAt) func(base string) (codeChanges, error) {
	if tree.reads == nil {
		tree = newTreeAt(tree.ctx, tree.root, tree.at)
	}
	type read struct {
		changes codeChanges
		err     error
	}
	reads := map[string]read{}
	return func(base string) (codeChanges, error) {
		got, done := reads[base]
		if !done {
			got.changes, got.err = changesSince(tree, base)
			reads[base] = got
		}
		return got.changes, got.err
	}
}

// CurrentTestsAt is the one rule over records the landing and the re-test both read (one-rule-decides-what-runs), as
// a pass: whether the test kept under key, of the package directory pkg in lane, passed at a commit since which nothing
// it executed or reads changed, nor its own function, for the checkout at root at the commit at, its changes read up to
// that commit, or to the working tree where a landing's candidate stands where at is empty, against the results and
// reaches kept at kept (holdingAt), so a question about a commit, as -lanes-passed-at asks, reads the rule a run reads
// (SQA-672). A test file whose edit changed only some tests' own functions, or only comments and layout, reaches no
// other test, judged by what it executed or by its lane's package reach alike (SQA-666). A test kept as declared
// inapplicable here is current as a pass is, in the lane that kept it alone (SQA-768), until what it reads changes, and
// is no pass to anything that counts passes (SQA-672).
func CurrentTestsAt(ctx context.Context, root, at string, kept processlock.Trunk, results map[string]plan.TestResult) (func(lane, pkg, key string) bool, error) {
	return holdingAt(ctx, root, at, kept, results, nil, false)
}

// CurrentPasses answers, of the results kept at kept, whether the test of the package pkg, by its import path, passed and
// its pass still stands in the checkout at root as its folder holds it now (CurrentTestsAt), in the lane that kept it:
// what -passed-since and a campaign's obligations ask of a pass beside the commit it ran at. Both had read that commit
// alone, so a pass stood for code, a driver and data it never ran on (SQA-937).
func CurrentPasses(ctx context.Context, root string, kept processlock.Trunk, results map[string]plan.TestResult) (func(pkg, test string) bool, error) {
	current, err := CurrentTestsAt(ctx, root, "", kept, results)
	if err != nil {
		return nil, err
	}
	module := gomodule.Declared(root) + "/"
	passed := func(key string) bool {
		pkg, _, _ := strings.Cut(key, " ")
		directory, inside := strings.CutPrefix(pkg, module)
		return inside && results[key].Passed() && current(results[key].Lane, "./"+directory, key)
	}
	return func(pkg, test string) bool {
		key := plan.PassedTest(pkg, test)
		for live, draw := range stillDraws {
			if slices.Contains(draw.replays, key) && !passed(live) {
				return false
			}
		}
		return passed(key)
	}, nil
}

// holdingAt is the one rule, read of passes (failed false: CurrentTestsAt) and of failures (failed true: FailingTests)
// alike: whether the result kept under key is of that kind and still holds at the commit at of the checkout at root,
// nothing it executed or reads having changed since (StillHolds, executedReach), nor its test's own function; its lanes'
// reach is discovered with the document census readers gives (discover). A failure is judged as a pass is, so a change
// that would rerun a pass owes a failure its rerun, and one that would leave a pass current leaves the failure standing
// (SQA-679: a copy of part of the rule for failures read every changed path outside a package, the plan among them, as
// one that reached them, and an edit to the failing test itself as none).
func holdingAt(ctx context.Context, root, at string, kept processlock.Trunk, results map[string]plan.TestResult, readers census, failed bool) (func(lane, pkg, key string) bool, error) {
	holds, err := resultsHolding(ctx, root, at, kept, results, readers, nil)
	if err != nil {
		return nil, err
	}
	return func(lane, pkg, key string) bool {
		return results[key].Failed == failed && holds(lane, pkg, key).Holds
	}, nil
}

// resultsHolding is the one rule whatever a result says (holdingAt): whether the result kept under key, a pass or a
// failure, still says what the test does at the commit at of the checkout at root, and why its lane's package reach
// judged it where what its run executed did not (ReachFallback). The lanes' reach is index's, nil discovering every
// lane's (lanesIndexed): a landing hands the reach it discovered to choose its lanes, which holds each lane it asks of
// (SQA-975: the rule discovered every lane again, 1.3 s of a 1.9 s skip, to answer for the one lane just discovered).
func resultsHolding(ctx context.Context, root, at string, kept processlock.Trunk, results map[string]plan.TestResult, readers census, index func() (laneIndex, error)) (func(lane, pkg, key string) Standing, error) {
	tree := newTreeAt(ctx, root, at)
	if readers != nil {
		tree.readers = readers
	}
	changes := changesAt(tree)
	judge, err := executedReach(changes, kept)
	if err != nil {
		return nil, err
	}
	// The whole data root is walked once, and only where a result asks for it: one that kept no reads (StillHolds).
	dataDigest := sync.OnceValues(plan.CurrentDataDigest)
	if index == nil {
		return ownFunctionHolds(StillHolds(tree.ctx, tree.root, results, dataDigest, changedPaths(changes), judge, tree.readers), changes, results), nil
	}
	return ownFunctionHolds(holdsOver(index, tree.root, results, matchingData(dataDigest), changedPaths(changes), judge, tree.readers), changes, results), nil
}

// changedPaths are the paths changes read as changed since each base, as StillHolds asks for them.
func changedPaths(changes func(base string) (codeChanges, error)) func(base string) ([]string, error) {
	return func(base string) ([]string, error) {
		changed, err := changes(base)
		return changed.wholePaths(), err
	}
}

// ownFunctionHolds is holds where, besides, the test's own function is unchanged since its result's commit
// (testEntries): a pass whose test was rewritten says nothing of the test now.
func ownFunctionHolds(holds func(lane, pkg, key string) Standing, changes func(base string) (codeChanges, error), results map[string]plan.TestResult) func(lane, pkg, key string) Standing {
	return func(lane, pkg, key string) Standing {
		standing := holds(lane, pkg, key)
		if !standing.Holds {
			return standing
		}
		_, changed, err := sinceStood(changes, results[key])
		_, test, _ := strings.Cut(key, " ")
		switch {
		case err != nil:
			standing.Due = "unknown, cannot read test changes, " + err.Error()
		case changed.testEntries[strings.TrimPrefix(pkg, "./")+" "+test]:
			standing.Due = "test changed, " + test
		}
		standing.Holds = standing.Due == ""
		return standing
	}
}

// DueReaches is the one rule asked, before a test of a run at the commit own of the checkout at root runs, whether a
// newer commit due reaches it (SQA-824): whether a pass the run kept of it at own would still hold at due, as a re-test
// at due reads it (StillHolds, ownFunctionHolds). What the test executes is taken from the reach its last run kept
// (known, read when first asked), and its lane's package reach judges it where that reach cannot: none is recorded, it
// started a process, or it names no function (reachFallback). Each due commit's changes since own are read once however
// many tests and turns ask, and the lanes' package reach once a run, never per test; changes that cannot be read are
// the error, and the caller takes them as reaching every test.
func DueReaches(ctx context.Context, root, own string, known func() map[string]plan.TestReach) func(due string) (func(lane, pkg, key string) bool, error) {
	readers := checkoutCensus(root)
	index := lanesIndexed(ctx, root, readers, nil)
	type dueRead struct {
		reached func(lane, pkg, key string) bool
		err     error
	}
	reads := map[string]dueRead{}
	return func(due string) (func(lane, pkg, key string) bool, error) {
		if read, done := reads[due]; done {
			return read.reached, read.err
		}
		tree := newTreeAt(ctx, root, due)
		tree.readers = readers
		changes := changesAt(tree)
		if _, err := changes(own); err != nil {
			reads[due] = dueRead{err: fmt.Errorf("what changed from %.12s to %.12s: %w", own, due, err)}
			return nil, reads[due].err
		}
		// Each test asked about is a pass the run would keep at own; a commit changes no data, so none is read.
		next := map[string]plan.TestResult{}
		holds := ownFunctionHolds(holdsOver(index, root, next, func(plan.TestResult) string { return "" }, changedPaths(changes), nextRunReach(changes, known), readers), changes, next)
		reached := func(lane, pkg, key string) bool {
			next[key] = plan.TestResult{Commit: own, Lane: lane}
			return !holds(lane, pkg, key).Holds
		}
		reads[due] = dueRead{reached: reached}
		return reached, nil
	}
}

// nextRunReach is the ReachJudge of a test's next run at the commit its result names: it executes what its last run
// executed, as known keeps it, wherever that ran, judged across the changes since as executedReach judges a kept run.
func nextRunReach(changes func(base string) (codeChanges, error), known func() map[string]plan.TestReach) ReachJudge {
	return func(pkg, key string, result plan.TestResult) (ReachFallback, codeImpact, []string) {
		reach, recorded := known()[key]
		reach.Commit = result.Commit
		if fallback := reachFallback(reach, recorded, result); fallback != "" {
			return fallback, codeImpact{}, nil
		}
		changed, err := changes(result.Commit)
		return judgeChanges(reach, pkg, key, changed, err)
	}
}

// Standing is what the one rule says of a kept result as a re-test reads it (StandingResults): whether it still holds,
// whether it is a failure, and why its lane's package reach judged it where what its run executed did not, none where
// that decided.
type Standing struct {
	Holds, Failed bool
	Fallback      ReachFallback
	// Due names the rule that requires another run. A standing result has no reason to run.
	Due string
	// Overlap means several code changes reached this one test.
	Overlap bool
	// MissedCase names an edited operation whose previous counter was zero.
	// It is only a prediction to check on a required rerun.
	MissedCase string
}

// StandingResults is the one rule as a re-test reads it at the checkout at root, whose HEAD its tests run at, against
// the results and reaches kept at kept: whether the result kept under key still holds, whether it is a failure, and why
// its package reach judged it, where it did (Standing). A pass that holds is current (CurrentTestsAt), and a failure that
// holds fails again at the inputs it failed at, so the re-test runs neither (no-rerun-at-same-inputs).
func StandingResults(ctx context.Context, root string, kept processlock.Trunk, results map[string]plan.TestResult) (func(lane, pkg, key string) Standing, error) {
	return resultsHolding(ctx, root, "", kept, results, nil, nil)
}
