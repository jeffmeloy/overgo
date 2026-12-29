package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/envsetting"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/repoanalysis"
	"overgo/internal/verifycmd"
	"overgo/internal/webuilane/chromium"
)

// lane is one check that drives real hardware or a browser. It runs when the
// change reaches the test closure of its packages, or touches a path under
// one of its prefixes; go list, not a manifest, decides the closure.
type lane struct {
	name     string
	packages []string
	prefixes []string
	// tags are the lane's build context: go lists its closure and runs its
	// tests with them.
	tags string
	// command is how the gate runs a gate lane's packages (gateOnly); the re-test runs every other lane by retestRun.
	command []string
	// environment is added to the gate's own for the lane's command.
	environment []string
	// testPrefix is what the names of the lane's tests begin with, in packages that hold others.
	testPrefix string
	// find finds the lane's packages in the checkout, where packages does not name them, and the lane runs only those
	// of them whose test closure the change enters, named after its command (reach.packages).
	find func(repo string) ([]string, error)
	// gateOnly says the lane runs at a commit's gate, when the change reaches it; every other lane runs in the re-test
	// after the commit alone, test by test, each test the one rule finds current left (RetestLanes). No lane runs in
	// both: the card lanes held 325 of a day's 479 gate minutes (landings-leave-the-card, 2026-12-08), and models-host's
	// stress suites ran before 9 of 13 landings though no commit was to run them (SQA-702).
	gateOnly bool
	// shared starts a runtime the lane's tests share, which each test's process is handed by the environment entry it
	// gives: a run of the lane starts one for each place its tests run side by side in, and ends them once its tests have
	// ended (laneRuntimes). None where the tests share nothing.
	shared func(ctx context.Context) (laneRuntime, error)
	// ahead are the lanes of its table ahead of it for a test both would list, with the packages each found (lanesOf).
	ahead []CycleLane
}

// laneRuntime is a heavy runtime a lane's tests share in a run of the lane, where each had started its own: the webui
// lane's headless browser (chromium.Lane), in which each test opens its pages in a browser context of its own
// (SQA-760: up to 172 browser tests had each started and ended a browser, 144-166 s of a landing's lanes).
type laneRuntime interface {
	// Environment is the entry that hands the runtime to a test's process.
	Environment() string
	// Output is the newest of what the runtime wrote, which the landing's log shows where the run failed.
	Output() string
	// Close ends the runtime.
	Close() error
}

// reach is what a change reaches a lane by: the first changed path that
// reached it, with the lane's own package whose closure that path entered,
// empty when none did.
type reach struct {
	by string
	// byPackage names the first changed path that reached each package, which can differ within a lane.
	byPackage map[string]string
	// packages are the lane's packages whose test closure the change entered, for a lane that runs those alone (find).
	packages []string
}

// webuiLanePackages are the packages that hold the page's browser tests.
var webuiLanePackages = []string{"./internal/server", "./internal/webuilane"}

// hostLanes are the host's lanes: the table the gate runs a landing's lanes from and the re-test lists, unless the
// run's context names another (lanesIn). It is a function, so no test replaces the table every landing in the process
// reads: a test's fixture names its own lanes in its landing's context (laneTableKey), and fixtures' landings run at
// once.
func hostLanes() []lane {
	// A fresh table serves one discovery in one checkout. Both model lanes
	// read the same partition, and a gate-only discovery reads neither.
	var partition sync.Once
	var card, host []string
	var modelErr error
	models := func(repo string) {
		partition.Do(func() { card, host, modelErr = modelsCardPartition(repo) })
	}
	return []lane{
		{
			// The page's assets, browser tests and page declarations. Its tests run by go test as every lane's do
			// (RunLaneTest), the ones the one rule finds not current, each in a process of its own kept with its reach, under
			// the switch that runs them (clioptions.WebUILaneEnvironment), the parallel ones side by side (laneTestRuns,
			// SQA-714) and each test's own subtests one at a time (SQA-689: a runner of its own, cmd/webui-lane, ran all 168
			// by -count=1 at every landing that reached them, keeping none).
			name: "webui", packages: webuiLanePackages, find: func(string) ([]string, error) { return webuiLanePackages, nil },
			prefixes: []string{"internal/server/webui/", "internal/server/webui_", "internal/webuilane/",
				"internal/server/workspace_manifest.json", "internal/server/workspace_schema.json"},
			// These private test binaries need counters and Go stack traces.
			// Omitting DWARF cut the median of three fresh covered server
			// links from 2.21 s to 1.01 s without sharing test processes.
			command:     []string{"test", "-json", "-parallel=1", "-timeout=0", "-ldflags=-w"},
			environment: []string{clioptions.WebUILaneEnvironment + "=1"},
			gateOnly:    true,
			// The server imports every model runtime; executed reach runs the browser tests that ran what a change reached.
			testPrefix: clioptions.BrowserTestPrefix,
			// A headless browser serves the run's tests, each in a browser context of its own (webuilane.Open).
			shared: func(ctx context.Context) (laneRuntime, error) {
				browser, err := chromium.Lane(ctx)
				if err != nil {
					return nil, err
				}
				return browser, nil
			},
		},
		{
			// The CUDA suites that build their own inputs: the device packages,
			// programs on synthetic weights, the trainers and the kernels only
			// they call, found in the checkout (cudaLanePackages).
			name: "cuda", tags: cudaTag, find: cudaLanePackages,
			environment: []string{cudaTestEnvironment},
		},
		{
			// Host-only model and integration suites whose test closures import no
			// CUDA package.
			name: "models-host", tags: CycleTags, find: func(repo string) ([]string, error) {
				models(repo)
				return host, modelErr
			},
		},
		{
			// Card-using model and integration suites whose test closures import
			// internal/cuda/....
			name: "models", tags: CycleTags, find: func(repo string) ([]string, error) {
				models(repo)
				return card, modelErr
			},
			environment: []string{cudaTestEnvironment},
		},
		{
			// Served-model browser journeys: packages declaring TestModelJourney* plus
			// cmd/server, which they build and serve, are discovered from the tree (journeyLanePackages). Each journey runs
			// as its own go test process through the re-test's per-test runner, its -run naming the lane's tests
			// (LaneTests), so a yield keeps every finished journey and each keeps its pass and reach (SQA-665: one
			// cmd/webui-lane process ran all five, about 11 minutes, and was killed mid-run 11 times). The journeys switch
			// themselves on by clioptions.ModelJourneyEnvironment and find the browser themselves.
			name: "model-journey", tags: CycleTags, find: journeyLanePackages,
			testPrefix:  "TestModelJourney",
			environment: []string{cudaTestEnvironment, clioptions.ModelJourneyEnvironment + "=1"},
		},
	}
}

// laneTableKey keys, in a run's context, the lanes a landing runs and the re-test lists in place of the host's
// (hostLanes): a test's fixture's. The key is the package's own, so no caller outside it names another table.
type laneTableKey struct{}

// lanesIn are the lanes of the run under ctx: the table its context names (laneTableKey), else the host's.
func lanesIn(ctx context.Context) []lane {
	if table, named := ctx.Value(laneTableKey{}).([]lane); named {
		return slices.Clone(table)
	}
	return hostLanes()
}

// retestRun is the command the re-test runs every lane's packages by, each alone and test by test: -count=1, since go
// test keys its cache on inputs inside the module and a lane's tests read models and fixtures outside it (SQA-315), and
// -timeout=0, since a test waits its card turn behind a render and go test's ten minutes ended one mid-run (no-clocks).
// One command for every lane: each lane had carried its own, and two tests held each to these flags.
var retestRun = []string{"test", "-count=1", "-p=1", "-timeout=0"}

// cudaTag is the build tag of synthetic real-device tests run by the cuda
// lane so host `go test ./...` never compiles or runs them (SQA-564).
const cudaTag = verifycmd.DeviceTag

// CycleTags are the build tags of tests that read external models or stores,
// aliased from verifycmd.CycleTags so card-verify detection, landing checks,
// and cycle lanes share one constant (SQA-620, SQA-631).
const CycleTags = verifycmd.CycleTags

// checkedTags are the tags vet and fix read the tree with, so every tagged file is still checked. No run of tests builds
// with them all at once: what runs is laneBuildContexts'.
const checkedTags = verifycmd.CardTags + "," + wholeTreeTag

// laneBuildContexts are the build tags of each run of the tree's tests, one set a run: none, the gate's host tests' and
// the browser lane's; wholeTreeTag, the invariants stage's (WholeTreeRun); and each other lane's own. A test file runs
// where one of them builds it (runsInALane), and a change's test binaries are built with each (startupChanged). Two
// tables had stood, and the rules stage's read every tag at once (checkedTags), admitting a constraint no run builds,
// cudatest && modeltest, and refusing one a run builds, cudatest && !modeltest (SQA-737). They are read from the lanes
// of the run under ctx (lanesIn), a test's fixture's where it names them.
func laneBuildContexts(ctx context.Context) [][]string {
	contexts := [][]string{nil, {wholeTreeTag}}
	for _, candidate := range lanesIn(ctx) {
		var tags []string
		if candidate.tags != "" {
			tags = strings.Split(candidate.tags, ",")
		}
		if !slices.ContainsFunc(contexts, func(held []string) bool { return slices.Equal(held, tags) }) {
			contexts = append(contexts, tags)
		}
	}
	return contexts
}

// OnCard says a lane's environment opts its tests into the card (cudaTestEnvironment).
func OnCard(environment []string) bool { return slices.Contains(environment, cudaTestEnvironment) }

// cudaTestEnvironment opts a lane's tests into the real device; without it
// cudatest.Require skips them.
const cudaTestEnvironment = "OVERGO_CUDA_TEST=1"

// walkTestPackages walks every *_test.go file under internal/ and cmd/ in repo
// and returns sorted "./dir" package patterns for directories where include
// reports true for one of them, asking include of each.
func walkTestPackages(repo string, skip func(directory string) bool, include func(dir, name, fullPath string) (bool, error)) ([]string, error) {
	found := map[string]bool{}
	for _, top := range []string{"internal", "cmd"} {
		err := filepath.WalkDir(filepath.Join(repo, top), func(name string, entry fs.DirEntry, err error) error {
			if errors.Is(err, fs.ErrNotExist) && name == filepath.Join(repo, top) {
				return fs.SkipDir
			}
			if err != nil || entry.IsDir() || !strings.HasSuffix(name, "_test.go") {
				return err
			}
			relative, err := filepath.Rel(repo, filepath.Dir(name))
			directory := filepath.ToSlash(relative)
			if err != nil || skip(directory) {
				return err
			}
			// Each file is asked, so include reads every file a package holds, not its first that matches alone.
			ok, err := include(filepath.Dir(name), entry.Name(), name)
			found[directory] = found[directory] || ok
			return err
		})
		if err != nil {
			return nil, err
		}
	}
	var packages []string
	for _, directory := range slices.Sorted(maps.Keys(found)) {
		if found[directory] {
			packages = append(packages, "./"+directory)
		}
	}
	return packages, nil
}

// taggedTestPackages returns every package under internal/ or cmd/ (not skipped
// by skip) that holds at least one *_test.go file building only when tags are set.
func taggedTestPackages(repo string, skip func(string) bool, tags []string) ([]string, error) {
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tags, nil
	return walkTestPackages(repo, skip, func(dir, name, _ string) (bool, error) {
		with, err := withTags.MatchFile(dir, name)
		if err != nil || !with {
			return false, err
		}
		without, err := withoutTags.MatchFile(dir, name)
		return !without, err
	})
}

// cudaLanePackages are the packages the cuda lane runs: each package under internal/ or cmd/ one of whose test files
// builds only under cudaTag (//go:build cudatest) (SQA-564), the device lane's eleven among them since it joined the
// cuda lane (SQA-663).
func cudaLanePackages(repo string) ([]string, error) {
	return taggedTestPackages(repo, func(string) bool { return false }, []string{cudaTag})
}

// fileHasTestPrefix reports whether the Go test file at fullPath declares at
// least one top-level function whose name starts with prefix.
func fileHasTestPrefix(fullPath, prefix string) (bool, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, fullPath, nil, parser.SkipObjectResolution)
	if err != nil {
		return false, err
	}
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if ok && fn.Recv == nil && fn.Name != nil && strings.HasPrefix(fn.Name.Name, prefix) {
			return true, nil
		}
	}
	return false, nil
}

// journeyLanePackages discovers the packages that declare TestModelJourney*
// tests plus ./cmd/server when present, replacing hand-kept journey lists
// (SQA-631).
func journeyLanePackages(repo string) ([]string, error) {
	pkgs, err := walkTestPackages(repo, func(string) bool { return false }, func(_, _, fullPath string) (bool, error) {
		return fileHasTestPrefix(fullPath, "TestModelJourney")
	})
	if err != nil {
		return nil, err
	}
	_, serves, err := pathidentity.Present(filepath.Join(repo, "cmd", "server"))
	if err != nil {
		return nil, err
	}
	if serves && !slices.Contains(pkgs, "./cmd/server") {
		pkgs = append(pkgs, "./cmd/server")
		slices.Sort(pkgs)
	}
	return pkgs, nil
}

// modelsLanePackages discovers every package under internal/ or cmd/ with a
// CycleTags-only test file (SQA-631).
func modelsLanePackages(repo string) ([]string, error) {
	return taggedTestPackages(repo, func(string) bool { return false }, strings.Split(CycleTags, ","))
}

// modelsCardPartition splits modelsLanePackages by whether each package's test
// build closure imports any internal/cuda package, so host-only model tests
// never take the card turn (SQA-631).
func modelsCardPartition(repo string) (card, host []string, err error) {
	pkgs, err := modelsLanePackages(repo)
	if err != nil || len(pkgs) == 0 {
		return nil, nil, err
	}
	usesCard := map[string]bool{}
	_, module, statErr := pathidentity.Present(filepath.Join(repo, "go.mod"))
	if statErr != nil {
		return nil, nil, statErr
	}
	if module {
		selection, listErr := gosource.HostBuildClosure(repo, append([]string{"-tags", CycleTags, "-test"}, pkgs...)...)
		if listErr != nil {
			return nil, nil, listErr
		}
		for file, importPath := range selection.Packages {
			pattern := "./" + path.Dir(file)
			if !slices.Contains(pkgs, pattern) || usesCard[pattern] {
				continue
			}
			for _, dep := range slices.Concat(selection.Dependencies[importPath], selection.Dependencies[importPath+".test"]) {
				dep, _, _ = strings.Cut(dep, " [")
				if strings.HasSuffix(dep, "/internal/cuda") || strings.Contains(dep, "/internal/cuda/") {
					usesCard[pattern] = true
					break
				}
			}
		}
	} else {
		for _, pkg := range pkgs {
			dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
			entries, readErr := os.ReadDir(dir)
			if readErr != nil {
				return nil, nil, readErr
			}
			for _, entry := range entries {
				if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") {
					continue
				}
				parsed, parseErr := parser.ParseFile(token.NewFileSet(), filepath.Join(dir, entry.Name()), nil, parser.ImportsOnly)
				if parseErr != nil {
					return nil, nil, parseErr
				}
				for _, spec := range parsed.Imports {
					imported := gosyntax.ImportPath(spec)
					if strings.HasSuffix(imported, "/internal/cuda") || strings.Contains(imported, "/internal/cuda/") {
						usesCard[pkg] = true
						break
					}
				}
			}
		}
	}
	for _, pkg := range pkgs {
		if usesCard[pkg] {
			card = append(card, pkg)
		} else {
			host = append(host, pkg)
		}
	}
	return card, host, nil
}

// lanesOf are the lanes of the run under ctx (lanesIn) as the checkout at repo holds them, the gate's and the
// re-test's, each with the packages it finds, a lane whose packages cannot be found failing them all, and each with the
// lanes ahead of it for a test both would list: those whose prefix names their tests more closely, and of those whose
// prefix names them alike, the ones before it in the table. A test so belongs to the first lane that would list it, and
// to no other (laneTests, SQA-768).
func lanesOf(ctx context.Context, repo string) ([]lane, error) {
	table := lanesIn(ctx)
	if err := findLanePackages(repo, table); err != nil {
		return nil, err
	}
	return table, nil
}

// precedes reports whether lane i can take a test from lane j. Prefixes
// must overlap, but different tags can still build the same test file.
func precedes(table []lane, i, j int) bool {
	first, second := table[i].testPrefix, table[j].testPrefix
	return strings.HasPrefix(first, second) && (first != second || i < j)
}

// findLanePackages resolves each lane once before assigning shared tests.
func findLanePackages(repo string, table []lane) error {
	for i, candidate := range table {
		if candidate.find == nil {
			continue
		}
		packages, err := candidate.find(repo)
		if err != nil {
			return fmt.Errorf("the %s lane's packages cannot be found: %w", candidate.name, err)
		}
		table[i].packages = packages
	}
	for i := range table {
		for j, sibling := range table {
			if precedes(table, j, i) {
				table[i].ahead = append(table[i].ahead, CycleLane{Name: sibling.name, Tags: sibling.tags, TestPrefix: sibling.testPrefix, Packages: sibling.packages})
			}
		}
	}
	return nil
}

// laneEnvironment is the environment a lane's command runs in: the gate's own stable test environment in gateTemp, what the lane
// adds, the CUDA driver the host runs, and keys, the settings read once a landing that key cached passes on what go
// test's cache does not see (the tree's commands' identity). The external data's digest had been one, which no test
// read since the lanes' tests that read the data run with -count=1, and it walked the whole data root at every landing
// (SQA-744).
func laneEnvironment(gateTemp GateTemp, candidate lane, keys ...string) ([]string, error) {
	environment, err := stableTestEnvironment(gateTemp, nil)
	if err != nil {
		return nil, err
	}
	return append(append(append(environment, candidate.environment...), driver.IdentityEnvironment+"="+driver.LibraryIdentity()), keys...), nil
}

// CycleLane is one lane the re-test runs, a set of packages run test by test: its name, the go command it runs a test
// by, its build tags, what its tests' names begin with, the environment it adds and its packages. Tests lists a package's
// tests and Run is the command for one, which the gate's lanes, the re-test and -lanes-passed-at all read
// (one-lane-kind/one-lister): the re-test had read the tags and prefix back out of a lane's arguments and listed an
// untagged lane's tests by go test -list, building each package's test binary to name them.
type CycleLane struct {
	Name        string
	Command     []string
	Tags        string
	TestPrefix  string
	Environment []string
	Packages    []string
	// Ahead are the lanes of its table ahead of it (lanesOf), by their names, tags, prefixes and packages: a test one of
	// them would list is that lane's, and this lane lists it not (laneTests).
	Ahead []CycleLane
}

// Tests are the tests of the package pkg (./directory) the lane runs in the checkout at root: those its test files
// declare under its tags and test prefix that no lane ahead of it lists (laneTests).
func (c CycleLane) Tests(root, pkg string) ([]string, error) {
	return laneTests(root, pkg, c)
}

// tags are the lane's build tags, as go's -tags list names them.
func (c CycleLane) tags() []string {
	if c.Tags == "" {
		return nil
	}
	return strings.Split(c.Tags, ",")
}

// Run is the go command's arguments that run the test named of the package pkg alone, its build tags after the
// command's verb; with none named, the package's tests the lane's prefix names, or all of them.
func (c CycleLane) Run(pkg, test string) []string {
	arguments := slices.Clone(c.Command)
	if c.Tags != "" {
		arguments = slices.Insert(arguments, 1, "-tags", c.Tags)
	}
	switch {
	case test != "":
		arguments = append(arguments, "-run", "^"+test+"$")
	case c.TestPrefix != "":
		arguments = append(arguments, "-run", "^"+c.TestPrefix)
	}
	return append(arguments, pkg)
}

// cycle is the lane as a CycleLane that runs a test by command.
func (candidate lane) cycle(command []string) CycleLane {
	return CycleLane{Name: candidate.name, Command: command, Tags: candidate.tags, TestPrefix: candidate.testPrefix,
		Environment: candidate.environment, Packages: candidate.packages, Ahead: candidate.ahead}
}

// laneTurn names the turn a landing holds while its lanes that use the card run, and a measurement run while its
// phases on the card run (HoldLaneTurn): the card's own turn (driver.CardTurnOf), which every context is created in, so
// the processes of those lanes and phases ride on the holder's place, and a render beside them gives the card up once
// for them all, where each test had waited out a picture (card-handover/lane-turn); the run's context can name another
// (laneTurnKey).
func laneTurn(ctx context.Context) (string, error) {
	if name, named := ctx.Value(laneTurnKey{}).(string); named {
		return name, nil
	}
	return driver.CardTurnOf(0)
}

// laneTurnKey keys, in a run's context, the turn its lanes and checks on the card take in place of the card's own
// (laneTurn): a test's, so landings and lanes that take different turns run at once. The key is the package's own, so
// no caller outside it takes another turn than the card's.
type laneTurnKey struct{}

// takeLaneTurn takes the lane turn of the run under ctx for purpose, saying on output, once, whom it waits for and how
// long it waited: the whole card, or where share is asked a share of it, for work nothing times
// (processcontrol.TakeCardShare). It says whether what it took is a share.
func takeLaneTurn(ctx context.Context, request processcontrol.TurnRequest, share bool) (release func() error, shared bool, err error) {
	name, err := laneTurn(ctx)
	if err != nil {
		return nil, false, err
	}
	if share {
		return request.TakeCardShare(name)
	}
	// The whole card: a measurement run's phase and a benchmark state no claim, and where the card is shared hold
	// every part of it (processcontrol.TakeCard).
	release, err = request.TakeCard(name, 0)
	return release, false, err
}

// HoldLaneTurn runs work in the lane turn of the run under ctx (laneTurn) for purpose, the whole card its own: a
// measurement run's phases that use the device hold it, so a landing beside the run runs its host stages and its lanes
// wait for the device in code, where every build, test and commit was once held for the run by a written rule.
func HoldLaneTurn(ctx context.Context, purpose string, work func() error) error {
	release, _, _, err := queueLaneTurn(ctx, processcontrol.TurnRequest{Purpose: purpose, Output: os.Stderr}, false)
	if err != nil {
		return err
	}
	return errors.Join(work(), release())
}

// laneCardTurn admits a test or verification command with the whole card its own.
func laneCardTurn(ctx context.Context) CardTurn {
	return CardTurn{
		Take: func(purpose string, output io.Writer) (func() error, error) {
			release, _, err := takeLaneTurn(ctx, processcontrol.TurnRequest{Purpose: purpose, Output: output, Check: true}, false)
			return release, err
		},
		Holders: func() ([]string, error) { return readLaneTurn(ctx, processcontrol.TurnsHeld) },
	}
}

// ShareLaneTurn runs work in the lane turn of the run under ctx (laneTurn) for purpose, holding a share of the card
// where the machine marks it as shared and the whole card where it does not: a run of the cycle's lanes holds it while
// a lane on the card runs (OnCard), so a render beside it gives the card up once for the lane, where each test had
// waited out a picture, and a lane's tests, which nothing times, run beside a served model and another commit's tests
// (card-held/lanes). A process
// of the work can then be refused memory that another run holds, which says nothing of what the work checks: where
// one was, the work runs again holding the whole card, and that run is its answer.
func ShareLaneTurn(ctx context.Context, request processcontrol.TurnRequest, work func() error) error {
	request.Check = true
	release, _, shared, err := queueLaneTurn(ctx, request, true)
	if err != nil {
		return err
	}
	ran := work()
	refused, err := false, error(nil)
	if shared {
		// Whether a process under the share was refused memory since it was last asked (processcontrol.CardRefused).
		refused, err = readLaneTurn(ctx, processcontrol.CardRefused)
	}
	if err := errors.Join(err, release()); err != nil {
		return errors.Join(ran, err)
	}
	if ran == nil || !refused {
		return ran
	}
	fmt.Fprintf(os.Stderr, "%s was refused memory of the card that other runs held: it runs again with the whole card\n", request.Purpose)
	release, _, _, err = queueLaneTurn(ctx, request, false)
	if err != nil {
		return err
	}
	return errors.Join(work(), release())
}

// queueLaneTurn takes the lane turn of the run under ctx for request as takeLaneTurn does, through queueForCard, so the
// wait ends when the run's context ends, naming the turn's holders, and the turn taken after it is given back.
func queueLaneTurn(ctx context.Context, request processcontrol.TurnRequest, share bool) (release func() error, queued time.Duration, shared bool, err error) {
	var took bool
	turn := laneCardTurn(ctx)
	turn.Take = func(string, io.Writer) (func() error, error) {
		release, shared, err := takeLaneTurn(ctx, request, share)
		took = shared
		return release, err
	}
	release, queued, err = queueForCard(ctx, turn, request.Purpose, request.Output)
	if err != nil {
		return nil, queued, false, err
	}
	return release, queued, took, nil
}

// readLaneTurn reads, of the lane turn of the run under ctx (laneTurn), what read reads of a turn by its name: whether a
// process under this process's share of it was refused memory, or which other processes hold it.
func readLaneTurn[T any](ctx context.Context, read func(name string) (T, error)) (T, error) {
	name, err := laneTurn(ctx)
	if err != nil {
		var none T
		return none, err
	}
	return read(name)
}

// letGo frees the checkout while the lanes wait for a lane turn another holds, a measurement run's above all: on
// 2026-10-30 a landing waited on the run's turn for hours, and as a landing ships the checkout's dirty tree, no other
// row could be edited until it landed. The stages read the candidate in a worktree of its own (checkOut), and the
// commit publishes it whatever the checkout holds by then (settled), so only the commit turn is left to give up. A
// merge keeps its commit turn. It says whether it gave the commit turn up.
func (l *landing) letGo() (bool, error) {
	if len(l.merging) > 0 {
		return false, nil
	}
	// The wait is the device's and no other commit's, so the commit turn goes free for it: on 2026-10-30 a report-only
	// commit waited hours behind a landing that was itself waiting on a measurement run. It goes free whether or not
	// the card is held as the landing comes to take it: a card found free could be taken before the landing took it,
	// and the landing would then wait for the card holding the commit turn (SQA-261).
	held := l.turn != nil
	if err := l.releaseTurn(); err != nil {
		return held, err
	}
	fmt.Fprintf(l.Log, "land: the landing takes the card's turn on the change as it stood, in %s: the checkout is free\n", l.tree)
	return held, nil
}

// takeTurnBack takes the commit turn again after the card's wait gave it up. A commit may have landed meanwhile, and
// the change was brought up to the tree as it was, so a trunk that moved refuses the landing rather than check and
// publish onto what it was not brought up to. It lands again on the trunk as it stands.
func (l *landing) takeTurnBack(ctx context.Context) error {
	turn, err := l.holdTurn(ctx)
	if err != nil {
		return err
	}
	l.turn = turn
	tip, err := gitauthority.Query(ctx, l.Repo, "rev-parse", cmp.Or(l.onto, "HEAD"))
	if err != nil {
		return err
	}
	if moved := strings.TrimSpace(string(tip)); moved != l.builtOn() {
		return fmt.Errorf("land: %.12s landed while this waited for the device, and the checks passed on %.12s; land again", moved, l.builtOn())
	}
	return nil
}

// holdCard keeps the landing's shared machine turn while it queues for the device.
// Every timed holder must take the machine first. Reversing those turns here could
// leave a benchmark waiting for the card while the landing waited for the benchmark.
// The checkout still goes free for the wait, and the wait ends when the run's context ends (queueLaneTurn), which
// refuses the landing.
func (l *landing) holdCard(ctx context.Context) error {
	freed, err := l.letGo()
	if err != nil {
		return err
	}
	release, queued, _, err := queueLaneTurn(ctx, processcontrol.TurnRequest{Purpose: "the commit checks of " + l.Ref, Output: l.Log, Check: true}, false)
	if err != nil {
		return err
	}
	l.card = release
	l.spent.Turn += queued.Round(time.Millisecond)
	// The commit turn is taken back once the card is the landing's, so the checkout is free for the wait alone: a
	// commit another session made while the landing ran its stages refused it after them, 30 minutes of checks in
	// (process-identity/start, 2026-11-12), where one made during the wait refuses it now, before them.
	if !freed {
		return nil
	}
	return l.takeTurnBack(ctx)
}

// resolvedLane holds one reached gate lane together with its reach description
// and any narrowed test selection.
type resolvedLane struct {
	lane     lane
	pulled   string
	packages []string
	pkgTests map[string][]string
}

// resolveLanes discovers the gate lanes reached by the change's paths and
// narrows each to the tests the one rule finds not current (CurrentTestsAt), package by package.
// The answer is resolved once a landing and kept for every stage that asks, the card's turn before the lanes and the
// scorecard among them (SQA-674: each landing had resolved its lanes three times, 141 to 172 s, two thirds outside the
// recorded stage walls); one judge of what is current serves every lane it selects in, and one census every discovery.
func (l *landing) resolveLanes(ctx context.Context) ([]resolvedLane, []string, error) {
	l.resolveOnce.Do(func() {
		l.resolution.resolved, l.resolution.skipped, l.resolution.err = l.resolveLanesNow(ctx)
	})
	return l.resolution.resolved, l.resolution.skipped, l.resolution.err
}

// census is a checkout's document census (checkoutCensus), taken once by whoever shares it.
type census func() (*documentCensus, error)

// census is the candidate's document census, taken once a landing for every discovery of it (discover).
func (l *landing) census() census {
	l.censusOnce.Do(func() {
		root := l.stageRoot()
		l.documents = checkoutCensus(root)
	})
	return l.documents
}

// resolveLanesNow resolves the lanes the change reaches (resolveLanes).
func (l *landing) resolveLanesNow(ctx context.Context) (resolved []resolvedLane, skipped []string, err error) {
	// Keep non-gate lanes only where they can own one of the gate's tests.
	table := lanesIn(ctx)
	var candidates []lane
	for i, candidate := range table {
		for j, gate := range table {
			if gate.gateOnly && (i == j || precedes(table, i, j)) {
				candidates = append(candidates, candidate)
				break
			}
		}
	}
	if err := findLanePackages(l.stageRoot(), candidates); err != nil {
		return nil, nil, err
	}
	candidates = slices.DeleteFunc(candidates, func(candidate lane) bool { return !candidate.gateOnly })
	reaches, err := discover(l.stageRoot(), l.census(), candidates...)
	if err != nil {
		return nil, nil, err
	}
	// The rule over records is asked of these lanes alone, so it reads the reach discovered here, not every lane's again.
	index := laneIndex{lanes: map[string]lane{}, reaches: reaches, tags: everyTag(table)}
	for _, candidate := range candidates {
		index.lanes[candidate.name] = candidate
	}
	current := sync.OnceValues(func() (func(lane, pkg, key string) bool, error) {
		results, err := plan.ReadTestResults(l.home)
		if err != nil {
			return nil, err
		}
		holds, err := resultsHolding(ctx, l.stageRoot(), "", l.home, results, l.census(), func() (laneIndex, error) { return index, nil })
		if err != nil {
			return nil, err
		}
		// What holds in the folder as it is judged is evidence of the candidate's tree where the folder holds exactly it.
		l.resolution.judged, l.resolution.stood = l.judgedTree(ctx), map[string]plan.TestResult{}
		return func(lane, pkg, key string) bool {
			held := holds(lane, pkg, key).Holds
			if held {
				l.resolution.stood[key] = results[key]
			}
			return held && !results[key].Failed
		}, nil
	})
	paths, err := l.reachingPaths(ctx)
	if err != nil {
		return nil, nil, err
	}
	for _, candidate := range candidates {
		got := reaches(candidate, paths)
		if got.by == "" {
			skipped = append(skipped, candidate.name)
			continue
		}
		rule, ruleErr := current()
		if ruleErr != nil {
			return nil, nil, ruleErr
		}
		pkgTests, narrowErr := l.reachedTests(candidate, got.packages, rule)
		if narrowErr != nil {
			return nil, nil, narrowErr
		}
		if len(pkgTests) == 0 {
			skipped = append(skipped, candidate.name)
			continue
		}
		testCount := 0
		for _, tests := range pkgTests {
			testCount += len(tests)
		}
		pulled := fmt.Sprintf("%s, %d of its %d packages", got.by, len(pkgTests), len(candidate.packages))
		if testCount > 0 {
			pulled += fmt.Sprintf(" (%d tagged tests)", testCount)
		}
		resolved = append(resolved, resolvedLane{
			lane:     candidate,
			pulled:   pulled,
			packages: slices.Sorted(maps.Keys(pkgTests)),
			pkgTests: pkgTests,
		})
	}
	return resolved, skipped, nil
}

// reachingPaths are the change's paths that can reach a lane: a Go file whose edit is only comments and layout changes
// no test and reaches none (SQA-666: a comment in cmd/evaluate/soak_test.go ran its 23 GPU tests); where the change
// cannot be read so, every path.
func (l *landing) reachingPaths(ctx context.Context) ([]string, error) {
	tree := newTreeAt(ctx, l.stageRoot(), "")
	changed, err := compareFiles(tree, l.builtOn(), false)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(slices.Clone(l.paths), changed.code.silent), nil
}

// reachedTests are the tests of each of packages, by candidate's tags, that one rule over records says the landing runs
// (CurrentTestsAt, the rule the re-test reads): a test with no pass kept at the data it reads, or one a change reaches
// through what its pass executed, its package's declarations, its own tests or the machine; a package with none left
// runs nothing. It replaces the static reach of changed symbols, which ran every test that could name one.
func (l *landing) reachedTests(candidate lane, packages []string, current func(lane, pkg, key string) bool) (map[string][]string, error) {
	root := l.stageRoot()
	module := gomodule.Declared(root)
	selected := map[string][]string{}
	for _, pkg := range packages {
		tests, err := candidate.cycle(nil).Tests(root, pkg)
		if err != nil {
			return nil, err
		}
		for _, test := range tests {
			if !current(candidate.name, pkg, plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test)) {
				selected[pkg] = append(selected[pkg], test)
			}
		}
	}
	return selected, nil
}

// reachedLanes returns the gate lanes of the run under ctx reached by the change's paths.
func (l *landing) reachedLanes(ctx context.Context) ([]lane, error) {
	resolved, _, err := l.resolveLanes(ctx)
	if err != nil {
		return nil, err
	}
	hit := make([]lane, len(resolved))
	for i, item := range resolved {
		hit[i] = item.lane
	}
	return hit, nil
}

// orderFailFastPackages sorts a tagged lane's packages so packages that failed
// the row's previous refusal run first, then edited packages, then packages
// with fewer tagged tests (putting multi-hour suites such as cmd/evaluate
// last), with internal packages before cmd on ties.
func orderFailFastPackages(packages []string, pkgTests map[string][]string, changedPaths []string, lastRefused map[string]bool) []string {
	edited := editedPackages(changedPaths)
	ordered := slices.Clone(packages)
	slices.SortFunc(ordered, func(a, b string) int {
		aRefused, bRefused := lastRefused[a], lastRefused[b]
		if aRefused != bRefused {
			if aRefused {
				return -1
			}
			return 1
		}
		aEdited, bEdited := edited[a], edited[b]
		if aEdited != bEdited {
			if aEdited {
				return -1
			}
			return 1
		}
		if c := cmp.Compare(len(pkgTests[a]), len(pkgTests[b])); c != 0 {
			return c
		}
		aCmd, bCmd := strings.HasPrefix(a, "./cmd/"), strings.HasPrefix(b, "./cmd/")
		if aCmd != bCmd {
			if aCmd {
				return 1
			}
			return -1
		}
		return strings.Compare(a, b)
	})
	return ordered
}

// lanes runs the gate's lanes the change reaches (gateOnly); the re-test after the commit runs the others
// (resolveLanes). The measurement says how long finding the reached lanes took and how each lane ended (runLanes).
func (l *landing) lanes(ctx context.Context) error {
	started := time.Now()
	resolved, skipped, err := l.resolveLanes(ctx)
	if err != nil {
		return err
	}
	tree, err := l.treeIdentity(ctx)
	if err != nil {
		return err
	}
	keys := []string{envsetting.TreeIdentity + "=" + tree}
	var reached []lane
	byName := map[string]resolvedLane{}
	for _, item := range resolved {
		reached = append(reached, item.lane)
		byName[item.lane.name] = item
	}
	l.spent.ReachedLanes = nil
	l.spent.LaneWalls = nil
	for _, candidate := range reached {
		l.spent.ReachedLanes = append(l.spent.ReachedLanes, candidate.name)
	}
	discovery := time.Since(started).Round(time.Millisecond)
	if len(reached) == 0 {
		l.details["lanes"] = describeLanes(discovery, nil, skipped)
		return nil
	}
	refusedPkgs, err := lastRefusedPackages(l.home, l.Ref)
	if err != nil {
		return err
	}
	entries, err := l.runLanes(ctx, reached, func(ctx context.Context, candidate lane) (_ laneRun, err error) {
		item := byName[candidate.name]
		ordered := orderFailFastPackages(item.packages, item.pkgTests, l.paths, refusedPkgs)
		fmt.Fprintf(l.Log, "land: lane %s scope: %s\n", candidate.name, item.pulled)
		gateTemp, err := HoldGateTemp(nil)
		if err != nil {
			return laneRun{}, err
		}
		defer func() { err = errors.Join(err, gateTemp.Release()) }()
		environment, err := laneEnvironment(gateTemp, candidate, keys...)
		if err != nil {
			return laneRun{}, err
		}
		return l.laneRun(ctx, candidate, environment, ordered, item.pkgTests)
	})
	if err != nil {
		return err
	}
	var passed []string
	for _, candidate := range reached {
		passed = append(passed, entries[candidate.name]+" for "+byName[candidate.name].pulled)
	}
	l.details["lanes"] = describeLanes(discovery, passed, skipped)
	return nil
}

// laneRun runs the tests pkgTests names of the lane's packages, in their order, the lane's command's way (laneTestRuns)
// with -failfast, under environment, and ends at the first package that fails. A lane whose tests share a runtime
// (lane.shared) hands each test the one of the place it runs in (laneRuntimes), and ends them all once its tests have
// ended, the run failed, cancelled or interrupted alike; where the run failed, the landing's log shows what each wrote.
func (l *landing) laneRun(ctx context.Context, candidate lane, environment, packages []string, pkgTests map[string][]string) (ran laneRun, failed error) {
	var runtimes *laneRuntimes
	if candidate.shared != nil {
		runtimes = &laneRuntimes{start: candidate.shared, started: map[int]laneRuntime{}}
		defer func() { failed = errors.Join(failed, runtimes.end(failed != nil, l.Log, candidate.name)) }()
	}
	for _, pkg := range packages {
		pkgRun, err := l.laneTestRuns(ctx, candidate.cycle(append(slices.Clone(candidate.command), "-failfast")), environment, pkg, pkgTests[pkg], runtimes)
		ran.passed = append(ran.passed, pkgRun.passed...)
		if err != nil {
			return ran, err
		}
	}
	return ran, nil
}

// runLanes runs the reached lanes one after another and says how each passed lane ended; the first to fail refuses the
// landing, by the tests it failed, and the lanes after it do not run. The gate's lanes had run side by side beside the
// card's, and a failure cancelled the others, whose cancellation the refusal once named in place of the failure
// (lane-cause/do); with the card's lanes left to the re-test, no lane shares the gate with another to cancel.
func (l *landing) runLanes(ctx context.Context, reached []lane, run func(context.Context, lane) (laneRun, error)) (map[string]string, error) {
	entries := map[string]string{}
	l.spent.LaneWalls = map[string]time.Duration{}
	for _, candidate := range reached {
		fmt.Fprintf(l.Log, "land: lane %s runs\n", candidate.name)
		began := time.Now()
		ran, err := run(ctx, candidate)
		wall := time.Since(began).Round(time.Millisecond)
		l.spent.LaneWalls[candidate.name] = wall
		if err != nil {
			fmt.Fprintf(l.Log, "land: lane %s refused after %s\n", candidate.name, wall)
			return entries, fmt.Errorf("lane %s: %w", candidate.name, err)
		}
		entries[candidate.name] = describeLane(candidate.name, wall, ran)
	}
	return entries, nil
}

// describeLane is a passed lane's entry in the measurement: its wall time and how many tests it passed, where it read
// them. Its processes
// ride on the landing's card turn, whose wait the lanes' measurement says once.
func describeLane(name string, wall time.Duration, ran laneRun) string {
	switch len(ran.passed) {
	case 0:
		return fmt.Sprintf("%s passed %s", name, wall)
	case 1:
		return fmt.Sprintf("%s passed %s, 1 test", name, wall)
	}
	return fmt.Sprintf("%s passed %s, %d tests", name, wall, len(ran.passed))
}

// describeLanes is the lanes stage's measurement: the time finding the
// reached lanes took, each passed lane's entry, and the lanes the change did
// not reach or left to the re-test.
func describeLanes(discovery time.Duration, passed, skipped []string) string {
	entries := append([]string{"discovery " + discovery.String()}, passed...)
	if len(skipped) > 0 {
		entries = append(entries, "skipped "+strings.Join(skipped, " "))
	}
	return strings.Join(entries, ", ")
}

// discover lists the lanes' test closures once per build context -- lanes
// share a listing only when they build with the same tags -- and returns
// whether changed paths reach a lane: a module file reaches every lane, a
// path under one of its prefixes reaches it, and so does a path in its test
// closure, what its own packages' test binaries import, or such a package
// imports without tests, save a data file whose readers the document census
// proves, which enters those readers alone (census.proven), and one beneath a package that it measures, which enters
// what may read it (census.known); a test file behind tags the lane does not build,
// such as CycleTags, reaches no lane that leaves it out. A package or
// dependency a listing cannot load refuses the landing. What it returns for a
// lane is its reach: a lane that runs for a change names what pulled it in, and
// one whose tests are named runs alone those a path reaching it only through
// their package's imports calls.
//
// It reads the document census readers gives, which callers that discover the same checkout more than once share, as a
// landing's lanes, its real-data reach and its rule over records do (SQA-674: the census, 9.3 s, was taken again for
// each); nil takes one of its own.
func discover(repo string, readers census, candidates ...lane) (func(lane, []string) reach, error) {
	if readers == nil {
		readers = checkoutCensus(repo)
	}
	lookup, err := discoverBuilds(repo, candidates...)
	if err != nil {
		return nil, err
	}
	return func(candidate lane, paths []string) reach {
		return lookup(readers, candidate, paths)
	}, nil
}

// discoverBuilds resolves the lane packages once. Replaying a different
// document policy changes the readers, never the build or test ownership.
func discoverBuilds(repo string, candidates ...lane) (func(census, lane, []string) reach, error) {
	patterns := map[string][]string{}
	for _, candidate := range candidates {
		for _, pattern := range candidate.packages {
			// A lane package this checkout does not hold, as in a fixture
			// repository, reaches nothing; one it holds must load.
			base, _ := strings.CutSuffix(strings.TrimPrefix(pattern, "./"), "/...")
			_, holds, err := pathidentity.Present(filepath.Join(repo, filepath.FromSlash(base)))
			if err != nil {
				return nil, err
			}
			if holds {
				patterns[candidate.tags] = append(patterns[candidate.tags], pattern)
			}
		}
	}
	selections := map[string]gosource.BuildSelection{}
	for tags, packages := range patterns {
		selection, err := gosource.HostBuildClosure(repo, append([]string{"-tags", tags, "-test"}, packages...)...)
		if err != nil {
			return nil, err
		}
		selections[tags] = selection
	}
	directories := map[string]map[string]string{}
	for tags, selection := range selections {
		directories[tags] = map[string]string{}
		for file, importPath := range selection.Packages {
			directories[tags][importPath] = path.Dir(file)
		}
	}
	// serving are, of a lane run package by package that names its tests by prefix, its packages that hold none of
	// them: what its tests build and start as a process, as cmd/server for the model-journey lane, which no test
	// package imports, so a change entering one reaches every package that holds the lane's tests (SQA-670: an edit to
	// cmd/server reached ./cmd/server alone, which holds no journey, and left all five journeys current).
	serving := map[string]map[string]bool{}
	for _, candidate := range candidates {
		if candidate.find == nil || candidate.testPrefix == "" {
			continue
		}
		serving[candidate.name] = map[string]bool{}
		for _, pkg := range candidate.packages {
			// A lane package this checkout does not hold, as in a fixture repository, serves nothing.
			tests, err := candidate.cycle(nil).Tests(repo, pkg)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				return nil, err
			}
			if len(tests) == 0 {
				serving[candidate.name][pkg] = true
			}
		}
	}
	// builds are each lane's closure, the directory of each package its own packages build with the lane package that
	// took it in, and its owners, every lane package that takes each closure directory in. A lane's are taken once,
	// whatever paths are asked of it (ratchet-review: taken again for each question, the reach invariants' 120 took 21 s
	// of their 22).
	type lanePackages struct {
		closure map[string]string
		owners  map[string][]string
	}
	var buildsMu sync.Mutex
	builds := map[string]lanePackages{}
	build := func(candidate lane) lanePackages {
		key := candidate.name + "\x00" + candidate.tags + "\x00" + strings.Join(candidate.packages, "\x00")
		buildsMu.Lock()
		defer buildsMu.Unlock()
		if held, ok := builds[key]; ok {
			return held
		}
		selection, directories := selections[candidate.tags], directories[candidate.tags]
		made := lanePackages{closure: map[string]string{}, owners: map[string][]string{}}
		// The listing holds every lane of the build context, so the lane's
		// closure is taken from its own packages: each one, what it imports,
		// and what its test binary imports, each directory kept with the
		// lane's package that took it in, in the listing's order. A
		// dependency compiled for a test binary is listed as "path [binary]";
		// one outside the repository has no directory.
		for _, file := range slices.Sorted(maps.Keys(selection.Packages)) {
			importPath := selection.Packages[file]
			if !candidate.owns(path.Dir(file)) {
				continue
			}
			imports, tested := selection.Dependencies[importPath], selection.Dependencies[importPath+".test"]
			for _, dependency := range slices.Concat([]string{importPath}, imports, tested) {
				dependency, _, _ = strings.Cut(dependency, " [")
				if _, held := made.closure[directories[dependency]]; !held {
					made.closure[directories[dependency]] = path.Dir(file)
				}
				if owned := made.owners[directories[dependency]]; !slices.Contains(owned, path.Dir(file)) {
					made.owners[directories[dependency]] = append(owned, path.Dir(file))
				}
			}
		}
		builds[key] = made
		return made
	}
	// A package can hold native, device and browser tests. Use the same
	// helper walk as carried results and the lane's own test list. A
	// package-wide read or an unavailable list must still enter the lane.
	tree := newTreeAt(context.Background(), repo, "")
	var lists sync.Map
	readsInLane := func(candidate lane, reader string, declarations []string) bool {
		if len(declarations) == 0 || candidate.find == nil {
			return true
		}
		helpers := testHelpers{}
		helpers.add(reader, declarations...)
		tests, whole, err := testsNaming(tree, reader, helpers[reader])
		if err != nil || whole {
			return true
		}
		key := [2]string{candidate.name, reader}
		list, _ := lists.LoadOrStore(key, sync.OnceValues(func() ([]string, error) {
			return candidate.cycle(nil).Tests(repo, "./"+reader)
		}))
		owned, err := list.(func() ([]string, error))()
		return err != nil || slices.ContainsFunc(tests, func(test string) bool { return slices.Contains(owned, test) })
	}
	return func(readers census, candidate lane, paths []string) reach {
		selection, built := selections[candidate.tags], build(candidate)
		closure, owners := built.closure, built.owners
		// enters is what a changed path reaches the lane by, with the closure
		// directories it entered, whose lane packages take it in, and the
		// lane's own packages it entered alone; it reaches the lane whole when
		// it enters neither, and nothing when by is empty.
		enters := func(name string) (by string, entered, own []string) {
			if moduleFile(name) || slices.ContainsFunc(candidate.prefixes, func(prefix string) bool { return strings.HasPrefix(name, prefix) }) {
				return name, nil, nil
			}
			// A test file compiles only into its own package's test binary,
			// so it reaches the lane only when that package is the lane's and
			// the lane's build compiles it; a deleted one no longer says
			// which builds did, so its package's lane is reached.
			testdata := repoanalysis.Testdata(name)
			if strings.HasSuffix(name, "_test.go") && !testdata {
				_, absent := os.Stat(filepath.Join(repo, filepath.FromSlash(name)))
				if candidate.owns(path.Dir(name)) && (selection.Files[name] || errors.Is(absent, fs.ErrNotExist)) {
					return name, nil, []string{path.Dir(name)}
				}
				return "", nil, nil
			}
			// A data file whose readers reach holds enters them alone: a package whose production code reads it, with
			// every lane package that builds it in, and one whose tests read it, itself.
			readIn := func(reach repoanalysis.DocumentReach) (by string, entered, own []string) {
				for _, reader := range reach.Production {
					if _, built := closure[reader]; built {
						by, entered = cmp.Or(by, name+" read by "+reader), append(entered, reader)
					}
				}
				for _, reader := range reach.Tests {
					if candidate.owns(reader) && readsInLane(candidate, reader, reach.TestDeclarations[reader]) {
						by, own = cmp.Or(by, name+" read by "+reader), append(own, reader)
					}
				}
				return by, entered, own
			}
			if reach, proven := readers.proven(name); proven {
				return readIn(reach)
			}
			// A file beneath a testdata directory, which no build compiles (repoanalysis.Testdata), enters what the census
			// says reads it (census.known), the rule the re-test's kept passes read too (codeChanges.dataChanges): an
			// embedding package with the lane packages that build it in, as the census names an embedder a reader, a
			// package whose production code reads it the same way, and a test that reads it, bound or unbound, itself alone.
			// The census measures every such file, so only a census that cannot be read leaves one to the package reach
			// below (testdata-reach: the Euler capture beneath internal/routedlm's testdata, of a kind the census had
			// measured none of, reached 11 models packages through routedlm and ran 8 cmd/evaluate tests again that executed
			// nothing it changed).
			if testdata {
				if reach, known := readers.known(name); known {
					return readIn(reach)
				}
			}
			// Any other data file nested under a closure package, an embedded recipe, is that package's input; a Go
			// file belongs to its own package, so only data walks up, and data beneath no closure package, as under
			// fixtures/, enters the lane's packages that read it. One beneath the package rather than in its directory
			// that the census measures enters what may read it (census.known), never the lane packages that build the
			// package in (census-unbound-readers: over the 300 commits to d4e5ee82c, combine_sharegpt's archives, an
			// eval reference and a tensorstats jsonl, which docs/verification/test-data-origins.json lists and
			// storepolicy walks docs/ for, owed 1,928 models-lane runs).
			for parent := path.Dir(name); ; parent = path.Dir(parent) {
				if owner, held := closure[parent]; held {
					if parent != path.Dir(name) {
						if reach, known := readers.known(name); known {
							return readIn(reach)
						}
					}
					if owner == parent {
						return name, []string{parent}, nil
					}
					return name + " through " + owner, []string{parent}, nil
				}
				if strings.HasSuffix(name, ".go") && !testdata {
					return "", nil, nil
				}
				if parent == "." {
					// Outside packages, use the readers still naming even a
					// deleted document. Production reads reach importers too.
					if slices.Contains(repoanalysis.WorkRecords, name) {
						return "", nil, nil
					}
					reading, _, err := readers.possible(name)
					if err != nil {
						return fmt.Sprintf("%s, whose readers are unknown (%v)", name, err), nil, nil
					}
					return readIn(reading)
				}
			}
		}
		narrowed := reach{}
		// A lane that runs only the packages a change enters names them: every package taking in the directory a path
		// entered, a package a path entered alone (a test file's own, a reader of data beneath no package), and all of
		// them for a path that reaches the lane whole.
		entered := map[string]string{}
		for _, name := range paths {
			by, entering, own := enters(name)
			if by == "" {
				continue
			}
			for _, pkg := range own {
				entered["./"+pkg] = cmp.Or(entered["./"+pkg], name)
			}
			for _, directory := range entering {
				for _, owner := range owners[directory] {
					entered["./"+owner] = cmp.Or(entered["./"+owner], name)
				}
			}
			if len(entering)+len(own) == 0 {
				for _, pattern := range candidate.packages {
					entered[pattern] = cmp.Or(entered[pattern], name)
				}
			}
			narrowed.by = cmp.Or(narrowed.by, by)
		}
		if built := serving[candidate.name]; len(built) > 0 {
			for _, pkg := range candidate.packages {
				if built[pkg] && entered[pkg] != "" {
					for _, pattern := range candidate.packages {
						entered[pattern] = cmp.Or(entered[pattern], entered[pkg])
					}
					break
				}
			}
		}
		narrowed.byPackage = entered
		narrowed.packages = slices.Sorted(maps.Keys(entered))
		return narrowed
	}, nil
}

// moduleFile says the changed path name is the module's own file, go.mod or go.sum, which every package builds by.
func moduleFile(name string) bool {
	return name == "go.mod" || name == "go.sum"
}

// documentCensus is what reads each document of a checkout (repoanalysis.DocumentReaches), and what reads each
// document it no longer holds, measured once each as it is asked for (reach).
type documentCensus struct {
	root      string
	documents []repoanalysis.TrackedDocument
	reaches   map[string]repoanalysis.DocumentReach
	source    func() (gosyntax.Snapshot, error)
	mu        sync.Mutex
}

// checkoutCensus is the document census of the checkout at repo, taken once when first asked for. A directory that is
// no checkout, as a test's fixture module, tracks no document.
func checkoutCensus(repo string) census {
	return sync.OnceValues(func() (*documentCensus, error) {
		taken := &documentCensus{root: repo, reaches: map[string]repoanalysis.DocumentReach{},
			source: sync.OnceValues(func() (gosyntax.Snapshot, error) { return repoanalysis.CensusSource(repo) })}
		if _, err := os.Stat(filepath.Join(repo, ".git")); errors.Is(err, fs.ErrNotExist) {
			return taken, nil
		}
		snapshot, err := taken.source()
		if err != nil {
			return nil, err
		}
		documents, err := repoanalysis.DocumentsFromSource(context.Background(), repo, snapshot)
		if err != nil {
			return nil, err
		}
		taken.documents, taken.reaches = documents, repoanalysis.DocumentReaches(documents)
		return taken, nil
	})
}

// reach is what reads the document name (measure).
func (readers census) reach(name string) (repoanalysis.DocumentReach, error) {
	reach, _, err := readers.measure(name)
	return reach, err
}

// measure is what reads the document name, and whether the census measures it: a held one's as the census measured it,
// and one the checkout no longer holds as what still names it there (repoanalysis.AbsentReach), measured once. A path
// that is no document, as a kernel's .ptx, is read by nothing the census knows, and proves nothing.
func (readers census) measure(name string) (repoanalysis.DocumentReach, bool, error) {
	if !repoanalysis.DocumentPath(name) {
		return repoanalysis.DocumentReach{}, false, nil
	}
	taken, err := readers()
	if err != nil {
		return repoanalysis.DocumentReach{}, false, err
	}
	taken.mu.Lock()
	defer taken.mu.Unlock()
	if reach, held := taken.reaches[name]; held || taken.documents == nil {
		return reach, held, nil
	}
	if _, err := os.Stat(filepath.Join(taken.root, filepath.FromSlash(name))); !errors.Is(err, fs.ErrNotExist) {
		return repoanalysis.DocumentReach{}, false, nil
	}
	snapshot, err := taken.source()
	if err != nil {
		return repoanalysis.DocumentReach{}, false, err
	}
	reach, err := repoanalysis.AbsentReach(snapshot, taken.documents, name, func(document string) ([]byte, error) {
		return os.ReadFile(filepath.Join(taken.root, filepath.FromSlash(document)))
	})
	if err != nil {
		return repoanalysis.DocumentReach{}, false, err
	}
	taken.reaches[name] = reach
	return reach, true, nil
}

// proven is the one rule over a changed data file whose readers the census proves, which the gate's lanes (discover)
// and the re-test's kept passes (codeChanges.dataChanges) both read: its readers, where every one of them is known
// (repoanalysis.DocumentReach.Proven) and it is neither Go, which its package compiles, nor a work record, whose changes
// reach nothing. A change to it reaches the packages whose production code reads it, as a change to their code would,
// and the tests of those whose tests alone read it, as a change to their test code would; never the importers of the
// directory it lies in (fixture-reach: a pin
// beneath internal/dataset/testdata that dataset's tests alone read had entered internal/dataset, and so reached 174
// Web UI tests and invalidated 156 kept passes). Where it is not proven, or the census cannot be read, each reads the
// broad reach it had.
func (readers census) proven(name string) (repoanalysis.DocumentReach, bool) {
	if !censusData(name) {
		return repoanalysis.DocumentReach{}, false
	}
	reach, err := readers.reach(name)
	return reach, err == nil && reach.Proven
}

// known is what may read the data file name where the census measures it (measure), data the census reads as such
// (censusData): its readers where the census proves them (proven), and otherwise its readers with the packages that may
// read it unbound (repoanalysis.DocumentReach.Unbound), in their tests, and in their production code too where any read
// of theirs is not their tests' alone (repoanalysis.DocumentReach.UnboundTests): a test's read compiles into its own
// binary, never an importer's. A file the census does not measure, as a kernel's module, is not known.
func (readers census) known(name string) (repoanalysis.DocumentReach, bool) {
	if !censusData(name) {
		return repoanalysis.DocumentReach{}, false
	}
	reach, measured, err := readers.possible(name)
	return reach, err == nil && measured
}

func (readers census) possible(name string) (repoanalysis.DocumentReach, bool, error) {
	reach, measured, err := readers.measure(name)
	if err != nil || !measured || reach.Proven {
		return reach, measured, err
	}
	production := slices.DeleteFunc(slices.Clone(reach.Unbound), func(reader string) bool { return slices.Contains(reach.UnboundTests, reader) })
	reach.Production = slices.Compact(slices.Sorted(slices.Values(slices.Concat(reach.Production, production))))
	reach.Tests = slices.Compact(slices.Sorted(slices.Values(slices.Concat(reach.Tests, reach.Unbound))))
	return reach, true, nil
}

// censusData says the census reads a change to the file name through its readers: neither a work record, whose changes
// reach nothing, nor Go, which its package compiles, but for Go beneath a testdata directory, which no package compiles
// (repoanalysis.Testdata).
func censusData(name string) bool {
	return !slices.Contains(repoanalysis.WorkRecords, name) && (!strings.HasSuffix(name, ".go") || repoanalysis.Testdata(name))
}

// readBy applies a document change at the declarations that read it. Follow
// constants through nameUsers and test helpers through testsNaming. Unknown
// users and initialization still reach the package.
func (c codeChanges) readBy(tree treeAt, reach repoanalysis.DocumentReach, named map[string][]string, packages map[string]string) (level []string, err error) {
	for _, reader := range reach.Production {
		names := reach.ProductionDeclarations[reader]
		if len(names) == 0 {
			c.packages[reader] = true
			continue
		}
		files, err := tree.goFiles(reader)
		if err != nil {
			return nil, err
		}
		for _, file := range files {
			if strings.HasSuffix(file, "_test.go") {
				continue
			}
			parsed, err := tree.syntax(file)
			if err != nil {
				return nil, err
			}
			for _, decl := range parsed.Decls {
				switch d := decl.(type) {
				case *ast.FuncDecl:
					if slices.Contains(names, gosyntax.FunctionName(d)) {
						if d.Recv == nil && d.Name.Name == "init" {
							c.packages[reader], level = true, append(level, file)
						} else {
							c.functions[plan.FunctionKey(file, d)] = true
						}
					}
				case *ast.GenDecl:
					for _, name := range declaredNames(d) {
						if !slices.Contains(names, name) {
							continue
						}
						if effectful(d, parsed) {
							c.packages[reader], level = true, append(level, file)
						} else {
							named[reader], packages[reader] = append(named[reader], name), parsed.Name.Name
						}
					}
				}
			}
		}
	}
	helpers := testHelpers{}
	for _, reader := range reach.Tests {
		declarations, attributed := reach.TestDeclarations[reader]
		if !attributed {
			c.testPackages[reader] = true
			continue
		}
		helpers.add(reader, declarations...)
	}
	return level, c.owe(tree, helpers)
}

// owns reports whether one of the lane's package patterns, ./directory or
// ./directory/..., names the directory.
func (candidate lane) owns(directory string) bool {
	return slices.ContainsFunc(candidate.packages, func(pattern string) bool {
		base, recursive := strings.CutSuffix(strings.TrimPrefix(pattern, "./"), "/...")
		return directory == base || recursive && strings.HasPrefix(directory, base+"/")
	})
}

// retestImpact prices only this candidate against recorded slow passes.
// Earlier outstanding edits and changes to the data remain the runner's
// responsibility. No estimate publishes a judgment or changes the queue.
func (l *landing) retestImpact(ctx context.Context, log io.Writer) error {
	results, err := plan.ReadTestResults(l.home)
	if err != nil || len(results) == 0 {
		return err
	}
	root := l.stageRoot()
	tree := newTreeAt(ctx, root, "")
	tree.readers = l.census()
	delta, err := changesSince(tree, l.builtOn())
	if err != nil {
		return err
	}
	changes := func(string) (codeChanges, error) { return delta, nil }
	judge, err := executedReach(changes, l.home)
	if err != nil {
		return err
	}
	index := lanesIndexed(ctx, root, tree.readers, nil)
	holds := ownFunctionHolds(holdsOver(index, root, results, func(plan.TestResult) string { return "" }, changedPaths(changes), judge, tree.readers), changes, results)
	module := gomodule.Declared(root) + "/"
	var inspected, reported bool
	for _, lane := range RetestLaneNames(ctx) {
		var affected, unknown, overlap, miss, fallback, untimed int
		var wall time.Duration
		for key, result := range results {
			if result.Lane != lane || !result.Passed() {
				continue
			}
			pkg, _, named := strings.Cut(key, " ")
			dir, local := strings.CutPrefix(pkg, module)
			if !named || !local {
				continue
			}
			inspected = true
			got := holds(lane, "./"+dir, key)
			if got.Holds {
				continue
			}
			if strings.HasPrefix(got.Due, "unknown") || got.Due == "machine changed" {
				unknown++
				continue
			}
			affected++
			if got.Overlap {
				overlap++
			}
			if got.MissedCase != "" {
				miss++
			}
			if got.Fallback != "" {
				fallback++
			}
			if result.Wall > 0 {
				wall += result.Wall
			} else {
				untimed++
			}
		}
		if affected+unknown > 0 {
			reported = true
			fmt.Fprintf(log, "land: slow test estimate from recorded passes, %s %d affected, %s summed test time, %d untimed, %d overlapping, %d package fallback, %d predicted misses, %d unknown\n", lane, affected, wall.Round(time.Millisecond), untimed, overlap, fallback, miss, unknown)
		}
	}
	if inspected && !reported {
		fmt.Fprintln(log, "land: slow test estimate, no recorded passes affected")
	}
	return nil
}
