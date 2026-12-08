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
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/envsetting"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/repoanalysis"
	"overgo/internal/runrecord"
)

// lane is one check that drives real hardware or a browser. It runs when the
// change reaches the test closure of its packages, or touches a path under
// one of its prefixes; go list, not a manifest, decides the closure.
type lane struct {
	name     string
	packages []string
	prefixes []string
	// tags are the lane's build context: go lists its closure and runs its
	// command, after the command's verb, with them.
	tags    string
	command []string
	// environment is added to the gate's own for the lane's command.
	environment []string
	// hostOnly says the lane needs no device, a browser against a server on the
	// host: it runs beside the lanes that share the device, not after them.
	hostOnly bool
	// tests is the lane's own package that holds its tests, and testPrefix
	// what their names begin with: a path that enters the lane only through
	// what that package imports reaches just the tests whose files' own
	// imports take it in, and the lane runs those alone.
	tests, testPrefix string
	// find finds the lane's packages in the checkout, where packages does not name them, and the lane runs only those
	// of them whose test closure the change enters, named after its command (reach.packages).
	find func(repo string) ([]string, error)
	// A lane runs at a commit's gate when the change reaches it, and in the re-test after the commit, test by test, each
	// test the one rule finds current left (RetestLanes): gateOnly says the re-test does not run it, and retestOnly that
	// the gate does not.
	gateOnly, retestOnly bool
}

// reach is what a change reaches a lane by: the first changed path that
// reached it, with the lane's own package whose closure that path entered,
// empty when none did, and the lane's tests it runs alone, none when it runs
// whole.
type reach struct {
	by    string
	tests []string
	// packages are the lane's packages whose test closure the change entered, for a lane that runs those alone (find).
	packages []string
}

// splitLanes divides the lanes a change reached into those that need no device,
// which run at once beside the rest, and those that share it, which run one after
// another in their order: the wall of the lanes is then the device lanes' alone
// when a host lane is shorter than they are.
func splitLanes(reached []lane) (beside, shared []lane) {
	for _, candidate := range reached {
		if candidate.hostOnly {
			beside = append(beside, candidate)
		} else {
			shared = append(shared, candidate)
		}
	}
	return beside, shared
}

var lanes = []lane{
	{
		// The page's assets, browser tests, lane and page declarations. Its
		// runner's own files reach it, as a prefix, and what the runner alone
		// imports does not.
		name: "webui", packages: []string{"./internal/server", "./internal/webuilane"},
		prefixes: []string{"internal/server/webui/", "internal/server/webui_", "cmd/webui-lane/", "internal/webuilane/",
			"internal/server/workspace_manifest.json", "internal/server/workspace_schema.json"},
		command:  []string{"run", "./cmd/webui-lane"},
		hostOnly: true, gateOnly: true,
		// The server imports every model runtime, and of its browser tests only
		// those whose files take one in call it: a media change runs those
		// alone. The prefix is webuilane.BrowserTestPrefix, which a test holds;
		// the landing does not import the browser's driver.
		tests: "internal/server", testPrefix: "TestWebUIBrowser",
	},
	{
		// The CUDA suites that build their own inputs: the device packages,
		// programs on synthetic weights, the trainers and the kernels only
		// they call, found in the checkout (cudaLanePackages).
		// One package at a time shares the device, and only those the change
		// enters run: a failing test of one it does not enter refused it,
		// since go test's cache replays a pass and never a failure (the
		// owner's review, 2026-11-14: image-readings refused by
		// trainingworkflow's sampler test).
		name: "cuda", tags: cudaTag, find: cudaLanePackages,
		command:     []string{"test", "-json", "-p=1", "-timeout=0"},
		environment: []string{cudaTestEnvironment},
	},
	{
		// Host-only model and integration suites whose test closures import no
		// CUDA package: they run beside the card lanes whenever a change
		// reaches them, keyed on OVERGO_DATA_DIGEST in Go's test cache (SQA-631, SQA-640).
		name: "models-host", tags: CycleTags, hostOnly: true, find: modelsHostLanePackages,
		command: []string{"test", "-json", "-p=1", "-timeout=0"},
	},
	{
		// Card-using model and integration suites whose test closures import
		// internal/cuda/...: they run on the card whenever a change reaches
		// them, keyed on OVERGO_DATA_DIGEST in Go's test cache so already-passed
		// packages replay across refused attempts (SQA-631, SQA-640).
		name: "models", tags: CycleTags, find: modelsCardLanePackages,
		command:     []string{"test", "-json", "-p=1", "-timeout=0"},
		environment: []string{cudaTestEnvironment},
	},
	{
		// Served-model browser journeys, which the re-test alone runs: packages declaring TestModelJourney* plus
		// cmd/server, which they build and serve, are discovered from the tree (journeyLanePackages). Each journey runs
		// as its own go test process through the re-test's per-test runner, its -run naming the lane's tests
		// (LaneTests), so a yield keeps every finished journey and each keeps its pass and reach (SQA-665: one
		// cmd/webui-lane process ran all five, about 11 minutes, and was killed mid-run 11 times). The journeys switch
		// themselves on by webuilane.ModelJourneyEnvironment and find the browser themselves.
		name: "model-journey", tags: CycleTags, find: journeyLanePackages,
		tests:       "internal/server",
		testPrefix:  "TestModelJourney",
		command:     []string{"test", "-count=1", "-p=1", "-timeout=0"},
		environment: []string{cudaTestEnvironment, "OVERGO_MODEL_JOURNEY=1"},
		retestOnly:  true,
	},
}

// retestRun is the command the re-test runs a gate lane's packages with, each alone and test by test, as a run of the
// lanes after a commit runs them; a lane the re-test alone runs keeps its own (retestCommand).
var retestRun = []string{"test", "-count=1", "-p=1", "-timeout=0"}

// retestCommand is the command the re-test runs the lane by (retestRun).
func (candidate lane) retestCommand() []string {
	if candidate.retestOnly {
		return candidate.command
	}
	return retestRun
}

// cudaTag is the build tag of synthetic real-device tests run by the cuda
// lane so host `go test ./...` never compiles or runs them (SQA-564).
const cudaTag = "cudatest"

// CycleTags are the build tags of tests that read external models or stores,
// aliased from runrecord.CycleTags so card-verify detection, landing checks,
// and cycle lanes share one constant (SQA-620, SQA-631).
const CycleTags = runrecord.CycleTags

// checkedTags are the tags vet and fix read the tree with, so every tagged file is still checked.
const checkedTags = CycleTags + "," + wholeTreeTag + "," + cudaTag

// OnCard says a lane's environment opts its tests into the card (cudaTestEnvironment).
func OnCard(environment []string) bool { return slices.Contains(environment, cudaTestEnvironment) }

// cudaTestEnvironment opts a lane's tests into the real device; without it
// cudatest.Require skips them.
const cudaTestEnvironment = "OVERGO_CUDA_TEST=1"

// DeferCardEnvironment names the setting by which a checkout puts the card off (the owner, 2026-11-25: a clone that
// works beside the trunk's checkout goes on with what needs no card while that one holds it). Set to 1, in the
// checkout's loop.json, its commits run no lane that uses the card and say which they left out (withoutCard), and a
// row's close names the commit the cycle's lanes are due at and starts no run of them (cmd/loop lanesOnClose): go run
// ./cmd/loop -lanes-due runs them at that commit once the card is free.
const DeferCardEnvironment = "OVERGO_DEFER_CARD"

// CardDeferred says this process's checkout puts the card off (DeferCardEnvironment).
func CardDeferred() bool {
	return envsetting.Neutral(DeferCardEnvironment, "says the checkout runs no lane on the card now: what a lane computes is as it was") == "1"
}

// withoutCard leaves out of reached the lanes that use the card and names each among skipped with why, for a checkout
// that puts the card off: the lanes that need none run as they would.
func withoutCard(reached []lane, skipped []string) ([]lane, []string) {
	var kept []lane
	for _, candidate := range reached {
		if candidate.hostOnly {
			kept = append(kept, candidate)
			continue
		}
		skipped = append(skipped, candidate.name+" ("+cardPutOff+")")
	}
	return kept, skipped
}

// cardPutOff is what a commit says of a lane or a benchmark it left out because its checkout puts the card off.
const cardPutOff = "put off with the card"

// walkTestPackages walks every *_test.go file under internal/ and cmd/ in repo
// and returns sorted "./dir" package patterns for directories where include
// reports true.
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
			if err != nil || found[directory] || skip(directory) {
				return err
			}
			ok, err := include(filepath.Dir(name), entry.Name(), name)
			if err != nil {
				return err
			}
			found[directory] = ok
			return nil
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
	if _, err := os.Stat(filepath.Join(repo, "cmd", "server")); err == nil && !slices.Contains(pkgs, "./cmd/server") {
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
	if _, statErr := os.Stat(filepath.Join(repo, "go.mod")); statErr == nil {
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
					imported, _ := strconv.Unquote(spec.Path.Value)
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

// modelsCardLanePackages returns CycleTags packages whose test closures import CUDA.
func modelsCardLanePackages(repo string) ([]string, error) {
	card, _, err := modelsCardPartition(repo)
	return card, err
}

// modelsHostLanePackages returns CycleTags packages whose test closures import no CUDA.
func modelsHostLanePackages(repo string) ([]string, error) {
	_, host, err := modelsCardPartition(repo)
	return host, err
}

// lanesOf are the lanes as the checkout at repo holds them, the gate's and the re-test's, each with the packages it finds.
func lanesOf(repo string) ([]lane, error) {
	found := slices.Clone(lanes)
	for index, candidate := range found {
		if candidate.find == nil {
			continue
		}
		packages, err := candidate.find(repo)
		if err != nil {
			return nil, err
		}
		found[index].packages = packages
	}
	return found, nil
}

// laneEnvironment is the environment a lane's command runs in: the gate's own
// stable test environment, what the lane adds, the CUDA driver the host runs,
// and the external data digest, read once a landing (plan.CurrentDataDigest), keying cached passes on driver and data.
func laneEnvironment(candidate lane, digest string) ([]string, error) {
	base, err := stableTestEnvironment(nil)
	if err != nil {
		return nil, err
	}
	return append(append(base, candidate.environment...),
		driver.IdentityEnvironment+"="+driver.LibraryIdentity(),
		dataroot.DataDigestEnvironment+"="+digest,
	), nil
}

// CycleLane is one lane the re-test runs, a set of packages run test by test: its name, the go command it runs a test
// by, its build tags, what its tests' names begin with, the environment it adds, its packages, and the tests of each
// package a record names where it runs those alone (the real-data lane's, RealDataReaders). Tests lists a package's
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
	Named       map[string][]string
}

// Tests are the tests of the package pkg (./directory) the lane runs in the checkout at root: those its test files
// declare under its tags and test prefix (laneTests), and of them, where the lane names its tests, those named.
func (c CycleLane) Tests(root, pkg string) ([]string, error) {
	var tags []string
	if c.Tags != "" {
		tags = strings.Split(c.Tags, ",")
	}
	tests, err := laneTests(root, pkg, tags, c.TestPrefix)
	if err != nil || c.Named == nil {
		return tests, err
	}
	return slices.DeleteFunc(tests, func(test string) bool { return !slices.Contains(c.Named[pkg], test) }), nil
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
		Environment: candidate.environment, Packages: candidate.packages}
}

// testTurn names the machine's turn for the test runs that hold much of its memory, one at a time: a commit's test
// stage (testInTurn) and each test of a cycle lane run test by test (CycleLane). A commit's tests hold at
// most the commit free as they start (processcontrol jobBound), and beside the cycle's model tests that was 18.3 GiB,
// so a commit was refused for memory while the lanes ran (lanes-turns, the owner's review of 2026-11-17). The turn is a
// named mutex, which the system hands to a process already waiting as its holder gives it up, so a run of the lanes that
// gives it up after each package and takes it again for the next lets a waiting commit's tests run first; a render
// never takes it. A test names its own.
var testTurn = func() string { return "overgo-test-turn" }

// holdTurnEach runs each step in the turn named name for purpose, giving the turn up between steps, so a commit's tests
// waiting for it run before the next step: the packages of a cycle lane, one by one. Each step takes the test turn
// inside outer, which holds what the step needs beside it and is taken first (a lane on the card holds the card's
// turn): a package that took the test turn and then waited 20 min 47 s for the card held the turn idle, and a commit's
// tests, which do not use the card, waited the whole of it (lanes-card-order). It runs every step, and answers their
// errors together; a turn it cannot take ends it, and so does a step that answers ErrNoMoreSteps, which takes no turn
// for the steps after it.
func holdTurnEach(name, purpose string, outer func(work func() error) error, steps []func() error) error {
	var failed error
	for index, step := range steps {
		var taking, stopped error
		failed = errors.Join(failed, outer(func() error {
			// Reset per-attempt state so a whole-card rerun under ShareLaneTurn
			// replaces an earlier shared-card failure's stop signal (SQA-621).
			taking, stopped = nil, nil
			release, err := processcontrol.TakeTurn(name, fmt.Sprintf("%s, %d of %d", purpose, index+1, len(steps)), os.Stderr)
			if taking = err; err != nil {
				return err
			}
			ran := step()
			if errors.Is(ran, ErrNoMoreSteps) {
				stopped, ran = ran, nil
			}
			return errors.Join(ran, processcontrol.YieldTurn(name, release))
		}))
		if taking != nil || stopped != nil {
			return failed
		}
	}
	return failed
}

// ErrNoMoreSteps is what a step of holdTurnEach answers when the steps after it are not to run: a run of the lanes
// that yielded to a newer commit due takes no turn of the card or the machine for steps it will not run (SQA-438).
var ErrNoMoreSteps = errors.New("no more steps")

// testInTurn runs the commit's tests in the test turn, after any package of a cycle lane that holds it ends, so the
// commit's tests have the machine's commit to themselves (testTurn).
func (l *landing) testInTurn(ctx context.Context) error {
	waiting := time.Now()
	release, err := processcontrol.TakeTurn(cmp.Or(l.TestTurn, TestTurnOf(cmp.Or(l.trunk, l.Repo))), "the tests of "+l.Ref, l.Log)
	if err != nil {
		return err
	}
	l.spent.Turn += time.Since(waiting).Round(time.Millisecond)
	return errors.Join(l.test(ctx), release())
}

// arguments run the lane, its build tags after the command's verb.
func (candidate lane) arguments() []string {
	return slices.Insert(slices.Clone(candidate.command), 1, "-tags", candidate.tags)
}

// laneTurn names the turn a landing holds while its lanes that use the card run, and a measurement run while its
// phases on the card run (HoldLaneTurn): the card's own turn (driver.CardTurnOf), which every context is created in, so
// the processes of those lanes and phases ride on the holder's place, and a render beside them gives the card up once
// for them all, where each test had waited out a picture (card-handover/lane-turn); a test names its own.
var laneTurn = func() (string, error) { return driver.CardTurnOf(0) }

// takeLaneTurn takes the lane turn for purpose, saying on output, once, whom it waits for and how long it waited: the
// whole card, or where share is asked a share of it, for work nothing times (processcontrol.TakeCardShare). It says
// whether what it took is a share.
func takeLaneTurn(purpose string, share bool, output io.Writer) (release func() error, shared bool, err error) {
	name, err := laneTurn()
	if err != nil {
		return nil, false, err
	}
	if share {
		return processcontrol.TakeCardShare(name, purpose, output)
	}
	// The whole card: a measurement run's phase and a benchmark state no claim, and where the card is shared hold
	// every part of it (processcontrol.TakeCard).
	release, err = processcontrol.TakeCard(name, 0, purpose, output)
	return release, false, err
}

// HoldLaneTurn runs work in the host's lane turn for purpose, the whole card its own: a measurement run's phases that
// use the device hold it, so a landing beside the run runs its host stages and its lanes wait for the device in code,
// where every build, test and commit was once held for the run by a written rule.
func HoldLaneTurn(purpose string, work func() error) error {
	release, _, err := takeLaneTurn(purpose, false, os.Stderr)
	if err != nil {
		return err
	}
	return errors.Join(work(), release())
}

// ShareLaneTurn runs work in the host's lane turn for purpose, holding a share of the card where the machine marks it
// as shared and the whole card where it does not: a run of the cycle's lanes holds it while a lane on the card runs
// (OnCard), so a render beside it gives the card up once for the lane, where each test had waited out a picture, and a
// lane's tests, which nothing times, run beside a served model and another commit's tests (card-held/lanes). A process
// of the work can then be refused memory that another run holds, which says nothing of what the work checks: where
// one was, the work runs again holding the whole card, and that run is its answer.
func ShareLaneTurn(purpose string, work func() error) error {
	release, shared, err := takeLaneTurn(purpose, true, os.Stderr)
	if err != nil {
		return err
	}
	ran := work()
	refused, err := false, error(nil)
	if shared {
		refused, err = laneRefused()
	}
	if err := errors.Join(err, release()); err != nil {
		return errors.Join(ran, err)
	}
	if ran == nil || !refused {
		return ran
	}
	fmt.Fprintf(os.Stderr, "%s was refused memory of the card that other runs held: it runs again with the whole card\n", purpose)
	return HoldLaneTurn(purpose, work)
}

// laneRefused says whether a process under the share of the card this process holds was refused memory since it was
// last asked (processcontrol.CardRefused).
func laneRefused() (bool, error) {
	name, err := laneTurn()
	if err != nil {
		return false, err
	}
	return processcontrol.CardRefused(name)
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
	release := l.turn
	if release != nil {
		l.turn = nil
		if err := release(); err != nil {
			return true, err
		}
	}
	fmt.Fprintf(l.Log, "land: the landing takes the card's turn on the change as it stood, in %s: the checkout is free\n", l.tree)
	return release != nil, nil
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

// holdCard takes the card's turn for the rest of the landing, which gives it up as it ends (Run): every process it starts
// from then rides on its place, the lanes' and the scorecard's benchmark alike, where each had taken the card per
// context and waited out a render's clip, and the
// benchmark timed its wait as its load (card-stages/whole-landing). It waits with the checkout let go (letGo) and no
// side of the quiet machine held, which it takes again once the turn is its own: a timed cell of a run that holds the
// turn takes the machine alone, and would otherwise wait on a landing that waits on the run. The wait is said on the
// landing's log as it starts and measured here.
func (l *landing) holdCard(ctx context.Context) error { return l.takeCard(ctx, false) }

// takeCard takes the card's turn as holdCard says: the whole card, or where share is asked a share of it, for the
// lanes, whose tests nothing times, so they run beside a served model and another commit's tests on a machine that
// marks the card as shared (card-held/lanes). A landing that holds a share gives it up for the whole card when that
// is asked: for the scorecard's benchmark, which is timed, and for a lane one of whose processes was refused memory
// under the share (againAlone).
func (l *landing) takeCard(ctx context.Context, share bool) error {
	if l.card != nil && (share || !l.cardShared) {
		return nil
	}
	if release := l.card; release != nil {
		l.card, l.cardShared = nil, false
		if err := release(); err != nil {
			return err
		}
	}
	freed, err := l.letGo()
	if err != nil {
		return err
	}
	machine := l.quietMachine
	if l.quiet != nil {
		released := l.quiet()
		l.quiet = nil
		if released != nil {
			return released
		}
	}
	waiting := time.Now()
	release, shared, err := takeLaneTurn("the commit checks of "+l.Ref, share, l.Log)
	if err != nil {
		return err
	}
	// A check on the card takes the turn and gives it up before the lanes take it again (checks), so the waits add.
	l.card, l.cardShared = release, shared
	l.spent.Turn += time.Since(waiting).Round(time.Millisecond)
	if machine != "" {
		quiet, err := l.holdQuiet(ctx, machine)
		if err != nil {
			return err
		}
		l.quiet = quiet
	}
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
	tests    []string
	packages []string
	pkgTests map[string][]string
}

// resolveLanes discovers the gate lanes reached by the change's paths and
// narrows tagged package-discovered lanes (cuda, models-host, models) to the
// tagged-only tests that reach the changed declarations.
// The answer is resolved once a landing and kept for every stage that asks, the card's turn before the lanes and the
// scorecard among them (SQA-674: each landing had resolved its lanes three times, 141 to 172 s, two thirds outside the
// recorded stage walls); one judge of what is current serves every lane it selects in, and one census every discovery.
func (l *landing) resolveLanes(ctx context.Context) ([]resolvedLane, []string, error) {
	l.resolveOnce.Do(func() {
		l.resolution.resolved, l.resolution.skipped, l.resolution.err = l.resolveLanesNow(ctx)
	})
	return l.resolution.resolved, l.resolution.skipped, l.resolution.err
}

// census is a checkout's document census (documentReaders), taken once by whoever shares it.
type census func() (map[string][]string, error)

// census is the candidate's document census, taken once a landing for every discovery of it (discover).
func (l *landing) census() census {
	l.censusOnce.Do(func() {
		root := l.stageRoot()
		l.documents = sync.OnceValues(func() (map[string][]string, error) { return documentReaders(root) })
	})
	return l.documents
}

// resolveLanesNow resolves the lanes the change reaches (resolveLanes).
func (l *landing) resolveLanesNow(ctx context.Context) (resolved []resolvedLane, skipped []string, err error) {
	all, err := lanesOf(l.stageRoot())
	if err != nil {
		return nil, nil, err
	}
	candidates := slices.DeleteFunc(all, func(candidate lane) bool { return candidate.retestOnly })
	reaches, err := discover(l.stageRoot(), l.census(), candidates...)
	if err != nil {
		return nil, nil, err
	}
	kept := cmp.Or(l.trunk, l.Repo)
	current := sync.OnceValues(func() (func(lane, pkg, key string) bool, error) {
		results, err := plan.ReadTestResults(kept)
		if err != nil {
			return nil, err
		}
		return holdingAt(ctx, l.stageRoot(), "", kept, results, l.census(), false)
	})
	l.deferredLanes = nil
	paths, err := l.reachingPaths(ctx)
	if err != nil {
		return nil, nil, err
	}
	edited := editedPackages(paths)
	failing, err := FailingTests(ctx, kept)
	if err != nil {
		return nil, nil, err
	}
	redPkgs := failingPackages(failing)
	for _, candidate := range candidates {
		got := reaches(candidate, paths)
		if got.by == "" {
			skipped = append(skipped, candidate.name)
			continue
		}
		if candidate.find != nil && candidate.tags != "" {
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
			// Card-using GPU/model suites run pre-commit for directly edited
			// packages (and any package currently red in lanes_verdict.json);
			// all other reached GPU/model packages run post-commit in lanesOnClose
			// so nothing is excluded from reach while commits stay fast
			// (slow-tests-after-commit/do).
			if !candidate.hostOnly {
				runNow := map[string][]string{}
				var putOff []string
				for pkg, tests := range pkgTests {
					if edited[pkg] || redPkgs[pkg] {
						runNow[pkg] = tests
					} else {
						putOff = append(putOff, pkg)
					}
				}
				if len(putOff) > 0 {
					l.deferredLanes = append(l.deferredLanes, fmt.Sprintf("%s %d of %d reached packages", candidate.name, len(putOff), len(pkgTests)))
				}
				if len(runNow) == 0 {
					skipped = append(skipped, candidate.name)
					continue
				}
				pkgTests = runNow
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
			continue
		}
		pulled := got.by
		if len(got.tests) > 0 {
			pulled += fmt.Sprintf(", %d of its tests", len(got.tests))
		}
		if candidate.find != nil {
			pulled += fmt.Sprintf(", %d of its %d packages", len(got.packages), len(candidate.packages))
		}
		resolved = append(resolved, resolvedLane{
			lane:     candidate,
			pulled:   pulled,
			tests:    got.tests,
			packages: got.packages,
		})
	}
	return resolved, skipped, nil
}

// reachingPaths are the change's paths that can reach a lane: a Go file whose edit is only comments and layout changes
// no test and reaches none (SQA-666: a comment in cmd/evaluate/soak_test.go ran its 23 GPU tests); where the change
// cannot be read so, every path.
func (l *landing) reachingPaths(ctx context.Context) ([]string, error) {
	changed, err := changesSince(newTreeAt(ctx, l.stageRoot(), ""), l.builtOn())
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(slices.Clone(l.paths), changed.silent), nil
}

// reachedTests are the tests of each of packages, by candidate's tags, that one rule over records says the landing runs
// (CurrentTestsAt, the rule the re-test reads): a test with no pass kept at the data it reads, or one a change reaches
// through what its pass executed, its package's declarations, its own tests or the machine; a package with none left
// runs nothing. It replaces the static reach of changed symbols, which ran every test that could name one.
func (l *landing) reachedTests(candidate lane, packages []string, current func(lane, pkg, key string) bool) (map[string][]string, error) {
	root := l.stageRoot()
	module := ModulePath(root)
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

// reachedLanes returns the gate lanes reached by the change's paths.
func (l *landing) reachedLanes() ([]lane, error) {
	resolved, _, err := l.resolveLanes(context.Background())
	if err != nil {
		return nil, err
	}
	hit := make([]lane, len(resolved))
	for i, item := range resolved {
		hit[i] = item.lane
	}
	return hit, nil
}

// reachesCard says whether the change reaches a lane that shares the device, so the landing holds the card's turn from
// its first stage on the card (holdCard). A landing that reaches none takes no turn, so a measurement run's phases
// keep it waiting for nothing it uses: on 2026-10-31 a landing whose one lane was webui waited 7.99 h for a run's turn
// (e63fd568a).
func (l *landing) reachesCard() (bool, error) {
	hit, err := l.reachedLanes()
	if err != nil {
		return false, err
	}
	for _, candidate := range hit {
		if !candidate.hostOnly {
			return true, nil
		}
	}
	return false, nil
}

// inTurnFor runs work in the card's turn when one of shared needs the device, the resource the turn guards, taking it
// if the landing holds it not yet (holdCard). Lanes that need none run at once.
func (l *landing) inTurnFor(ctx context.Context, shared []lane, work func() error) error {
	if len(shared) == 0 {
		return work()
	}
	if err := l.takeCard(ctx, true); err != nil {
		return err
	}
	return work()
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

// againAlone runs a lane on the card, and where the landing holds a share of the card and a process of the lane was
// refused memory that another run held, runs the lane again once the landing holds the whole card and answers that
// run alone: the refusal says nothing of the change (card-held/lanes).
func (l *landing) againAlone(ctx context.Context, name string, run func() (laneRun, error)) (laneRun, error) {
	ran, err := run()
	if !l.cardShared {
		return ran, err
	}
	refused, asked := laneRefused()
	if asked != nil || err == nil || !refused {
		return ran, errors.Join(err, asked)
	}
	fmt.Fprintf(l.Log, "land: lane %s was refused memory of the card that other runs held: it runs again with the whole card\n", name)
	if err := l.holdCard(ctx); err != nil {
		return ran, err
	}
	return run()
}

// lanes runs every lane the change reaches: the lanes that share the device one
// after another, and the lanes that need none beside them. A change that reaches a
// lane of the device runs them in the host's lane turn, so another landing on this
// machine waits for it rather than running its lanes beside these on the one GPU;
// one that reaches none takes no turn (inTurnFor). A turn, not a claim on the device: a
// claim would make every lane process its member and erase the process
// identities the device's own admission tests exercise. The measurement says how
// long finding the reached lanes and waiting for the turn took, and how each lane
// ended (runLanes).
func (l *landing) lanes(ctx context.Context) error {
	started := time.Now()
	resolved, skipped, err := l.resolveLanes(ctx)
	if err != nil {
		return err
	}
	// The data root is walked once a landing: every lane package had walked it again (SQA-690).
	digest, err := plan.CurrentDataDigest()
	if err != nil {
		return err
	}
	var reached []lane
	byName := map[string]resolvedLane{}
	for _, item := range resolved {
		reached = append(reached, item.lane)
		byName[item.lane.name] = item
	}
	if l.cardOff {
		reached, skipped = withoutCard(reached, skipped)
	}
	l.spent.ReachedLanes = nil
	l.spent.LaneWalls = nil
	for _, candidate := range reached {
		l.spent.ReachedLanes = append(l.spent.ReachedLanes, candidate.name)
	}
	discovery := time.Since(started).Round(time.Millisecond)
	if len(reached) == 0 {
		detail := describeLanes(discovery, 0, nil, skipped)
		if len(l.deferredLanes) > 0 {
			detail += "; " + deferredRetestMarker + ": " + strings.Join(l.deferredLanes, ", ")
		}
		l.details["lanes"] = detail
		return nil
	}
	beside, shared := splitLanes(reached)
	// The card's turn is the landing's from its first stage on the card (holdCard), and its wait is measured there.
	beforeCard := l.spent.Turn
	return l.inTurnFor(ctx, shared, func() error {
		turnWait := l.spent.Turn - beforeCard
		refusedPkgs, err := lastRefusedPackages(cmp.Or(l.trunk, l.Repo), l.Ref)
		if err != nil {
			return err
		}
		entries, err := l.runLanes(ctx, beside, shared, func(ctx context.Context, candidate lane) (laneRun, error) {
			item := byName[candidate.name]
			if len(item.pkgTests) > 0 {
				ordered := orderFailFastPackages(item.packages, item.pkgTests, l.paths, refusedPkgs)
				fmt.Fprintf(l.Log, "land: lane %s scope: %s\n", candidate.name, item.pulled)
				var ran laneRun
				for _, pkg := range ordered {
					if !candidate.hostOnly && l.cardShared {
						// Drain any handled refusal from an earlier passing package so it cannot trigger a bogus rerun here.
						_, _ = laneRefused()
					}
					runPkg := func() (laneRun, error) {
						environment, err := laneEnvironment(candidate, digest)
						if err != nil {
							return laneRun{}, err
						}
						return l.laneTestRuns(ctx, candidate.cycle(append(slices.Clone(candidate.command), "-failfast")), environment, pkg, item.pkgTests[pkg])
					}
					var pkgRun laneRun
					var pkgErr error
					if candidate.hostOnly {
						pkgRun, pkgErr = runPkg()
					} else {
						pkgRun, pkgErr = l.againAlone(ctx, candidate.name+" "+pkg, runPkg)
					}
					ran.passed = append(ran.passed, pkgRun.passed...)
					if pkgErr != nil {
						return ran, pkgErr
					}
				}
				return ran, nil
			}
			run := func() (laneRun, error) {
				arguments := append(candidate.arguments(), item.packages...)
				if len(item.tests) > 0 {
					arguments = append(arguments, "-run", "^("+strings.Join(item.tests, "|")+")$")
				}
				environment, err := laneEnvironment(candidate, digest)
				if err != nil {
					return laneRun{}, err
				}
				// A lane run whole says each line as it comes, so one that hangs says where (no-endless-loops).
				output, err := l.runMirrored(ctx, &prefixedLines{log: l.Log, prefix: "land: " + candidate.name + ": "}, l.stageRoot(), environment, "go", arguments...)
				if err != nil {
					err = testFailure(output, err)
				}
				return laneRun{passed: passedTests(output)}, err
			}
			if candidate.hostOnly {
				return run()
			}
			return l.againAlone(ctx, candidate.name, run)
		})
		if err != nil {
			return err
		}
		var passed []string
		for _, candidate := range reached {
			passed = append(passed, entries[candidate.name]+" for "+byName[candidate.name].pulled)
		}
		detail := describeLanes(discovery, turnWait, passed, skipped)
		if len(l.deferredLanes) > 0 {
			detail += "; " + deferredRetestMarker + ": " + strings.Join(l.deferredLanes, ", ")
		}
		l.details["lanes"] = detail
		return nil
	})
}

// runLanes runs, by run, the lanes beside the device's at once and the device's one after another, and says how each
// passed lane ended. The first lane to fail refuses the landing, by the tests it failed, and cancels the others, which
// are not its cause: the web UI lane's failed test once cancelled the device lane, and the refusal named the device
// lane's cancellation (lane-cause/do).
func (l *landing) runLanes(ctx context.Context, beside, shared []lane, run func(context.Context, lane) (laneRun, error)) (map[string]string, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	entries := map[string]string{}
	var mu sync.Mutex
	each := func(candidate lane) {
		fmt.Fprintf(l.Log, "land: lane %s runs\n", candidate.name)
		began := time.Now()
		ran, err := run(ctx, candidate)
		wall := time.Since(began).Round(time.Millisecond)
		mu.Lock()
		defer mu.Unlock()
		if l.spent.LaneWalls == nil {
			l.spent.LaneWalls = map[string]time.Duration{}
		}
		l.spent.LaneWalls[candidate.name] = wall
		switch {
		case err == nil:
			entries[candidate.name] = describeLane(candidate.name, wall, ran)
			l.passed = append(l.passed, ran.passed...)
		case ctx.Err() != nil:
			fmt.Fprintf(l.Log, "land: lane %s cancelled after %s\n", candidate.name, wall)
		default:
			fmt.Fprintf(l.Log, "land: lane %s refused after %s\n", candidate.name, wall)
			cancel(fmt.Errorf("lane %s: %w", candidate.name, err))
		}
	}
	var group sync.WaitGroup
	for _, candidate := range beside {
		group.Go(func() { each(candidate) })
	}
	for _, candidate := range shared {
		if ctx.Err() != nil {
			break
		}
		each(candidate)
	}
	group.Wait()
	return entries, context.Cause(ctx)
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
// reached lanes took, the wait for the card's turn when a lane ran,
// each passed lane's entry, and the lanes the change did not reach.
func describeLanes(discovery, turnWait time.Duration, passed, skipped []string) string {
	entries := []string{"discovery " + discovery.String()}
	if len(passed) > 0 {
		entries = append(entries, "card wait "+turnWait.String())
	}
	entries = append(entries, passed...)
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
// imports without tests; a test file behind tags the lane does not build,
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
		readers = sync.OnceValues(func() (map[string][]string, error) { return documentReaders(repo) })
	}
	patterns := map[string][]string{}
	for _, candidate := range candidates {
		for _, pattern := range candidate.packages {
			// A lane package this checkout does not hold, as in a fixture
			// repository, reaches nothing; one it holds must load.
			base, _ := strings.CutSuffix(strings.TrimPrefix(pattern, "./"), "/...")
			if _, err := os.Stat(filepath.Join(repo, filepath.FromSlash(base))); err == nil {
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
	calls := map[string]map[string][]string{}
	for _, candidate := range candidates {
		if candidate.tests != "" {
			called, err := calledTests(repo, candidate, selections[candidate.tags], directories[candidate.tags])
			if err != nil {
				return nil, err
			}
			calls[candidate.name] = called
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
			if tests, err := candidate.cycle(nil).Tests(repo, pkg); err == nil && len(tests) == 0 {
				serving[candidate.name][pkg] = true
			}
		}
	}
	// readBy is what a changed data file beneath no package of a lane's closure reaches the lane by, with the lane's own
	// packages it enters: those that read it, as the checkout's document census finds them (documentReaders, taken once
	// and only when such a file changed), as a golden test reads fixtures/ (SQA-415). The census counts a test's reads,
	// which compile into its own package's test binary alone, so a reader enters only itself, as a test file does. The
	// work's own records, which change with every landing, reach none, as before; a census that cannot be taken reaches
	// the lane whole. A file the checkout no longer holds is in no census of it, so its readers are the packages whose Go
	// still names it, as the census finds a held document's: a deleted fixture had reached nothing, its reader's kept pass
	// staying current under -reached while the reader failed on the missing file (SQA-415).
	source := sync.OnceValues(func() (gosyntax.Snapshot, error) { return gosyntax.DiscoverGo(repo, "internal", "cmd") })
	readBy := func(name string, candidate lane) (by string, own []string) {
		if slices.Contains(repoanalysis.WorkRecords, name) {
			return "", nil
		}
		read, err := readers()
		named := read[name]
		if _, absent := os.Stat(filepath.Join(repo, filepath.FromSlash(name))); err == nil && errors.Is(absent, fs.ErrNotExist) {
			var snapshot gosyntax.Snapshot
			var census []repoanalysis.TrackedDocument
			if snapshot, err = source(); err == nil {
				if census, err = repoanalysis.TrackedDocumentCensus(snapshot, []string{name}); err == nil {
					named = census[0].Readers
				}
			}
		}
		if err != nil {
			return fmt.Sprintf("%s, whose readers are unknown (%v)", name, err), nil
		}
		for _, reader := range named {
			if candidate.owns(reader) {
				by = cmp.Or(by, name+" read by "+reader)
				own = append(own, reader)
			}
		}
		return by, own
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
	return func(candidate lane, paths []string) reach {
		selection, built := selections[candidate.tags], build(candidate)
		closure, owners := built.closure, built.owners
		// enters is what a changed path reaches the lane by, with the closure
		// directories it entered, whose lane packages take it in, and the
		// lane's own packages it entered alone; it reaches the lane whole when
		// it enters neither, and nothing when by is empty.
		enters := func(name string) (by string, entered, own []string) {
			if name == "go.mod" || name == "go.sum" || slices.ContainsFunc(candidate.prefixes, func(prefix string) bool { return strings.HasPrefix(name, prefix) }) {
				return name, nil, nil
			}
			// A test file compiles only into its own package's test binary,
			// so it reaches the lane only when that package is the lane's and
			// the lane's build compiles it; a deleted one no longer says
			// which builds did, so its package's lane is reached.
			if strings.HasSuffix(name, "_test.go") {
				_, absent := os.Stat(filepath.Join(repo, filepath.FromSlash(name)))
				if candidate.owns(path.Dir(name)) && (selection.Files[name] || errors.Is(absent, fs.ErrNotExist)) {
					return name, nil, []string{path.Dir(name)}
				}
				return "", nil, nil
			}
			// A data file nested under a closure package, testdata or an
			// embedded recipe, is that package's input; a Go file belongs to
			// its own package, so only data walks up, and data beneath no
			// closure package, as under fixtures/, enters the lane's packages
			// that read it.
			for parent := path.Dir(name); ; parent = path.Dir(parent) {
				if owner, held := closure[parent]; held {
					if owner == parent {
						return name, []string{parent}, nil
					}
					return name + " through " + owner, []string{parent}, nil
				}
				if strings.HasSuffix(name, ".go") {
					return "", nil, nil
				}
				if parent == "." {
					by, own := readBy(name, candidate)
					return by, nil, own
				}
			}
		}
		called, narrowed := calls[candidate.name], reach{}
		if candidate.find != nil {
			// A lane that runs only the packages a change enters names them: every package taking in the directory a path
			// entered, a package a path entered alone (a test file's own, a reader of data beneath no package), and all of
			// them for a path that reaches the lane whole.
			entered := map[string]bool{}
			for _, name := range paths {
				by, entering, own := enters(name)
				if by == "" {
					continue
				}
				for _, pkg := range own {
					entered["./"+pkg] = true
				}
				for _, directory := range entering {
					for _, owner := range owners[directory] {
						entered["./"+owner] = true
					}
				}
				if len(entering)+len(own) == 0 {
					for _, pattern := range candidate.packages {
						entered[pattern] = true
					}
				}
				narrowed.by = cmp.Or(narrowed.by, by)
			}
			if built := serving[candidate.name]; slices.ContainsFunc(slices.Collect(maps.Keys(entered)), func(pkg string) bool { return built[pkg] }) {
				for _, pattern := range candidate.packages {
					entered[pattern] = true
				}
			}
			narrowed.packages = slices.Sorted(maps.Keys(entered))
			return narrowed
		}
		for _, name := range paths {
			// A path that enters the lane's own packages alone runs the lane whole, as one that enters none does.
			by, entering, _ := enters(name)
			if by != "" && len(entering) == 0 {
				return reach{by: by}
			}
			for _, entered := range entering {
				switch owner := closure[entered]; {
				case called == nil || owner != candidate.tests || entered == owner:
					return reach{by: by}
				case len(called[entered]) > 0:
					narrowed.by = cmp.Or(narrowed.by, by)
					narrowed.tests = append(narrowed.tests, called[entered]...)
				}
			}
		}
		slices.Sort(narrowed.tests)
		narrowed.tests = slices.Compact(narrowed.tests)
		return narrowed
	}, nil
}

// documentReaders returns, for each document of the checkout at repo, the
// package directories that read it directly or through a structured data
// manifest (repoanalysis.DocumentReaders). A file the checkout no longer holds
// is in no census, and a directory that is no checkout, as a test's fixture
// module, tracks no document.
func documentReaders(repo string) (map[string][]string, error) {
	if _, err := os.Stat(filepath.Join(repo, ".git")); errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	census, err := repoanalysis.CheckoutDocuments(context.Background(), repo)
	if err != nil {
		return nil, err
	}
	return repoanalysis.DocumentReaders(census), nil
}

// calledTests lists, for each directory a test file of the lane's tests
// package takes in through its own imports, the lane's tests that file holds.
func calledTests(repo string, candidate lane, selection gosource.BuildSelection, directories map[string]string) (map[string][]string, error) {
	called := map[string][]string{}
	for _, file := range slices.Sorted(maps.Keys(selection.Files)) {
		if path.Dir(file) != candidate.tests || !strings.HasSuffix(file, "_test.go") || !selection.Files[file] {
			continue
		}
		parsed, err := parser.ParseFile(token.NewFileSet(), filepath.Join(repo, filepath.FromSlash(file)), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		var tests []string
		for _, declaration := range parsed.Decls {
			if function, ok := declaration.(*ast.FuncDecl); ok && function.Recv == nil && strings.HasPrefix(function.Name.Name, candidate.testPrefix) {
				tests = append(tests, function.Name.Name)
			}
		}
		taken := map[string]bool{}
		for _, spec := range parsed.Imports {
			imported, _ := strconv.Unquote(spec.Path.Value)
			for _, dependency := range append([]string{imported}, selection.Dependencies[imported]...) {
				if directory, held := directories[dependency]; held && len(tests) > 0 && !taken[directory] {
					taken[directory] = true
					called[directory] = append(called[directory], tests...)
				}
			}
		}
	}
	return called, nil
}

// owns reports whether one of the lane's package patterns, ./directory or
// ./directory/..., names the directory.
func (candidate lane) owns(directory string) bool {
	return slices.ContainsFunc(candidate.packages, func(pattern string) bool {
		base, recursive := strings.CutSuffix(strings.TrimPrefix(pattern, "./"), "/...")
		return directory == base || recursive && strings.HasPrefix(directory, base+"/")
	})
}
