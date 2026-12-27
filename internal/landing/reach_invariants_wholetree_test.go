//go:build wholetree

// The reach invariants run the lane discovery over the repository, so go test would count the tree among this
// package's inputs: built apart, they run in the landing's invariants stage, and the commit tool's other tests are
// reused until their own code changes (test-reuse).

package landing

import (
	"cmp"
	"context"
	"flag"
	"fmt"
	"go/ast"
	"go/token"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// The history the reach replay reads beyond the replayed rows (replayReach), asked for by hand: go test -tags wholetree
// -run TestReachInvariants ./internal/landing -args -reach-replay=200 -reach-records=<checkout whose lane records
// convert the tests saved to wall time>.
var (
	reachReplay  = flag.Int("reach-replay", 0, "replay the reach of the last n trunk commits that changed a file other than Go beneath internal/ or cmd/")
	reachRecords = flag.String("reach-records", "", "the checkout whose kept test results give the replay's walls; the replayed checkout's where empty")
)

// replayedChanges are changes whose reach the invariants replay, each of which must reach fewer tests than the rule
// before reached (fixture-reach: e7acfe89b added a pin beneath internal/dataset/testdata that dataset's tests alone
// read, and its entering internal/dataset reached 174 Web UI tests and invalidated 156 kept passes).
var replayedChanges = []string{"e7acfe89b"}

// The lane sets reach rows name, each written once. Every lane a set names
// must be in the gate's or the cycle's table, so a renamed or removed lane
// fails the table rather than silently emptying the rows that name its set.
var (
	// servingLanes build or run what serves a model: the page at the gate,
	// and in the cycle the served-model journeys.
	servingLanes = []string{"webui", "model-journey"}
	// kernelLanes run synthetic CUDA kernel and trainer suites, never plan or
	// gate tooling.
	kernelLanes = []string{"cuda"}
	// hostOnlyLanes drive a browser or host-only model suites and never the device.
	hostOnlyLanes = []string{"webui", "models-host"}
)

// The parallel whole-tree checks inspect the same read-only checkout.
// Only this test binary shares the discovery. Fixture trees keep their own.
var invariantLanes = sync.OnceValues(func() ([]lane, error) {
	root, err := filepath.Abs("../..")
	if err != nil {
		return nil, err
	}
	return lanesOf(context.Background(), root)
})

// InvariantCycles returns the re-test view of the whole-tree checks' lanes.
func InvariantCycles(t *testing.T) []CycleLane {
	t.Helper()
	return retestCycles(testcheck.Must(invariantLanes())(t))
}

// TestReachInvariants pins the boundaries between a changed path and the
// lanes it must never reach, and between a moved suite and the cycle lane
// that runs it, one row per invariant, all selected by one discovery over
// each real lane table, the way the lanes stage and validate -run select
// them. A row states what must never come back, a set of lanes the path
// stays out of, never the lanes it reaches today, so a lane it may
// legitimately reach later is no failure. A production row also holds every
// lane the path does reach to compiling it into that lane's production
// closure in the lane's build context, the code its tests build and run: a
// test import alone would make every such edit pay for a lane that never
// runs it, and the cure is moving the fixture that needs the import out of
// the lane or importing the smaller owner it uses. A row naming a cycle lane
// holds a suite moved off the gate: an edit to it must reach that lane, or
// the cycle would never run what the gate gave up. No gate lane builds with
// the cycle's tags, so a landing compiles none of the tests behind them.
//
// To pin a new boundary, add a row, never a test function: a representative
// path that exists, the named set it must not reach (add a set beside the
// others when none fits), whether only production code may carry it into a
// lane, the cycle lane that runs it when it is a moved suite, and the
// reason in one line.
func TestReachInvariants(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	// The document census and lane builds read the same checkout independently.
	// readers keeps both the census and its error for the assertions below.
	readers := checkoutCensus(repo)
	var censusWork sync.WaitGroup
	censusWork.Go(func() { readers() })
	defer censusWork.Wait()

	// A saved comparison alone can never qualify a changed renderer.
	archives := map[string]bool{}
	for _, pair := range stillDraws {
		for _, name := range pair.replays {
			archives[name] = true
		}
	}
	files := testcheck.Must(filepath.Glob(filepath.Join(repo, "cmd/*/*_test.go")))(t)
	for _, path := range files {
		src := string(testcheck.Must(os.ReadFile(path))(t))
		if !strings.Contains(src, "replayRoots") && !strings.Contains(src, "packed-http") && !strings.Contains(src, "packed-server") {
			continue
		}
		pkg := "overgo/cmd/" + filepath.Base(filepath.Dir(path))
		f := testcheck.Must((treeAt{root: filepath.Dir(path)}).syntax(filepath.Base(path)))(t)
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || !strings.HasPrefix(fn.Name.Name, "Test") || archives[pkg+" "+fn.Name.Name] || pkg == "overgo/cmd/evaluate" && fn.Name.Name == "TestStillServerSupport" {
				continue
			}
			var replay, experiment, packed bool
			for node := range ast.Preorder(fn) {
				switch n := node.(type) {
				case *ast.Ident:
					replay = replay || n.Name == "replayRoots"
					experiment = experiment || n.Name == "RoleExperiments"
				case *ast.BasicLit:
					packed = packed || n.Value == `"packed-http"` || n.Value == `"packed-server"`
				}
			}
			if replay || experiment && packed {
				t.Errorf("%s %s has no matching live draw", pkg, fn.Name)
			}
		}
	}
	// The lanes as a landing finds them in this checkout: the cuda lane reads its packages from the tree, so the table
	// alone holds none of them and no row would hold an edit off it. The gate's are those it runs, the cycle's those the
	// re-test runs.
	everyLane := testcheck.Must(invariantLanes())(t)
	lookup := testcheck.Must(discoverBuilds(repo, everyLane...))(t)
	gates := slices.DeleteFunc(slices.Clone(everyLane), func(candidate lane) bool { return !candidate.gateOnly })
	cycles := slices.DeleteFunc(slices.Clone(everyLane), func(candidate lane) bool { return candidate.gateOnly })
	for _, name := range slices.Concat(servingLanes, kernelLanes, hostOnlyLanes) {
		if !slices.ContainsFunc(everyLane, func(candidate lane) bool { return candidate.name == name }) {
			t.Fatalf("no lane is named %s; the rows naming its set would hold nothing", name)
		}
	}
	var gateLanes []string
	for _, candidate := range gates {
		gateLanes = append(gateLanes, candidate.name)
	}
	allLanes := slices.Clone(gateLanes)
	for _, candidate := range cycles {
		allLanes = append(allLanes, candidate.name)
	}
	type boundary struct {
		path         string
		mustNotReach []string
		production   bool
		cycle        string
		reason       string
	}
	rows := []boundary{
		{"README.md", servingLanes, false, "", "Git status and upstream model inventories never open the checkout README"},
		{".github/protection.json", allLanes, false, "", "the Git status classifier never opens the branch protection policy"},
		{"docs/sqa.md", servingLanes, false, "", "tests that read skill.md do not link its review process into serving code"},
		{"SBOM.cdx.json", allLanes, false, "", "a package glob over training data never reads the checkout's software bill of materials"},
		{"compatibility.json", slices.Concat(servingLanes, kernelLanes), false, "models", "model checks read compatibility claims, but dataset globs never involve the browser, CUDA kernels or served journeys"},
		{"skill.md", gateLanes, false, "", "skill.md is read only by governance and landing checks; editing it runs no device, browser, CUDA or model lane"},
		{"internal/plan/plan.go", kernelLanes, true, "", "the plan is the loop's work list; editing it runs no kernel or synthetic CUDA lane"},
		{"internal/landing/landing.go", kernelLanes, true, "", "the gate chooses the lanes; no kernel or synthetic CUDA lane runs the gate"},
		{"internal/loop/improve.go", kernelLanes, true, "", "the loop's measurement cycle files rows; no kernel or synthetic CUDA lane runs it"},
		{"internal/scorecard/scorecard.go", kernelLanes, true, "", "the scorecard reads recorded evidence; it measures nothing on the device"},
		{"internal/devicegrad/windowed_attention_backward_cuda.go", servingLanes, false, "", "devicegrad holds kernels only trainers call, and no serving package links a trainer"},
		{"internal/densecausaltrain/train_resident_cuda.go", servingLanes, false, "", "the device dense-causal trainer is imported only by the commands that train"},
		{"internal/scratchtrain/resident_cuda.go", servingLanes, false, "", "the device scratch trainer is imported only by trainers, never by the model builder the server links"},
		{"internal/e4btrain/model.go", servingLanes, false, "", "E4B training is a trainer; serving E4B never links it"},
		{"internal/devicemath/cuda_scope_gpu.go", servingLanes, false, "", "no serving path calls devicemath; the served-model lanes link only host training"},
		{"cmd/server/main.go", kernelLanes, false, "model-journey", "the served-model journeys build the server command and serve real models"},
		{"docs/verification/exact-pins/executor.json", servingLanes, false, "cuda", "executor tests read their own pins"},
		{"docs/verification/exact-pins/adaptiveparity.json", slices.Concat(servingLanes, kernelLanes), false, "models", "LiveEdit reads its own pins without running other users of the recorder"},
		{"fixtures/rae/raw/decoder_latent.f32le", servingLanes, false, "models", "a manifest-named golden tensor reaches only the models lane that tests its manifest, never a serving lane via a bare word (SQA-544, SQA-549)"},
	}
	for _, document := range testcheck.Must(readers())(t).documents {
		switch {
		case strings.HasPrefix(document.Path, "assets/"):
			rows = append(rows, boundary{document.Path, servingLanes, false, "", "README examples do not become serving inputs through a test-only reader"})
		case strings.HasPrefix(document.Path, "cmd/") && strings.Contains(document.Path, "/testdata/"):
			rows = append(rows, boundary{document.Path, servingLanes, false, "", "selecting a command package never reads its testdata"})
		}
	}
	pins, known := readers.known("docs/verification/exact-pins/adaptiveparity.json")
	if !known || !slices.Equal(pins.TestDeclarations["internal/adaptiveparity"], []string{"TestServedEditMatchesTheModelsOwnEdit"}) {
		t.Errorf("LiveEdit pin readers = %v, want its edit test", pins.TestDeclarations)
	}
	for _, unrelated := range []string{"internal/mediatest", "internal/workflowclock/record", "internal/cuda/executor", "internal/hybridtrain", "internal/inference", "internal/latentimage", "internal/latentvideo", "internal/sensenovarecipe"} {
		if slices.Contains(pins.Production, unrelated) || slices.Contains(pins.Tests, unrelated) {
			t.Errorf("LiveEdit pin reached %s, including unrelated pixel or Wan clock users", unrelated)
		}
	}
	// A Go package selected for identity calculation contributes its compiled
	// and embedded files. Its model tests alone load these reference traces.
	// Counting the directory as a production read also expires Wan's pass
	// through inferencesurface.Execution on every new text reference.
	for _, name := range []string{"internal/inference/testdata/qwen4_rows.json.gz", "internal/inference/testdata/qwen4_parent_paths.json.gz"} {
		reach, known := readers.known(name)
		if !known || !slices.Contains(reach.Tests, "internal/inference") || slices.Contains(reach.Production, "internal/inferencesurface") || slices.Contains(reach.Production, "internal/repoanalysis") {
			t.Errorf("%s must reach its inference test without invalidating execution identities, got production %v, tests %v", name, reach.Production, reach.Tests)
		}
	}
	// The speech recorder compares its entire source tree against Git.
	// A suite selector and the roots recognized in prose read no such tree.
	dataset, known := readers.known("internal/dataset/testdata/ami_source_decode_expectations.json")
	if !known || !slices.Contains(dataset.Production, "cmd/speech-capture") || slices.Contains(dataset.Production, "internal/repoanalysis") {
		t.Errorf("unexpected dataset fixture readers: %v", dataset.Production)
	}
	provenReadersComplete(t, repo, readers)
	reaches := func(candidate lane, paths []string) reach { return lookup(readers, candidate, paths) }
	// The -test listing includes dependencies imported only by test files.
	// An independent production build keeps that distinction observable.
	productions := map[string]gosource.BuildSelection{}
	for _, row := range rows {
		if _, err := os.Stat(filepath.Join(repo, filepath.FromSlash(row.path))); err != nil {
			t.Errorf("row %s holds nothing; point it at a path that still carries the boundary: %v", row.path, err)
			continue
		}
		if moved := slices.IndexFunc(cycles, func(candidate lane) bool { return candidate.name == row.cycle }); row.cycle != "" && (moved < 0 || reaches(cycles[moved], []string{row.path}).by == "") {
			t.Errorf("an edit to %s reaches no cycle lane %s, so the cycle never runs what the gate gave up: %s", row.path, row.cycle, row.reason)
		}
		for _, candidate := range everyLane {
			switch {
			case reaches(candidate, []string{row.path}).by == "":
			case slices.Contains(row.mustNotReach, candidate.name):
				t.Errorf("an edit to %s reaches lane %s: %s", row.path, candidate.name, row.reason)
			case row.production:
				production, listed := productions[candidate.name]
				if !listed {
					production = testcheck.Must(gosource.HostBuildClosure(repo, append([]string{"-tags", candidate.tags}, candidate.packages...)...))(t)
					productions[candidate.name] = production
				}
				if !production.Files[row.path] {
					t.Errorf("an edit to %s reaches lane %s only through a test import; move the fixture that needs it out of the lane or import the smaller owner it uses", row.path, candidate.name)
				}
			}
		}
	}
	replayReach(t, repo, readers, everyLane, lookup)
	if *selectionReplay > 0 {
		replaySelection(t, repo, readers, everyLane, reaches)
	}
	if *retainedReplay > 0 {
		replayRetained(t, repo)
	}
}

// provenReadersComplete holds every document whose readers the census proves (census.proven), the ones a change
// reaches no further than, to a reader set that misses none: every package go list reports embedding it, under no tags
// and under every tag the tree is checked with, and every package whose literals outside comparisons spell its path from the
// package's directory or from the root, or its file name from a directory above it, is among them.
func provenReadersComplete(t *testing.T, repo string, readers census) {
	t.Helper()
	taken := testcheck.Must(readers())(t)
	module := gomodule.Declared(repo)
	required := map[string]map[string]bool{}
	need := func(document, pkg string) {
		if _, proven := readers.proven(document); proven {
			if required[document] == nil {
				required[document] = map[string]bool{}
			}
			required[document][pkg] = true
		}
	}
	for _, tags := range []string{"", checkedTags} {
		for _, pkg := range testcheck.Must(gosource.ListGraph(t.Context(), repo, false, "-tags", tags, "./..."))(t) {
			directory := strings.TrimPrefix(strings.TrimPrefix(pkg.ImportPath, module), "/")
			for _, embedded := range slices.Concat(pkg.EmbedFiles, pkg.TestEmbedFiles, pkg.XTestEmbedFiles) {
				need(path.Join(directory, embedded), directory)
			}
		}
	}
	byBase := map[string][]string{}
	for _, document := range taken.documents {
		byBase[path.Base(document.Path)] = append(byBase[path.Base(document.Path)], document.Path)
	}
	snapshot := testcheck.Must(taken.source())(t)
	for _, file := range snapshot.Files {
		syntax := testcheck.Must(file.Syntax())(t)
		pkg := path.Dir(file.Path)
		ast.PreorderStack(syntax, nil, func(node ast.Node, stack []ast.Node) bool {
			var spelled string
			switch typed := node.(type) {
			case *ast.ImportSpec:
				return false
			case *ast.BasicLit:
				if op, ok := stack[len(stack)-1].(*ast.BinaryExpr); ok && (op.Op == token.EQL || op.Op == token.NEQ) {
					return false
				}
				spelled, _ = strconv.Unquote(typed.Value)
			}
			if spelled == "" {
				return true
			}
			for _, document := range byBase[path.Base(spelled)] {
				if document == path.Join(pkg, spelled) || document == path.Clean(spelled) || spelled == path.Base(document) && strings.HasPrefix(document, pkg+"/") {
					need(document, pkg)
				}
			}
			return true
		})
	}
	narrowed := 0
	for _, document := range taken.documents {
		reach, proven := readers.proven(document.Path)
		if !proven {
			continue
		}
		narrowed++
		for _, pkg := range slices.Sorted(maps.Keys(required[document.Path])) {
			if !slices.Contains(reach.Production, pkg) && !slices.Contains(reach.Tests, pkg) {
				t.Errorf("%s reaches %v and %v, and misses %s, which embeds or names it", document.Path, reach.Production, reach.Tests, pkg)
			}
		}
	}
	t.Logf("%d of %d documents reach their proven readers alone", narrowed, len(taken.documents))
}

// replayReach replays the reach of real changes under the rule over documents whose readers the census proves
// (census.proven) and under the rule before it, which proved none, each by the checkout's lanes and their tests: each
// replayed change (replayedChanges) must reach fewer tests than it did; asked for (reachReplay), the last trunk commits
// that changed a file other than Go beneath internal/ or cmd/ are replayed too, and the tests, packages and walls
// reached each way are logged, each distinct test once however many changes reach it, and summed over the changes.
func replayReach(t *testing.T, repo string, readers census, lanes []lane, lookup func(census, lane, []string) reach) {
	t.Helper()
	var commits []string
	for _, commit := range replayedChanges {
		commits = append(commits, strings.TrimSpace(string(testcheck.Must(gitauthority.Query(t.Context(), repo, "rev-parse", commit))(t))))
	}
	replayed := slices.Clone(commits)
	if *reachReplay > 0 {
		listed := testcheck.Must(gitauthority.Query(t.Context(), repo, "log", "--first-parent", fmt.Sprintf("-%d", *reachReplay), "--format=%H", "HEAD"))(t)
		commits = append(commits, strings.Fields(string(listed))...)
	}
	changed := map[string][]string{}
	for _, commit := range commits {
		listed := testcheck.Must(gitauthority.Query(t.Context(), repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--no-renames", "-m", "--first-parent", commit))(t)
		paths := strings.Fields(string(listed))
		data := slices.ContainsFunc(paths, func(name string) bool {
			return !strings.HasSuffix(name, ".go") && (strings.HasPrefix(name, "internal/") || strings.HasPrefix(name, "cmd/"))
		})
		if !data && !slices.Contains(replayed, commit) {
			continue
		}
		changed[commit] = paths
	}
	// before is the rule before the census read any reader: a census that measures no document, so a changed data file
	// entered the package it lies beneath, and one beneath no package no reader the census names (an unproven reader
	// set no longer stands for it: census.known enters what may read such a file).
	before := census(func() (*documentCensus, error) { return &documentCensus{root: repo}, nil })
	tests := map[[2]string][]string{}
	laneTests := func(candidate lane, pkg string) []string {
		at := [2]string{candidate.name, pkg}
		if _, held := tests[at]; !held {
			tests[at] = testcheck.Must(candidate.cycle(nil).Tests(repo, pkg))(t)
		}
		return tests[at]
	}
	// reached are the tests, as lane, package and name, the reach of paths runs in every lane.
	// A positive limit asks only for a lower bound on the old count.
	reached := func(policy census, paths []string, limit int) map[[3]string]bool {
		found := map[[3]string]bool{}
		for _, candidate := range lanes {
			got := lookup(policy, candidate, paths)
			if got.by == "" {
				continue
			}
			packages := got.packages
			if len(packages) == 0 {
				packages = candidate.packages
			}
			for _, pkg := range packages {
				for _, test := range laneTests(candidate, pkg) {
					found[[3]string{candidate.name, pkg, test}] = true
					if limit > 0 && len(found) >= limit {
						return found
					}
				}
			}
		}
		return found
	}
	// Count every selected test. One more distinct test under the old rule
	// proves strict reduction without assuming any package is nonempty.
	if *reachReplay == 0 {
		for _, commit := range replayed {
			is := len(reached(readers, changed[commit], 0))
			was := len(reached(before, changed[commit], is+1))
			if was <= is {
				t.Errorf("replay %s reaches %d tests, and the rule before reached %d", commit, is, was)
			}
		}
		return
	}
	records := cmp.Or(*reachRecords, repo)
	results := testcheck.Must(plan.ReadTestResults(trunkAt(t, records)))(t)
	module := gomodule.Declared(repo)
	// byLane is how many of found each lane runs, before and after, in the lanes' order.
	byLane := func(was, is map[[3]string]bool) string {
		var entries []string
		for _, candidate := range lanes {
			count := func(found map[[3]string]bool) int {
				return len(slices.Collect(func(yield func([3]string) bool) {
					for test := range found {
						if test[0] == candidate.name && !yield(test) {
							return
						}
					}
				}))
			}
			if before, after := count(was), count(is); before+after > 0 {
				entries = append(entries, fmt.Sprintf("%s %d->%d", candidate.name, before, after))
			}
		}
		return strings.Join(entries, ", ")
	}
	measure := func(found map[[3]string]bool) (packages, kept int, wall time.Duration) {
		distinct := map[[2]string]bool{}
		for test := range found {
			distinct[[2]string{test[0], test[1]}] = true
			result, held := results[plan.PassedTest(module+"/"+strings.TrimPrefix(test[1], "./"), test[2])]
			if held && !result.Failed && !result.Yielded {
				kept++
				wall += result.Wall
			}
		}
		return len(distinct), kept, wall
	}
	allBefore, allAfter := map[[3]string]bool{}, map[[3]string]bool{}
	// runs are the tests each change ran, summed over the changes, before and after, with their walls: a test two
	// changes reach runs for each.
	var runsBefore, runsAfter int
	var wallBefore, wallAfter time.Duration
	for _, commit := range slices.Sorted(maps.Keys(changed)) {
		was, is := reached(before, changed[commit], 0), reached(readers, changed[commit], 0)
		maps.Copy(allBefore, was)
		maps.Copy(allAfter, is)
		_, _, wasWall := measure(was)
		_, _, isWall := measure(is)
		runsBefore, runsAfter, wallBefore, wallAfter = runsBefore+len(was), runsAfter+len(is), wallBefore+wasWall, wallAfter+isWall
		if len(was) != len(is) {
			t.Logf("history %.9s: %d -> %d tests (%s -> %s); by lane %s", commit, len(was), len(is), wasWall, isWall, byLane(was, is))
		}
		if !slices.Contains(replayed, commit) {
			continue
		}
		wasPackages, wasKept, wasWall := measure(was)
		isPackages, isKept, isWall := measure(is)
		t.Logf("replay %s: before %d tests in %d packages, %d kept passes (%s); after %d tests in %d packages, %d kept passes (%s); by lane %s",
			commit, len(was), wasPackages, wasKept, wasWall, len(is), isPackages, isKept, isWall, byLane(was, is))
		if len(is) >= len(was) {
			t.Errorf("replay %s reaches %d tests, and the rule before reached %d: a change to a proven fixture saves nothing", commit, len(is), len(was))
		}
	}
	wasPackages, wasKept, wasWall := measure(allBefore)
	isPackages, isKept, isWall := measure(allAfter)
	t.Logf("history %d commits, %d changing data: distinct before %d tests in %d packages, %d kept passes (%s); after %d tests in %d packages, %d kept passes (%s); by lane %s; summed over changes %d -> %d test runs (%s -> %s)",
		*reachReplay, len(changed), len(allBefore), wasPackages, wasKept, wasWall, len(allAfter), isPackages, isKept, isWall, byLane(allBefore, allAfter),
		runsBefore, runsAfter, wallBefore, wallAfter)
}

// TestCommandModesReachOnlyTheirCallers uses the command's actual Go counters.
// Each request stops at a known validation error, before opening a model.
// Replay edits in a private repository so no live result or source changes.
func TestCommandModesReachOnlyTheirCallers(t *testing.T) {
	t.Parallel()
	checkout := testcheck.RepoRoot(t)
	for _, request := range []struct {
		command            string
		args               []string
		refusal            string
		unrelated, reached []string
	}{
		{"evaluate", []string{"-alignment-manifest", "missing-alignment.json"}, "missing-alignment.json",
			[]string{"with -build-panel: write one private generation", "evaluate: -fit-out requires -build-panel",
				"curation.BuildPanel", "trainingworkflow.ExportReplay"},
			[]string{".Parse(", "evaluateAlignmentManifest", "evaluate: select one speech analysis manifest"}},
		{"recipe", []string{"measure", "-task", "unknown", "unavailable"}, "has no registered runtime",
			[]string{"activation reason recorded in the decision event", "activate requires -reason"},
			[]string{"exactly one model reference is required"}},
	} {
		t.Run(request.command, func(t *testing.T) {
			t.Parallel()
			base := t.TempDir()
			testcheck.NoError(t, os.Mkdir(dataroot.ForBase(base).Store, 0700))
			var binaries gosource.Binaries
			t.Cleanup(func() { testcheck.NoError(t, binaries.Remove()) })
			pkg := "cmd/" + request.command
			binary := testcheck.Must(binaries.Binary(t.Context(), checkout, nil, "-cover", "-coverpkg=overgo/"+pkg, "./"+pkg))(t)
			folder := t.TempDir()
			output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
				Path: binary, Args: request.args, Dir: t.TempDir(),
				Env: append(dataroot.EnvWith(os.Environ(), base), "GOCOVERDIR="+folder),
			})
			if err == nil || !strings.Contains(string(output), request.refusal) {
				t.Fatalf("request did not reach its intended validation: %v %s", err, output)
			}
			read := testcheck.Must(plan.CommandReach(checkout, "overgo", folder))(t)
			root, file := t.TempDir(), pkg+"/main.go"
			source := string(testcheck.Must(os.ReadFile(filepath.Join(checkout, file)))(t))
			testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
			testcheck.WriteTextFile(t, root, file, source)
			git := fixtureGit(t, root)
			git("init", "-q")
			git("add", ".")
			git("commit", "-qm", "request")
			read.Commit = git("rev-parse", "HEAD")
			trunk := trunkAt(t, root)
			testcheck.NoError(t, plan.RecordCellReach(trunk, pkg, read))
			reach := testcheck.Must(plan.CellReach(trunk))(t)[pkg][0]
			for _, edit := range slices.Concat(request.unrelated, request.reached) {
				if strings.Count(source, edit) != 1 {
					t.Fatalf("need one edit at %q", edit)
				}
				testcheck.WriteTextFile(t, root, file, strings.Replace(source, edit, "Changed"+edit, 1))
				holds, built, err := ExecutionHolds(t.Context(), root)("", read.Commit, reach)
				if err != nil || len(built) != 0 || holds != slices.Contains(request.unrelated, edit) {
					t.Errorf("%s across an edit to %q: holds=%v, build=%v, error=%v", request.args, edit, holds, built, err)
				}
			}
		})
	}
}

// TestDiffusionCreditSurvivesALatentGeneratorEdit measures the real catalog in a
// fresh process. A private generator field reaches the latent director through
// its type alias. It must not reach a diffusion-only request.
func TestDiffusionCreditSurvivesALatentGeneratorEdit(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(filepath.Abs("../.."))(t)
	const pkg = "./internal/mediacapability"
	const name = "TestCatalogSelectsDiffusionWithoutOtherModels"
	ran, err := RunLaneTest(t.Context(), LaneTest{
		Root: root, Module: "overgo", Scratch: t.TempDir(),
		Lane:    CycleLane{Name: "catalog", Command: []string{"test", "-json", "-count=1"}},
		Package: pkg, Test: name,
	})
	if err != nil || ran.ReachErr != nil || ran.Reach.Spawns || len(ran.Reach.Functions) == 0 {
		t.Fatal("catalog reach was not measured", err, ran.ReachErr)
	}
	const media = "internal/mediacapability/"
	if !slices.Contains(ran.Reach.Functions, media+"image_cuda.go diffusionImageExecutor") {
		t.Error("diffusion request did not reach its own executor")
	}
	const picture = media + "image_cuda.go pictureSessions"
	for _, f := range []string{
		"image_cuda.go pictureSessions", "image_cuda.go routedImageExecutor", "image_cuda.go oscillatorImageExecutor", "image_source.go raeImage",
		"video_cuda.go wanSessions", "video_cuda.go studentSessions", "video_cuda.go editSessions", "video_cuda.go oscillatorVideoExecutor",
		"video_cuda.go deviceReconstruction", "video_source.go representationReconstruction",
		"capabilities.go defaultSpeechExecutor", "capabilities.go thoughtBankExecutor", "capabilities.go forecastExecutor",
		"capabilities.go tabularExecutor", "capabilities.go seq2seqExecutor", "capabilities.go embeddingExecutor",
		"capabilities.go activityExecutor", "capabilities.go transcriptionExecutor",
	} {
		if slices.Contains(ran.Reach.Functions, media+f) {
			t.Errorf("diffusion reached %s", f)
		}
	}
	// A real change to an unexported field exercises the same name closure
	// used for both lane passes and cells, with a positive control for the alias.
	fixture := t.TempDir()
	git := fixtureGit(t, fixture)
	git("init", "-q")
	const generator = "internal/latentimage/runtime_cuda.go"
	files := map[string]string{}
	for _, file := range []string{"go.mod", generator, media + "image_cuda.go", media + "image_cuda_test.go", media + "capabilities.go"} {
		files[file] = string(testcheck.Must(os.ReadFile(filepath.Join(root, file)))(t))
	}
	writeModule(t, fixture, files)
	git("add", "-A")
	git("commit", "-q", "-m", "generator")
	base := git("rev-parse", "HEAD")
	const declaration = "type Generator struct {"
	testcheck.WriteTextFile(t, fixture, generator, strings.Replace(files[generator], declaration, declaration+"\n\tprivateField int", 1))
	changed := testcheck.Must(changesSince(newTreeAt(t.Context(), fixture, ""), base))(t)
	if !changed.functions[picture] {
		t.Fatal("generator field did not reach its sessions")
	}
	home := trunkAt(t, fixture)
	ran.Reach.Commit = base
	key := plan.PassedTest("overgo/internal/mediacapability", name)
	testcheck.NoError(t, plan.RecordTestReaches(home, map[string]plan.ExecutedReach{key: ran.Reach}))
	kept := testcheck.Must(plan.ReadTestReach(home))(t)[key]
	if len(kept.Executed) == 0 {
		t.Fatal("diffusion pass was not recorded")
	}
	if !reachStillHolds(kept, pkg, changed) {
		for f := range kept.Functions() {
			if changed.functions[f] {
				t.Log("affected:", f)
			}
		}
		t.Fatal("generator edit invalidated the recorded diffusion pass")
	}
}
