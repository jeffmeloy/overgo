package landing

import (
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// fixtureGit runs git in the fixture repository at root as a fixed author, saying its output trimmed, and fails t on
// an error.
func fixtureGit(t *testing.T, root string) func(arguments ...string) string {
	return func(arguments ...string) string {
		t.Helper()
		out, err := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, arguments...)...).CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", arguments, err, out)
		}
		return strings.TrimSpace(string(out))
	}
}

const (
	profileSource   = "internal/cuda/device/profile.go"
	workerSource    = "internal/cuda/device/worker.go"
	graphSource     = "internal/cuda/executor/executor.go"
	launchSource    = "internal/cuda/executor/fallback.go"
	rewritesSource  = "internal/cuda/executor/fusion_rewrites.go"
	spatialSource   = "internal/cuda/executor/convolution.go"
	attentionSource = "internal/cuda/executor/launch_attention_layout.go"
)

func executorSources(t *testing.T, paths ...string) (string, map[string]string) {
	t.Helper()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	files := map[string]string{"go.mod": "module overgo\n\ngo 1.26\n"}
	for _, file := range paths {
		files[file] = string(testcheck.Must(os.ReadFile(filepath.Join("../..", file)))(t))
	}
	writeModule(t, root, files)
	git("add", "-A")
	git("commit", "-qm", "base")
	return root, files
}

func TestFusionStorageIsIndependent(t *testing.T) {
	t.Parallel()
	const declaration = "type bf16AttentionFusion struct {"
	root, files := executorSources(t, graphSource, rewritesSource, spatialSource, attentionSource)
	testcheck.WriteTextFile(t, root, rewritesSource, replaceOnce(t, files[rewritesSource], declaration, declaration+"\n\textraWindow uint32"))
	changed := testcheck.Must(changesSince(newTreeAt(t.Context(), root, ""), "HEAD"))(t)
	for _, function := range []string{rewritesSource + " applyBF16AttentionRewrite", attentionSource + " launchBF16Attention"} {
		if !changed.functions[function] {
			t.Errorf("attention field missed %s", function)
		}
	}
	for _, function := range []string{
		spatialSource + " applySpatialSiLURewrite", graphSource + " compileGraph", graphSource + " launchCompiledFusion",
		attentionSource + " CompiledGraph.bindAttention", rewritesSource + " applyWeightedRMSRewrite",
	} {
		if changed.functions[function] {
			t.Errorf("attention field invalidated %s", function)
		}
	}
}

// A new timing field must reach the recorder, without invalidating ordinary
// launches. Exercise the real declarations and the same reader used by lanes.
func TestLaunchProfileReach(t *testing.T) {
	t.Parallel()
	root, files := executorSources(t, profileSource, workerSource, graphSource, launchSource)
	const declaration = "type LaunchProfile struct {"
	testcheck.WriteTextFile(t, root, profileSource, strings.Replace(files[profileSource], declaration, declaration+"\n\textraInterval int64", 1))
	changed := testcheck.Must(changesSince(newTreeAt(t.Context(), root, ""), "HEAD"))(t)
	for _, function := range []string{profileSource + " LaunchProfile.Resolve", profileSource + " LaunchProfile.finish"} {
		if !changed.functions[function] {
			t.Errorf("a change in timing storage missed %s", function)
		}
	}
	for _, function := range []string{workerSource + " New", graphSource + " Executor.runCompiled", launchSource + " launchGridSharedABI"} {
		if changed.functions[function] {
			t.Errorf("a change in timing storage reached %s", function)
		}
	}
	// Actual workerSource layout changes still reach all three users.
	const state = "type State struct {"
	testcheck.WriteTextFile(t, root, workerSource, strings.Replace(files[workerSource], state, state+"\n\tExtraStream uintptr", 1))
	changed = testcheck.Must(changesSince(newTreeAt(t.Context(), root, ""), "HEAD"))(t)
	for _, function := range []string{workerSource + " New", graphSource + " Executor.runCompiled", launchSource + " launchGridSharedABI"} {
		if !changed.functions[function] {
			t.Errorf("a change in worker storage missed %s", function)
		}
	}
}

func TestPrivateHandleReach(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	const library = `package engine
const slots = 2
type Table [slots]int
type Storage struct { table Table }
type Engine struct { state Storage }
func (e *Engine) Run() {}
`
	writeModule(t, root, map[string]string{
		"go.mod":           "module fixture\n\ngo 1.26\n",
		"engine/device.go": library,
		"app/app.go": `package app
import (
	gpu "fixture/engine"
	"fmt"
	r "reflect"
	"unsafe"
)
type Server struct { device *gpu.Engine }
type Inline struct { state [2]gpu.Engine }
type Embedded struct { *gpu.Engine }
type Public struct { Device *gpu.Engine }
type Unknown struct { device any }
func Web(*Server) {}
func NewFeeds(device *gpu.Engine) *Server { return &Server{device: device} }
func Close(e *gpu.Engine) { if e != nil { e.Run() } }
func (s *Server) close(e *gpu.Engine) { if s != nil { e.Run() } }
func Forward(e *gpu.Engine) *gpu.Engine { return e }
func Unused(*gpu.Engine) {}
func Value(Inline) {}
func Promoted(Embedded) {}
func Exported(Public) {}
func Direct(gpu.Engine) {}
func Make() *gpu.Engine { return &gpu.Engine{} }
func Copy(e *gpu.Engine) { _ = *e }
func Print(e *gpu.Engine) { fmt.Print(e) }
func Inspect(e *gpu.Engine) { _ = r.TypeOf(e) }
func Pointer(e *gpu.Engine) { _ = unsafe.Pointer(e) }
func Escape(e *gpu.Engine, use func(any)) { use(e) }
func Store(e *gpu.Engine) *Unknown { return &Unknown{device: e} }
func Named() (e *gpu.Engine) { fmt.Print(e); return }
func Box(e *gpu.Engine) any { return e }
func Alias(e *gpu.Engine) { a := e; _ = *a }
`,
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	home := trunkAt(t, root)
	const run = "engine/device.go Engine.Run"
	cpu := []string{"app/app.go Web", "app/app.go NewFeeds", "app/app.go Close", "app/app.go Server.close"}
	testcheck.NoError(t, plan.RecordTestReaches(home, map[string]plan.ExecutedReach{
		"web": {Commit: base, Functions: cpu},
		"gpu": {Commit: base, Functions: append(cpu, run)},
	}))
	kept := testcheck.Must(plan.ReadTestReach(home))(t)
	for _, public := range []bool{false, true} {
		after := strings.Replace(library, "slots = 2", "slots = 3", 1)
		if public {
			after = strings.Replace(after, "state Storage", "State Storage", 1)
		}
		testcheck.WriteTextFile(t, root, "engine/device.go", after)
		changed := testcheck.Must(changesSince(newTreeAt(t.Context(), root, ""), base))(t)
		if reachStillHolds(kept["web"], "app", changed) == public || reachStillHolds(kept["gpu"], "app", changed) {
			t.Errorf("public change %t, wrong CPU or GPU reach in %v", public, changed.functions)
		}
		for _, name := range append(cpu, "app/app.go Forward", "app/app.go Unused") {
			if changed.functions[name] != public {
				t.Errorf("public change %t, unexpected reach for %s", public, name)
			}
		}
		for _, name := range []string{"Value", "Promoted", "Exported", "Direct", "Make", "Copy", "Print", "Inspect", "Pointer", "Escape", "Store", "Named", "Box", "Alias"} {
			if !changed.functions["app/app.go "+name] {
				t.Errorf("public change %t missed %s", public, name)
			}
		}
	}
}

// The fixture of TestWhatAChangeReruns: package work, whose code reads the constant consts.Limit, holds cuda tests
// judged by what they executed (TestOne ran Do), by their lane's package reach (TestTwo, whose record of what it ran
// names nothing, as a run cut short left one; TestSpawns and TestParent, which start processes, TestParent its own
// binary for TestChildStage by name) and
// model tests (TestFirst ran First, TestSecond and TestOtherData ran Second, TestSecond reading consts.Limit through the
// helper limit, TestOtherData kept at another data root, TestNew never kept); package other is unrelated.
const (
	reranTests  = "internal/work/work_cuda_test.go"
	reranStage  = "internal/work/stage_cuda_test.go"
	reranCode   = "internal/work/work.go"
	reranConsts = "internal/consts/consts.go"
	// reranRegistry registers as it initializes; reranExtra is a second file of the package; reranWindows, a file this
	// machine does not build by its name alone, imports the registry.
	reranRegistry = "internal/reg/reg.go"
	reranExtra    = "internal/work/extra.go"
	reranWindows  = "internal/work/work_windows.go"
	reranWork     = "package work\n\nimport \"fixture/internal/consts\"\n\n// Do works.\nfunc Do() int { return consts.Limit }\n\n" +
		"// First doubles.\nfunc First(x int) int { return 2 * x }\n\n// Second triples.\nfunc Second(x int) int { return 3 * x }\n\n" +
		"var registered = map[string]bool{}\n\nfunc register(name string) bool { registered[name] = true; return true }\n\n" +
		"var entry = register(consts.Name)\n\nvar _ = register(consts.Blank)\n"
	reranLimits = "package consts\n\n// Limit bounds.\nconst Limit = 1\n\n// Unused is called by nothing.\nfunc Unused() int { return 1 }\n\n" +
		"// Name is registered by name.\nconst Name = \"alpha\"\n\n// Blank is registered blank.\nconst Blank = \"beta\"\n"
	reranModels = "//go:build modeltest\n\npackage work\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/consts\"\n)\n\n" +
		"func limit() int { return consts.Limit }\n\nfunc TestFirst(t *testing.T) { _ = First(1) }\n\nfunc TestSecond(t *testing.T) { _ = Second(limit()) }\n\n" +
		"func TestNew(t *testing.T) { _ = t.Name() }\n\nfunc TestOtherData(t *testing.T) { _ = Second(2) }\n"
)

// reranCUDA is the cuda test file with TestOne's value, TestSpawns' value, the body of the helper value, which TestOne
// names and TestTwo names through twice, and what follows the imports given.
func reranCUDA(one, spawns, helper, header string) string {
	return "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n" + header + "\n" +
		"func value() int { return " + helper + " }\n\nfunc twice() int { return 2 * value() }\n\n" +
		"func TestOne(t *testing.T) {\n\tif value() != " + one + " {\n\t\tt.Fatal(\"one\")\n\t}\n}\n\n" +
		"func TestTwo(t *testing.T) {\n\tif twice() != 2*Do() {\n\t\tt.Fatal(\"two\")\n\t}\n}\n\n" +
		"func TestSpawns(t *testing.T) {\n\tif Do() != " + spawns + " {\n\t\tt.Fatal(\"spawns\")\n\t}\n}\n"
}

// reranStages is the cuda test file whose parent runs a stage by its name, with the stage's body and TestMain's.
func reranStages(stage, main string) string {
	return "//go:build cudatest\n\npackage work\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\n" +
		"func TestMain(m *testing.M) { " + main + " }\n\n" +
		"func TestParent(t *testing.T) {\n\t_ = exec.Command(os.Args[0], \"-test.run=^TestChildStage$\").Run()\n}\n\n" +
		"func TestChildStage(t *testing.T) {\n\t" + stage + "\n}\n"
}

// TestWhatAChangeReruns holds the one rule over records that the landing and the re-test read (CurrentTestsAt) to what
// each kind of change makes owed, one row a change over one fixture whose tests passed at its base, each row's edit
// made in the working tree, where a landing's candidate stands, and undone after it (rule-tables: eight tests had each
// built a repository and records for one case). A test with no result, or one kept at another data root, is owed by
// every row. Comments and layout reach nothing, in a test file, in the code it tests, or in an added file, and such a
// path reaches no lane (SQA-666). A change to one test's own function makes that test alone owed, whatever judges it.
// A change to a test helper or a test file's declaration makes owed the tests whose code names it, through the helpers
// that name it in turn, and a test another runs by name (SQA-671) the one that runs it; one nothing names, and an added
// test file, make none owed but its own (test-helper-reach: a helper added beside a fixture's tests had owed 28 tagged
// model tests that named nothing of it). TestMain, or an import that links a package the test binary links nowhere else
// and that registers as it initializes, makes every test of the package owed, and an import another file of the binary
// holds makes none: two files that add one import at once, or an import that only a file this machine does not build
// held, change the binary (SQA-683, SQA-740). A changed function makes owed the tests that executed it
// and those judged by package reach, and the landing selects them; an unrelated package's change makes none owed. A
// changed constant of an imported package makes owed the tests that executed a function naming it and those whose own
// code or helpers name it (SQA-667, package-level-uses); an added one nothing names makes owed only those judged by package
// reach, as a body no pass executed does; an imported package's init or computed variable, which runs in every
// importer, makes every test owed, and so does a changed constant a registration of the package reads as it
// initializes, named or blank (SQA-681). A test whose lane the index lacks is judged by its package's own reach, as its
// lane would judge it (SQA-661, SQA-679). A pass kept at a later commit than its reach, as one kept with no reach of its
// own, is owed where that reach is a spawning mark, names nothing or was taken on another machine, and is left to its
// lane's package reach where it names what ran here (SQA-835).
func TestWhatAChangeReruns(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", reranCode: reranWork, reranConsts: reranLimits,
		"internal/work/work_model_test.go": reranModels, reranTests: reranCUDA("1", "1", "Do()", ""), reranStage: reranStages("t.Log(1)", "os.Exit(m.Run())"),
		"internal/other/other.go":         "package other\n\n// Else is elsewhere.\nfunc Else() int { return 2 }\n",
		"internal/dataroot/test_reach.go": "package dataroot\n\nimport \"os\"\n\nvar liveRoot = os.Getenv(\"OVERGO_DATA_ROOT\")\n",
		reranRegistry:                     "package reg\n\n// Registered is what registers as the package initializes.\nvar Registered = map[string]bool{}\n\nfunc init() { Registered[\"reg\"] = true }\n",
		reranExtra:                        "package work\n\n// Extra is extra.\nfunc Extra() int { return 0 }\n",
		reranWindows:                      "package work\n\nimport _ \"fixture/internal/reg\"\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	key := func(test string) string { return plan.PassedTest("fixture/internal/work", test) }
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	keep := func(lane, data string, tests ...string) {
		t.Helper()
		each := map[string]plan.TestResult{}
		for _, test := range tests {
			each[key(test)] = plan.TestResult{Commit: base, Lane: lane, DataDigest: data, Ended: time.Now()}
		}
		testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), each))
	}
	keep("cuda", digest, "TestOne", "TestTwo", "TestSpawns", "TestParent")
	keep("models", digest, "TestFirst", "TestSecond")
	keep("models", digest+"-other", "TestOtherData")
	for test, ran := range map[string]plan.ExecutedReach{
		"TestOne": {Functions: []string{"internal/work/work.go Do"}}, "TestTwo": {}, "TestSpawns": {Spawns: true}, "TestParent": {Spawns: true},
		"TestFirst": {Functions: []string{"internal/work/work.go First"}}, "TestSecond": {Functions: []string{"internal/work/work.go Second"}},
		"TestOtherData": {Functions: []string{"internal/work/work.go Second"}},
	} {
		ran.Commit, ran.Machine = base, machine
		testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key(test): ran}))
	}
	lanes := map[string]string{"TestOne": "cuda", "TestTwo": "cuda", "TestSpawns": "cuda", "TestParent": "cuda",
		"TestFirst": "models", "TestSecond": "models", "TestNew": "models", "TestOtherData": "models"}
	unknown := []string{"TestNew", "TestOtherData"}
	byPackageReach := []string{"TestParent", "TestSpawns", "TestTwo"}
	every := slices.Sorted(func(yield func(string) bool) {
		for test := range lanes {
			if !yield(test) {
				return
			}
		}
	})
	owed := func(tests ...string) []string { return slices.Sorted(slices.Values(slices.Concat(unknown, tests))) }
	const none = "no path"
	for _, row := range []struct {
		name    string
		edits   map[string]string
		added   []string
		deleted string
		owed    []string
		// reaches is what the edited path reaches the lanes by: none, or the path itself; empty is not asked.
		reaches string
		// selected are the model tests the landing selects of the package, where asked.
		selected []string
		// reachesEdited asks that every edited path reach the lanes.
		reachesEdited bool
	}{
		{name: "nothing", owed: owed()},
		{name: "a test file's comments and layout", edits: map[string]string{reranTests: strings.Replace(reranCUDA("1", "1", "Do()", ""),
			"func TestOne(t *testing.T) {\n", "// TestOne checks one.\nfunc TestOne(t *testing.T) {\n\t// the value is one\n", 1)}, owed: owed(), reaches: none},
		{name: "the tested code's comments and layout", edits: map[string]string{reranCode: strings.Replace(reranWork,
			"// Do works.\nfunc Do() int { return consts.Limit }", "// Do works, and returns the limit.\nfunc Do() int {\n\treturn consts.Limit\n}", 1)}, owed: owed(), reaches: none},
		{name: "one test's own function", edits: map[string]string{reranTests: reranCUDA("2", "1", "Do()", "")}, owed: owed("TestOne"), reaches: reranTests},
		{name: "a spawning test's own function", edits: map[string]string{reranTests: reranCUDA("1", "2", "Do()", "")}, owed: owed("TestSpawns")},
		{name: "a test helper", edits: map[string]string{reranTests: reranCUDA("1", "1", "Do() + 0", "")}, owed: owed("TestOne", "TestTwo")},
		{name: "a test file's declaration nothing names", edits: map[string]string{reranTests: reranCUDA("1", "1", "Do()", "\nvar seed = 3\n")}, owed: owed()},
		{name: "an import the test binary links anyway", edits: map[string]string{reranTests: reranCUDA("1", "1", "Do()", "\nimport _ \"os\"\n")}, owed: owed()},
		{name: "an import that only captures the initial data root", edits: map[string]string{
			reranTests: reranCUDA("1", "1", "Do()", "\nimport _ \"fixture/internal/dataroot\"\n")}, owed: owed()},
		{name: "an import the test binary links nowhere else", edits: map[string]string{reranTests: reranCUDA("1", "1", "Do()", "\nimport _ \"net/http/pprof\"\n")}, owed: every},
		{name: "two test files of one build add one import that registers", edits: map[string]string{
			reranTests: reranCUDA("1", "1", "Do()", "\nimport _ \"fixture/internal/reg\"\n"),
			reranStage: strings.Replace(reranStages("t.Log(1)", "os.Exit(m.Run())"), "import (\n", "import (\n\t_ \"fixture/internal/reg\"\n", 1)},
			owed: every, reachesEdited: true},
		{name: "two package files add one import that registers", edits: map[string]string{
			reranCode:  strings.Replace(reranWork, `import "fixture/internal/consts"`, "import (\n\t\"fixture/internal/consts\"\n\t_ \"fixture/internal/reg\"\n)", 1),
			reranExtra: "package work\n\nimport _ \"fixture/internal/reg\"\n\n// Extra is extra.\nfunc Extra() int { return 0 }\n"},
			owed: every, reachesEdited: true},
		{name: "an import only a file this machine does not build held", edits: map[string]string{
			reranExtra: "package work\n\nimport _ \"fixture/internal/reg\"\n\n// Extra is extra.\nfunc Extra() int { return 0 }\n"},
			owed: every, reachesEdited: true},
		{name: "a test another runs by name", edits: map[string]string{reranStage: reranStages("t.Log(2)", "os.Exit(m.Run())")}, owed: owed("TestParent")},
		{name: "TestMain", edits: map[string]string{reranStage: reranStages("t.Log(1)", "code := m.Run(); os.Exit(code)")}, owed: every},
		{name: "a function a test executed", edits: map[string]string{reranCode: strings.Replace(reranWork, "return 2 * x", "return x + x", 1)},
			owed: owed(slices.Concat([]string{"TestFirst"}, byPackageReach)...), selected: []string{"TestFirst", "TestNew", "TestOtherData"}},
		{name: "an unrelated package", edits: map[string]string{"internal/other/other.go": "package other\n\n// Else is elsewhere.\nfunc Else() int { return 3 }\n"}, owed: owed()},
		{name: "an imported package's constant", edits: map[string]string{reranConsts: strings.Replace(reranLimits, "Limit = 1", "Limit = 2", 1)},
			owed: owed(slices.Concat([]string{"TestOne", "TestSecond"}, byPackageReach)...)},
		{name: "an added constant nothing names", edits: map[string]string{reranConsts: reranLimits + "\n// More is more.\nconst More = 2\n"}, owed: owed(byPackageReach...)},
		{name: "an imported package's init", edits: map[string]string{reranConsts: reranLimits + "\nfunc init() { println() }\n"}, owed: every},
		{name: "a constant a registration reads as its package initializes", edits: map[string]string{reranConsts: strings.Replace(reranLimits, `"alpha"`, `"gamma"`, 1)}, owed: every},
		{name: "a constant a blank registration reads", edits: map[string]string{reranConsts: strings.Replace(reranLimits, `"beta"`, `"delta"`, 1)}, owed: every},
		{name: "an imported package's computed variable", edits: map[string]string{reranConsts: reranLimits + "\n// Table is built.\nvar Table = make([]int, Unused())\n"}, owed: every},
		{name: "an imported package's variable a builtin makes", edits: map[string]string{reranConsts: reranLimits + "\n// Table is made.\nvar Table = make([]int, Limit)\n"}, owed: owed(byPackageReach...)},
		{name: "an imported function no pass executed", edits: map[string]string{reranConsts: strings.Replace(reranLimits, "return 1", "return 2", 1)}, owed: owed(byPackageReach...)},
		{name: "an added file of a comment", edits: map[string]string{"internal/work/notes.go": "// Package work's notes say nothing.\npackage work\n"},
			added: []string{"internal/work/notes.go"}, owed: owed(), reaches: none},
		{name: "an added test file", edits: map[string]string{"internal/work/more_cuda_test.go": "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n\nfunc TestMore(t *testing.T) {}\n"},
			added: []string{"internal/work/more_cuda_test.go"}, owed: owed()},
		{name: "the file of the executed functions deleted", deleted: reranCode, owed: every},
	} {
		t.Run(row.name, func(t *testing.T) {
			t.Cleanup(func() {
				git("reset", "-q")
				git("checkout", "-q", "--", ".")
				git("clean", "-fdq")
			})
			var edited string
			for _, path := range slices.Sorted(maps.Keys(row.edits)) {
				testcheck.WriteTextFile(t, root, path, row.edits[path])
				edited = path
			}
			for _, path := range row.added {
				git("add", "-N", path)
			}
			if row.deleted != "" {
				testcheck.NoError(t, os.Remove(filepath.Join(root, filepath.FromSlash(row.deleted))))
			}
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			var stale []string
			for _, test := range every {
				if !current(lanes[test], "./internal/work", key(test)) {
					stale = append(stale, test)
				}
			}
			if !slices.Equal(stale, row.owed) {
				t.Errorf("the change makes %v owed; want %v", stale, row.owed)
			}
			if current("nonesuch", "./internal/work", key("TestTwo")) != current("cuda", "./internal/work", key("TestTwo")) {
				t.Error("a test whose lane the index lacks is judged otherwise than its own lane judges it; want its package's own reach")
			}
			if row.reaches != "" {
				want := []string{row.reaches}
				if row.reaches == none {
					want = nil
				}
				if got := testcheck.Must((&landing{Options: Options{Repo: root}, paths: []string{edited}}).reachingPaths(t.Context()))(t); !slices.Equal(got, want) {
					t.Errorf("the change reaches the lanes by %v; want %v", got, want)
				}
			}
			if row.reachesEdited {
				paths := slices.Sorted(maps.Keys(row.edits))
				if got := testcheck.Must((&landing{Options: Options{Repo: root}, paths: paths}).reachingPaths(t.Context()))(t); !slices.Equal(got, paths) {
					t.Errorf("the change reaches the lanes by %v; want every edited path, %v", got, paths)
				}
			}
			if row.selected != nil {
				l := &landing{Options: Options{Repo: root}}
				if got := testcheck.Must(l.reachedTests(lane{name: "models", tags: "modeltest"}, []string{"./internal/work"}, current))(t)["./internal/work"]; !slices.Equal(got, row.selected) {
					t.Errorf("the landing selects %v of the package's model tests; want %v", got, row.selected)
				}
			}
		})
	}
	// A pass kept over the reach of an earlier commit, as -run-tests kept them before SQA-835, stands on that reach only
	// where it names what ran here: a spawning mark, a record naming nothing and a reach of another machine are owed, so
	// the next run is covered, and a reach naming what ran here leaves an unrelated change to its lane's package reach.
	t.Run("a pass kept over the reach of an earlier commit", func(t *testing.T) {
		testcheck.WriteTextFile(t, root, "internal/other/other.go", "package other\n\n// Else is elsewhere.\nfunc Else() int { return 4 }\n")
		git("commit", "-q", "-am", "later")
		later := git("rev-parse", "HEAD")
		each := map[string]plan.TestResult{}
		for _, test := range []string{"TestOne", "TestTwo", "TestSpawns", "TestFirst"} {
			each[key(test)] = plan.TestResult{Commit: later, Lane: lanes[test], DataDigest: digest, Ended: time.Now()}
		}
		testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), each))
		testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{
			key("TestFirst"): {Commit: base, Machine: "another machine", Functions: []string{"internal/work/work.go First"}},
		}))
		current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
		for test, holds := range map[string]bool{"TestOne": true, "TestTwo": false, "TestSpawns": false, "TestFirst": false} {
			if current(lanes[test], "./internal/work", key(test)) != holds {
				t.Errorf("%s's pass at %.12s over its reach of %.12s holds %v; want %v", test, later, base, !holds, holds)
			}
		}
	})
	t.Run("what names a test function", func(t *testing.T) {
		for name, want := range map[string]bool{"Test": true, "TestA": true, "Test_a": true, "Testing": false, "TestMain": false, "Example": true,
			"ExampleWork_two": true, "Examples": false, "BenchmarkDo": true, "FuzzDo": true, "helper": false, "worker.Test": false} {
			if testFunction(name) != want {
				t.Errorf("testFunction(%q) = %v, want %v", name, !want, want)
			}
		}
	})
}

// TestAMachineChangeOwesEveryLaneResult holds the one rule over records to the machine each lane result ran on
// (SQA-769), as the landing and -lanes-passed-at (CurrentTestsAt), the re-test (StandingResults) and the trunk's red
// (FailingTests) read it: on the machine they ran on, a pass judged by what it executed, a spawning pass, a pass whose
// reach names nothing, a spawning failure and an inapplicability kept with the machine alone hold, and an
// inapplicability kept with no reach, which names no machine, holds nothing; once a cuDNN upgrade where the CUDA
// libraries load from names another machine, none holds. A spawning reach and one naming nothing had been judged by
// package reach alone, and an inapplicable result kept no reach, so a driver, CUDA toolkit or cuDNN change owed none
// of the 24 spawning tests, every journey among them, nor the 4 inapplicable ones.
func TestAMachineChangeOwesEveryLaneResult(t *testing.T) {
	// Serial: it sets CUDA_PATH, where the machine's toolkit is read, and a data root of its own.
	t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
	toolkit := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(toolkit, "lib64"), 0o755))
	t.Setenv("CUDA_PATH", toolkit)
	install := func(build string) {
		testcheck.NoError(t, os.WriteFile(filepath.Join(toolkit, "lib64", "libcudnn.so.9"), []byte(build), 0o644))
	}
	install("cuDNN 9.13.0")
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod":                "module overgo\n\ngo 1.26\n",
		"internal/work/work.go": "package work\n\n// Do works.\nfunc Do() int { return 1 }\n",
		"internal/work/work_cuda_test.go": "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n\n" +
			"func TestJudged(t *testing.T) { _ = Do() }\n\nfunc TestSpawns(t *testing.T) {}\n\nfunc TestEmpty(t *testing.T) {}\n\n" +
			"func TestFails(t *testing.T) {}\n\nfunc TestSkips(t *testing.T) {}\n\nfunc TestUnkept(t *testing.T) {}\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	key := func(test string) string { return plan.PassedTest("overgo/internal/work", test) }
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	kept := map[string]plan.TestResult{}
	for test, result := range map[string]plan.TestResult{"TestJudged": {}, "TestSpawns": {}, "TestEmpty": {}, "TestFails": {Failed: true},
		"TestSkips": {Inapplicable: true}, "TestUnkept": {Inapplicable: true}} {
		result.Commit, result.Lane, result.DataDigest, result.Ended = base, "cuda", digest, time.Now()
		kept[key(test)] = result
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), kept))
	reaches := map[string]plan.ExecutedReach{}
	for test, reach := range map[string]plan.ExecutedReach{"TestJudged": {Functions: []string{"internal/work/work.go Do"}}, "TestSpawns": {Spawns: true},
		"TestEmpty": {}, "TestFails": {Spawns: true}, "TestSkips": {}} {
		reach.Commit, reach.Machine = base, machine
		reaches[key(test)] = reach
	}
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), reaches))
	every := []string{"TestEmpty", "TestFails", "TestJudged", "TestSkips", "TestSpawns", "TestUnkept"}
	holding := func() (current, standing, failing []string) {
		t.Helper()
		results := testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)
		currentAt := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), results))(t)
		standingAt := testcheck.Must(StandingResults(t.Context(), root, trunkAt(t, root), results))(t)
		for _, test := range every {
			if currentAt("cuda", "./internal/work", key(test)) {
				current = append(current, test)
			}
			if standingAt("cuda", "./internal/work", key(test)).Holds {
				standing = append(standing, test)
			}
		}
		for _, failed := range testcheck.Must(FailingTests(t.Context(), trunkAt(t, root)))(t) {
			failing = append(failing, strings.TrimPrefix(failed, "overgo/internal/work "))
		}
		return current, standing, failing
	}
	current, standing, failing := holding()
	if want := []string{"TestEmpty", "TestJudged", "TestSkips", "TestSpawns"}; !slices.Equal(current, want) {
		t.Errorf("on the machine they ran on, the passes current are %v; want %v, and no inapplicability that kept no machine", current, want)
	}
	if want := []string{"TestEmpty", "TestFails", "TestJudged", "TestSkips", "TestSpawns"}; !slices.Equal(standing, want) {
		t.Errorf("on the machine they ran on, the results the re-test leaves out are %v; want %v", standing, want)
	}
	if !slices.Equal(failing, []string{"TestFails"}) {
		t.Errorf("on the machine it ran on, the trunk's failing tests are %v; want the spawning failure", failing)
	}
	install("cuDNN 9.14.0, rebuilt")
	if plan.MachineIdentity() == machine {
		t.Fatal("a cuDNN upgrade names the machine as before")
	}
	current, standing, failing = holding()
	if len(current)+len(standing)+len(failing) > 0 {
		t.Errorf("after a cuDNN upgrade, passes current %v, results the re-test leaves out %v and failing tests %v; want every lane result owed",
			current, standing, failing)
	}
}

// TestTestMethodReaders follows a fixture across files, a selector on a value
// returned by production code and a child test run by name.
func TestTestMethodReaders(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	const helpers = `package work

func (f *fixture[T]) check() int { return 1 }
func (f *fixture[T]) Write() int { return 2 }
func (p product) inspect() int { return 3 }
func (p product) other() int { return 4 }
func (p product) String() string { return "name" }
func verify() int { return new(fixture[int]).check() }
`
	const tests = `package work

import "testing"

type fixture[T any] struct{}
func TestDirect(t *testing.T) { _ = new(fixture[string]).Write() }
func TestChild(t *testing.T) { _ = verify() }
func TestParent(t *testing.T) { t.Log("-test.run=^TestChild$") }
func TestOther(t *testing.T) { _ = build().other() }
func TestProduct(t *testing.T) { _ = build().inspect() }
func TestImplicit(t *testing.T) { t.Log(product{}) }
func TestUnrelated(t *testing.T) {
	r := struct{ check, Write int }{}
	t.Log(r.check, r.Write)
	check, inspect := true, true
	if !check || !inspect { t.Fatal("check Write inspect verify") }
}
`
	writeModule(t, root, map[string]string{
		"go.mod":   "module fixture\n\ngo 1.26\n",
		reranCode:  "package work\ntype embedded struct{}\nfunc (embedded) inspect() int { return 0 }\ntype product struct{ embedded }\nfunc build() product { return product{} }\n",
		reranTests: helpers, reranStage: tests,
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	checkReaders := func(t *testing.T, want ...string) {
		t.Helper()
		tree := newTreeAt(t.Context(), root, "")
		changes := testcheck.Must(compareFiles(tree, "HEAD", true))(t).code
		var got []string
		for name := range changes.testEntries {
			got = append(got, strings.TrimPrefix(name, "internal/work "))
		}
		slices.Sort(got)
		if changes.testPackages["internal/work"] || !slices.Equal(got, want) {
			t.Errorf("whole %v, reached %v, want %v", changes.testPackages, got, want)
		}
	}
	for _, edit := range []struct {
		from string
		want []string
	}{
		{"return 1", []string{"TestChild", "TestDirect", "TestParent"}},
		{"return 2", []string{"TestChild", "TestDirect", "TestParent"}},
		{"return 3", []string{"TestProduct"}},
		{`return "name"`, []string{"TestImplicit"}},
		{"return new(fixture[int]).check()", []string{"TestChild", "TestParent"}},
	} {
		t.Run(edit.from, func(t *testing.T) {
			testcheck.WriteTextFile(t, root, reranTests, strings.Replace(helpers, edit.from, "println(0); "+edit.from, 1))
			checkReaders(t, edit.want...)
		})
	}
	t.Run("rename fixture across files", func(t *testing.T) {
		renamed := strings.ReplaceAll(helpers, "fixture", "replacement")
		testcheck.WriteTextFile(t, root, reranStage, strings.ReplaceAll(tests, "fixture", "replacement"))
		testcheck.WriteTextFile(t, root, reranTests, renamed)
		checkReaders(t, "TestChild", "TestDirect", "TestParent")

		// Removing a method from a production receiver exposes a promoted
		// method to the unchanged build().inspect() call in TestProduct.
		testcheck.WriteTextFile(t, root, reranTests, strings.Replace(renamed, "func (p product) inspect() int { return 3 }", "", 1))
		checkReaders(t, "TestChild", "TestDirect", "TestParent", "TestProduct")
	})
	t.Run("old readers of a deleted method file", func(t *testing.T) {
		// Attribute the deletion independently of edits to the callers.
		tree := newTreeAt(t.Context(), t.TempDir(), "")
		base := newTreeAt(t.Context(), root, "HEAD")
		got, whole, err := changedTests(base, tree, reranTests, []byte(helpers), nil, true)
		testcheck.NoError(t, err)
		if whole || !slices.Equal(got, []string{"TestChild", "TestDirect", "TestImplicit", "TestOther", "TestParent", "TestProduct"}) {
			t.Errorf("deleted helpers reached %v, whole package %t", got, whole)
		}
	})
}

// TestBuildWidthReplayPreservesCoverage replays a leaf edit before and after
// moving the leaf into its caller. Both users owe a run in either layout.
// The independent operation should keep its pass even in the wider package.
func TestBuildWidthReplayPreservesCoverage(t *testing.T) {
	t.Parallel()
	for _, leaf := range []string{"merge", "export"} {
		t.Run(leaf, func(t *testing.T) {
			root := t.TempDir()
			git := fixtureGit(t, root)
			git("init", "-q")
			packages := []string{"./export"}
			caller, prefix := "package export\n", ""
			if leaf != "export" {
				packages = append(packages, "./merge")
				caller += "import \"fixture/merge\"\n"
				prefix = "merge."
			}
			const tag = "//go:build modeltest\n\n"
			path := leaf + "/merge.go"
			source := "package " + leaf + "\nfunc Merge() int { return 1 }\n"
			writeModule(t, root, map[string]string{
				"go.mod":                      "module fixture\n\ngo 1.26\n",
				path:                          source,
				leaf + "/merge_model_test.go": tag + "package " + leaf + "\nimport \"testing\"\nfunc TestMerge(t *testing.T) { _ = Merge() }\n",
				"export/write.go":             caller + "func Write() int { return " + prefix + "Merge() }\nfunc Size() int { return 2 }\n",
				"export/write_model_test.go":  tag + "package export\nimport \"testing\"\nfunc TestWrite(t *testing.T) { _ = Write() }\nfunc TestSize(t *testing.T) { _ = Size() }\n",
			})
			git("add", "-A")
			git("commit", "-qm", "base")
			base, home := git("rev-parse", "HEAD"), trunkAt(t, root)
			digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
			results := map[string]plan.TestResult{}
			reach := map[string]plan.ExecutedReach{}
			for key, functions := range map[string][]string{
				plan.PassedTest("fixture/"+leaf, "TestMerge"):  {path + " Merge"},
				plan.PassedTest("fixture/export", "TestWrite"): {"export/write.go Write", path + " Merge"},
				plan.PassedTest("fixture/export", "TestSize"):  {"export/write.go Size"},
			} {
				results[key] = plan.TestResult{Commit: base, Lane: "models", DataDigest: digest, Ended: time.Now()}
				reach[key] = plan.ExecutedReach{Commit: base, Machine: machine, Functions: functions}
			}
			testcheck.NoError(t, plan.RecordTestReaches(home, reach))
			gate := landing{Options: Options{Repo: root}}
			selected := func() []string {
				t.Helper()
				current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", home, results))(t)
				got := testcheck.Must(gate.reachedTests(lane{name: "models", tags: "modeltest"}, packages, current))(t)
				var tests []string
				for _, pkg := range packages {
					tests = append(tests, got[pkg]...)
				}
				slices.Sort(tests)
				return tests
			}
			if got := selected(); len(got) != 0 {
				t.Fatalf("unchanged tests due: %v", got)
			}
			testcheck.WriteTextFile(t, root, path, strings.Replace(source, "return 1", "return 3", 1))
			if got := selected(); !slices.Equal(got, []string{"TestMerge", "TestWrite"}) {
				t.Fatalf("leaf edit selected %v, want TestMerge and TestWrite", got)
			}
		})
	}
}
