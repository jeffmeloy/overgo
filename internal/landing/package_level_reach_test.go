package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestANonGoFileOrPureImportReachesOnlyItsPackagesTests: package kernel embeds ops.ptx in its exported
// OpsPTX and sm80/ops_sm80.ptx, a directory of no Go, in opsSM80, which Load reads and Version does not, holds
// notes.json, which no Go embeds and its test TestVersion may read by a name it computes, and links crypto/sha256
// through hashing; package table's test TestRows reads testdata/rows.json by path and testdata/manifest.json, which
// names testdata/listed.jsonl, and its TestWalk lists testdata/walked; package server imports kernel and table, its
// Modules naming kernel.OpsPTX, and its test TestManifest reads ops.ptx and table's testdata/shared.json by path.
const (
	levelKernel  = "internal/kernel/kernel.go"
	levelImports = "import (\n\t_ \"embed\"\n\n\t\"fixture/internal/hashing\"\n)"
	levelCode    = "package kernel\n\n" + levelImports + "\n\n// OpsPTX is the kernels' module.\n//\n//go:embed ops.ptx\nvar OpsPTX []byte\n\n" +
		"var (\n\t//go:embed sm80/ops_sm80.ptx\n\topsSM80 []byte\n)\n\n" +
		"// Load loads the modules.\nfunc Load() int { leaf(); return len(OpsPTX) + len(opsSM80) + hashing.Size() }\n\n" +
		"// Version is the kernels' version.\nfunc Version() int { return 1 }\n\nfunc leaf()\n"
	levelLoad   = "return len(OpsPTX) + len(opsSM80) + hashing.Size()"
	levelServer = "//go:build cudatest\n\npackage server\n\nimport (\n\t\"os\"\n\t\"path/filepath\"\n\t\"testing\"\n)\n\n" +
		"func TestServe(t *testing.T) { _ = Serve() }\n\nfunc TestModules(t *testing.T) { _ = Modules() }\n\n" +
		"func TestManifest(t *testing.T) {\n\t_, _ = os.ReadFile(filepath.Join(\"..\", \"kernel\", \"ops.ptx\"))\n" +
		"\t_, _ = os.ReadFile(filepath.Join(\"..\", \"table\", \"testdata\", \"shared.json\"))\n\t_ = Serve()\n}\n"
	levelTable = "//go:build cudatest\n\npackage table\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" +
		"func TestRows(t *testing.T) {\n\t_, _ = os.ReadFile(\"testdata/rows.json\")\n\t_, _ = os.ReadFile(\"testdata/manifest.json\")\n\t_ = Rows()\n}\n\n" +
		"func TestWalk(t *testing.T) {\n\t_, _ = os.ReadDir(\"testdata/walked\")\n\t_ = Rows()\n}\n"
)

// TestANonGoFileOrPureImportReachesOnlyItsPackagesTests holds the one rule over records (CurrentTestsAt) to what a
// package's data and its imports owe, one row a change over the fixture, whose tests passed at its base, each judged by
// what it executed (SQA-740: any non-Go file of a Go package, and any import added or removed, had changed its package
// at its level, so every test whose binary linked the package was owed, 163 browser tests a landing that none of them
// executed). A file of a package's directory that no Go embeds owes the tests that executed the package; one a
// //go:embed directive fills a variable with, beneath the package or in a directory of no Go beneath it, owes the tests
// that executed a function naming the variable, in its package or another, and not those that executed only the
// package's other functions; and a test whose code spells the file's name, reading it by path, is owed wherever it is,
// and its package's other tests only where the package may read it by a name the census cannot follow.
// A changed //go:embed line changes its variable so. An import of a package that runs nothing as it initializes, or of
// one the binary links already, or a new package's own imports, which no binary of the base linked, owe only the tests
// that executed what changed beside it; one that links a package that registers as it initializes, the module's or the
// toolchain's, owes every test whose binary links the package, and so does a file a build compiles beside its Go
// (assembly), as its lane's package reach decides.
func TestANonGoFileOrPureImportReachesOnlyItsPackagesTests(t *testing.T) {
	t.Parallel()
	fixture := newLevelFixture(t)
	root, base, key := fixture.root, fixture.base, fixture.key
	for _, row := range levelRows() {
		t.Run(row.name, func(t *testing.T) {
			fixture.change(t, row)
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			if row.name == "local assembly" {
				reaches := testcheck.Must(plan.ReadTestReach(trunkAt(t, root)))(t)
				judge := ExecutionHolds(t.Context(), root)
				for _, name := range []string{"TestLoad", "TestVersion"} {
					holds, built, err := judge("", base, reaches[key("internal/kernel", name)])
					if err != nil || len(built) != 0 || holds != (name == "TestVersion") {
						t.Errorf("%s cell holds %v, built %v, error %v", name, holds, built, err)
					}
				}
			}
			if owed := fixture.owed(current); !slices.Equal(owed, row.owed) {
				t.Errorf("the change makes %v owed; want %v", owed, row.owed)
			}
			if row.lane != nil {
				cuda := lane{name: "cuda", tags: cudaTag, packages: []string{"./internal/kernel", "./internal/server", "./internal/table"}}
				reached := testcheck.Must(discover(root, nil, cuda))(t)(cuda, slices.Concat(slices.Collect(maps.Keys(row.edits)), row.deleted))
				if got := reached.packages; !slices.Equal(got, row.lane) && len(got)+len(row.lane) > 0 {
					t.Errorf("the gate's lane runs %v for the change (%s); want %v", got, reached.by, row.lane)
				}
			}
		})
	}
}

// Pause after setup so both checkouts have published the same key before
// either judges its edits, even with -parallel=1.
func TestParallelGateFixturesAreIsolated(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"edited", "failed"} {
		t.Run(name, func(t *testing.T) {
			f := newLevelFixture(t)
			trunk := trunkAt(t, f.root)
			key := f.key("internal/kernel", "TestVersion")
			function := levelKernel + " Version"
			if name == "edited" {
				testcheck.WriteTextFile(t, f.root, levelKernel, strings.Replace(levelCode, "return 1", "return 2", 1))
			} else {
				result := testcheck.Must(plan.ReadTestResults(trunk))(t)[key]
				result.Failed, result.Ended = true, time.Now()
				testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: result}))
				function = levelKernel + " Load"
				reach := plan.ExecutedReach{Commit: f.base, Machine: plan.MachineIdentity(), Functions: []string{function}}
				testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
			}
			t.Parallel()
			result := testcheck.Must(plan.ReadTestResults(trunk))(t)[key]
			reach := testcheck.Must(plan.ReadTestReach(trunk))(t)[key]
			if result.Commit != f.base || result.Failed != (name == "failed") || !reach.Ran(function) {
				t.Fatalf("fixture kept result %+v and reach %v", result, slices.Collect(reach.Functions()))
			}
			holds, _, err := ExecutionHolds(t.Context(), f.root)("", f.base, reach)
			testcheck.NoError(t, err)
			if holds != (name == "failed") {
				t.Fatalf("version still holds = %t in %s", holds, name)
			}
		})
	}
}

// levelFixture is the fixture the package-level rows change (levelRows), its tests' passes and what each executed kept
// at base: its checkout, its git, the commit the passes were kept at, and the tests by package directory, each with
// the function its pass executed.
type levelFixture struct {
	root     string
	git      func(arguments ...string) string
	base     string
	executed map[string]map[string]string
}

// levelRow is one change over the fixture: the files it writes, adds and deletes, the tests the one rule owes for it,
// and the packages the gate's cuda lane runs for it (discover), where the row holds the gate to the rule the re-test
// reads.
type levelRow struct {
	name           string
	edits          map[string]string
	added, deleted []string
	owed           []string
	lane           []string
	// cell are the tests a cycle cell holding the test's reach alone would run again (ExecutionHolds), and built the
	// changed paths that judgment leaves to the closure of the cell's build.
	cell, built []string
}

// key is the key a test of the fixture's package directory is kept under.
func (levelFixture) key(directory, test string) string {
	return plan.PassedTest("fixture/"+directory, test)
}

// newLevelFixture commits the fixture and keeps each of its tests' passes, and what each executed, at that commit.
func newLevelFixture(t *testing.T) levelFixture {
	t.Helper()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", levelKernel: levelCode,
		"internal/kernel/leaf.s":  "TEXT ·leaf(SB),0,$0-0\n RET\n",
		"internal/kernel/ops.ptx": "ops 1\n", "internal/kernel/sm80/ops_sm80.ptx": "ops sm80 1\n", "internal/kernel/notes.json": "{}\n",
		"internal/kernel/kernel_cuda_test.go": "//go:build cudatest\n\npackage kernel\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" +
			"func TestLoad(t *testing.T) { _ = Load() }\n\nfunc TestVersion(t *testing.T) {\n\t_, _ = os.ReadFile(t.Name() + \".json\")\n\t_ = Version()\n}\n",
		"internal/hashing/hashing.go": "package hashing\n\nimport \"crypto/sha256\"\n\n// Size is a digest's size.\nfunc Size() int { return sha256.Size }\n",
		"internal/pure/pure.go":       "package pure\n\n// Twice doubles.\nfunc Twice(x int) int { return 2 * x }\n",
		"internal/reg/reg.go": "package reg\n\n// Registered is what registers as the package initializes.\nvar Registered = map[string]bool{}\n\n" +
			"func init() { Registered[\"reg\"] = true }\n",
		"internal/server/server.go": "package server\n\nimport (\n\t\"fixture/internal/kernel\"\n\t\"fixture/internal/table\"\n)\n\n" +
			"// Serve serves.\nfunc Serve() int { return table.Rows() }\n\n// Modules counts the kernels' bytes.\nfunc Modules() int { return len(kernel.OpsPTX) }\n",
		"internal/server/server_cuda_test.go": levelServer,
		"internal/table/table.go":             "package table\n\n// Rows counts the table's rows.\nfunc Rows() int { return 1 }\n",
		"internal/table/table_cuda_test.go":   levelTable,
		"internal/table/testdata/rows.json":   "{}\n", "internal/table/testdata/manifest.json": "{\"rows\": \"listed.jsonl\"}\n",
		"internal/table/testdata/listed.jsonl": "{}\n", "internal/table/testdata/shared.json": "{}\n",
		"internal/table/testdata/walked/a.json": "{}\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	// executed are the tests by package directory, each with the function its pass executed.
	executed := map[string]map[string]string{
		"internal/server": {"TestServe": "internal/server/server.go Serve", "TestModules": "internal/server/server.go Modules",
			"TestManifest": "internal/server/server.go Serve"},
		"internal/kernel": {"TestLoad": levelKernel + " Load", "TestVersion": levelKernel + " Version"},
		"internal/table":  {"TestRows": "internal/table/table.go Rows", "TestWalk": "internal/table/table.go Rows"},
	}
	fixture := levelFixture{root: root, git: git, base: base, executed: executed}
	key := fixture.key
	for directory, tests := range executed {
		for test, function := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key(directory, test): plan.TestResult{Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{
				key(directory, test): {Functions: []string{function}, Commit: base, Machine: machine}}))
		}
	}
	return fixture
}

// change makes row's change in the fixture's folder, which is as its HEAD holds it again as the test ends.
func (f levelFixture) change(t *testing.T, row levelRow) {
	t.Helper()
	root, git := f.root, f.git
	t.Cleanup(func() {
		git("reset", "-q")
		git("checkout", "-q", "--", ".")
		git("clean", "-fdq")
	})
	for _, path := range slices.Sorted(maps.Keys(row.edits)) {
		testcheck.WriteTextFile(t, root, path, row.edits[path])
	}
	for _, path := range row.added {
		git("add", "-N", path)
	}
	for _, path := range row.deleted {
		testcheck.NoError(t, os.Remove(filepath.Join(root, filepath.FromSlash(path))))
	}
}

// owed are the fixture's tests current calls owed, sorted.
func (f levelFixture) owed(current func(lane, pkg, key string) bool) []string {
	var owed []string
	for directory, tests := range f.executed {
		for test := range tests {
			if !current("cuda", "./"+directory, f.key(directory, test)) {
				owed = append(owed, test)
			}
		}
	}
	slices.Sort(owed)
	return owed
}

// levelRows are the changes over the fixture, each with what it owes.
func levelRows() []levelRow {
	// every are the tests whose binary links kernel.
	every := []string{"TestLoad", "TestManifest", "TestModules", "TestServe", "TestVersion"}
	withImport := func(spec, load string) string {
		return strings.Replace(strings.Replace(levelCode, "\n\n\t\"fixture/internal/hashing\"", "\n\n\t\"fixture/internal/hashing\"\n\t"+spec, 1), levelLoad, load, 1)
	}
	return []levelRow{
		{name: "nothing"},
		{name: "a file a //go:embed fills an exported variable with", cell: []string{"TestLoad", "TestModules"}, edits: map[string]string{"internal/kernel/ops.ptx": "ops 2\n"},
			owed: []string{"TestLoad", "TestManifest", "TestModules"}},
		{name: "an embedded file in a directory of no Go", cell: []string{"TestLoad"}, edits: map[string]string{"internal/kernel/sm80/ops_sm80.ptx": "ops sm80 2\n"}, owed: []string{"TestLoad"}},
		{name: "a data file of the package no Go embeds that its test may read by a name it computes", cell: []string{"TestLoad", "TestVersion"}, edits: map[string]string{"internal/kernel/notes.json": "{\"kept\": true}\n"},
			owed: []string{"TestLoad", "TestVersion"}},
		// A fixture whose readers the census proves owes the tests that read it alone, never the tests of the packages
		// that import the one it lies beneath (fixture-reach: the old rule owed every test linking table), nor the other
		// tests of its readers' packages (SQA-822: every test of a reader's package had been owed), whoever reads it: its
		// own package's test, by path or through a manifest that names it, or another package's.
		{name: "a fixture its package's test reads by path", edits: map[string]string{"internal/table/testdata/rows.json": "{\"rows\": 2}\n"},
			owed: []string{"TestRows"}, lane: []string{"./internal/table"}},
		{name: "a fixture a read manifest names", edits: map[string]string{"internal/table/testdata/listed.jsonl": "{\"rows\": 2}\n"},
			owed: []string{"TestRows"}, lane: []string{"./internal/table"}},
		{name: "a fixture another package's test reads", edits: map[string]string{"internal/table/testdata/shared.json": "{\"rows\": 2}\n"},
			owed: []string{"TestManifest"}, lane: []string{"./internal/server"}},
		// One whose readers the census cannot prove, as a directory a test lists by a name it cannot follow, owes what may
		// read it (census.known), table's TestWalk alone. A test's read compiles into its
		// own test binary alone, so the gate's lane takes in no package that imports table either (testdata-reach).
		{name: "a fixture in a directory a test lists", edits: map[string]string{"internal/table/testdata/walked/a.json": "{\"rows\": 2}\n"},
			owed: []string{"TestWalk"}, lane: []string{"./internal/table"}},
		{name: "a deleted fixture its reader still names", deleted: []string{"internal/table/testdata/rows.json"},
			owed: []string{"TestRows"}, lane: []string{"./internal/table"}},
		{name: "a fixture moved and its reader with it", edits: map[string]string{
			"internal/table/table_cuda_test.go": strings.Replace(levelTable, "testdata/rows.json", "testdata/rows_v2.json", 1), "internal/table/testdata/rows_v2.json": "{}\n"},
			added: []string{"internal/table/testdata/rows_v2.json"}, deleted: []string{"internal/table/testdata/rows.json"}, owed: []string{"TestRows"},
			lane: []string{"./internal/table"}},
		{name: "an added fixture nothing reads", edits: map[string]string{"internal/table/testdata/stray.json": "{}\n"},
			added: []string{"internal/table/testdata/stray.json"}, lane: []string{}},
		{name: "a //go:embed line", cell: []string{"TestLoad", "TestModules"}, edits: map[string]string{levelKernel: strings.Replace(levelCode, "//go:embed ops.ptx", "//go:embed ops_v2.ptx", 1),
			"internal/kernel/ops_v2.ptx": "ops 2\n"}, added: []string{"internal/kernel/ops_v2.ptx"}, owed: []string{"TestLoad", "TestModules"}},
		{name: "an import of a module package that runs nothing as it initializes", cell: []string{"TestLoad"},
			edits: map[string]string{levelKernel: withImport(`"fixture/internal/pure"`, "return pure.Twice(len(OpsPTX)) + len(opsSM80) + hashing.Size()")},
			owed:  []string{"TestLoad"}},
		{name: "an import of a standard package that registers, linked already", cell: []string{"TestLoad"},
			edits: map[string]string{levelKernel: withImport(`"crypto/sha256"`, "return len(OpsPTX) + len(opsSM80) + hashing.Size() + sha256.BlockSize")},
			owed:  []string{"TestLoad"}},
		{name: "an import of a new package whose imports the package links already", cell: []string{"TestLoad"}, edits: map[string]string{
			levelKernel:               withImport(`"fixture/internal/fresh"`, "return len(OpsPTX) + len(opsSM80) + hashing.Size() + fresh.Block()"),
			"internal/fresh/fresh.go": "package fresh\n\nimport \"crypto/sha256\"\n\n// Block is a digest's block.\nfunc Block() int { return sha256.BlockSize }\n"},
			added: []string{"internal/fresh/fresh.go"}, owed: []string{"TestLoad"}},
		{name: "an import of a module package that registers", cell: []string{"TestLoad", "TestVersion"}, built: []string{"internal/kernel/kernel.go"}, edits: map[string]string{levelKernel: withImport(`_ "fixture/internal/reg"`, levelLoad)}, owed: every},
		{name: "an import of a standard package that registers", cell: []string{"TestLoad", "TestVersion"}, built: []string{"internal/kernel/kernel.go"}, edits: map[string]string{levelKernel: withImport(`_ "image/png"`, levelLoad)}, owed: every},
		{name: "local assembly", cell: []string{"TestLoad"}, edits: map[string]string{"internal/kernel/leaf.s": "#include \"textflag.h\"\nTEXT ·leaf(SB),NOSPLIT,$0-0\n NOP\n RET\n"}, owed: []string{"TestLoad"}},
		{name: "unmatched symbol", cell: []string{"TestLoad", "TestVersion"}, built: []string{"internal/kernel/leaf.s"}, edits: map[string]string{"internal/kernel/leaf.s": "TEXT ·other(SB),0,$0-0\n RET\n"}, owed: every},
		{name: "assembly data", cell: []string{"TestLoad", "TestVersion"}, built: []string{"internal/kernel/leaf.s"}, edits: map[string]string{"internal/kernel/leaf.s": "TEXT ·leaf(SB),0,$0-0\n RET\nGLOBL ·word(SB), $8\n"}, owed: every},
		{name: "assembly stub", cell: []string{"TestLoad"}, edits: map[string]string{levelKernel: strings.Replace(levelCode, "func leaf()", "//go:noescape\nfunc leaf()", 1)}, owed: []string{"TestLoad"}},
		{name: "function directive", cell: []string{"TestVersion"}, edits: map[string]string{levelKernel: strings.Replace(levelCode, "func Version", "//go:noinline\nfunc Version", 1)}, owed: []string{"TestVersion"}},
		{name: "generator directive", edits: map[string]string{levelKernel: levelCode + "\n//go:generate echo source\n"}},
		{name: "an assembly file", cell: []string{"TestLoad", "TestVersion"}, built: []string{"internal/kernel/ops.s"}, edits: map[string]string{"internal/kernel/ops.s": "// The kernels' assembly.\n"}, added: []string{"internal/kernel/ops.s"}, owed: every},
	}
}

// The test and the importer sort before the stub. Neither can depend on
// git grep having already visited the package's non-test Go file.
func TestAssemblyCallersBeforeTheStub(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	const dir = "internal/z"
	const stub = dir + "/kernel.go"
	const asm = dir + "/leaf.s"
	const code = "package kernel\nfunc Leaf()\nfunc Stable(){}\ntype K struct{}\nfunc (K) method()\nfunc Call(){K{}.method()}\n"
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", stub: code, asm: "TEXT ·Leaf(SB),0,$0-0\n RET\n",
		dir + "/a_test.go":     "package kernel\nimport \"testing\"\nfunc TestDirect(t *testing.T){ Stable(); Leaf() }\nfunc TestMethod(t *testing.T){ Call() }\n",
		"internal/a/a.go":      "package a\nimport \"fixture/internal/z\"\nfunc Call(){ kernel.Leaf() }\n",
		"internal/a/a_test.go": "package a\nimport \"testing\"\nfunc TestImported(t *testing.T){Call()}\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	trunk := trunkAt(t, root)
	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	machine := plan.MachineIdentity()
	for _, tc := range []struct{ file, edit, pkg, name, fn string }{
		{asm, "TEXT ·Leaf(SB),0,$0-0\n NOP\n RET\n", dir, "TestDirect", stub + " Stable"},
		{asm, "TEXT ·Leaf(SB),0,$0-0\n NOP\n RET\n", "internal/a", "TestImported", "internal/a/a.go Call"},
		{stub, strings.Replace(code, "func (K)", "//go:noescape\nfunc (K)", 1), dir, "TestMethod", stub + " Call"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer git("checkout", "-q", "--", tc.file)
			key := plan.PassedTest("fixture/"+tc.pkg, tc.name)
			reach := plan.ExecutedReach{Commit: base, Machine: machine, Functions: []string{tc.fn}}
			testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
			testcheck.WriteTextFile(t, root, tc.file, tc.edit)
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunk, testcheck.Must(plan.ReadTestResults(trunk))(t)))(t)
			if current("cuda", "./"+tc.pkg, key) {
				t.Error("test kept stale credit")
			}
			if tc.name != "TestDirect" {
				holds, _, err := ExecutionHolds(t.Context(), root)("", base, testcheck.Must(plan.ReadTestReach(trunk))(t)[key])
				testcheck.NoError(t, err)
				if holds {
					t.Error("cell kept stale credit")
				}
			}
		})
	}
}
