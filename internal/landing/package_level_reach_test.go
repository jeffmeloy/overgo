package landing

import (
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestANonGoFileOrPureImportReachesOnlyItsPackagesTests: package kernel embeds ops.ptx in its exported
// OpsPTX and sm80/ops_sm80.ptx, a directory of no Go, in opsSM80, which Load reads and Version does not, holds
// notes.json, which no Go embeds, and links crypto/sha256 through hashing; package server imports kernel, its Modules
// naming kernel.OpsPTX, and its test TestManifest reads ops.ptx by path.
const (
	levelKernel  = "internal/kernel/kernel.go"
	levelImports = "import (\n\t_ \"embed\"\n\n\t\"fixture/internal/hashing\"\n)"
	levelCode    = "package kernel\n\n" + levelImports + "\n\n// OpsPTX is the kernels' module.\n//\n//go:embed ops.ptx\nvar OpsPTX []byte\n\n" +
		"var (\n\t//go:embed sm80/ops_sm80.ptx\n\topsSM80 []byte\n)\n\n" +
		"// Load loads the modules.\nfunc Load() int { return len(OpsPTX) + len(opsSM80) + hashing.Size() }\n\n" +
		"// Version is the kernels' version.\nfunc Version() int { return 1 }\n"
	levelLoad   = "return len(OpsPTX) + len(opsSM80) + hashing.Size()"
	levelServer = "//go:build cudatest\n\npackage server\n\nimport (\n\t\"os\"\n\t\"path/filepath\"\n\t\"testing\"\n)\n\n" +
		"func TestServe(t *testing.T) { _ = Serve() }\n\nfunc TestModules(t *testing.T) { _ = Modules() }\n\n" +
		"func TestManifest(t *testing.T) {\n\t_, _ = os.ReadFile(filepath.Join(\"..\", \"kernel\", \"ops.ptx\"))\n\t_ = Serve()\n}\n"
)

// TestANonGoFileOrPureImportReachesOnlyItsPackagesTests holds the one rule over records (CurrentTestsAt) to what a
// package's data and its imports owe, one row a change over the fixture, whose tests passed at its base, each judged by
// what it executed (SQA-740: any non-Go file of a Go package, and any import added or removed, had changed its package
// at its level, so every test whose binary linked the package was owed, 163 browser tests a landing that none of them
// executed). A file of a package's directory that no Go embeds owes the tests that executed the package; one a
// //go:embed directive fills a variable with, beneath the package or in a directory of no Go beneath it, owes the tests
// that executed a function naming the variable, in its package or another, and not those that executed only the
// package's other functions; and a test whose code spells the file's name, reading it by path, is owed wherever it is.
// A changed //go:embed line changes its variable so. An import of a package that runs nothing as it initializes, or of
// one the binary links already, or a new package's own imports, which no binary of the base linked, owe only the tests
// that executed what changed beside it; one that links a package that registers as it initializes, the module's or the
// toolchain's, owes every test whose binary links the package, and so does a file a build compiles beside its Go
// (assembly), as its lane's package reach decides.
func TestANonGoFileOrPureImportReachesOnlyItsPackagesTests(t *testing.T) {
	// Serial: the data root is set to one of the test's own.
	t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", levelKernel: levelCode,
		"internal/kernel/ops.ptx": "ops 1\n", "internal/kernel/sm80/ops_sm80.ptx": "ops sm80 1\n", "internal/kernel/notes.json": "{}\n",
		"internal/kernel/kernel_cuda_test.go": "//go:build cudatest\n\npackage kernel\n\nimport \"testing\"\n\nfunc TestLoad(t *testing.T) { _ = Load() }\n\n" +
			"func TestVersion(t *testing.T) { _ = Version() }\n",
		"internal/hashing/hashing.go": "package hashing\n\nimport \"crypto/sha256\"\n\n// Size is a digest's size.\nfunc Size() int { return sha256.Size }\n",
		"internal/pure/pure.go":       "package pure\n\n// Twice doubles.\nfunc Twice(x int) int { return 2 * x }\n",
		"internal/reg/reg.go": "package reg\n\n// Registered is what registers as the package initializes.\nvar Registered = map[string]bool{}\n\n" +
			"func init() { Registered[\"reg\"] = true }\n",
		"internal/server/server.go": "package server\n\nimport \"fixture/internal/kernel\"\n\n// Serve serves.\nfunc Serve() int { return 1 }\n\n" +
			"// Modules counts the kernels' bytes.\nfunc Modules() int { return len(kernel.OpsPTX) }\n",
		"internal/server/server_cuda_test.go": levelServer,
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
	}
	key := func(directory, test string) string { return plan.PassedTest("fixture/"+directory, test) }
	for directory, tests := range executed {
		for test, function := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(root, map[string]plan.TestResult{key(directory, test): plan.TestResult{Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(root, map[string]plan.ExecutedReach{
				key(directory, test): {Functions: []string{function}, Commit: base, Machine: machine}}))
		}
	}
	every := []string{"TestLoad", "TestManifest", "TestModules", "TestServe", "TestVersion"}
	withImport := func(spec, load string) string {
		return strings.Replace(strings.Replace(levelCode, "\n\n\t\"fixture/internal/hashing\"", "\n\n\t\"fixture/internal/hashing\"\n\t"+spec, 1), levelLoad, load, 1)
	}
	for _, row := range []struct {
		name  string
		edits map[string]string
		added []string
		owed  []string
	}{
		{name: "nothing"},
		{name: "a file a //go:embed fills an exported variable with", edits: map[string]string{"internal/kernel/ops.ptx": "ops 2\n"},
			owed: []string{"TestLoad", "TestManifest", "TestModules"}},
		{name: "an embedded file in a directory of no Go", edits: map[string]string{"internal/kernel/sm80/ops_sm80.ptx": "ops sm80 2\n"}, owed: []string{"TestLoad"}},
		{name: "a data file of the package no Go embeds", edits: map[string]string{"internal/kernel/notes.json": "{\"kept\": true}\n"},
			owed: []string{"TestLoad", "TestVersion"}},
		{name: "a //go:embed line", edits: map[string]string{levelKernel: strings.Replace(levelCode, "//go:embed ops.ptx", "//go:embed ops_v2.ptx", 1),
			"internal/kernel/ops_v2.ptx": "ops 2\n"}, added: []string{"internal/kernel/ops_v2.ptx"}, owed: []string{"TestLoad", "TestModules"}},
		{name: "an import of a module package that runs nothing as it initializes",
			edits: map[string]string{levelKernel: withImport(`"fixture/internal/pure"`, "return pure.Twice(len(OpsPTX)) + len(opsSM80) + hashing.Size()")},
			owed:  []string{"TestLoad"}},
		{name: "an import of a standard package that registers, linked already",
			edits: map[string]string{levelKernel: withImport(`"crypto/sha256"`, "return len(OpsPTX) + len(opsSM80) + hashing.Size() + sha256.BlockSize")},
			owed:  []string{"TestLoad"}},
		{name: "an import of a new package whose imports the package links already", edits: map[string]string{
			levelKernel:               withImport(`"fixture/internal/fresh"`, "return len(OpsPTX) + len(opsSM80) + hashing.Size() + fresh.Block()"),
			"internal/fresh/fresh.go": "package fresh\n\nimport \"crypto/sha256\"\n\n// Block is a digest's block.\nfunc Block() int { return sha256.BlockSize }\n"},
			added: []string{"internal/fresh/fresh.go"}, owed: []string{"TestLoad"}},
		{name: "an import of a module package that registers", edits: map[string]string{levelKernel: withImport(`_ "fixture/internal/reg"`, levelLoad)}, owed: every},
		{name: "an import of a standard package that registers", edits: map[string]string{levelKernel: withImport(`_ "image/png"`, levelLoad)}, owed: every},
		{name: "an assembly file", edits: map[string]string{"internal/kernel/ops.s": "// The kernels' assembly.\n"}, added: []string{"internal/kernel/ops.s"}, owed: every},
	} {
		t.Run(row.name, func(t *testing.T) {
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
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", root, testcheck.Must(plan.ReadTestResults(root))(t)))(t)
			var owed []string
			for directory, tests := range executed {
				for test := range tests {
					if !current("cuda", "./"+directory, key(directory, test)) {
						owed = append(owed, test)
					}
				}
			}
			if slices.Sort(owed); !slices.Equal(owed, row.owed) {
				t.Errorf("the change makes %v owed; want %v", owed, row.owed)
			}
		})
	}
}
