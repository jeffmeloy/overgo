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

// The fixture of TestATestdataChangeReachesOnlyTheTestsThatReadIt. Package flow's test reads its testdata's
// reference.json by name and walks the rest of its testdata by names the census cannot follow (unbound, from a test),
// files of every kind the census had measured none of among them: a capture script, a chat template, a grammar, a
// picture, a reference source, an Arrow table, an export template, a model and a Go fixture no package compiles.
// Package imp imports flow, and its test runs flow's code, reading none of them. Package pins reads flow's export
// template by path in its production code. Package emb embeds its own testdata's text, which user2's test runs through
// emb's code.
const (
	testdataFlow  = "package flow\n\n// Step steps.\nfunc Step(s string) string { return s }\n"
	testdataImp   = "package imp\n\nimport \"fixture/internal/flow\"\n\n// Use uses flow.\nfunc Use(s string) string { return flow.Step(s) }\n"
	testdataPins  = "package pins\n\nimport \"os\"\n\n// Pins reads flow's export template.\nfunc Pins() ([]byte, error) { return os.ReadFile(\"internal/flow/testdata/export.yaml\") }\n"
	testdataEmb   = "package emb\n\nimport _ \"embed\"\n\n//go:embed testdata/emb.txt\nvar text string\n\n// Text is the embedded text.\nfunc Text() string { return text }\n"
	testdataUser2 = "package user2\n\nimport \"fixture/internal/emb\"\n\n// Use uses emb.\nfunc Use() string { return emb.Text() }\n"
	testdataFlowT = "//go:build cudatest\n\npackage flow\n\nimport (\n\t\"io/fs\"\n\t\"os\"\n\t\"path/filepath\"\n\t\"testing\"\n)\n\n" +
		"func TestFlow(t *testing.T) {\n\t_, _ = os.ReadFile(\"testdata/reference.json\")\n" +
		"\t_ = filepath.WalkDir(\"testdata\", func(string, fs.DirEntry, error) error { return nil })\n\t_ = Step(\"\")\n}\n" +
		`func TestListing(t *testing.T) { _, _ = os.ReadDir(".") }
func readFrame(name string) { _, _ = os.ReadFile(filepath.Join("../..", filepath.Join("fixtures/frames", name+".json"))) }
func TestFrame(t *testing.T) { readFrame("one") }
func TestJoined(t *testing.T) { _, _ = os.ReadFile(filepath.Join("..", "..", "fixtures", "moss", gradient)) }
func TestPrefix(t *testing.T) { _, _ = os.ReadFile("../../" + ("fixtures/frames/" + t.Name() + ".json")) }
`
)

// TestATestdataChangeReachesOnlyTheTestsThatReadIt holds the re-test's one rule over records (CurrentTestsAt) and the
// gate's lanes (discover) to what a change beneath a package's testdata reaches (testdata-reach): the tests that read
// it, bound or unbound, and those that ran the production code of a package that reads it, never the importers of the
// package it lies beneath, whose builds compile none of it. The census measured none of the 25 tracked files of 9 kinds
// beneath testdata outside its extensions, and a test's unbound read counted as its package's production code:
// e9d7a1d53 added internal/routedlm/testdata/sensenova_euler_step_oracle.py, which routedlm's tests alone read, and 8
// cmd/evaluate passes that executed nothing it changed ran again, reached through routedlm. So a change to any of
// flow's files of those kinds, its Go fixture, a reference only its walk reads, or a deletion, owes flow's TestFlow
// alone; to the export template pins reads in production, TestFlow and TestPins; never imp's TestImp. A file a package
// embeds is compiled into it, and owes every test that ran the embedding code, as before.
func TestATestdataChangeReachesOnlyTheTestsThatReadIt(t *testing.T) {
	// Serial: the data root is set to one of the test's own.
	t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	cudaTest := func(pkg, body string) string {
		return "//go:build cudatest\n\npackage " + pkg + "\n\nimport \"testing\"\n\n" + body + "\n"
	}
	kinds := map[string]string{
		"oracle.py": "print(1)\n", "chat.jinja": "{{ messages }}\n", "grammar.gbnf": "root ::= \"a\"\n", "frame.png": "\x89PNG\r\n",
		"capture.cpp": "int main() {}\n", "rows.arrow": "ARROW1\x00", "export.yaml": "pairs: 1\n", "tiny.gguf": "GGUF\x03",
		"skip/skip_test.go": "package skip\n", "walked.json": "{\"walked\": 1}\n",
	}
	files := map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", "internal/flow/flow.go": testdataFlow, "internal/flow/flow_cuda_test.go": testdataFlowT,
		"internal/flow/constants_test.go":       "package flow\nconst gradient = \"gradient.bin\"\n",
		"fixtures/frames/one.json":              "{}\n",
		"fixtures/moss/gradient.bin":            "bytes",
		"fixtures/moss/unused.bin":              "unused",
		"internal/flow/testdata/reference.json": "{\"reference\": 1}\n",
		"internal/imp/imp.go":                   testdataImp, "internal/imp/imp_cuda_test.go": cudaTest("imp", "func TestImp(t *testing.T) { _ = Use(\"\") }"),
		"internal/pins/pins.go": testdataPins, "internal/pins/pins_cuda_test.go": cudaTest("pins", "func TestPins(t *testing.T) { _, _ = Pins() }"),
		"internal/emb/emb.go": testdataEmb, "internal/emb/testdata/emb.txt": "embedded\n",
		"internal/emb/emb_cuda_test.go": cudaTest("emb", "func TestEmb(t *testing.T) { _ = Text() }"),
		"internal/user2/user2.go":       testdataUser2, "internal/user2/user2_cuda_test.go": cudaTest("user2", "func TestUser2(t *testing.T) { _ = Use() }"),
	}
	for name, content := range kinds {
		files["internal/flow/testdata/"+name] = content
	}
	writeModule(t, root, files)
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	// executed are the tests by package directory, each with the functions its pass executed.
	executed := map[string]map[string][]string{
		"internal/flow": {"TestFlow": {"internal/flow/flow.go Step"}, "TestListing": {"internal/flow/flow.go Step"},
			"TestFrame": {"internal/flow/flow.go Step"}, "TestJoined": {"internal/flow/flow.go Step"}, "TestPrefix": {"internal/flow/flow.go Step"}},
		"internal/imp":   {"TestImp": {"internal/imp/imp.go Use", "internal/flow/flow.go Step"}},
		"internal/pins":  {"TestPins": {"internal/pins/pins.go Pins"}},
		"internal/emb":   {"TestEmb": {"internal/emb/emb.go Text"}},
		"internal/user2": {"TestUser2": {"internal/user2/user2.go Use", "internal/emb/emb.go Text"}},
	}
	key := func(directory, test string) string { return plan.PassedTest("fixture/"+directory, test) }
	for directory, tests := range executed {
		for test, functions := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key(directory, test): {Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key(directory, test): {Functions: functions, Commit: base, Machine: machine}}))
		}
	}
	cuda := lane{name: "cuda", tags: cudaTag, packages: []string{"./internal/emb", "./internal/flow", "./internal/imp", "./internal/pins", "./internal/user2"}}
	type change struct {
		name    string
		edits   map[string]string
		deleted []string
		owed    []string
		lane    []string
	}
	rows := []change{{name: "nothing"}}
	for _, name := range slices.Sorted(maps.Keys(kinds)) {
		owed, lane := []string{"TestFlow"}, []string{"./internal/flow"}
		if name == "export.yaml" {
			owed, lane = []string{"TestFlow", "TestPins"}, []string{"./internal/flow", "./internal/pins"}
		}
		rows = append(rows, change{name: "flow's " + name, edits: map[string]string{"internal/flow/testdata/" + name: kinds[name] + "changed\n"}, owed: owed, lane: lane})
	}
	rows = append(rows,
		change{name: "computed frame", edits: map[string]string{"fixtures/frames/one.json": "{\"changed\": true}\n"}, owed: []string{"TestFrame", "TestPrefix"}, lane: []string{"./internal/flow"}},
		change{name: "computed frame deleted", deleted: []string{"fixtures/frames/one.json"}, owed: []string{"TestFrame", "TestPrefix"}, lane: []string{"./internal/flow"}},
		change{name: "constant basename", edits: map[string]string{"fixtures/moss/gradient.bin": "changed"}, owed: []string{"TestJoined"}, lane: []string{"./internal/flow"}},
		change{name: "unread sibling", edits: map[string]string{"fixtures/moss/unused.bin": "changed"}},
		change{name: "flow's capture deleted", deleted: []string{"internal/flow/testdata/oracle.py"}, owed: []string{"TestFlow"}, lane: []string{"./internal/flow"}},
		change{name: "emb's embedded text", edits: map[string]string{"internal/emb/testdata/emb.txt": "embedded again\n"}, owed: []string{"TestEmb", "TestUser2"},
			lane: []string{"./internal/emb", "./internal/user2"}})
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			t.Cleanup(func() {
				git("checkout", "-q", "--", ".")
			})
			for _, path := range slices.Sorted(maps.Keys(row.edits)) {
				testcheck.WriteTextFile(t, root, path, row.edits[path])
			}
			for _, path := range row.deleted {
				testcheck.NoError(t, os.Remove(filepath.Join(root, filepath.FromSlash(path))))
			}
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			var owed []string
			for directory, tests := range executed {
				for test := range tests {
					if !current("cuda", "./"+directory, key(directory, test)) {
						owed = append(owed, test)
					}
				}
			}
			if slices.Sort(owed); !slices.Equal(owed, row.owed) {
				t.Errorf("the re-test owes %v; want %v", owed, row.owed)
			}
			paths := slices.Concat(slices.Sorted(maps.Keys(row.edits)), row.deleted)
			if len(paths) == 1 && paths[0] == "fixtures/frames/one.json" {
				key := key("internal/flow", "TestFrame")
				results := testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)
				holds := StillHolds(t.Context(), root, results, plan.CurrentDataDigest, func(string) ([]string, error) { return paths, nil }, nil, nil)
				if got := holds("cuda", "./internal/flow", key); got.Holds || got.Fallback != "" || !strings.Contains(got.Due, paths[0]) {
					t.Errorf("package reach for %s = %+v", paths[0], got)
				}
			}
			reached := testcheck.Must(discover(root, nil, cuda))(t)(cuda, paths)
			if got := slices.Sorted(slices.Values(reached.packages)); !slices.Equal(got, row.lane) && len(got)+len(row.lane) > 0 {
				t.Errorf("the gate's lane runs %v for the change (%s); want %v", got, reached.by, row.lane)
			}
		})
	}
}
