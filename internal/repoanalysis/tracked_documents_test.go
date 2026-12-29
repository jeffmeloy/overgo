package repoanalysis

import (
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// ValidateTrackedDocuments refuses every tracked document nothing reads.
func ValidateTrackedDocuments(census []TrackedDocument) error {
	var findings []error
	live := LiveDocuments(census)
	for _, document := range census {
		if !live[document.Path] {
			findings = append(findings, fmt.Errorf("tracked document %s has no reader: no package, test, embed or read document names it; give it a reader or delete it", document.Path))
		}
	}
	return errors.Join(findings...)
}

// TestEveryTrackedFileHasAReader holds every document in the checkout --
// tracked, or untracked and not ignored, wherever it is -- to a reader: a
// package or test that names or embeds it, the tool that writes it, a read
// document that names it, or being an entry document or license notice a
// person opens. A stray document fails here, and so does one that loses its
// last reader.
func TestEveryTrackedFileHasAReader(t *testing.T) {
	t.Parallel()
	census := testcheck.Must(liveDocuments())(t)
	testcheck.NoError(t, ValidateTrackedDocuments(census))
	t.Logf("documents=%d all read", len(census))
}

// TestEveryFixtureHasAReader holds every file beneath the fixtures folder,
// whatever its type, to a reader, as a document is held: a golden tensor that
// lost its test is megabytes nobody opens, and nothing said so while only the JSON
// beside it was measured. In a census of invented files, a tensor a test names
// by its file name is read, and so is one that only a read manifest names; one
// that nothing names is refused; and so is one that only a directory covers,
// whether a test joins that directory to a name from its table or a package
// writes the folder's own bare name, as a list of the repository's roots does.
// A file that is no text is never opened to look for the names it carries.
// Then the real checkout: the census covers every fixture git lists there,
// and each has a reader.
func TestEveryFixtureHasAReader(t *testing.T) {
	t.Parallel()
	const fixtures = "fixtures/"
	snapshot := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
		"internal/golden/golden_test.go": []byte(`package golden
func TestGolden(t *testing.T) { load("fixtures/model/latent.f32le"); open("fixtures/model/manifest.json"); join("fixtures/joined", row.Name); bare := "stray.sum"; _ = bare }
`),
		"internal/prose/prose.go": []byte("package prose\nvar roots = []string{\"cmd/\", \"fixtures/\"}\n"),
	}))(t)
	texts := map[string]string{"fixtures/model/manifest.json": `{"weights": "weights.bin"}`}
	census, err := TrackedDocumentCensus(snapshot, []string{
		"fixtures/joined/tensor.bin", "fixtures/model/latent.f32le", "fixtures/model/manifest.json", "fixtures/model/weights.bin", "fixtures/stray.sum",
	})
	if err == nil {
		err = DocumentReferences(census, func(document string) ([]byte, error) {
			text, isText := texts[document]
			if !isText {
				return nil, fmt.Errorf("%s is no text, and was opened to look for the names it carries", document)
			}
			return []byte(text), nil
		})
	}
	testcheck.NoError(t, err)
	var refused []string
	for _, finding := range unwrapFindings(ValidateTrackedDocuments(census)) {
		refused = append(refused, strings.Fields(finding.Error())[2])
	}
	if want := []string{"fixtures/joined/tensor.bin", "fixtures/stray.sum"}; !slices.Equal(refused, want) {
		t.Errorf("the census refuses %q, want %q: the fixture nothing names and the one only a directory covers, and neither the one a test names nor the one a read manifest names", refused, want)
	}

	listed := testcheck.Must(checkoutFiles(t.Context(), "../..", []string{fixtures}))(t)
	checkout := testcheck.Must(liveDocuments())(t)
	live, covered := LiveDocuments(checkout), 0
	for _, document := range checkout {
		if !strings.HasPrefix(document.Path, fixtures) {
			continue
		}
		covered++
		if !live[document.Path] {
			t.Errorf("the fixture %s has no reader: no package, test, embed or read document names it; give it a reader or delete it", document.Path)
		}
	}
	if covered != len(listed) || covered == 0 {
		t.Fatalf("the census covers %d of the %d files the checkout holds beneath %s, want every one of them", covered, len(listed), fixtures)
	}
	if !t.Failed() {
		t.Logf("fixtures=%d all read", covered)
	}
}

// TestTrackedDocumentCensusFollowsTheName pins how a document's name reaches
// the census from source. A writer is a call named as a file writer is -- a
// function, never a method on a stream -- whose arguments carry the name: as a
// literal, through a package-level constant declared in another file, through
// an imported package's constant, or through a local variable. Every other
// naming is a read, a test's included: a test that opens a document reads it,
// and what a test writes makes no writer. A go:embed pattern reads what it
// matches; a test's bare stem word matches nothing. A name inside a longer file name, a variable of
// another function and an import path name nothing, and a directory names
// what is beneath it only in production source, which may walk it -- a test
// joins a directory to a file name of its own, and the directory alone would
// pass off a stray as read. A reader whose tests alone name a document is its
// test reader (T), and a go:embed pattern of a test reads what it matches, a
// directory included. A package that reads beneath a directory by a name it
// computes leaves what it reads there unbound (U): a directory it lists, a join
// of literals a computed name follows, a literal directory a computed name is
// concatenated or formatted onto, of what ends in the literal after it, and "."
// handed to a directory reader; a path of dots and slashes alone, and a
// package's directory named as a package, read nothing.
func TestTrackedDocumentCensusFollowsTheName(t *testing.T) {
	// Serial: AllocsPerRun measures process-wide allocation counts.
	t.Run("recorder reads", func(t *testing.T) {
		tree := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
			"internal/paths/paths.go": []byte("package paths\nconst File = \"docs/table.json\"\n"),
			"cmd/tool/main.go": []byte(`package main
import ("os"; "overgo/internal/paths")
func record() { os.WriteFile(paths.File, nil, 0600) }
func compare() { target := paths.File; os.ReadFile(target) }
func check() { os.ReadFile("docs/table.json") }
func other() {}
`),
			"internal/scan/main.go": []byte(`package scan
import "os"
func save() { os.WriteFile("docs/table.json", nil, 0600) }
func load() { os.ReadFile("docs/table.json") }
func scan(file string) { os.ReadFile("docs/" + file + ".json") }
`),
			"docs/main.go": []byte(`package docs
import ("os"; _ "embed")
//go:embed table.json
var table []byte
func save() { os.WriteFile("docs/table.json", table, 0600) }
func load() { os.ReadFile("docs/table.json") }
`),
		}))(t)
		const file = "docs/table.json"
		got := DocumentReaches(testcheck.Must(TrackedDocumentCensus(tree, []string{file}))(t))[file]
		if !slices.Equal(got.ProductionDeclarations["cmd/tool"], []string{"check", "compare"}) {
			t.Fatalf("lost recorder readers: %+v", got)
		}
		for _, pkg := range []string{"docs", "internal/scan"} {
			if !slices.Contains(got.Production, pkg) || len(got.ProductionDeclarations[pkg]) != 0 {
				t.Errorf("failed to keep package reach for %s: %+v", pkg, got)
			}
		}
	})
	t.Run("status paths and package selectors", func(t *testing.T) {
		tree := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
			"cmd/tool/main.go": []byte("package main\n"),
			"internal/status/status.go": []byte(`package status
func inputs(file, command string) {
	switch file { case ".github": return }
	if file == "README.md" { list("./" + command) }
}
`),
			"internal/read/read.go": []byte(`package read
func load(name string) {
	if read("README.md") == "" { read(".github/protection.json") }
	read("./testdata/" + name)
 read("./cmd/" + name)
}
`),
		}))(t)
		docs := []string{"README.md", ".github/protection.json", "cmd/tool/testdata/a.json", "internal/read/testdata/b.json"}
		reaches := DocumentReaches(testcheck.Must(TrackedDocumentCensus(tree, docs))(t))
		for _, name := range docs {
			got := reaches[name]
			if slices.Contains(got.Production, "internal/status") || slices.Contains(got.Unbound, "internal/status") {
				t.Errorf("%s treated as a status reader's input: %+v", name, got)
			}
		}
		for _, name := range docs[:2] {
			if !slices.Contains(reaches[name].Production, "internal/read") {
				t.Errorf("lost direct read of %s", name)
			}
		}
		for _, name := range docs[2:] {
			if !slices.Contains(reaches[name].Unbound, "internal/read") {
				t.Errorf("lost computed testdata read %s", name)
			}
		}
	})
	t.Run("computed fixtures and directory listings", func(t *testing.T) {
		tree := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
			"internal/reader/paths.go": []byte("package reader\nconst bank = \"frozen-inputs\"\n"),
			"internal/reader/read_test.go": []byte(`package reader
func check(run, section string) { open(testcheck.FixturePath(t, filepath.Join("fixtures/records", run, section+".json"))) }
func TestOne() { open(testcheck.FixturePath(t, "fixtures/records/" + part + ".json")) }
func TestDocs() { open(filepath.Join("docs", "schemas", name)) }
func TestNested() { open(filepath.Join(root, "docs/schemas/" + name)) }
func TestAssets() { open("assets/images/" + name) }
func TestHere() { os.ReadDir(".") }
func TestList() { os.ReadDir("testdata") }
func TestWalk() { filepath.WalkDir("testdata", visit) }
func TestBank() { open(filepath.Join(testcheck.RepoRoot(t), "fixtures", bank, name)) }
func TestShadow(bank string) { open(filepath.Join("fixtures", "other", bank)) }
`),
		}))(t)
		want := map[string][]string{
			"fixtures/records/seed/a.json": {"TestOne", "check"},
			"fixtures/records/seed/a.bin":  nil,
			"fixtures/other/a.bin":         {"TestShadow"},
			"fixtures/frozen-inputs/a.bin": {"TestBank"},
			"docs/schemas/a.json":          {"TestDocs", "TestNested"},
			"assets/images/a.png":          {"TestAssets"},
			"internal/reader/top.json":     {"TestHere"},
			"internal/reader/testdata/a":   {"TestList", "TestWalk"},
			"internal/reader/testdata/d/b": {"TestWalk"},
		}
		documents := slices.Sorted(maps.Keys(want))
		reaches := DocumentReaches(testcheck.Must(TrackedDocumentCensus(tree, documents))(t))
		for _, name := range documents {
			reach := reaches[name]
			if got := reach.TestDeclarations["internal/reader"]; !slices.Equal(got, want[name]) || slices.Contains(reach.UnboundTests, "internal/reader") != (len(want[name]) != 0) {
				t.Errorf("%s: got %+v, want computed reads from %v", name, reach, want[name])
			}
		}
	})
	// Growing an unrelated subtree must cost fewer allocations for scoped
	// reads than for a single reader that really visits every new document.
	var scoped strings.Builder
	for i := range 64 {
		fmt.Fprintf(&scoped, "open(filepath.Join(\"testdata/%d\", name))\n", i)
	}
	growth := func(body string, whole bool) float64 {
		source := "package reader\nfunc TestRead(t *testing.T) { for name := range files() {\n" + body + "\n} }"
		tree := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
			"internal/reader/read_test.go": []byte(source),
		}))(t)
		docs := []string{"internal/reader/testdata/0/row.json"}
		allocs := func() float64 {
			var got []TrackedDocument
			count := testing.AllocsPerRun(1, func() {
				got = testcheck.Must(TrackedDocumentCensus(tree, docs))(t)
			})
			for i, doc := range got {
				if slices.Contains(doc.UnboundTests, "internal/reader") != (i == 0 || whole) {
					t.Fatalf("whole=%t: unexpected test reach for %s: %v", whole, doc.Path, doc.UnboundTests)
				}
			}
			return count
		}
		before := allocs()
		for i := range 128 {
			docs = append(docs, fmt.Sprintf("fixtures/other/%d.json", i))
		}
		return allocs() - before
	}
	if local, all := growth(scoped.String(), false), growth(`open(filepath.Join("..", "..", name))`, true); local >= all {
		t.Fatalf("unrelated files added %.0f allocations for scoped reads, want fewer than a whole checkout read (%.0f)", local, all)
	}
	snapshot := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
		"cmd/report/paths.go":    []byte("package main\nconst reportPath = \"docs/REPORT.md\"\n"),
		"internal/pins/paths.go": []byte("package pins\nconst pinsPath = \"docs/verification/exact-pins.json\"\n"),
		"internal/pins/pins.go": []byte(`package pins
import ("os"; "path/filepath")
func load(root string) { os.ReadFile(filepath.Join(root, pinsPath)) }
func save(root string) {
	os.WriteFile(filepath.Join(root, pinsPath), nil, 0)
	os.WriteFile("docs/generated.json", nil, 0)
}
`),
		"internal/pins/pins_test.go": []byte(`package pins
func TestRead() { load("docs/generated.json") }
`),
		"cmd/report/main.go": []byte(`package main
import (
	"overgo/internal/atomicfile"
	"overgo/internal/clioptions"
	"overgo/internal/owner"
)
func run() error {
	if err := clioptions.OutputGenerated(nil, reportPath, false, true, "stale", nil); err != nil { return err }
	target := filepath.Join(root, owner.LedgerPath)
	return atomicfile.Write(target, nil, 0)
}
func other() { target := "docs/baseline.json"; _ = target }
func stream(w io.Writer) { w.Write([]byte("see docs/notes.md")) ; load("docs/model_report.json") }
`),
		"internal/owner/owner.go":   []byte("package owner\nconst LedgerPath = \"docs/ledger.json\"\nfunc Load() { read(LedgerPath) }\n"),
		"internal/reader/reader.go": []byte("package reader\nimport _ \"docs/imported.json\"\nvar pattern = \"docs/receipts/*.json\"\nvar samples = \"docs/samples\"\n"),
		"internal/reader/reader_test.go": []byte(`package reader
import "os"
func TestGolden(t *testing.T) { os.WriteFile("docs/golden.json", nil, 0); open("docs/tested.json"); join("docs/receipts", row.Name) }
`),
		"internal/policy/policy.go":            []byte("package policy\nimport _ \"embed\"\n//go:embed rules.json\nvar rules []byte\n"),
		"internal/fixtures/fixtures_test.go":   []byte("package fixtures\nfunc TestBlocks(t *testing.T) { load(\"fixtures/blocks/resblock.json\") }\n"),
		"internal/fixtures/stray_name_test.go": []byte("package fixtures\nvar _ = \"unused\"\nvar _ = \"a sentence mentioning unused\"\n"),
		"internal/production/production.go":    []byte("package production\nvar word = \"orphan\"\n"),
		"internal/walk/walk_test.go": []byte(`package walk
func TestWalk(t *testing.T) {
	os.ReadDir("testdata/listed"); load(filepath.Join("testdata", "rows", row.Name+".json")); load("golden/" + name + ".bin")
	load(fmt.Sprintf("formatted/%s.json", name)); _ = "../.."; _ = "internal/reader"
}
`),
		"internal/walk/embed_test.go":    []byte("package walk\nimport \"embed\"\n//go:embed testdata/embedded\nvar embedded embed.FS\n"),
		"internal/listed/listed.go":      []byte("package listed\nfunc List() { os.ReadDir(\".\") }\n"),
		"internal/listed/listed_test.go": []byte("package listed\nfunc TestList(t *testing.T) { open(\"testdata/known.json\") }\n"),
		"internal/globs/globs_test.go":   []byte("package globs\nfunc TestFiles(t *testing.T) { filepath.Glob(\"testdata/*.jinja\") }\n"),
	}))(t)
	documents := []string{
		"docs/REPORT.md", "docs/baseline.json", "docs/golden.json", "docs/imported.json",
		"docs/ledger.json", "docs/model_report.json", "docs/notes.md", "docs/receipts/run.json", "docs/receipts/stray.txt", "docs/samples/a.png",
		"docs/tested.json", "docs/generated.json", "docs/verification/exact-pins.json", "fixtures/blocks/resblock.json", "fixtures/blocks/unused.json", "fixtures/orphan.json",
		"internal/listed/testdata/known.json", "internal/policy/rules.json", "internal/walk/formatted/e.json", "internal/walk/golden/d.bin",
		"internal/walk/golden/d.json", "internal/walk/named.json", "internal/walk/testdata/embedded/g.json", "internal/walk/testdata/listed/a.json",
		"internal/walk/testdata/rows/b.json", "report.json", "internal/globs/testdata/a.jinja", "internal/globs/testdata/nested/b.jinja",
	}
	census := testcheck.Must(TrackedDocumentCensus(snapshot, documents))(t)
	pins := DocumentReaches(census)["docs/verification/exact-pins.json"]
	if !slices.Contains(pins.ProductionDeclarations["internal/pins"], "load") {
		t.Fatalf("missing reader of generated pins: %+v", pins)
	}
	var measured []string
	for _, document := range census {
		line := document.Path + " W=" + strings.Join(document.Writers, ",") + " R=" + strings.Join(document.Readers, ",")
		for _, column := range []struct {
			name     string
			packages []string
		}{{" T=", document.Tests}, {" U=", document.Unbound}} {
			if len(column.packages) > 0 {
				line += column.name + strings.Join(column.packages, ",")
			}
		}
		measured = append(measured, line)
	}
	want := []string{
		"docs/REPORT.md W=cmd/report R=",
		"docs/baseline.json W= R=cmd/report",
		"docs/golden.json W= R=internal/reader T=internal/reader",
		"docs/imported.json W= R=",
		"docs/ledger.json W=cmd/report R=internal/owner",
		"docs/model_report.json W= R=cmd/report",
		"docs/notes.md W= R=cmd/report",
		"docs/receipts/run.json W= R=internal/reader",
		"docs/receipts/stray.txt W= R=",
		"docs/samples/a.png W= R=internal/reader",
		"docs/tested.json W= R=internal/reader T=internal/reader",
		"docs/generated.json W=internal/pins R=internal/pins T=internal/pins",
		"docs/verification/exact-pins.json W=internal/pins R=internal/pins",
		"fixtures/blocks/resblock.json W= R=internal/fixtures T=internal/fixtures",
		"fixtures/blocks/unused.json W= R=",
		"fixtures/orphan.json W= R=",
		"internal/listed/testdata/known.json W= R=internal/listed T=internal/listed",
		"internal/policy/rules.json W= R=internal/policy",
		"internal/walk/formatted/e.json W= R= U=internal/walk",
		"internal/walk/golden/d.bin W= R= U=internal/walk",
		"internal/walk/golden/d.json W= R=",
		"internal/walk/named.json W= R=",
		"internal/walk/testdata/embedded/g.json W= R=internal/walk T=internal/walk",
		"internal/walk/testdata/listed/a.json W= R= U=internal/walk",
		"internal/walk/testdata/rows/b.json W= R= U=internal/walk",
		"report.json W= R=",
		"internal/globs/testdata/a.jinja W= R=internal/globs T=internal/globs",
		"internal/globs/testdata/nested/b.jinja W= R=",
	}
	if !slices.Equal(measured, want) {
		t.Fatalf("census:\n%s\nwant:\n%s", strings.Join(measured, "\n"), strings.Join(want, "\n"))
	}
}

// TestAComputedReadAcrossPackagesLeavesItsDocumentsUnproven holds the census to what a name it cannot follow reads when
// the code that makes the name is not the test that runs it. A helper of one package that completes a test's stem in
// a directory of its own, as "testdata/" + name + ".json", reads in the directory of whichever test runs it, so the
// document is unbound in the package whose test links the helper; one that completes the stem from the checkout's root
// reads anywhere. A test that joins the checkout's root -- as a function that returns the directory holding go.mod
// finds it, or as a literal climbing to it -- to a name it computes, none of it a literal, a parameter or a
// declaration of a package, reads the whole checkout, and every document is unbound in it but one it also reads by
// name, whose reader it is. A helper that joins the root to its caller's name whole reads only what its callers name.
func TestAComputedReadAcrossPackagesLeavesItsDocumentsUnproven(t *testing.T) {
	t.Parallel()
	base := map[string]string{
		"internal/testcheck/paths.go": `package testcheck
func RepoRoot(t testing.TB) string {
	directory := working()
	for !exists(filepath.Join(directory, "go.mod")) { directory = filepath.Dir(directory) }
	return directory
}
func FixturePath(t testing.TB, fixture string) string { return filepath.Join(RepoRoot(t), filepath.FromSlash(fixture)) }
`,
		"internal/golden/golden.go": `package golden
func Load(t testing.TB, name string) []byte { return read(filepath.Join("testdata", name+".json")) }
`,
		"internal/tensor/tensor_test.go": `package tensor
import ("overgo/internal/golden"; "overgo/internal/testcheck")
func TestDecode(t *testing.T) { golden.Load(t, "decoder"); open("testdata/named.bin"); open(testcheck.FixturePath(t, "fixtures/rae/decoder.json")) }
`,
	}
	documents := []string{"fixtures/rae/decoder.json", "fixtures/rae/encoder.json", "internal/tensor/testdata/decoder.json", "internal/tensor/testdata/named.bin"}
	for _, check := range []struct {
		name  string
		added map[string]string
		want  []string
	}{
		{"a helper completes a test's stem in the test's directory", nil, []string{
			"fixtures/rae/decoder.json proven",
			"fixtures/rae/encoder.json proven",
			"internal/tensor/testdata/decoder.json U=internal/tensor",
			"internal/tensor/testdata/named.bin proven",
		}},
		{"a helper completes a test's stem from the checkout's root", map[string]string{
			"internal/golden/fixture.go": `package golden
import "overgo/internal/testcheck"
func Fixture(t testing.TB, stem string) []byte { return read(filepath.Join(testcheck.RepoRoot(t), stem+".json")) }
`,
			"internal/tensor/encoder_test.go": "package tensor\nfunc TestEncode(t *testing.T) { golden.Fixture(t, \"fixtures/rae/encoder\") }\n",
		}, []string{
			"fixtures/rae/decoder.json U=internal/golden",
			"fixtures/rae/encoder.json U=internal/golden",
			"internal/tensor/testdata/decoder.json U=internal/golden,internal/tensor",
			"internal/tensor/testdata/named.bin proven",
		}},
		{"a test reads the whole checkout from the root a finder returns", map[string]string{"internal/survey/survey_test.go": `package survey
import "overgo/internal/testcheck"
func TestEveryDocument(t *testing.T) {
	root := testcheck.RepoRoot(t)
	for _, document := range listed(t.Context(), root) { open(filepath.Join(root, filepath.FromSlash(document))) }
	open("../../fixtures/rae/decoder.json")
}
`}, []string{
			"fixtures/rae/decoder.json proven",
			"fixtures/rae/encoder.json U=internal/survey",
			"internal/tensor/testdata/decoder.json U=internal/survey,internal/tensor",
			"internal/tensor/testdata/named.bin U=internal/survey",
		}},
		{"a test reads the whole checkout from a literal climbing to its root", map[string]string{"internal/sweep/sweep_test.go": `package sweep
func TestEveryDocument(t *testing.T) {
	for name := range strings.Lines(listing(t)) { open(filepath.Join("..", "..", strings.TrimSpace(name))) }
}
`}, []string{
			"fixtures/rae/decoder.json U=internal/sweep",
			"fixtures/rae/encoder.json U=internal/sweep",
			"internal/tensor/testdata/decoder.json U=internal/sweep,internal/tensor",
			"internal/tensor/testdata/named.bin U=internal/sweep",
		}},
	} {
		files := map[string][]byte{}
		for name, source := range base {
			files[name] = []byte(source)
		}
		for name, source := range check.added {
			files[name] = []byte(source)
		}
		snapshot := testcheck.Must(gosyntax.Snapshot{}.Overlay(files))(t)
		census := testcheck.Must(TrackedDocumentCensus(snapshot, documents))(t)
		reaches := DocumentReaches(census)
		var measured []string
		for _, document := range census {
			line := document.Path + " proven"
			if !reaches[document.Path].Proven {
				line = document.Path + " U=" + strings.Join(document.Unbound, ",")
			}
			measured = append(measured, line)
		}
		if !slices.Equal(measured, check.want) {
			t.Errorf("%s:\n%s\nwant:\n%s", check.name, strings.Join(measured, "\n"), strings.Join(check.want, "\n"))
		}
	}
}

// TestNoTrackedDocumentIsUnread holds the census to refusing a document that
// nothing reads and to seeing the reads source syntax cannot: a specification
// a tool reads lists its evidence files, and the tool then opens each one, so a
// document is read when a document that is read names it -- by its repository
// path, or by its path from the naming document's own directory, as a report
// writes a link. Reading is followed to a fixed point and starts only from
// what is read: two documents that name only each other are both unread. The
// entry documents and the license notices need no reader; a work record such
// as the plan names what a row will delete and keeps nothing; a name that is
// the tail of a longer file name is no reference.
func TestNoTrackedDocumentIsUnread(t *testing.T) {
	t.Parallel()
	texts := map[string]string{
		"README.md":              "see the [guide](docs/GUIDE.md)",
		"licenses/tool.txt":      "license terms",
		"docs/plan.json":         `{"rationale": "delete docs/stale.md"}`,
		"docs/stale.md":          "old notes",
		"docs/spec.json":         `{"evidence_files": ["docs/runs/evidence.txt"]}`,
		"docs/runs/evidence.txt": "continued in nested.txt; unrelated: other_orphan.txt",
		"docs/runs/nested.txt":   "end of the chain",
		"docs/REPORT.md":         "see the [protocol](protocol.json)",
		"docs/protocol.json":     "{}",
		"docs/runs/orphan.txt":   "see docs/runs/twin.txt",
		"docs/runs/twin.txt":     "see docs/runs/orphan.txt",
		"docs/GUIDE.md":          "a person reads this",
		"stray.json":             "{}",
	}
	census := make([]TrackedDocument, 0, len(texts))
	for document := range texts {
		census = append(census, TrackedDocument{Path: document})
	}
	slices.SortFunc(census, func(left, right TrackedDocument) int { return strings.Compare(left.Path, right.Path) })
	for index := range census {
		switch census[index].Path {
		case "docs/spec.json", "docs/plan.json":
			census[index].Readers = []string{"cmd/tool"}
		case "docs/REPORT.md":
			census[index].Writers = []string{"cmd/tool"}
		}
	}
	err := DocumentReferences(census, func(document string) ([]byte, error) { return []byte(texts[document]), nil })
	testcheck.NoError(t, err)
	var refused []string
	for _, finding := range unwrapFindings(ValidateTrackedDocuments(census)) {
		refused = append(refused, finding.Error())
	}
	slices.Sort(refused)
	want := []string{
		"tracked document docs/runs/orphan.txt has no reader",
		"tracked document docs/runs/twin.txt has no reader",
		"tracked document docs/stale.md has no reader",
		"tracked document stray.json has no reader",
	}
	if len(refused) != len(want) {
		t.Fatalf("findings:\n%s\nwant:\n%s", strings.Join(refused, "\n"), strings.Join(want, "\n"))
	}
	for index, prefix := range want {
		if !strings.HasPrefix(refused[index], prefix) {
			t.Errorf("finding %d = %q, want it to start %q", index, refused[index], prefix)
		}
	}
	if err := DocumentReferences(census, func(string) ([]byte, error) { return nil, os.ErrNotExist }); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a document that cannot be read passed: %v", err)
	}
}

// TestDocumentNamesAreScopedToTheirPath verifies SQA-538: bare basenames and
// stems only resolve to fixtures or package-local files (never files in another
// package such as kernels/README.md or internal/sampledata/testdata/corpus.json),
// and skill.md's direct readers include no browser or CUDA lane packages.
func TestDocumentNamesAreScopedToTheirPath(t *testing.T) {
	t.Parallel()
	snapshot := testcheck.Must(gosyntax.Snapshot{}.Overlay(map[string][]byte{
		"internal/samples/load.go": []byte(`package samples
var _ = "*.json"
var _ = "*.md"
var _ = "fixtures/labels/*.json"
var _ = "local/*.json"
`),
		"internal/webuilane/page_test.go": []byte(`package webuilane
var _ = "README.md"
`),
		"cmd/train/route_test.go": []byte(`package main
var _ = "corpus.json"
var _ = "skill"
`),
		"internal/sampledata/reader_test.go": []byte(`package sampledata
var _ = "corpus.json"
`),
	}))(t)
	census := testcheck.Must(TrackedDocumentCensus(snapshot, []string{
		"README.md", "skill.md", "kernels/README.md", "internal/sampledata/testdata/corpus.json",
		"root.json", "internal/samples/example.json", "internal/samples/local/item.json", "fixtures/labels/item.json",
	}))(t)
	byPath := map[string]TrackedDocument{}
	for _, doc := range census {
		byPath[doc.Path] = doc
	}
	for _, name := range []string{"README.md", "root.json", "internal/sampledata/testdata/corpus.json", "internal/samples/example.json", "internal/samples/local/item.json", "fixtures/labels/item.json"} {
		want := strings.HasPrefix(name, "internal/samples/") || strings.HasPrefix(name, "fixtures/labels/")
		if doc, ok := byPath[name]; !ok || slices.Contains(doc.Readers, "internal/samples") != want {
			t.Errorf("package glob reached %s through %v, want samples reader %t", name, doc.Readers, want)
		}
	}
	if got := byPath["kernels/README.md"].Readers; len(got) != 0 {
		t.Errorf("kernels/README.md wrongly matched bare README.md in another package: %v", got)
	}
	if got := byPath["internal/sampledata/testdata/corpus.json"].Readers; !slices.Equal(got, []string{"internal/sampledata"}) {
		t.Errorf("internal/sampledata/testdata/corpus.json readers = %v, want [internal/sampledata]", got)
	}
	if got := byPath["skill.md"].Readers; len(got) != 0 {
		t.Errorf("skill.md wrongly matched bare stem in another package: %v", got)
	}
	// The same inventory may also name a real checkout input. Keep local,
	// mixed and indeterminate references, even when the names coincide.
	license := `{"source_repository":"https://example.org/model","source_commit":"7e74c6438b7cfb5090cb6a131538f5e8515a7de3","license":{"path":"README.md","artifact":"file:sha256:4953938517b4d2e25313f1b6853f4f8cec6e64ac629beacba91008ef6f2fe280"}}`
	files := `{"revision":"7e74c6438b7cfb5090cb6a131538f5e8515a7de3","files":{"README.md":"4953938517b4d2e25313f1b6853f4f8cec6e64ac629beacba91008ef6f2fe280"},"prompt":"a\nb"}`
	citation := `{"source":"https://example.org/model at 7e74c6438b7cfb5090cb6a131538f5e8515a7de3, README.md, published result"}`
	for _, row := range []struct {
		text string
		root bool
	}{
		{files, false},
		{strings.Replace(files, `a\nb`, `README\u002emd`, 1), true},
		{strings.Replace(files, "prompt", `README\u002emd`, 1), true},
		{strings.Replace(files, "49539", "wrong", 1), true},
		{strings.Replace(files, `"files":{`, `"files":{"other":"pending",`, 1), true},
		{strings.Replace(files, "7e74c", "wrong", 1), true},
		{citation, false},
		{strings.Replace(citation, "7e74c", "wrong", 1), true},
		{strings.Replace(citation, "published result", "local README.md", 1), true},
		{`{"model_dir":"models/example","model_files":[{"name":"README.md","bytes":17}]}`, false},
		{`{"model_dir":"models/example","model_files":[{"name":"README.md","bytes":17}],"input":"README.md"}`, true},
		{`{"model_dir":"models/../local","model_files":[{"name":"README.md","bytes":17}]}`, true},
		{`{"model_dir":"models/example","model_files":[{"name":"README.md"}]}`, true},
		{`{"model_files":[{"name":"README.md","bytes":17}]}`, true},
		{`{"source":"https://example.org/model","revision":"main","files":[{"path":"README.md","sha256":"pending"}]}`, true},
		{`{"files":[{"path":"README.md"}]}`, true},
		{`{"model_dir":"models/example","model_files":[{"name":"README.md"}]`, true},
		{"[" + license + "," + license + "]", false},
		{"[" + license + `,{"input":"README.md"}]`, true},
		{"[" + strings.Replace(license, "file:sha256:", "unverified:", 1) + "]", true},
	} {
		targets := []TrackedDocument{{Path: "README.md"}, {Path: "fixtures/example/README.md"}}
		testcheck.NoError(t, referencesOnto([]string{"fixtures/example/manifest.json"}, targets, func(string) ([]byte, error) {
			return []byte(row.text), nil
		}))
		if (len(targets[0].ReferencedBy) != 0) != row.root || len(targets[1].ReferencedBy) == 0 {
			t.Errorf("manifest %s reached root %v and sibling %v", row.text, targets[0].ReferencedBy, targets[1].ReferencedBy)
		}
	}
	// Embedded source receipts describe an upstream checkout. Only
	// complete pins distinguish that README from our own.
	receipt := `{"source":"https://example.org/model","revision":"7e74c6438b7cfb5090cb6a131538f5e8515a7de3","files":[{"path":"README.md","sha256":"4953938517b4d2e25313f1b6853f4f8cec6e64ac629beacba91008ef6f2fe280","bytes":17}]}`
	for text, local := range map[string]bool{receipt: false, strings.Replace(receipt, "49539", "wrong", 1): true, strings.Replace(receipt, "{", `{"input":"README.md",`, 1): true} {
		targets := []TrackedDocument{{Path: "README.md"}}
		testcheck.NoError(t, referencesOnto([]string{"internal/modelrecipe/example_source.json"}, targets, func(string) ([]byte, error) { return []byte(text), nil }))
		if (len(targets[0].ReferencedBy) > 0) != local {
			t.Errorf("receipt %s reached %v", text, targets[0].ReferencedBy)
		}
	}
	live := testcheck.Must(liveDocuments())(t)
	readers := DocumentReaders(live)
	for _, doc := range live {
		if doc.Path == "README.md" && (slices.Contains(doc.ReferencedBy, "internal/audioparity/testdata/granite_speech_5_election.json") ||
			slices.Contains(doc.ReferencedBy, "internal/server/testdata/qwen3vl_retrieval.json") ||
			slices.Contains(doc.ReferencedBy, "internal/mediacapability/testdata/firered_vad_published.json") ||
			slices.Contains(doc.ReferencedBy, "internal/audioparity/testdata/registered_models.json") ||
			!slices.Contains(doc.ReferencedBy, "docs/assets/overgo_graphic.json")) {
			t.Errorf("expected only the checkout graphic among the graphic and upstream citations, got %v", doc.ReferencedBy)
		}
	}
	for _, pkg := range []string{"internal/latentvideo", "internal/latentimage"} {
		if slices.Contains(readers["README.md"], pkg) {
			t.Errorf("the checkout README reaches %s through an external file inventory", pkg)
		}
	}
	for _, reader := range readers["skill.md"] {
		if reader == "internal/server" || reader == "internal/webuilane" || reader == "cmd/train" || reader == "internal/densecausal" || reader == "internal/trainingworkflow" {
			t.Errorf("skill.md wrongly lists %s as a reader", reader)
		}
	}
	if !slices.Contains(readers["fixtures/rae/raw/decoder_latent.f32le"], "internal/rae") {
		t.Errorf("fixtures/rae/raw/decoder_latent.f32le readers = %v, want internal/rae via fixtures/rae/decoder.json", readers["fixtures/rae/raw/decoder_latent.f32le"])
	}
	for _, reader := range readers["fixtures/rae/raw/decoder_latent.f32le"] {
		if reader == "internal/hfbpe" || reader == "internal/audioparity" || reader == "internal/speechsynth" {
			t.Errorf("fixtures/rae/raw/decoder_latent.f32le wrongly lists %s as a reader via bare word", reader)
		}
	}
}

// unwrapFindings returns the findings one joined error carries.
func unwrapFindings(err error) []error {
	joined, isJoined := err.(interface{ Unwrap() []error })
	if !isJoined {
		return nil
	}
	return joined.Unwrap()
}

// TestADocumentIsFoundByEachWayALiteralNamesIt holds the document index to each way a literal of a package names a
// document, each found by a lookup where the census had tested every literal against every document (ratchet-review:
// the census took 9 s of each whole-tree check and landing that read it): by the digest it is named by, by its bare
// name within its own package's directory and by no other package's, by its path from the package, by a path a
// sentence carries from a boundary on, beneath a directory or at the root, by a pattern, and by a directory above it
// but for the documents and fixtures roots themselves; a path carried from inside another file's name names nothing.
func TestADocumentIsFoundByEachWayALiteralNamesIt(t *testing.T) {
	t.Parallel()
	digest := strings.Repeat("ab", 32)
	digested := "assets/" + digest + ".png"
	documents := []string{digested, "internal/work/table.json", "docs/plan.json", "README.md", "fixtures/model/a.json", "fixtures/model/b.json", "docs/guide/x.md"}
	index := newDocumentIndex(documents)
	for _, row := range []struct {
		pkg, name string
		want      []string
	}{
		{"internal/other", digest, []string{digested}},
		{"internal/work", "table.json", []string{"internal/work/table.json"}},
		{"internal/other", "table.json", nil},
		{"internal", "work/table.json", []string{"internal/work/table.json"}},
		{"cmd/tool", "see docs/plan.json, then", []string{"docs/plan.json"}},
		{"cmd/tool", "the README.md says", []string{"README.md"}},
		{"cmd/tool", "mydocs/plan.json", nil},
		{"cmd/tool", "fixtures/model/*.json", []string{"fixtures/model/a.json", "fixtures/model/b.json"}},
		{"cmd/tool", "fixtures/model/", []string{"fixtures/model/a.json", "fixtures/model/b.json"}},
		{"cmd/tool", "docs/guide", []string{"docs/guide/x.md"}},
		{"cmd/tool", "docs/", nil},
		{"cmd/tool", "fixtures", nil},
	} {
		found := map[int]bool{}
		index.named(row.pkg, row.name, found)
		var got []string
		for at := range found {
			got = append(got, documents[at])
		}
		if slices.Sort(got); !slices.Equal(got, row.want) {
			t.Errorf("%q in %s names %v; want %v", row.name, row.pkg, got, row.want)
		}
	}
}
