package landing

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestLandingDerivesOperationsAndRejectsStaticErrorsEarly holds three checks that read no test's result to the stages
// before the first that runs tests (SQA-976): from 2026-12-16 to 2026-12-22 they refused thirteen landings in the test
// stage, 23 to 49 seconds in, where each answers in under a second.
//   - an import across a boundary of the module's graph is refused by the rules stage with its chain, and the import
//     taken out passes
//   - a kernel file its manifest does not hold is refused by the rules stage in the manifest tool's own words, the
//     file put right passes, and a change to no kernel file does not ask the tool, which here would refuse
//   - the counted lines of the record of the operation switches are written by the derive stage from the candidate,
//     what a person wrote beside them kept and the checkout left as it stands, and written again they do not change
//   - a switch with no reading is refused by the derive stage, and a change to no file the record cites runs no reader
//   - a landing commits the record as derive wrote it over the reading its change holds, and leaves the checkout clean
func TestLandingDerivesOperationsAndRejectsStaticErrorsEarly(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	var stages []string
	for _, stage := range (&landing{}).checks() {
		stages = append(stages, stage.name)
	}
	if rules, derive, tests := slices.Index(stages, "rules"), slices.Index(stages, "derive"), slices.Index(stages, "test"); rules < 0 || rules > tests || derive < 0 || derive > tests {
		t.Fatalf("the stages run as %v; want rules and derive before test", stages)
	}
	// refusedBy holds a refusal of the rules stage to the phrases it says and to the rule its record names.
	refusedBy := func(err error, rule string, phrases ...string) {
		t.Helper()
		if err == nil {
			t.Fatalf("the rules stage passed a change that breaks %s", rule)
		}
		for _, phrase := range phrases {
			if !strings.Contains(err.Error(), phrase) {
				t.Fatalf("the refusal of %s does not say %q: %v", rule, phrase, err)
			}
		}
		if got := Classify("row/do", "gate: "+stagePrefix+"rules: "+err.Error()); !slices.Contains(got.Rules, rule) {
			t.Fatalf("the refusal is recorded under %v, want %s: %v", got.Rules, rule, err)
		}
	}

	const kernelTest = "internal/cuda/kernel/kernel_test.go"
	boundary := newRowFixture(t, map[string]string{
		"internal/cuda/kernel/kernel.go": "package kernel\n",
		"internal/helper/helper.go":      "package helper\n\nimport _ \"overgo/internal/runrecord\"\n",
		"internal/runrecord/record.go":   "package runrecord\n",
	})
	boundary.write(kernelTest, "package kernel\n\nimport _ \"overgo/internal/helper\"\n")
	refusedBy(boundary.candidate().rules(ctx), "import-boundary", "internal/cuda/kernel imports internal/helper imports internal/runrecord", "edit:")
	boundary.write(kernelTest, "package kernel\n")
	if err := boundary.candidate().rules(ctx); err != nil {
		t.Fatalf("the rules stage refused the kernel test with its import taken out: %v", err)
	}

	const manifest = "kernels/manifest.json"
	const tool = `package main

import (
	"fmt"
	"os"
	"strings"
)

func main() {
	data, err := os.ReadFile("kernels/manifest.json")
	if err != nil || strings.Contains(string(data), "unrounded") {
		fmt.Println("kernel manifest: the normalization row x_norm is not rounded", err)
		os.Exit(1)
	}
}
`
	kernels := newRowFixture(t, map[string]string{"cmd/kernel-manifest/main.go": tool, manifest: "unrounded\n", "internal/p/p.go": emptyPackage})
	kernels.write("internal/p/p.go", "// Package p is the fixture.\npackage p\n")
	if err := kernels.candidate().rules(ctx); err != nil {
		t.Fatalf("the rules stage asked the kernel manifest of a change to no kernel file: %v", err)
	}
	kernels.write(manifest, "unrounded, and changed\n")
	refusedBy(kernels.candidate().rules(ctx), "kernel-manifest", "the normalization row x_norm is not rounded")
	kernels.write(manifest, "rounded\n")
	if err := kernels.candidate().rules(ctx); err != nil {
		t.Fatalf("the rules stage refused the kernel manifest put right: %v", err)
	}

	// The fixture's reader counts the lines of the one file its record cites, and under -update writes the count over
	// the record's last line; it refuses a switch it is told no one read.
	const record, switches, reader = "docs/verification/operation-kinds.txt", "internal/ops/ops.go", `package repoanalysis

import (
	"flag"
	"os"
	"strconv"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "write the record's count")

func TestShapeReadingFindsPlantedFamilies(t *testing.T) {
	const record = "../../docs/verification/operation-kinds.txt"
	source, err := os.ReadFile("../ops/ops.go")
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(record)
	if err != nil {
		t.Fatal(err)
	}
	if *update {
		lines := strings.Split(strings.TrimSpace(string(data)), "\n")
		lines[len(lines)-1] = "lines: " + strconv.Itoa(strings.Count(string(source), "\n"))
		if err := os.WriteFile(record, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if strings.Contains(string(source), "unread") {
		t.Fatal("the switch internal/ops/ops.go#run has no reading")
	}
}
`
	const stale, grown = "switch: internal/ops/ops.go#run\ndecides: the launch\nlines: 7\n", "package ops\n\nfunc run() string { return \"shipped\" }\n"
	files := map[string]string{record: stale, switches: "package ops\n", "internal/repoanalysis/reader_test.go": reader, "internal/p/p.go": emptyPackage}
	// derived runs the derive stage over the fixture's change and returns the landing, which holds what it derived.
	derived := func(fixture *repoFixture) (*landing, error) {
		t.Helper()
		l := fixture.candidate()
		testcheck.NoError(t, l.checkOut(ctx))
		return l, l.derive(ctx)
	}
	// counted is the record as the fixture's reader writes it over a reading, for a switch file of three lines.
	counted := func(reading string) string { return strings.Replace(reading, "lines: 7", "lines: 3", 1) }

	kinds := newRowFixture(t, files)
	kinds.write("internal/p/p.go", "// Package p is the fixture.\npackage p\n")
	if l, err := derived(kinds); err != nil || len(l.derived) != 0 {
		t.Fatalf("a change to no file the record cites derived %d files (%v); want the reader not run and the stale record left", len(l.derived), err)
	}
	kinds.write(switches, grown)
	l, err := derived(kinds)
	if err != nil || string(l.derived[record]) != counted(stale) {
		t.Fatalf("a change to the switch derived the record %q (%v); want its count written and its reading kept: %q", l.derived[record], err, counted(stale))
	}
	if held, taken := kinds.read(record), kinds.git("cat-file", "blob", l.candidate+":"+record); held != stale || taken+"\n" != counted(stale) {
		t.Fatalf("the checkout holds the record %q and the candidate %q; want the checkout left as it stood and the candidate holding what derive wrote", held, taken)
	}
	const reread = "switch: internal/ops/ops.go#run\ndecides: the launch, read again\nlines: 7\n"
	kinds.write(record, reread)
	if l, err := derived(kinds); err != nil || string(l.derived[record]) != counted(reread) {
		t.Fatalf("beside a reading its change wrote, derive wrote the record %q (%v); want the reading kept and the count written: %q", l.derived[record], err, counted(reread))
	}
	kinds.write(record, counted(reread))
	if l, err := derived(kinds); err != nil || len(l.derived) != 0 {
		t.Fatalf("over the record it had written, derive wrote %q again (%v); want nothing to write", l.derived[record], err)
	}
	kinds.write(switches, grown+"\n// unread\n")
	if _, err := derived(kinds); err == nil || !strings.Contains(err.Error(), "internal/ops/ops.go#run has no reading") {
		t.Fatalf("the derive stage passed a switch no one read: %v", err)
	}

	testcheck.NoError(t, os.MkdirAll(filepath.Join(os.Getenv("OVERGO_DATA_ROOT"), "overgodb-store"), 0o700))
	landed := newCheckedFixture(t, files, "grep -q shipped "+switches)
	landed.write(switches, grown)
	landed.write(record, reread)
	var said strings.Builder
	if _, err := Run(ctx, Options{Repo: landed.repo, Ref: "row/do", Log: &said,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
		t.Fatalf("the landing of a change to the switch and its reading was refused: %v\n%s", err, said.String())
	}
	if committed, held, dirty := landed.git("cat-file", "blob", "HEAD:"+record), landed.read(record), landed.git("status", "--porcelain", "--", record); committed+"\n" != counted(reread) || held != counted(reread) || dirty != "" {
		t.Fatalf("the landing committed the record %q and left the checkout's %q (status %q); want both as derive wrote it over the change's reading: %q", committed, held, dirty, counted(reread))
	}
}
