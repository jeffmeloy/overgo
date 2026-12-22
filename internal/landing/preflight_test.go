package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestPreflightRunsTheCheapStagesOnly holds the preflight to the stages that
// take seconds and refuse what the change itself got wrong, and the full
// landing's long stages out of it: every package's tests, the lanes and the
// scorecard slice run only when the change lands.
func TestPreflightRunsTheCheapStagesOnly(t *testing.T) {
	t.Parallel()
	var cheap, long []string
	for _, check := range (&landing{}).checks() {
		if check.cheap {
			cheap = append(cheap, check.name)
		} else {
			long = append(long, check.name)
		}
	}
	if want := []string{"format", "fix", "rules", "form", "vet", "derive", "verify", "invariants"}; !slices.Equal(cheap, want) {
		t.Errorf("the preflight runs %v, want %v", cheap, want)
	}
	if want := []string{"test", "lanes"}; !slices.Equal(long, want) {
		t.Errorf("the stages it leaves to the landing are %v, want %v", long, want)
	}
	// A card-bound verify is excluded from preflight and ordered after invariants and test (SQA-601).
	var cardCheap, cardLong []string
	for _, check := range (&landing{verifiers: []string{"go test -tags modeltest ./internal/latentvideo -run '^TestX$'"}}).checks() {
		if check.cheap {
			cardCheap = append(cardCheap, check.name)
		} else {
			cardLong = append(cardLong, check.name)
		}
	}
	if want := []string{"format", "fix", "rules", "form", "vet", "derive", "invariants"}; !slices.Equal(cardCheap, want) {
		t.Errorf("card-bound preflight runs %v, want %v", cardCheap, want)
	}
	if want := []string{"test", "verify", "lanes"}; !slices.Equal(cardLong, want) {
		t.Errorf("card-bound stages left to landing are %v, want %v", cardLong, want)
	}
}

// TestStaticChecksRunOnceBeforeExpensiveStages keeps the ordinary suite,
// including repoanalysis, ahead of the whole-tree build in both orders.
func TestStaticChecksRunOnceBeforeExpensiveStages(t *testing.T) {
	t.Parallel()
	f := newRowFixture(t, map[string]string{"internal/p/p.go": "package p\n"})
	f.write("internal/p/load_model_test.go", "//go:build modeltest\n\npackage p\n\nfunc TestLoad(t *testing.T) { open(modeltest.Directory(t, \"m\")) }\n")
	if err := f.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), "loads real weights") {
		t.Fatalf("rules missed an unjustified model load: %v", err)
	}
	layer := newRowFixture(t, map[string]string{
		"cmd/tool/main.go":   "package main\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/p.go":  "package low\n",
		"internal/high/p.go": "package high\n\nimport _ \"overgo/internal/low\"\n",
	})
	layer.write("internal/low/p_test.go", "package low_test\n\nimport _ \"overgo/internal/high\"\n")
	if err := layer.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), "above it") {
		t.Fatalf("rules missed an external test above its layer: %v", err)
	}
	const sheet = "internal/server/webui/style.css"
	const design = "docs/workbench_design.json"
	web := newRowFixture(t, map[string]string{sheet: "", design: "old", "internal/webuilane/design_test.go": `package webuilane
import ("flag";"testing";"os")
var update=flag.Bool("update",false,"write")
func TestDesignDocumentMatchesStylesheet(t *testing.T) {
 if *update { if err:=os.WriteFile("../../docs/workbench_design.json",[]byte("derived"),0644);err!=nil {t.Fatal(err)} }
}
`})
	web.write(sheet, "new")
	l := web.candidate()
	testcheck.NoError(t, l.checkOut(t.Context()))
	testcheck.NoError(t, l.derive(t.Context()))
	if string(l.derived[design]) != "derived" || web.read(design) != "old" {
		t.Fatal("derive must capture the design from the candidate and leave the checkout alone")
	}
	for _, verify := range []string{"go test ./internal/plan", "go test -tags modeltest ./internal/inference"} {
		var suites []string
		for _, stage := range (&landing{verifiers: []string{verify}}).checks() {
			if stage.tests {
				suites = append(suites, stage.name)
			}
		}
		if !slices.Equal(suites, []string{"test", "invariants", "lanes"}) {
			t.Errorf("%q runs suites %v, want ordinary tests once before whole-tree tests and lanes", verify, suites)
		}
	}
}

// TestALandingRunsEachSuiteOnce holds a landing to running each package's suite in one stage, the step's check before
// any (SQA-516): its invariants stage runs the whole-tree tests alone and its test stage every package's suite, the
// invariant packages' among them, where both stages had run those, internal/landing 252 s and then 292 s at ff47d11d6.
// A preflight, which has no test stage, runs the invariant suites in its invariants stage.
func TestALandingRunsEachSuiteOnce(t *testing.T) {
	t.Parallel()
	fixture := newRepoFixture(t, map[string]string{
		"internal/plan/plan.go":                   "// Package plan is a fixture.\npackage plan\n",
		"internal/plan/plan_test.go":              "package plan\n\nimport \"testing\"\n\nfunc TestHeld(t *testing.T) {}\n",
		"internal/landing/landing.go":             "// Package landing is a fixture.\npackage landing\n",
		"internal/landing/tree_wholetree_test.go": "//go:build wholetree\n\npackage landing\n\nimport \"testing\"\n\nfunc TestWhole(t *testing.T) {}\n",
	})
	held, whole := plan.PassedTest("fixture/internal/plan", "TestHeld"), plan.PassedTest("fixture/internal/landing", "TestWhole")
	for _, preflight := range []bool{false, true} {
		l := &landing{Options: Options{Repo: fixture.repo, Preflight: preflight}, details: map[string]string{}}
		testcheck.NoError(t, l.invariants(t.Context()))
		if !preflight {
			testcheck.NoError(t, l.test(t.Context()))
		}
		ran := map[string]int{}
		for _, passed := range slices.Concat(slices.Collect(maps.Values(l.passed))...) {
			ran[passed]++
		}
		if ran[held] != 1 || ran[whole] != 1 {
			t.Errorf("a gate (preflight %t) ran the invariant suite %d times and the whole-tree test %d times; want each once", preflight, ran[held], ran[whole])
		}
	}
	var stages []string
	for _, check := range (&landing{}).checks() {
		stages = append(stages, check.name)
	}
	if verify := slices.Index(stages, "verify"); verify > slices.Index(stages, "invariants") || verify > slices.Index(stages, "test") {
		t.Errorf("a landing orders its stages %v; want the step's check before every suite", stages)
	}
}

// TestGeneratorsAreThoseTheRepositoryHas checks the outputs owned by the candidate's generator.
func TestGeneratorsAreThoseTheRepositoryHas(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	l := &landing{Options: Options{Repo: root}}
	if got := testcheck.Must(l.generated())(t); len(got) != 0 {
		t.Fatalf("no generator, got %v", got)
	}
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "cmd", "api-manifest"), 0o755))
	want := []string{"docs/api_manifest.json", "docs/COMPATIBILITY.md", "docs/TRAINING_COMPATIBILITY.md"}
	if got := testcheck.Must(l.generated())(t); !slices.Equal(got, want) {
		t.Fatalf("generator owns %v, want %v", got, want)
	}
}
