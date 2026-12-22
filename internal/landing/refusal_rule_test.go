package landing

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/repoanalysis"
)

// TestARefusalRecordsTheRuleThatRefused holds a refusal of the rules stage to naming every rule it broke, read from the
// text each rule's own check writes, so a rule whose refusals are not defects can be counted and found; a refusal of
// another stage names none.
func TestARefusalRecordsTheRuleThatRefused(t *testing.T) {
	t.Parallel()
	snapshot := func(source string) gosyntax.Snapshot { return packageSnapshot(t, source) }
	base := snapshot("// Package p is a fixture.\npackage p\n")
	candidate := snapshot(`// Package p is a fixture.
package p

import (
	"sort"
	"sync"
)

// Sorts values and counts a few.
func LoadUrl(values []int) int {
	sort.Slice(values, func(i, j int) bool { return values[i] < values[j] })
	var once sync.Once
	once.Do(func() {})
	return 7
}
`)
	style := repoanalysis.ValidateGoStyleDelta(candidate, base)
	if style == nil {
		t.Fatal("the fixture breaks no style rule")
	}
	refused := append([]string{style.Error()}, newLegacyForms(base, candidate)...)
	got := Classify("row/do", "gate: "+stagePrefix+"rules: "+strings.Join(refused, "; "))
	if want := []string{"style", "legacy-forms"}; got.Class != "rules" || !slices.Equal(got.Rules, want) {
		t.Fatalf("a refusal of every rule classed %s naming %v, want rules naming %v", got.Class, got.Rules, want)
	}
	if other := Classify("row/do", "gate: "+stagePrefix+"test: FAIL internal/p"); other.Class != "test" || len(other.Rules) != 0 {
		t.Fatalf("a refusal of the test stage classed %s naming %v, want test naming none", other.Class, other.Rules)
	}
}

// TestChangedSourcesFailBeforeTheExpensiveGate exercises the live rules
// stage with each refusal separately and a clean edit on the same base.
func TestChangedSourcesFailBeforeTheExpensiveGate(t *testing.T) {
	t.Parallel()
	const (
		production = "internal/p/p.go"
		test       = "internal/p/p_test.go"
		start      = "package p\n\n"
	)
	for _, tc := range []struct{ name, file, body, rule string }{
		{"initializer", production, "var loaded = read()\n\nfunc read() int { return 1 }\n", "package-state"},
		{"joined", production, `import "errors"

func read(startErr, endErr error, empty bool) error {
	if startErr != nil || endErr != nil || empty {
		return errors.Join(startErr, errors.New("invalid range"))
	}
	return nil
}
`, "error-branch"},
		{"fallback", production, "func read(err error) int {\n	if err != nil {\n		return 0\n	}\n	return 1\n}\n", "error-branch"},
		{"test-fallback", test, "import \"testing\"\n\nfunc TestRead(t *testing.T) {\n	_, err := load()\n	if err != nil {\n		t.Skip(err)\n	}\n}\n", "error-branch"},
		{"tolerance", test, "import \"testing\"\n\nfunc TestRead(t *testing.T) {\n	if read() > 0.031 {\n		t.Fatal(\"changed\")\n	}\n}\n", "number-provenance"},
		{"threshold", production, "func ok(x float64) bool { return x > 0.812 }\n", "number-provenance"},
		{"import", production, "import \"overgo/internal/limits\"\n\nfunc ok(x float64) bool { return x > limits.Cutoff }\n", "number-provenance"},
		{"roundoff", test, "const gap = 1.1920929e-7\n", "roundoff"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			f := newRowFixture(t, map[string]string{
				production:                  emptyPackage,
				"internal/limits/limits.go": "package limits\n\nconst Cutoff = 0.812\n\nfunc read() {}\n",
			})
			f.write(tc.file, start+tc.body)
			err := f.candidate().rules(t.Context())
			if err == nil || !strings.Contains(err.Error(), tc.file+":") || !strings.Contains(err.Error(), "edit:") {
				t.Fatalf("rules missed %s or its clearing edit: %v", tc.name, err)
			}
			got := Classify("row/do", "gate: "+stagePrefix+"rules: "+err.Error())
			if !slices.Contains(got.Rules, tc.rule) {
				t.Fatalf("wrong rule %v for %v", got.Rules, err)
			}
			fixed := "func ok(x, bound float64) bool { return x > bound }\n"
			if tc.name == "joined" {
				fixed = strings.Replace(tc.body, "Join(startErr, ", "Join(startErr, endErr, ", 1)
			}
			f.write(tc.file, start+fixed)
			if err := f.candidate().rules(t.Context()); err != nil {
				t.Fatal("refused the clearing edit", err)
			}
		})
	}
}

func TestMovingAFlagKeepsOnlyItsOriginalDefault(t *testing.T) {
	t.Parallel()
	const file = "cmd/probe/main.go"
	const start = "package main\n\nimport \"flag\"\n\nconst limit = 7\n\n"
	f := newRowFixture(t, map[string]string{file: start + `func run() {
	flag.Int("size", 16, "")
	flag.Int("count", limit, "")
}
`})
	const moved = start + `func bind(flags *flag.FlagSet) {
	var size, count int
	flags.IntVar(&size, "size", 16, "size")
	flags.IntVar(&count, "count", limit, "count")
}
`
	f.write(file, moved)
	if err := f.candidate().rules(t.Context()); err != nil {
		t.Fatalf("refused the same defaults on a flag set: %v", err)
	}
	for old, changed := range map[string]string{
		"limit = 7": "limit = 9", `"size", 16`: `"size", 17`,
		`"size", 16, "size"`:       `"other", 16, "size"`,
		`IntVar(&size, "size", 16`: `IntVar(&size, "count", limit`,
	} {
		f.write(file, strings.Replace(moved, old, changed, 1))
		if err := f.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), "flag_default") {
			t.Errorf("did not refuse %q: %v", changed, err)
		}
	}
}

// TestSourceRulesFollowTheEditedDeclaration checks an unchanged use of an
// edited constant and an unchanged condition whose branch drops an error.
func TestSourceRulesFollowTheEditedDeclaration(t *testing.T) {
	t.Parallel()
	const limits = "internal/p/limits.go"
	const read = "internal/p/read.go"
	const uses = `package p

func read(x float64, err error) bool {
	if err != nil {
		panic(err)
	}
	return x > limit
}
`
	const definition = "package p\n\nconst limit = 0.4\n"
	f := newRowFixture(t, map[string]string{
		limits: definition, read: uses,
		"internal/units/units.go":      "package units\n\nconst Width = 0.75\n",
		"internal/units/units_test.go": "package units\n\nimport \"testing\"\n\nfunc TestWidth(t *testing.T) { if Width != 0.75 { t.Fatal(Width) } }\n",
	})
	f.write(limits, "package p\n\nconst limit = 0.5\n")
	if err := f.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), read+":") || !strings.Contains(err.Error(), limits+":3") {
		t.Fatalf("missing unchanged use or edited definition: %v", err)
	}
	f.write(limits, definition)
	f.write(read, strings.Replace(uses, "panic(err)", "return false", 1))
	if err := f.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), "unanswered error branch") {
		t.Fatalf("ignored dropped error: %v", err)
	}
	f.write(read, strings.Replace(uses, "func read", "import \"overgo/internal/units\"\n\nfunc read", 1)+"\nfunc narrow(x float64) bool { return x < units.Width }\n")
	if err := f.candidate().rules(t.Context()); err != nil {
		t.Fatal("unchanged comparison or bound definition refused", err)
	}
}
