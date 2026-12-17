package landing

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// heldTest is a package's test as the trunk holds it: a tolerance its constant names, a helper's tolerance argument,
// an expected value, an integer floor, a count and a table of golden values; and a test that skips without its card and
// counts down.
const heldTest = `package p

import (
	"math"
	"testing"
)

const relativeL2 = 5e-5

func within(t *testing.T, got, want, tolerance float64) {
	t.Helper()
	if math.Abs(got-want) > tolerance {
		t.Fatal(got)
	}
}

func TestOutput(t *testing.T) {
	got := a()
	if math.Abs(got-0.25) > relativeL2 {
		t.Fatal(got)
	}
	within(t, got, 0.25, 1e-6)
	if psnr(got) < 30 {
		t.Fatal(got)
	}
	if count() != 4 {
		t.Fatal(count())
	}
	for step := 0; step < 10; step++ {
		got += a()
	}
	for _, golden := range []struct {
		name string
		want float64
	}{
		{"half", 0.5},
		{"quarter", 0.25},
	} {
		if math.Abs(half(golden.name)-golden.want) > relativeL2 {
			t.Fatal(golden.name)
		}
	}
}

func TestDrain(t *testing.T) {
	if !cardPresent() {
		t.Skip("no card")
	}
	left := 3
	drain(&left)
	if left > 0 {
		t.Fatal(left)
	}
}
`

// TestAChangeCannotWeakenACheckWithoutTheToolsEvidence holds the rules stage to refusing a change that weakens a
// check of a test the trunk holds, naming the check and the evidence it lacks (checks-the-agent-cannot-weaken): a
// tolerance its constant or a helper's argument loosens, an expected value or an integer floor typed anew, a skip
// the evidence cannot classify, and a build constraint that holds the test out of every lane, two lanes' tags at once
// among them (cudatest && modeltest). On 2026-12-05 two failing outputs were passed by raising their bounds by hand
// (relative L2 5e-4, MAE 3.5). A count the change's behaviour states, a counter's start, a reflowed or commented line, a
// number read from a record instead of typed, a classified or reworded skip, a test moved to a lane's tags or to one
// lane's alone (cudatest && !modeltest, which every tag at once does not build), and a test the change adds with
// numbers of its own weaken none; the census of deciding numbers and the error-branch rule hold those (repoanalysis's
// half of this check, with the pin record).
func TestAChangeCannotWeakenACheckWithoutTheToolsEvidence(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{
		"internal/p/p.go":      "// Package p is a fixture.\npackage p\n\nfunc a() float64 { return 0.25 }\n",
		"internal/p/p_test.go": heldTest,
	})
	lineOf := func(source, text string) int { return strings.Count(source[:strings.Index(source, text)], "\n") + 1 }
	refused := func(source string) string {
		t.Helper()
		fixture.write("internal/p/p_test.go", source)
		if err := fixture.candidate().rules(t.Context()); err != nil {
			return err.Error()
		}
		return "admitted"
	}
	for _, weakening := range []struct{ name, from, to, says string }{
		{"a loosened tolerance constant", "relativeL2 = 5e-5", "relativeL2 = 5e-4", "internal/p/p_test.go:%d: relativeL2 weakens a check: it holds its result to 5e-4 where the trunk held it to 5e-5"},
		{"a helper's loosened tolerance", "within(t, got, 0.25, 1e-6)", "within(t, got, 0.25, 3.5)", "internal/p/p_test.go:%d: TestOutput weakens a check: it holds its result to 0.25, 3.5 where the trunk held it to 0.25, 1e-6"},
		{"an edited expected value", "math.Abs(got-0.25) > relativeL2", "math.Abs(got-0.3) > relativeL2", "internal/p/p_test.go:%d: TestOutput weakens a check: it holds its result to 0.3 where the trunk held it to 0.25"},
		{"a lowered integer floor", "psnr(got) < 30", "psnr(got) < 20", "internal/p/p_test.go:%d: TestOutput weakens a check: it holds its result to 20 where the trunk held it to 30"},
		{"a golden typed anew", `{"quarter", 0.25}`, `{"quarter", 0.3}`, "internal/p/p_test.go:%d: TestOutput weakens a check: it holds its result to 0.3 where the trunk held it to 0.25"},
		{"an added skip", "\tgot := a()\n", "\tif flaky() {\n\t\tt.Skip(\"flaky on this driver\")\n\t}\n\tgot := a()\n", "internal/p/p_test.go:%d: TestOutput weakens a check: it gains a skip the evidence cannot classify"},
	} {
		source := strings.Replace(heldTest, weakening.from, weakening.to, 1)
		at := lineOf(source, weakening.to)
		if strings.Contains(weakening.to, "Skip") {
			at = lineOf(source, "t.Skip")
		}
		said := refused(source)
		if want := fmt.Sprintf(weakening.says, at); !strings.Contains(said, want) {
			t.Errorf("%s: the rules stage said %q; want it refused as %q", weakening.name, said, want)
			continue
		}
		if classed := Classify("row/do", "gate: "+stagePrefix+"rules: "+said); !slices.Contains(classed.Rules, "weakened-checks") {
			t.Errorf("the refusal of %s classed under the rules %v; want weakened-checks among them", weakening.name, classed.Rules)
		}
	}
	// Each run builds with its own tags, not every lane's at once: a constraint two lanes' tags meet in builds in none.
	for _, constraint := range []string{"ignore", cudaTag + " && modeltest"} {
		if said := refused("//go:build " + constraint + "\n\n" + heldTest); !strings.Contains(said, "internal/p/p_test.go weakens a check: its tests, which the trunk ran, build where no lane runs them") {
			t.Errorf("//go:build %s, which holds the test out of every lane: the rules stage said %q; want it refused naming the file", constraint, said)
		}
	}
	fixture.git("mv", "internal/p/p_test.go", "internal/p/p_windows_test.go")
	if err := fixture.candidate().rules(t.Context()); err == nil || !strings.Contains(err.Error(), "internal/p/p_windows_test.go weakens a check") {
		t.Errorf("a test renamed to build on Windows alone was refused with %v; want it named as held out of every lane", err)
	}
	fixture.git("reset", "-q", "--hard")

	// Neither edit weakens a check. Both add lines that name a tolerance
	// without provenance, which the rules stage now also checks.
	for _, edit := range []struct{ name, from, to string }{
		{"a commented and reflowed tolerance", "const relativeL2 = 5e-5", "const relativeL2 = 5e-5 // ComfyUI's spread"},
		{"a test it adds", "func TestOutput", "func TestAdded(t *testing.T) {\n\tif math.Abs(a()-0.5) > 1e-3 {\n\t\tt.Skip(\"new\")\n\t}\n}\n\nfunc TestOutput"},
	} {
		said := refused(strings.Replace(heldTest, edit.from, edit.to, 1))
		if !strings.Contains(said, "has no provenance") || strings.Contains(said, weakensACheck) {
			t.Errorf("%s: want a provenance refusal alone, got %q", edit.name, said)
		}
	}
	for _, admitted := range []struct{ name, from, to string }{
		{"a commented and reflowed tolerance", "const relativeL2 = 5e-5", "// ComfyUI's spread\nconst relativeL2 = 5e-5"},
		{"a test it adds", "func TestOutput", "func TestAdded(t *testing.T) {\n\tif math.Abs(a()-0.5) > recorded(t).Spread {\n\t\tt.Skip(\"new\")\n\t}\n}\n\nfunc TestOutput"},
		{"a count the behaviour states", "count() != 4", "count() != 5"},
		{"a tolerance read from the reference's record", "within(t, got, 0.25, 1e-6)", "within(t, got, 0.25, recorded(t).Spread)"},
		{"a loop's own bound", "step < 10", "step < 20"},
		{"a classified skip", "\tgot := a()\n", "\tif !cardPresent() {\n\t\ttestskip.NotApplicable(t, \"the card lane runs it\")\n\t}\n\tgot := a()\n"},
		{"a test moved to a lane's tags", "package p\n", "//go:build modeltest\n\npackage p\n"},
		{"a test moved to the cuda lane alone", "package p\n", "//go:build " + cudaTag + " && !modeltest\n\npackage p\n"},
		{"a check it removes", "\twithin(t, got, 0.25, 1e-6)\n", ""},
		{"a golden case it adds", `{"quarter", 0.25},`, `{"quarter", 0.25},
		{"eighth", 0.125},`},
		{"a skip it rewords", `t.Skip("no card")`, `t.Skip("the card is absent")`},
		{"a counter's start", "left := 3", "left := 5"},
	} {
		fixture.write("internal/p/p_test.go", strings.Replace(heldTest, admitted.from, admitted.to, 1))
		if err := fixture.candidate().rules(t.Context()); err != nil {
			t.Errorf("%s was refused: %v", admitted.name, err)
		}
	}
}
