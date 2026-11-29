package landing

import (
	"io"
	"strconv"
	"testing"

	"overgo/internal/plan"
)

// TestAnAbortedLandingLeavesTheCheckoutAsItFoundIt verifies that when a landing
// fails or aborts after writing into the checkout (lowering a ceiling, rewriting
// a renamed test's citation, or reformatting a file), every file the gate wrote
// is restored to the exact bytes the checkout held before the landing began.
func TestAnAbortedLandingLeavesTheCheckoutAsItFoundIt(t *testing.T) {
	t.Parallel()
	const ceilingFile = "internal/repoanalysis/ceiling_test.go"
	const fall = "ceiling fell: lineCeiling of " + ceilingFile + " from 5 to 3"
	ceiling := "package repoanalysis\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\n" +
		"// lineCeiling is the most lines internal/p may hold.\nconst lineCeiling = 5\n\n" +
		"func TestPHoldsToItsCeiling(t *testing.T) {\n" +
		"\tsource, err := os.ReadFile(\"../p/p.go\")\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tcount := strings.Count(string(source), \"\\n\")\n" +
		"\tif count > lineCeiling {\n\t\tt.Errorf(\"internal/p holds %d lines, over its ceiling\", count)\n\t}\n" +
		"\tif count < lineCeiling {\n\t\tt.Log(" + strconv.Quote(fall) + ")\n\t}\n}\n"

	const originalSkill = "- a rule (check: internal/p TestOld)\n"
	fixture := newCheckedFixture(t, map[string]string{
		"skill.md":             originalSkill,
		"internal/p/p.go":      "package p\n\nfunc a() string {\n\treturn \"base\"\n}\n",
		"internal/p/p_test.go": "package p\n\nimport \"testing\"\n\nfunc TestOld(t *testing.T) {}\n",
		"internal/q/q_test.go": "package q\n\nimport \"testing\"\n\nfunc TestFailLater(t *testing.T) { t.Fatal(\"later stage refuses\") }\n",
		ceilingFile:            ceiling,
	}, shippedCheck)
	fixture.git("config", "core.autocrlf", "false")
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"internal/p"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "fixture ready")

	// Author an unformatted file, shorten internal/p so lineCeiling falls, and rename TestOld -> TestNew
	// so fix rewrites skill.md; then the test stage fails on internal/q/q_test.go.
	unformatted := "package p\n\nfunc a() string{return \"shipped\"}\n"
	fixture.write("internal/p/p.go", unformatted)
	fixture.write("internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestNew(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n")

	message := []byte("Aborted landing test\n\nCause: test abort cleanup.\nPredicted effect: first-output holds.\n")
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: io.Discard}); err == nil {
		t.Fatal("expected landing to fail in test stage, got nil")
	}

	if got := heldFile(fixture, ceilingFile); got != ceiling {
		t.Errorf("aborted landing left ceiling file modified:\ngot:\n%s\nwant:\n%s", got, ceiling)
	}
	if got := heldFile(fixture, "skill.md"); got != originalSkill {
		t.Errorf("aborted landing left skill.md modified:\ngot:\n%s\nwant:\n%s", got, originalSkill)
	}
	if got := heldFile(fixture, "internal/p/p.go"); got != unformatted {
		t.Errorf("aborted landing left formatted file modified:\ngot:\n%s\nwant:\n%s", got, unformatted)
	}
}
