package landing

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
)

// TestAChecksFormIsReadBeforeItRuns holds a landing to reading each step's check before any long stage, card or not
// (cheap-first/form): a cheap stage named form comes before every package's tests and the lanes; a check runs before
// them too, one that needs model files alone on the host and one that sets OVERGO_CUDA_TEST=1 on the card
// (verify-first/do); the form stage refuses a check naming a package that holds no test of its name; and a change whose tests do
// not build without it passes the form stage, the undo run saying it is no evidence (the owner's review, 2026-11-14).
func TestAChecksFormIsReadBeforeItRuns(t *testing.T) {
	t.Parallel()
	stage := func(checks []check, name string) int {
		return slices.IndexFunc(checks, func(check check) bool { return check.name == name })
	}
	host := "go test ./internal/devicebudget -count=1 -run '^TestADeclaredDeviceBudgetBoundsWhatACardWould$'"
	models := "OVERGO_DATA_ROOT=C:/data go test -tags modeltest ./cmd/validate -count=1 -run '^TestThreeWorkloadsAreReadUnderSmallerCards$' -timeout 120m"
	card := "OVERGO_CUDA_TEST=1 OVERGO_DATA_ROOT=C:/data go test -tags modeltest ./cmd/loop -count=1 -run '^TestTheLocalWorkerLandsStepsUnaided$' -timeout 120m"
	for _, verify := range []string{host, models, card} {
		order := (&landing{verifiers: []string{verify}}).checks()
		var names []string
		for _, check := range order {
			names = append(names, check.name)
		}
		if form := stage(order, "form"); form < 0 || !order[form].cheap || form > stage(order, "test") || form > stage(order, "lanes") {
			t.Errorf("a landing of %q orders its stages %v; want a cheap form stage before the tests and the lanes", verify, names)
		}
		run := stage(order, "verify")
		if verify == card || verify == models {
			if run < stage(order, "test") || run > stage(order, "lanes") {
				t.Errorf("a landing of %q orders its stages %v; want cycle-tag verify after test and before lanes", verify, names)
			}
		} else if run < 0 || run > stage(order, "test") || run > stage(order, "lanes") {
			t.Errorf("a landing of %q orders its stages %v; want host verify before test and lanes", verify, names)
		}
	}

	form := func(t *testing.T, verify, source, test string) error {
		t.Helper()
		fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue, "q/q.go": "// Package q is a fixture.\npackage q\n"})
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items[0].Steps[0].Verify = verify
		})
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "the row's check")
		fixture.write("p/p.go", source)
		fixture.write("p/p_test.go", "package p\n\nimport \"testing\"\n\n"+test)
		l := fixture.candidate()
		at := stage(l.checks(), "form")
		if at < 0 {
			t.Fatal("no stage of the landing is named form")
		}
		return l.checks()[at].run(t.Context())
	}
	t.Run("a check whose test is there and builds without the change", func(t *testing.T) {
		t.Parallel()
		if err := form(t, undoneCheck, strings.Replace(undoneValue, "return 1", "return 2", 1), caughtTest); err != nil {
			t.Fatalf("the form stage refused a check whose test is in its package and builds without the change: %v", err)
		}
	})
	t.Run("multi-package check where another named package holds the test", func(t *testing.T) {
		t.Parallel()
		if err := form(t, "go test ./p ./q -run '^TestValue$' -count=1", strings.Replace(undoneValue, "return 1", "return 2", 1), caughtTest); err != nil {
			t.Fatalf("the form stage refused a multi-package check whose packages together hold TestValue: %v", err)
		}
	})
	t.Run("one of two named tests is absent", func(t *testing.T) {
		t.Parallel()
		err := form(t, "go test ./p ./q -run '^(TestValue|TestMissing)$'", undoneValue, caughtTest)
		if err == nil || !strings.Contains(err.Error(), "TestMissing") {
			t.Fatalf("missing member not identified: %v", err)
		}
	})
	t.Run("packages together holding no test the check runs", func(t *testing.T) {
		t.Parallel()
		err := form(t, "go test ./p ./q -run '^$' -count=1", strings.Replace(undoneValue, "return 1", "return 2", 1), caughtTest)
		if err == nil || !strings.Contains(err.Error(), "./p ./q holds no test") {
			t.Fatalf("the form stage gave %v for a check whose packages together hold no matching test; want it refused", err)
		}
	})
	t.Run("tests that do not build without the change", func(t *testing.T) {
		t.Parallel()
		if err := form(t, undoneCheck, undoneValue+twice, unbuiltTest); err != nil {
			t.Fatalf("the form stage refused a change whose test does not build without it: %v; the undo run says it is no evidence", err)
		}
	})
}
