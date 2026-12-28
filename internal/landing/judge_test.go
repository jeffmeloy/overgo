package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestCheckingAStepJudgesItsCheckAsTheAttemptDoes holds JudgeCheck, which plan -verify runs after the check passes on
// the change, to the attempt's own judgment of the check over the working tree (verify-as-gate): a check that passes
// with the change's production Go restored is refused as the attempt refuses it, and so is one naming a package that
// holds no test it runs; a check that fails without the change is taken, the undo run said; and a check the caller
// passed already is not run again, while the attempt's check the caller did not run is run on the change first.
func TestCheckingAStepJudgesItsCheckAsTheAttemptDoes(t *testing.T) {
	t.Parallel()
	judged := func(t *testing.T, check, source, test string, passed map[string]time.Duration) (string, error) {
		t.Helper()
		fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue, "q/q.go": "// Package q is a fixture.\npackage q\n"})
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items[0].Steps[0].Verify = check
		})
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "the row's check")
		fixture.write("p/p.go", source)
		fixture.write("p/p_test.go", "package p\n\nimport \"testing\"\n\n"+test)
		var log bytes.Buffer
		err := JudgeCheck(t.Context(), fixture.repo, "row/do", passed, &log)
		return log.String(), err
	}
	changed := strings.Replace(undoneValue, "return 1", "return 2", 1)
	ran := map[string]time.Duration{undoneCheck: time.Second}
	t.Run("a check that passes without the change", func(t *testing.T) {
		t.Parallel()
		_, err := judged(t, undoneCheck, undoneValue+twice, "func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n", ran)
		if err == nil || !strings.Contains(err.Error(), "proves nothing") {
			t.Fatalf("a check that passes with the change's production Go restored was judged %v; want it refused", err)
		}
	})
	t.Run("packages together without the check's test", func(t *testing.T) {
		t.Parallel()
		check := "go test ./q -run '^TestValue$' -count=1"
		_, err := judged(t, check, changed, caughtTest, map[string]time.Duration{check: time.Second})
		if err == nil || !strings.Contains(err.Error(), "./q holds no test") {
			t.Fatalf("a check naming ./q, which holds no TestValue, was judged %v; want it refused naming ./q", err)
		}
	})
	t.Run("a check that catches the change", func(t *testing.T) {
		t.Parallel()
		log, err := judged(t, undoneCheck, changed, caughtTest, ran)
		if err != nil || !strings.Contains(log, undoSection+"\n- with p/p.go restored to ") || strings.Contains(log, "verify: pass\tfixture/p") {
			t.Fatalf("a check that fails without the change was judged %v, saying:\n%s\nwant it taken, the undo run said, the check not run again on the change", err, log)
		}
	})
	t.Run("the attempt's check the caller did not run", func(t *testing.T) {
		t.Parallel()
		log, err := judged(t, undoneCheck, changed, caughtTest, nil)
		if err != nil || !strings.Contains(log, "verify: pass\tfixture/p") || !strings.Contains(log, "with p/p.go restored to ") {
			t.Fatalf("the attempt's check not run by the caller was judged %v, saying:\n%s\nwant it run on the change, then without it", err, log)
		}
	})
}

func TestStepCheckEnforcesOwnReads(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	module := testcheck.Must(filepath.Abs("../.."))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo/reads\n\ngo 1.26.0\n\nrequire overgo v0.0.0\nreplace overgo => "+strconv.Quote(module)+"\n")
	const source = `package probe
import (
	"flag"
	"os"
	"testing"
	"overgo/internal/suitetest"
)
func TestMain(m *testing.M) { os.Exit(suitetest.OwnReads(m.Run())) }
func TestRead(t *testing.T) {
	if _, err := os.ReadFile(os.Getenv("READ_FILE")); err != nil { t.Fatal(err) }
	if err := os.WriteFile("logged", []byte(flag.Lookup("test.testlogfile").Value.String()), 0600); err != nil { t.Fatal(err) }
}
`
	for _, pkg := range []string{"one", "two"} {
		testcheck.WriteTextFile(t, root, pkg+"/probe_test.go", source)
	}
	check := func(file string) error {
		_, err := ExecuteCheck(t.Context(), root, "go test -count=1 ./one ./two -run '^TestRead$'", []string{"READ_FILE=" + file}, nil, nil)
		return err
	}
	testcheck.NoError(t, check("probe_test.go"))
	seen := map[string]bool{}
	for _, pkg := range []string{"one", "two"} {
		name := string(testcheck.Must(os.ReadFile(filepath.Join(root, pkg, "logged")))(t))
		if _, err := os.Stat(name); name == "" || seen[name] || !os.IsNotExist(err) {
			t.Fatalf("%s: log %q repeated, absent or retained (%v)", pkg, name, err)
		}
		seen[name] = true
	}
	if err := check("../two/probe_test.go"); err == nil || !strings.Contains(err.Error(), "read two/probe_test.go") || !strings.Contains(err.Error(), "TestMain") {
		t.Fatalf("foreign read: %v", err)
	}
}
