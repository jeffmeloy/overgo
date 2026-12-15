package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheFixStageWritesWhatARuleRefused holds the fix stage to writing, in the test files a change wrote, the two
// forms a program can write that the repository's rules had only refused (fix-rewrites/do). An error check of three
// lines becomes one call of testcheck.NoError, bare or with the call its init made, and the file imports the package:
// in a block of its own where the file had one import, and among the module's where it had some. A check whose init
// assigns an err declared before it, one with a comment inside, and one that fails with words of its own are left. A
// test of a suite held to running in parallel gains t.Parallel() as its first line, where it neither sets the
// process's state nor says why it is serial. A dry run of a change that holds both forms leaves the file rewritten and
// its check, which reads the rewritten form, passes.
func TestTheFixStageWritesWhatARuleRefused(t *testing.T) {
	t.Parallel()
	const before = "package p\n\nimport \"testing\"\n\nfunc TestChecks(t *testing.T) {\n\tvar err error\n" +
		"\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err := run(1,\n\t\t2); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err = run(3); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err != nil {\n\t\t// why it matters\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err != nil {\n\t\tt.Fatalf(\"run: %v\", err)\n\t}\n}\n"
	const after = "package p\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/testcheck\"\n)\n\nfunc TestChecks(t *testing.T) {\n\tvar err error\n" +
		"\ttestcheck.NoError(t, err)\n" +
		"\ttestcheck.NoError(t, run(1,\n\t\t2))\n" +
		"\tif err = run(3); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err != nil {\n\t\t// why it matters\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err != nil {\n\t\tt.Fatalf(\"run: %v\", err)\n\t}\n}\n"
	if got := string(testcheck.Must(oneCallChecks([]byte(before), "fixture/internal/testcheck"))(t)); got != after {
		t.Fatalf("the checks are rewritten as\n%s\nwant\n%s", got, after)
	}
	// Among the module's imports, and under the name the file already calls the package by.
	grouped := "package p\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/plan\"\n)\n\nfunc TestOne(tb testing.TB) {\n\tif err := plan.Run(); err != nil {\n\t\ttb.Fatal(err)\n\t}\n}\n"
	if got := string(testcheck.Must(oneCallChecks([]byte(grouped), "fixture/internal/testcheck"))(t)); !strings.Contains(got, "\t\"fixture/internal/plan\"\n\t\"fixture/internal/testcheck\"\n)") || !strings.Contains(got, "\ttestcheck.NoError(tb, plan.Run())\n") {
		t.Fatalf("a file that imports the module is rewritten as\n%s", got)
	}
	named := "package p\n\nimport (\n\t\"testing\"\n\n\tcheck \"fixture/internal/testcheck\"\n)\n\nfunc TestOne(t *testing.T) {\n\tif err := run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n"
	if got := string(testcheck.Must(oneCallChecks([]byte(named), "fixture/internal/testcheck"))(t)); strings.Count(got, "internal/testcheck") != 1 || !strings.Contains(got, "\tcheck.NoError(t, run())\n") {
		t.Fatalf("a file that imports the package under a name of its own is rewritten as\n%s", got)
	}
	const kept = "package p\n\nfunc a() {}\n"
	if got := testcheck.Must(oneCallChecks([]byte(kept), "fixture/internal/testcheck"))(t); !bytes.Equal(got, []byte(kept)) {
		t.Errorf("a file that has no such check is rewritten as\n%s", got)
	}
	// A file that does not parse is refused as the build would refuse it, never rewritten.
	if got, err := oneCallChecks([]byte("package p\n\nfunc a( {\n"), "fixture/internal/testcheck"); err == nil {
		t.Errorf("a file that does not parse is rewritten as\n%s, want why it does not parse", got)
	}

	const serial = "package p\n\nimport \"testing\"\n\nfunc TestPlain(t *testing.T) {\n\twork()\n}\n\nfunc TestSets(t *testing.T) {\n\tt.Setenv(\"A\", \"b\")\n}\n\n" +
		"func TestMarked(t *testing.T) {\n\t// Serial: it measures a time.\n\twork()\n}\n\nfunc TestParallel(t *testing.T) {\n\tt.Parallel()\n}\n\nfunc helper(t *testing.T) {\n}\n"
	parallel := strings.Replace(serial, "func TestPlain(t *testing.T) {\n", "func TestPlain(t *testing.T) {\n\tt.Parallel()\n", 1)
	if got := string(testcheck.Must(parallelFirst([]byte(serial)))(t)); got != parallel {
		t.Fatalf("the tests are given their parallel lines as\n%s\nwant\n%s", got, parallel)
	}

	// A dry run of a change with both forms in a suite held to running in parallel rewrites the file.
	fixture := newCheckedFixture(t, map[string]string{
		"internal/testcheck/testcheck.go": "// Package testcheck is a fixture.\npackage testcheck\n\nimport \"testing\"\n\n// NoError ends the test with err.\nfunc NoError(t testing.TB, err error) {\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n",
		"internal/plan/plan.go":           "// Package plan is a fixture.\npackage plan\n\nfunc run() error { return nil }\n",
	}, "grep -q 'testcheck.NoError(t, run())' internal/plan/plan_test.go")
	fixture.write("internal/plan/plan_test.go", "package plan\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {\n\tif err := run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n")
	var said bytes.Buffer
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &said, Preflight: true}); err != nil {
		t.Fatalf("the dry run of a change with both forms ended with %v; it said\n%s", err, said.String())
	}
	written := string(testcheck.Must(os.ReadFile(filepath.Join(fixture.repo, "internal", "plan", "plan_test.go")))(t))
	want := "package plan\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/testcheck\"\n)\n\nfunc TestRuns(t *testing.T) {\n\tt.Parallel()\n\ttestcheck.NoError(t, run())\n}\n"
	if written != want {
		t.Fatalf("the dry run left the test as\n%s\nwant\n%s", written, want)
	}
}

func TestNestedCallbackChecksSurviveTheRewrite(t *testing.T) {
	t.Parallel()
	const pkg = "fixture/internal/testcheck"
	const before = `package p
import "fixture/internal/testcheck"
func verify(t *testing.T) {
	if err := run(func() {
		if err := load(); err != nil { t.Fatal(err) }
	}); err != nil { t.Fatal(err) }
	outer, err := section(func() {
		inner, err := section(nil)
		testcheck.NoError(t, err)
		use(inner)
	})
	testcheck.NoError(t, err)
	use(outer)
}
`
	t.Run("error", func(t *testing.T) {
		got := string(testcheck.Must(oneCallChecks([]byte(before), pkg))(t))
		if !strings.Contains(got, "testcheck.NoError(t, run(func() {\n\t\ttestcheck.NoError(t, load())\n\t}))") {
			t.Fatalf("lost a nested error check:\n%s", got)
		}
	})
	t.Run("value", func(t *testing.T) {
		got := string(testcheck.Must(mustCallValues([]byte(before), pkg))(t))
		if !strings.Contains(got, "outer := testcheck.Must(section(func() {\n\t\tinner := testcheck.Must(section(nil))(t)\n\t\tuse(inner)\n\t}))(t)\n\tuse(outer)") {
			t.Fatalf("lost a nested value check:\n%s", got)
		}
	})
}

func TestMustCallValuesRewritesValueThenCheckPairs(t *testing.T) {
	t.Parallel()
	const before = `package p

import (
	"testing"

	"fixture/internal/testcheck"
)

func TestSimple(t *testing.T) {
	got, err := load(1)
	testcheck.NoError(t, err)
	got, err = load(2)
	testcheck.NoError(t, err)
	_ = got
}

func TestKeepUsedErr(t *testing.T) {
	got, err := load(1)
	testcheck.NoError(t, err)
	err = other()
	testcheck.NoError(t, err)
	_ = got
}

func TestKeepVarErrAlone(t *testing.T) {
	var err error
	var got int
	got, err = load(1)
	testcheck.NoError(t, err)
	_ = got
}

func TestRedeclaredValue(t *testing.T) {
	got := 0
	got, err := load(1)
	testcheck.NoError(t, err)
	_ = got
}
`
	const want = `package p

import (
	"testing"

	"fixture/internal/testcheck"
)

func TestSimple(t *testing.T) {
	got := testcheck.Must(load(1))(t)
	got = testcheck.Must(load(2))(t)
	_ = got
}

func TestKeepUsedErr(t *testing.T) {
	got, err := load(1)
	testcheck.NoError(t, err)
	err = other()
	testcheck.NoError(t, err)
	_ = got
}

func TestKeepVarErrAlone(t *testing.T) {
	var err error
	var got int
	got, err = load(1)
	testcheck.NoError(t, err)
	_ = got
}

func TestRedeclaredValue(t *testing.T) {
	got := 0
	got = testcheck.Must(load(1))(t)
	_ = got
}
`
	if got := string(testcheck.Must(mustCallValues([]byte(before), "fixture/internal/testcheck"))(t)); got != want {
		t.Fatalf("mustCallValues produced:\n%s\nwant:\n%s", got, want)
	}

	// Chained after oneCallChecks: v, err := load(1); if err != nil { t.Fatal(err) } -> v := testcheck.Must(load(1))(t).
	const threeLine = "package p\n\nimport \"testing\"\n\nfunc TestChain(t *testing.T) {\n\tgot, err := load(1)\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\t_ = got\n}\n"
	chained := testcheck.Must(mustCallValues(testcheck.Must(oneCallChecks([]byte(threeLine), "fixture/internal/testcheck"))(t), "fixture/internal/testcheck"))(t)
	if !strings.Contains(string(chained), "\tgot := testcheck.Must(load(1))(t)\n") {
		t.Fatalf("chained rewrite produced:\n%s", chained)
	}
}
