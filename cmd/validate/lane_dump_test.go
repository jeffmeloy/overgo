package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAStalledLaneTestKeepsItsWholeDump holds a lane test that stalls to keeping what it said whole, in a file beside
// the lanes' records that the lane's log names (journey-stall/do): TestModelJourneyFirstRun hung for 36m21s at
// 54e61065a and its goroutine dump reached the log as its last 2,000 bytes alone, its test's frames and its server
// child's last words lost, and the rerun that passed at 01:32 would have replaced any whole copy. The fixture's test
// says its phase and its child's last words, more than a failure's tail holds after them, and blocks reading a reply
// its server never sends, whose handler asks the test binary for its stacks as an operator does, SIGQUIT. The log's
// tail lacks the phase; the file holds the phase, the child's words and the dump with the test's frames. A run that
// yields, one stopped while the test runs and one that fails another way keep that first failure; the pass after them
// is kept in a file of its own beside it.
func TestAStalledLaneTestKeepsItsWholeDump(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	const (
		key     = "lanefixture/stall TestStalls"
		phase   = "journey phase: the page swaps to the second model"
		child   = "server child: shutting down; a second interrupt abandons the drain"
		another = "the answer is 5, want 4"
		passes  = "the swap drained"
	)
	// A failure's tail is the newest DiagnosticTailBytes it said: the test says that much after its phase and its child.
	filler := strings.Repeat("the page waits on the swap. ", clioptions.DiagnosticTailBytes/len("the page waits on the swap. ")+1)
	fixture := func(body string) string {
		return "package stall\n\nimport (\n\t\"fmt\"\n\t\"net/http\"\n\t\"net/http/httptest\"\n\t\"os\"\n\t\"syscall\"\n\t\"testing\"\n)\n\n" +
			"var _, _, _, _ = fmt.Println, http.Get, httptest.NewServer, syscall.Kill\n\n" +
			"var _ = os.Getpid\n\n" +
			"func TestStalls(t *testing.T) {\n" + body + "}\n"
	}
	// stall blocks the test reading a reply its server never sends; ask says what the handler does first.
	stall := func(ask string) string {
		return "\tfmt.Println(" + strconv.Quote(phase) + ")\n\tfmt.Fprintln(os.Stderr, " + strconv.Quote(child) + ")\n\tfmt.Println(" + strconv.Quote(filler) + ")\n" +
			"\tnever := make(chan struct{})\n" +
			"\tserver := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {\n\t\t" + ask + "\n\t\t<-never\n\t}))\n" +
			"\tdefer server.Close()\n\t_, _ = http.Get(server.URL)\n"
	}
	lanes := Plan{LanesKept: trunk, Suites: []landing.CycleLane{
		{Name: "model-journey", Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./stall"}},
	}}
	run := func(ctx context.Context, selected Plan, body, message string) string {
		t.Helper()
		write("stall/stall_test.go", fixture(body))
		commitFixture(t, root, message)
		var output bytes.Buffer
		_ = executeRun(ctx, &output, root, "C:/stores/selected", nil, selected, scopeLanes)
		return output.String()
	}
	keptIn := regexp.MustCompile(`validate -run: ` + regexp.QuoteMeta(key) + `'s whole output is kept in (.+)\n`)
	read := func(path string) string {
		t.Helper()
		return string(testcheck.Must(os.ReadFile(path))(t))
	}

	said := run(t.Context(), lanes, stall("_ = syscall.Kill(os.Getpid(), syscall.SIGQUIT)"), "the test stalls and is asked for its stacks")
	named := keptIn.FindStringSubmatch(said)
	if named == nil {
		t.Fatalf("the stalled test's failure names no file that keeps its whole output:\n%s", said)
	}
	failure := named[1]
	if !strings.HasPrefix(failure, processlock.TestOutput.Path(trunk)+string(filepath.Separator)) {
		t.Errorf("the stalled test's output is kept in %s; want it beside the lanes' records, in %s", failure, processlock.TestOutput.Path(trunk))
	}
	if strings.Contains(said, phase) {
		t.Fatalf("the log holds the stalled test's phase, so its tail did not lose it and nothing here is shown:\n%s", said)
	}
	dump := read(failure)
	for what, want := range map[string]string{"its phase": phase, "its child's last words": child, "the signal's dump": "SIGQUIT",
		"the test's own frames": "lanefixture/stall.TestStalls"} {
		if !strings.Contains(dump, want) {
			t.Errorf("the kept output of the stalled test lacks %s, %q:\n%s", what, want, dump)
		}
	}
	if results := testcheck.Must(plan.ReadTestResults(trunk))(t); !results[key].Failed {
		t.Fatalf("the stalled test is kept as %+v; want it failed", results[key])
	}

	yielding := lanes
	yielding.Yields = func() (string, bool, error) { return "a newer commit", true, nil }
	// The test now stalls with no one asking for its stacks: the run that yields does not reach it, and the next is
	// stopped while it runs, at the same commit.
	run(t.Context(), yielding, stall("<-never"), "a run that yields to a newer commit")
	stopping, stop := context.WithCancelCause(t.Context())
	defer stop(nil)
	stopped := &stopOn{needle: "run\tlanefixture/stall\tTestStalls", stop: stop}
	_ = executeRun(stopping, stopped, root, "C:/stores/selected", nil, lanes, scopeLanes)
	if stopped.mu.Lock(); !strings.Contains(stopped.said.String(), "ended by the run's stop") && !strings.Contains(stopped.said.String(), "stops unfinished") {
		t.Errorf("the run stopped while the test ran said:\n%s", stopped.said.String())
	}
	stopped.mu.Unlock()
	said = run(t.Context(), lanes, "\tt.Fatal("+strconv.Quote(another)+")\n", "the test fails another way")
	if kept := read(failure); kept != dump {
		t.Fatalf("after a yield, a stop and a failure of another kind, the first failure's kept output reads:\n%s", kept)
	}
	if named := keptIn.FindStringSubmatch(said); named == nil || named[1] == failure || !strings.Contains(read(named[1]), another) {
		t.Errorf("the failure of another kind is kept as %v; want it in the test's last run, apart from the first failure:\n%s", named, said)
	}

	run(t.Context(), lanes, "\tt.Log("+strconv.Quote(passes)+")\n", "the test passes")
	if results := testcheck.Must(plan.ReadTestResults(trunk))(t); !results[key].Passed() {
		t.Fatalf("the test that passed is kept as %+v", results[key])
	}
	if kept := read(failure); kept != dump {
		t.Errorf("the pass after the stall emptied its kept output, which reads:\n%s", kept)
	}
	last := filepath.Join(filepath.Dir(failure), "TestStalls.txt")
	if pass := read(last); !strings.Contains(pass, passes) || strings.Contains(pass, "SIGQUIT") {
		t.Errorf("the pass is kept in %s as:\n%s\nwant the pass alone, apart from the stall", last, pass)
	}
}
