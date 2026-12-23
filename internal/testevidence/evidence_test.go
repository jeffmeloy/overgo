package testevidence

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/verifycmd"
)

func TestVerifyGoTestEvidenceSubtests(t *testing.T) {
	// The fixture is a module of its own, where go test runs it: run from this package's folder, go test kept this
	// package's pass under the identity of the whole tree, which every commit changes (SQA-721).
	module := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(module, "go.mod"), []byte("module selector\n\ngo 1.26\n"), 0600))
	fixture := filepath.Join(module, "selector_test.go")
	const source = `package selector
import "testing"
func TestProbe(t *testing.T) {
 t.Run("child", func(t *testing.T) { t.Run("leaf", func(t *testing.T) {}) })
 t.Run("space name", func(t *testing.T) {})
 t.Run("skip", func(t *testing.T) { t.Skip("fixture skip") })
 t.Run("fail", func(t *testing.T) { t.Fatal("fixture failure") })
}
func TestOther(t *testing.T) {}
func TestSkippedParent(t *testing.T) { t.Run("child", func(t *testing.T) { t.Skip("fixture skip") }) }
func TestLogsPass(t *testing.T) { t.Log("--- PASS: TestLogsPass (0.00s)"); t.Skip("fixture skip") }
`
	testcheck.NoError(t, os.WriteFile(fixture, []byte(source), 0600))
	var passing string
	for _, tc := range []struct {
		pattern string
		accept  bool
	}{
		{`^TestProbe$/^child$`, true},
		{`^TestProbe$/^child$/^leaf$`, true},
		{`^TestOther$|^TestProbe$/^child$`, true},
		{`^TestProbe$/^[c/|]hild$`, true},
		{`^(TestOther|TestProbe)$/^child$`, true},
		{`^TestProbe$/^space name$`, true},
		{`^TestProbe\/child$`, false},
		{`^(TestProbe/child)$`, false},
		{`^TestProbe$/^missing$`, false},
		{`^TestProbe$/^skip$`, false},
		{`^TestProbe$/^fail$`, false},
		{`^TestProbe$`, false},
		{`^TestSkippedParent$`, false},
		{`^TestLogsPass$`, false},
		{`^TestProbe$/[`, false},
		{`^TestProbe$/\`, false},
	} {
		t.Run(tc.pattern, func(t *testing.T) {
			out, runErr := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"test", "-json", fixture, "-run", tc.pattern, "-count=1"}, Dir: module})
			command := "go test ./fixture -run '" + tc.pattern + "' -count=1"
			if err := VerifyGoTestEvidence(command, string(out)); (err == nil) != tc.accept {
				t.Errorf("evidence = %v, accept = %v; go test = %v\n%s", err, tc.accept, runErr, out)
			}
			if tc.accept && runErr != nil {
				t.Fatalf("native Go selector failed: %v\n%s", runErr, out)
			}
			if tc.pattern == `^TestProbe$/^child$` {
				passing = string(out)
			}
		})
	}
	const command = "go test ./fixture -run '^TestProbe$/^child$'"
	compound := command + " && " + command
	if err := VerifyGoTestEvidence(compound, passing+passing); err != nil {
		t.Fatalf("separate complete invocations rejected: %v", err)
	}
	other := strings.ReplaceAll(passing, "TestProbe", "TestAnother")
	guarded := "test -f fixture.go && " + command + " && " + strings.ReplaceAll(command, "TestProbe", "TestAnother")
	if err := VerifyGoTestEvidence(guarded, passing+"fixture present\n"+other); err != nil {
		t.Fatalf("guarded distinct selectors rejected: %v", err)
	}
	if err := VerifyGoTestEvidence(guarded, passing+passing); err == nil {
		t.Fatal("first selector hid a missing second selector")
	}
	otherPackage := strings.ReplaceAll(passing, "command-line-arguments", "example/other")
	// A same-named test skipped in another package keeps its own verdict
	// in either event order: neither package lends the other its outcome.
	otherSkipped := strings.ReplaceAll(otherPackage, `"Action":"pass","Package":"example/other","Test":"TestProbe/child"`, `"Action":"skip","Package":"example/other","Test":"TestProbe/child"`)
	for _, stream := range []string{passing + otherSkipped, otherSkipped + passing} {
		report, err := GoTestJSONReport(stream)
		if err != nil || !report.PackagePassed("command-line-arguments") || report.PackagePassed("example/other") || !slices.Equal(report.Skipped, []string{"example/other: TestProbe/child"}) {
			t.Fatalf("same-named tests across packages exchanged verdicts: %+v, %v", report, err)
		}
	}
	for _, mutation := range []string{"package terminal", "child terminal", "child absent", "child skipped", "child failed", "unrelated skip", "package contradicted"} {
		t.Run(mutation, func(t *testing.T) {
			var out strings.Builder
			for line := range strings.SplitSeq(passing, "\n") {
				if line == "" {
					continue
				}
				var event goTestEvent
				testcheck.NoError(t, json.Unmarshal([]byte(line), &event))
				child := strings.HasPrefix(event.Test, "TestProbe/child")
				if mutation == "package terminal" && event.Test == "" && event.Action == "pass" || mutation == "child terminal" && child && event.Action == "pass" || mutation == "child absent" && child {
					continue
				}
				if child && event.Action == "pass" {
					switch mutation {
					case "child skipped":
						event.Action = "skip"
					case "child failed":
						event.Action = "fail"
					}
				}
				if event.Test == "" && event.Action == "pass" {
					extra := event
					if mutation == "unrelated skip" {
						extra.Test, extra.Action = "TestOther", "skip"
					}
					if mutation == "package contradicted" {
						extra.Action = "fail"
					}
					if mutation == "unrelated skip" || mutation == "package contradicted" {
						testcheck.NoError(t, json.NewEncoder(&out).Encode(extra))
					}
				}
				testcheck.NoError(t, json.NewEncoder(&out).Encode(event))
			}
			if err := VerifyGoTestEvidence(command, out.String()); (err == nil) != (mutation == "unrelated skip") {
				t.Fatalf("mutated evidence = %v", err)
			}
			if err := VerifyGoTestEvidence(compound, passing+out.String()); (err == nil) != (mutation == "unrelated skip") {
				t.Fatalf("earlier pass hid later incomplete invocation: %v", err)
			}
		})
	}
	if err := VerifyGoTestEvidence(command, ""); err == nil {
		t.Fatal("empty evidence passed")
	}
	for _, pattern := range []string{`^TestProbe$/[`, `^TestProbe$/\`} {
		if _, err := verifycmd.GoTestTargets("go test ./fixture -run '"+pattern+"'", true); err == nil {
			t.Fatalf("malformed selector %q passed admission", pattern)
		}
	}
}

func TestGoTestJSONReportPreservesSkippedEvidence(t *testing.T) {
	out := "{\"Action\":\"skip\",\"Package\":\"overgo/example\",\"Test\":\"TestFixture\",\"Output\":\"UNAVAILABLE: fixture\\n\"}\n"
	report := testcheck.Must(GoTestJSONReport(out))(t)
	if len(report.Skipped) != 1 {
		t.Fatalf("report = %+v", report)
	}
	if err := RequireComplete(report); err == nil {
		t.Fatal("strict evidence accepted a skipped fixture")
	}
}

func TestCIRequiredEvidence(t *testing.T) {
	out := fmt.Sprintf(
		"{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestPass\"}\n"+
			"{\"Action\":\"attr\",\"Package\":\"x\",\"Test\":\"TestSlow\",\"Key\":%q,\"Value\":%q}\n"+
			"{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestSlow\"}\n"+
			"{\"Action\":\"pass\",\"Package\":\"x\"}\n",
		testskip.Key, testskip.KindShort,
	)
	report := testcheck.Must(goTestJSONReport(out, true, false))(t)
	if report.PassedTests != 1 || report.PassedPackages != 1 || len(report.ClassifiedSkipped) != 1 {
		t.Fatalf("required evidence counts are wrong: %+v", report)
	}
	if len(report.Skipped) != 0 {
		t.Fatalf("required evidence unexpectedly incomplete: %+v", report)
	}
	mystery, err := goTestJSONReport(out+"{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestMystery\"}\n", true, false)
	if err == nil && RequireComplete(mystery) == nil {
		t.Fatal("CI evidence accepted an unclassified skip")
	}
}

func TestVerifyOutput(t *testing.T) {
	tests := []struct {
		name, output    string
		goTest, wantErr bool
	}{
		{name: "pass", goTest: true, output: "--- PASS: TestX (0.00s)\nPASS\n"},
		{name: "benchmark", goTest: true, output: "BenchmarkX-8  1  120 ns/op\nPASS\n"},
		{name: "benchmark name only", goTest: true, output: "BenchmarkX\nPASS\n", wantErr: true},
		{name: "skip", goTest: true, output: "--- SKIP: TestX (0.00s)\nPASS\n", wantErr: true},
		{name: "quiet", goTest: true, output: "ok\tx\t0.1s\n", wantErr: true},
		{name: "non-go", output: ""},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := testskip.VerifyOutput(test.goTest, test.output) != nil; got != test.wantErr {
				t.Fatalf("error = %v, want %v", got, test.wantErr)
			}
		})
	}
}

func TestVerifyGoTestEvidenceWithoutRun(t *testing.T) {
	passing := "{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"x\"}\n"
	testcheck.NoError(t, VerifyGoTestEvidence("go test ./x -count=1", passing))
	if err := VerifyGoTestEvidence("go test ./x -count=1", "{\"Action\":\"pass\",\"Package\":\"x\"}\n"); err == nil {
		t.Fatal("package-only output passed without an executed test")
	}
	skipped := "{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"x\"}\n"
	if err := VerifyGoTestEvidence("go test ./x -count=1", skipped); err == nil {
		t.Fatal("broad acceptance credited a skipped test")
	}
}

func TestVerifyGoTestEvidenceClassifiesExplicitShortExclusions(t *testing.T) {
	passing := "{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"x\"}\n"
	classified := fmt.Sprintf(
		"{\"Action\":\"attr\",\"Package\":\"x\",\"Test\":\"TestIntegration\",\"Key\":%q,\"Value\":%q}\n"+
			"{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestIntegration\"}\n",
		testskip.Key, testskip.KindShort,
	)
	testcheck.NoError(t, VerifyGoTestEvidence("go test -race -short ./x", passing+classified))
	if err := VerifyGoTestEvidence("go test -race ./x", passing+classified); err == nil {
		t.Fatal("non-short verifier accepted a short exclusion")
	}
	if err := VerifyGoTestEvidence("go test -race -short ./x", passing+"{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestMystery\"}\n"); err == nil {
		t.Fatal("short verifier accepted an unclassified skip")
	}
}

func TestVerifyGoTestEvidenceMixedCommand(t *testing.T) {
	passing := "{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"x\"}\n"
	command := "go test ./x && go run ./cmd/device-lane"
	testcheck.NoError(t, VerifyGoTestEvidence(command, passing+"device lane green\n"))
	if err := VerifyGoTestEvidence(command, passing+"{malformed event\n"); err == nil {
		t.Fatal("mixed verifier accepted malformed JSON event")
	}
	if err := VerifyGoTestEvidence("go test ./x", passing+"unexpected output\n"); err == nil {
		t.Fatal("test-only verifier accepted auxiliary output")
	}
}

// TestAVerifyReadsAnIndentedJSONDocumentBesideItsTests holds a verify that runs another command beside go test to
// that command's indented JSON: benchmark -check-paired printed its verdict as one, and the reader took the document's
// opening "{" for a malformed go test event, so gemma-native-precision/do's verify, whose check and tests all passed,
// read as VACUOUS. A one-line malformed event still fails, and a document left open credits no test after it.
func TestAVerifyReadsAnIndentedJSONDocumentBesideItsTests(t *testing.T) {
	passing := "{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"x\"}\n"
	verdict := "{\n  \"outcome\": \"pass\",\n  \"bounds\": [\n    {\n      \"held\": true\n    }\n  ]\n}\n"
	command := "go run ./cmd/benchmark -check-paired protocol.json && go test ./x -count=1 -run '^TestOne$'"
	if err := VerifyGoTestEvidence(command, verdict+passing); err != nil {
		t.Fatalf("a verify printing an indented verdict beside its passing test was refused: %v", err)
	}
	if err := VerifyGoTestEvidence(command, verdict+"{malformed event\n"+passing); err == nil {
		t.Fatal("a malformed go test event beside an indented verdict was accepted")
	}
	if err := VerifyGoTestEvidence(command, "{\n  \"outcome\": \"pass\",\n"+passing); err == nil {
		t.Fatal("a document left open credited the tests after it")
	}
}

// TestFailureSummary holds a failed run's summary to what failed and where it hung: the failed tests and packages,
// and a test that started and never ended, with what it said last, as a goroutine dump that ended its process
// (no-endless-loops: a browser lane hung 80 minutes, and the dump of the test it hung in was left out). A stream no go
// test wrote has none, and its caller keeps the raw output.
func TestFailureSummary(t *testing.T) {
	evidence := "{\"Action\":\"fail\",\"Package\":\"x\",\"Test\":\"TestBroken\"}\n" +
		"{\"Action\":\"fail\",\"Package\":\"x\"}\n" +
		"device diagnostics\n"
	if got := testcheck.Must(FailureSummary(evidence))(t); got != "x: TestBroken, x" {
		t.Fatalf("failure summary = %q", got)
	}
	hung := "{\"Action\":\"run\",\"Package\":\"y\",\"Test\":\"TestWaits\"}\n" +
		"{\"Action\":\"output\",\"Package\":\"y\",\"Test\":\"TestWaits\",\"Output\":\"goroutine 7 [select]: y.wait()\\n\"}\n" +
		"{\"Action\":\"fail\",\"Package\":\"y\"}\n"
	if got := testcheck.Must(FailureSummary(hung))(t); !strings.HasPrefix(got, "y, y: TestWaits (did not finish)") || !strings.Contains(got, "goroutine 7 [select]: y.wait()") {
		t.Fatalf("a hung test's summary = %q; want it named unfinished with what it said last", got)
	}
	summary := testcheck.Must(FailureSummary(evidence + hung))(t)
	failed, interrupted := SummaryTests(summary)
	if !slices.Equal(failed, []string{"x: TestBroken"}) || !slices.Equal(interrupted, []string{"y: TestWaits"}) {
		t.Fatalf("failed %q, interrupted %q in %q", failed, interrupted, summary)
	}
	if got, err := FailureSummary("held-by-verifier\n"); err != nil || got != "" {
		t.Fatalf("a stream no go test wrote summarizes as %q (%v), want none", got, err)
	}
}

// TestAFailuresAssertionLeadsItsDiagnostic holds a failed test's diagnostic to the start of the check that failed: the
// file and line go test prints, with the message's head, though the line runs past the bound and more output follows
// it. On 2026-12-09 linux-truth's web UI refusal kept only a long line's tail, the page's text, and named neither the
// predicate nor the file that waited for it.
func TestAFailuresAssertionLeadsItsDiagnostic(t *testing.T) {
	t.Parallel()
	event := func(action, output string) string {
		return string(testcheck.Must(json.Marshal(map[string]string{"Action": action, "Package": "x", "Test": "TestPage", "Output": output}))(t)) + "\n"
	}
	const head = "    page_test.go:471: the tab opens: the page is idle and the predicate does not hold"
	stream := event("run", "") + event("output", "    page_test.go:12: opened the page\n") +
		event("output", head+", panels "+strings.Repeat("x", 400)+"\n") +
		event("output", "--- FAIL: TestPage (0.54s)\n") + event("fail", "") +
		`{"Action":"fail","Package":"x"}` + "\n"
	report := testcheck.Must(ReadGoTestJSON(strings.NewReader(stream), GoTestOptions{DiagnosticBytes: 128}))(t)
	if got := report.FailedAssertion("TestPage"); !strings.HasPrefix(got, "the tab opens: the page is idle") || strings.Contains(got, "\n") || report.FailedAssertion("TestOther") != "" {
		t.Fatalf("wrong focused assertion %q", got)
	}
	if got := Failures(report); !strings.Contains(got, head) || strings.Contains(got, "opened the page") {
		t.Fatalf("the failure reads %q; want it to carry the failed check's line from its start, not an earlier log", got)
	}
}

// TestVerifyGoTestEvidencePairsSelectorsPerInvocation holds a chained
// verifier to being judged invocation by invocation: the targeted invocation
// answers for its packages' reports and the broad one for its own, an
// auxiliary command between them yields nothing, and each invocation must
// have produced a report that meets its own contract.
func TestVerifyGoTestEvidencePairsSelectorsPerInvocation(t *testing.T) {
	command := "OVERGO_DATA_ROOT=C:/root go test ./cmd/x -run '^TestOne$' -count=1 && go test ./internal/y -count=1 && go run ./cmd/lane -diagnostic"
	targeted := "{\"Action\":\"start\",\"Package\":\"overgo/cmd/x\"}\n" +
		"{\"Action\":\"run\",\"Package\":\"overgo/cmd/x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/cmd/x\",\"Test\":\"TestOne\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/cmd/x\"}\n"
	broad := "{\"Action\":\"start\",\"Package\":\"overgo/internal/y\"}\n" +
		"{\"Action\":\"run\",\"Package\":\"overgo/internal/y\",\"Test\":\"TestTwo\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/internal/y\",\"Test\":\"TestTwo\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/internal/y\"}\n"
	testcheck.NoError(t, VerifyGoTestEvidence(command, targeted+broad+"lane passed\n"))
	for name, out := range map[string]string{
		"broad invocation skipped":   targeted + strings.ReplaceAll(broad, "\"pass\",\"Package\":\"overgo/internal/y\",\"Test\"", "\"skip\",\"Package\":\"overgo/internal/y\",\"Test\""),
		"selector matched nothing":   strings.ReplaceAll(targeted, "TestOne", "TestOther") + broad,
		"broad invocation absent":    targeted,
		"targeted invocation absent": broad,
	} {
		if err := VerifyGoTestEvidence(command, out+"lane passed\n"); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// TestEveryNamedTestNeedsPassingEvidence requires all explicitly selected names within the same invocation.
func TestEveryNamedTestNeedsPassingEvidence(t *testing.T) {
	t.Parallel()
	const command = "go test ./a ./b -run '^(TestA|TestB)$'"
	report := func(pkg, name, action string) string {
		return fmt.Sprintf(`{"Action":"start","Package":"fixture/%[1]s"}
{"Action":"run","Package":"fixture/%[1]s","Test":"%[2]s"}
{"Action":"%[3]s","Package":"fixture/%[1]s","Test":"%[2]s"}
{"Action":"pass","Package":"fixture/%[1]s"}
`, pkg, name, action)
	}
	a, b := report("a", "TestA", "pass"), report("b", "TestB", "pass")
	testcheck.NoError(t, VerifyGoTestEvidence(command, b+a))
	for name, out := range map[string]string{
		"missing":       a,
		"skip":          a + report("b", "TestB", "skip"),
		"other package": a + report("c", "TestB", "pass"),
		"only child":    a + report("b", "TestB/child", "pass"),
		"unfinished":    a + strings.TrimSuffix(b, "{\"Action\":\"pass\",\"Package\":\"fixture/b\"}\n"),
	} {
		if err := VerifyGoTestEvidence(command, out); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	if err := VerifyGoTestEvidence(command+" && "+command, a+a+b); err == nil {
		t.Fatal("one invocation supplied the other one's missing member")
	}
	testcheck.NoError(t, VerifyGoTestEvidence("go test ./a -run '^Test[A-Z]$'", a))
}
