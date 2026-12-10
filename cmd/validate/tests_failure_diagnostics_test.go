package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

func diagnosticEvent(action, pkg, test, output string) string {
	data, err := json.Marshal(map[string]string{"Action": action, "Package": pkg, "Test": test, "Output": output})
	if err != nil {
		panic(err)
	}
	return string(data) + "\n"
}

// blockedAnnouncement names the environment variable carrying the address
// the blocked fixture connects to once it has entered its block.
const blockedAnnouncement = "OVERGO_FAILURE_DIAGNOSTICS_BLOCKED"

func TestFailureDiagnostics(t *testing.T) {
	t.Parallel()
	if os.Getenv("OVERGO_FAILURE_DIAGNOSTICS_CHILD") == "wait" {
		fmt.Fprint(os.Stdout, diagnosticEvent("run", "fixture", "TestBlocked", ""))
		// Both streams feed the parser, so the fixture announces its block by
		// connecting to its caller, then lives until the caller ends it: it
		// reads from the connection, which the caller holds open and never
		// writes to. A goroutine parked on the network is no deadlock to the
		// runtime, where an empty select is one: with every goroutine asleep
		// the runtime ended the fixture by itself a few milliseconds after
		// its announcement, and the caller's cancellation had to win that race.
		connection := testcheck.Must(net.Dial("tcp", os.Getenv(blockedAnnouncement)))(t)
		_, _ = connection.Read(make([]byte, 1))
		// The read returns only when the caller is gone.
		os.Exit(1)
	}
	if os.Getenv("OVERGO_FAILURE_DIAGNOSTICS_CHILD") == "1" {
		fmt.Fprint(os.Stdout, diagnosticEvent("output", "fixture", "TestBroken", "assertion: expected preserved value\n"))
		fmt.Fprint(os.Stderr, diagnosticEvent("fail", "fixture", "TestBroken", ""))
		fmt.Fprintln(os.Stdout, "{malformed")
		for range 1000 {
			fmt.Fprintln(os.Stdout, strings.Repeat("x", clioptions.DiagnosticTailBytes))
		}
		os.Exit(1)
	}
	runFixture := func(t *testing.T, input string, processErr error) (string, testevidence.GoTestReport) {
		t.Helper()
		var output strings.Builder
		report, parseErr := testevidence.ReadGoTestJSON(strings.NewReader(input), testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		err := runTests(t.TempDir(), nil, &output, func([]string) (testevidence.GoTestReport, error) {
			return report, errors.Join(parseErr, processErr)
		})
		if err == nil {
			t.Fatalf("failure accepted: report=%+v output=%s", report, output.String())
		}
		return output.String(), report
	}
	t.Run("named assertion survives unrelated passing output", func(t *testing.T) {
		var input strings.Builder
		input.WriteString(diagnosticEvent("run", "broken", "TestWrong", "") +
			diagnosticEvent("output", "broken", "TestWrong", "expected 4, got 7\n") +
			diagnosticEvent("fail", "broken", "TestWrong", "") +
			diagnosticEvent("fail", "broken", "", ""))
		for range 100 {
			input.WriteString(diagnosticEvent("output", "passing", "TestGood", strings.Repeat("irrelevant", 100)+"\n"))
		}
		input.WriteString(diagnosticEvent("pass", "passing", "TestGood", "") + diagnosticEvent("pass", "passing", "", ""))
		output, report := runFixture(t, input.String(), nil)
		if !strings.Contains(output, "broken: TestWrong") || !strings.Contains(output, "expected 4, got 7") || strings.Contains(output, "irrelevant") {
			t.Fatalf("diagnostic=%s", output)
		}
		if len(report.Diagnostics) != 1 {
			t.Fatalf("diagnostics=%v", report.Diagnostics)
		}
	})
	t.Run("timeout cause survives stack tail", func(t *testing.T) {
		var input strings.Builder
		input.WriteString(diagnosticEvent("start", "hung", "", "") + diagnosticEvent("run", "hung", "TestBlocked", "") +
			diagnosticEvent("output", "hung", "", "panic: test timed out after 1s\n"))
		for range 100 {
			input.WriteString(diagnosticEvent("output", "hung", "", "goroutine stack "+strings.Repeat("frame ", 100)+"\n"))
		}
		input.WriteString(diagnosticEvent("output", "hung", "", "last stack frame\n") + diagnosticEvent("fail", "hung", "", ""))
		output, report := runFixture(t, input.String(), errors.New("exit status 1"))
		for _, want := range []string{"panic: test timed out after 1s", "unfinished: hung: TestBlocked", "last stack frame"} {
			if !strings.Contains(output, want) {
				t.Fatalf("missing %q in %s", want, output)
			}
		}
		if len(strings.Join(report.Diagnostics, "")) > 3*clioptions.DiagnosticTailBytes {
			t.Fatal("full stack retained")
		}
	})
	t.Run("panic reason survives test output", func(t *testing.T) {
		var input strings.Builder
		input.WriteString(diagnosticEvent("run", "panicpkg", "TestPanic", "") +
			diagnosticEvent("output", "panicpkg", "TestPanic", "panic: invalid buffer ownership\n"))
		for range 100 {
			input.WriteString(diagnosticEvent("output", "panicpkg", "TestPanic", strings.Repeat("frame ", 100)+"\n"))
		}
		input.WriteString(diagnosticEvent("fail", "panicpkg", "TestPanic", ""))
		output, _ := runFixture(t, input.String(), errors.New("exit status 2"))
		if !strings.Contains(output, "panic: invalid buffer ownership") || !strings.Contains(output, "panicpkg: TestPanic") {
			t.Fatal(output)
		}
	})
	t.Run("malformed event preserves earlier verdicts", func(t *testing.T) {
		input := diagnosticEvent("output", "broken", "TestFirst", "original assertion\n") +
			diagnosticEvent("fail", "broken", "TestFirst", "") + "{bad event\n"
		output, report := runFixture(t, input, nil)
		for _, want := range []string{"decode go test event", "original assertion", "broken: TestFirst", "{bad event"} {
			if !strings.Contains(output, want) {
				t.Fatalf("missing %q in %s", want, output)
			}
		}
		if len(report.Failed) != 1 {
			t.Fatalf("failed evidence lost: %+v", report)
		}
	})
	t.Run("truncated stream is unfinished", func(t *testing.T) {
		output, _ := runFixture(t, diagnosticEvent("start", "partial", "", "")+diagnosticEvent("run", "partial", "TestStillRunning", ""), nil)
		if !strings.Contains(output, "unfinished: partial: TestStillRunning") {
			t.Fatal(output)
		}
	})
	t.Run("malformed prefix preserves later diagnostics", func(t *testing.T) {
		input := "# compiler output\n" + diagnosticEvent("output", "later", "TestAfterMalformed", "assertion after malformed event\n") +
			diagnosticEvent("fail", "later", "TestAfterMalformed", "") + "source.go:42: undefined: missingSymbol\n"
		output, report := runFixture(t, input, errors.New("exit status 1"))
		for _, want := range []string{"decode go test event", "assertion after malformed event", "later: TestAfterMalformed", "undefined: missingSymbol"} {
			if !strings.Contains(output, want) {
				t.Fatalf("missing %q in %s", want, output)
			}
		}
		if len(report.Failed) != 1 {
			t.Fatal("later failure verdict was discarded")
		}
	})
	t.Run("build output names its import path", func(t *testing.T) {
		input := "{\"Action\":\"build-output\",\"ImportPath\":\"broken/build\",\"Output\":\"undefined: missingBuildSymbol\\n\"}\n"
		output, _ := runFixture(t, input, errors.New("exit status 1"))
		if !strings.Contains(output, "broken/build") || !strings.Contains(output, "missingBuildSymbol") {
			t.Fatal(output)
		}
	})
	t.Run("advisory skips do not bury failures", func(t *testing.T) {
		var input strings.Builder
		input.WriteString(diagnosticEvent("output", "broken", "TestFailure", "causal assertion\n") + diagnosticEvent("fail", "broken", "TestFailure", ""))
		for index := range 100 {
			name := fmt.Sprintf("TestOptional%d", index)
			input.WriteString(diagnosticEvent("output", "optional", name, strings.Repeat("unavailable fixture ", 100)) + diagnosticEvent("skip", "optional", name, ""))
		}
		report, err := testevidence.ReadGoTestJSON(strings.NewReader(input.String()), testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes})
		if err != nil || len(report.Skipped) != 100 || len(report.Diagnostics) != 1 || !strings.Contains(report.Diagnostics[0], "causal assertion") {
			t.Fatalf("err=%v report=%+v", err, report)
		}
	})
	t.Run("success stays quiet and counted", func(t *testing.T) {
		input := diagnosticEvent("run", "okpkg", "TestWorks", "") +
			diagnosticEvent("output", "okpkg", "TestWorks", "diagnostic from passing test\n") +
			diagnosticEvent("pass", "okpkg", "TestWorks", "") + diagnosticEvent("pass", "okpkg", "", "")
		var output strings.Builder
		err := runTests(t.TempDir(), nil, &output, func([]string) (testevidence.GoTestReport, error) {
			return testevidence.ReadGoTestJSON(strings.NewReader(input), testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		})
		if err != nil || strings.Contains(output.String(), "diagnostic from passing test") || !strings.Contains(output.String(), "PASS packages=1 tests=1") {
			t.Fatalf("err=%v output=%s", err, output.String())
		}
	})
	t.Run("malformed subprocess drains pipe", func(t *testing.T) {
		ctx := t.Context()
		report, err := testevidence.RunGoTestCommand(ctx, processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^TestFailureDiagnostics$"},
			Env: append(os.Environ(), "OVERGO_FAILURE_DIAGNOSTICS_CHILD=1"),
		}, testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		if ctx.Err() != nil {
			t.Fatal(context.Cause(ctx))
		}
		if err == nil || len(report.Failed) != 1 || !strings.Contains(strings.Join(report.Diagnostics, ""), "expected preserved value") {
			t.Fatalf("err=%v report=%+v", err, report)
		}
	})
	t.Run("streamed successful process", func(t *testing.T) {
		// A passing package of a module of its own: run on this checkout, go test kept this package's pass under the
		// identity of the whole tree, which every commit changes (SQA-721).
		module := t.TempDir()
		testcheck.WriteTextFile(t, module, "go.mod", "module fixture\n\ngo 1.26\n")
		testcheck.WriteTextFile(t, module, "passing/passing_test.go", "package passing\n\nimport \"testing\"\n\nfunc TestPasses(t *testing.T) {}\n")
		report, err := runGoTest(t.Context(), module, []string{"./passing"})
		if err != nil || testevidence.RequireComplete(report) != nil || report.PassedTests == 0 || report.PassedPackages != 1 {
			t.Fatalf("err=%v report=%+v", err, report)
		}
		if len(report.Diagnostics) != 0 {
			t.Fatalf("successful transcript retained: %v", report.Diagnostics)
		}
	})
	t.Run("cancellation preserves unfinished evidence", func(t *testing.T) {
		// The caller ends the run once the fixture announces its block.
		ended := errors.New("the caller ended the blocked run")
		ctx, cancel := context.WithCancelCause(t.Context())
		blocked := testcheck.Must(net.Listen("tcp", "127.0.0.1:0"))(t)
		defer blocked.Close()
		// The fixture's connection is held open until the run has ended: the
		// fixture lives on its read of it.
		announced := make(chan net.Conn, 1)
		go func() {
			connection, _ := blocked.Accept()
			announced <- connection
			cancel(ended)
		}()
		report, err := testevidence.RunGoTestCommand(ctx, processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^TestFailureDiagnostics$"},
			Env: append(os.Environ(), "OVERGO_FAILURE_DIAGNOSTICS_CHILD=wait", blockedAnnouncement+"="+blocked.Addr().String()),
		}, testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		// A fixture that never announced leaves the accept waiting: closing the listener ends it.
		_ = blocked.Close()
		if connection := <-announced; connection != nil {
			_ = connection.Close()
		}
		if !errors.Is(err, ended) || len(report.Unfinished) != 1 || report.Unfinished[0] != "fixture: TestBlocked" {
			t.Fatalf("err=%v report=%+v", err, report)
		}
	})
	t.Run("start failure returns without a blocked pipe", func(t *testing.T) {
		if _, err := testevidence.RunGoTestCommand(t.Context(), processcontrol.Command{}, testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes}); err == nil {
			t.Fatal("absent process accepted")
		}
	})
	t.Run("read errors retain failures", func(t *testing.T) {
		reader := io.MultiReader(strings.NewReader(diagnosticEvent("fail", "broken", "TestRead", "")), diagnosticReadError{})
		report, err := testevidence.ReadGoTestJSON(reader, testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		if err == nil || len(report.Failed) != 1 {
			t.Fatalf("err=%v report=%+v", err, report)
		}
	})
}

type diagnosticReadError struct{}

func (diagnosticReadError) Read([]byte) (int, error) { return 0, errors.New("fixture read failed") }
