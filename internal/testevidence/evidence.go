// Package testevidence validates that successful test processes ran assertions.
package testevidence

import (
	"bufio"
	"cmp"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/testskip"
	"overgo/internal/verifycmd"
)

// ShortIntegrationSkip is the skip reason under its retained name, kept
// for harness files whose bytes an acquisition record binds; a new test
// calls testskip.Short.
const ShortIntegrationSkip = testskip.ShortIntegration

type GoTestReport struct {
	// StreamDigest binds diagnostics to consumed bytes without retaining raw output.
	StreamDigest      string
	PassedTests       int
	PassedPackages    int
	NoTestPackages    int
	ClassifiedSkipped []string
	// Remade names, among ClassifiedSkipped, the tests declared while their data is re-created (testskip.KindRemade).
	Remade     []string
	Skipped    []string
	Failed     []string
	Unfinished []string
	// Contended names, once each, the packages whose failures carried the
	// typed refusal of a physical resource claim: their tests claim the
	// device exclusively and cannot under a holder's lease.
	Contended   []string
	Diagnostics []string
	// Executions retain package lifecycle costs independently of evidence credit.
	Executions []PackageExecution
	tests      []testResult
	packages   map[string]packageEvidence
}

type packageEvidence struct {
	passed, tested, incomplete bool
}

type testResult struct {
	Package     string
	Name        string
	Action      string
	started     bool
	ineligible  bool
	excluded    bool
	elapsed     *float64
	costStart   string
	costEnd     string
	costInvalid bool
}

// PackageExecution reports a package process, not a test or compiler duration.
// Empty Action means interrupted; absent Elapsed means no terminal measurement.
type PackageExecution struct {
	Package string   `json:"package"`
	Action  string   `json:"action"`
	Started bool     `json:"started"`
	Elapsed *float64 `json:"elapsed_seconds,omitempty"`
}

// PackagePassed reports complete, non-vacuous package evidence independently
// of sibling failures, within the parsed execution profile. Declared short
// exclusions contribute no passes; all other skips prevent reuse.
func (report GoTestReport) PackagePassed(packagePath string) bool {
	result := report.packages[packagePath]
	return packagePath != "" && result.passed && result.tested && !result.incomplete
}

// RequireComplete rejects failed, unfinished or unclassified
// skipped tests. Classified short exclusions remain visible but are permitted.
func RequireComplete(report GoTestReport) error {
	if len(report.Failed) > 0 {
		return fmt.Errorf("%s failed", report.Failed[0])
	}
	if len(report.Unfinished) > 0 {
		return fmt.Errorf("%s did not finish", report.Unfinished[0])
	}
	if len(report.Skipped) > 0 {
		return fmt.Errorf("%s skipped", report.Skipped[0])
	}
	return nil
}

// ReadGoTestJSON reads a go test -json stream as RunGoTestCommand reads its command's: test evidence under the
// options' short skips and diagnostic budget, each package's verdict, terminal event and each top-level test's
// lifecycle given to the options' observers as the stream reports them, its bounded failure diagnostics and completed
// verdicts kept even when a later event is malformed.
func ReadGoTestJSON(reader io.Reader, options GoTestOptions) (GoTestReport, error) {
	if options.DiagnosticBytes <= 0 {
		return GoTestReport{}, fmt.Errorf("diagnostic byte limit must be positive")
	}
	return readGoTestJSON(reader, options.Short, false, options.DiagnosticBytes, options.Observe,
		packageProgressObserver(options.Progress, testProgressObserver(options)))
}

// GoTestJSONReport decodes complete test evidence without crediting skips.
// Callers decide whether the tested package is in the changed ownership cone.
func GoTestJSONReport(out string) (GoTestReport, error) {
	return goTestJSONReport(out, false, false)
}

func goTestJSONReport(out string, short, allowAuxiliary bool) (GoTestReport, error) {
	return readGoTestJSON(strings.NewReader(out), short, allowAuxiliary, 0, nil, nil)
}

type goTestEvent struct {
	Action, Package, ImportPath, Test, Output string
	Key, Value                                string
	Time                                      string
	Elapsed                                   *float64
}

func readGoTestJSON(reader io.Reader, short, allowAuxiliary bool, diagnosticBytes int, observe func(string, bool) error, eventObserved func(goTestEvent)) (report GoTestReport, err error) {
	digest := sha256.New()
	reader = io.TeeReader(reader, digest)
	scanner := bufio.NewScanner(reader)
	seen := false
	classified := map[string]bool{}
	remade := map[string]bool{}
	typed := map[string]bool{}
	contended := map[string]bool{}
	results := map[string]*testResult{}
	updates := packageUpdates{observe: observe, passed: map[string]bool{}}
	tails := map[string]diagnosticTail{}
	var malformed diagnosticTail
	defer func() {
		report.StreamDigest = fmt.Sprintf("%x", digest.Sum(nil))
		if err == nil && !allowAuxiliary {
			report.packages = map[string]packageEvidence{}
		}
		if malformed.tail != "" {
			report.Diagnostics = append(report.Diagnostics, "malformed output:\n"+malformed.text())
		}
		for _, key := range slices.Sorted(maps.Keys(results)) {
			result := results[key]
			if result.Name == "" && result.Package != "" && (result.started || result.Action != "") {
				report.Executions = append(report.Executions, PackageExecution{
					Package: result.Package, Action: result.Action, Started: result.started, Elapsed: result.elapsed,
				})
			}
			if result.Name != "" {
				report.tests = append(report.tests, *result)
			}
			name := result.Package
			if result.Name != "" {
				name += ": " + result.Name
			}
			if result.started && result.Action == "" {
				report.Unfinished = append(report.Unfinished, name)
			}
			if report.packages != nil {
				report.packages[result.Package] = includePackageResult(report.packages[result.Package], result)
			}
			if tail, found := tails[key]; found {
				report.Diagnostics = append(report.Diagnostics, name+":\n"+tail.text())
			}
		}
	}()
	// document says the stream is inside an indented JSON document another command of the verify printed.
	document := false
	for scanner.Scan() {
		raw := scanner.Text()
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		var event goTestEvent
		if allowAuxiliary {
			// A verify that runs more than go test interleaves the other commands' output, which may be an indented
			// JSON document (benchmark -check-paired prints its verdict so): from a line that is only "{" or "[" to the
			// line that only closes it, the lines are that document's, not go test events. A document left open
			// leaves every later line unread, so the verify credits no test it did not see.
			if document {
				document = raw != "}" && raw != "]"
				continue
			}
			if raw == "{" || raw == "[" {
				document = true
				continue
			}
			if !strings.HasPrefix(line, "{") {
				continue
			}
		}
		if decodeErr := json.Unmarshal([]byte(line), &event); decodeErr != nil {
			err = cmp.Or(err, fmt.Errorf("decode go test event: %w", decodeErr))
			if updateErr := updates.invalidate(); updateErr != nil {
				return report, errors.Join(err, updateErr)
			}
			if diagnosticBytes > 0 {
				malformed.append(line+"\n", diagnosticBytes)
			}
			continue
		}
		seen = true
		event.Package = cmp.Or(event.Package, event.ImportPath)
		if eventObserved != nil {
			eventObserved(event)
		}
		if terminal := results[event.Package+"\x00"]; terminal != nil && terminal.Action != "" && event.Test != "" {
			terminal.ineligible = true
		}
		key := event.Package + "\x00" + event.Test
		if results[key] == nil {
			results[key] = &testResult{Package: event.Package, Name: event.Test}
		}
		if results[key].Action != "" && event.Action != "output" || event.Action == "fail" {
			results[key].ineligible = true
		}
		if results[key].Action != "" && event.Action != "output" {
			results[key].costInvalid = true
		}
		if event.Action == "run" || event.Action == "start" {
			results[key].costInvalid = results[key].costInvalid || results[key].started
			results[key].costStart = event.Time
			results[key].started = true
		}
		if event.Output != "" && diagnosticBytes > 0 {
			tail := tails[key]
			tail.append(event.Output, diagnosticBytes)
			tails[key] = tail
		}
		// A recorded kind decides, replacing any reading of the skip text; a
		// test that recorded none -- a stored receipt, a frozen harness -- is
		// read by its skip message.
		if event.Action == "attr" && event.Key == testskip.Key {
			typed[key] = true
			remade[key] = event.Value == testskip.KindRemade
			classified[key] = short && event.Value == testskip.KindShort || event.Value == testskip.KindInapplicable || remade[key]
		} else if !typed[key] && (short && strings.Contains(event.Output, testskip.ShortIntegration) || strings.Contains(event.Output, testskip.Inapplicable) ||
			strings.Contains(event.Output, testskip.DataRemade)) {
			remade[key] = remade[key] || strings.Contains(event.Output, testskip.DataRemade)
			classified[key] = true
		}
		if strings.Contains(event.Output, processcontrol.ErrResourceBusy.Error()) {
			contended[key] = true
		}
		switch {
		case event.Action == "pass" && event.Test != "":
			report.PassedTests++
		case event.Action == "pass" && event.Test == "":
			report.PassedPackages++
		case event.Action == "skip" && event.Test != "" && classified[key]:
			results[key].excluded = true
			report.ClassifiedSkipped = append(report.ClassifiedSkipped, event.Package+": "+event.Test)
			if remade[key] {
				report.Remade = append(report.Remade, event.Package+": "+event.Test)
			}
		case event.Action == "skip" && event.Test != "":
			report.Skipped = append(report.Skipped, event.Package+": "+event.Test)
		case event.Action == "skip" && event.Test == "":
			report.NoTestPackages++
		case event.Action == "fail" && event.Test != "":
			report.Failed = append(report.Failed, event.Package+": "+event.Test)
			if contended[key] && !slices.Contains(report.Contended, event.Package) {
				report.Contended = append(report.Contended, event.Package)
			}
		case event.Action == "fail" && event.Test == "":
			report.Failed = append(report.Failed, event.Package)
		}
		if event.Action == "pass" || event.Action == "skip" || event.Action == "fail" {
			results[key].Action = event.Action
			results[key].costEnd = event.Time
			if event.Elapsed != nil && *event.Elapsed >= 0 {
				results[key].elapsed = event.Elapsed
			}
			if event.Action == "pass" || event.Action == "skip" && (!short || event.Test == "" || classified[key]) {
				delete(tails, key)
			}
		}
		if updateErr := updates.update(results, event.Package, err == nil); updateErr != nil {
			return report, errors.Join(err, updateErr)
		}
	}
	if scanErr := scanner.Err(); scanErr != nil {
		return report, errors.Join(err, fmt.Errorf("read go test events: %w", scanErr), updates.invalidate())
	}
	if !seen && err == nil {
		return report, ErrNoEvents
	}
	return report, err
}

// ErrNoEvents is a stream no go test wrote an event in.
var ErrNoEvents = errors.New("go test emitted no events")

// diagnosticTail keeps a failure's cause apart from its bounded output tail, from the cause's start: a panic's stack
// can push its first line out of the tail, and so can the rest of one long line. An assertion's own line, where go test
// prints the file and line a check failed at, had been kept only by its tail, and linux-truth's web UI refusal of
// 2026-12-09 named the page's text without the predicate or the file that waited for it. The latest assertion is the
// cause until a panic, a fatal error or a timeout, which stays (final).
type diagnosticTail struct {
	tail  string
	cause string
	final bool
}

// assertionLine says line opens as go test opens a check's message: indented under its test, the file and line the
// check failed at.
func assertionLine(line string) bool {
	trimmed := strings.TrimLeft(line, " \t")
	location, _, said := strings.Cut(trimmed, ": ")
	file, number, numbered := strings.Cut(location, ".go:")
	_, err := strconv.Atoi(number)
	return len(trimmed) < len(line) && said && numbered && err == nil && file != "" && !strings.ContainsAny(file, " \t")
}

// FailedAssertion returns the last located assertion on a failed test,
// excluding package output, the source location, and continuation lines.
func (report GoTestReport) FailedAssertion(test string) string {
	for _, diagnostic := range report.Diagnostics {
		name, output, ok := strings.Cut(diagnostic, ":\n")
		if !ok || !strings.HasSuffix(name, ": "+test) || !slices.Contains(report.Failed, name) {
			continue
		}
		var assertion string
		for line := range strings.SplitSeq(output, "\n") {
			if assertionLine(line) {
				_, assertion, _ = strings.Cut(line, ": ")
			}
		}
		if assertion != "" {
			return assertion
		}
	}
	return ""
}

func (tail *diagnosticTail) append(output string, limit int) {
	tail.tail = boundedDiagnostic(tail.tail+output, limit)
	for line := range strings.SplitSeq(output, "\n") {
		switch {
		case tail.final:
			return
		case strings.Contains(line, "panic:") || strings.Contains(line, "fatal error:") || strings.Contains(line, "test timed out"):
			tail.cause, tail.final = strings.Clone(line[:min(len(line), limit)]), true
		case assertionLine(line):
			tail.cause = strings.Clone(line[:min(len(line), limit)])
		}
	}
}

func boundedDiagnostic(text string, limit int) string {
	return strings.Clone(text[max(0, len(text)-limit):])
}

func (tail diagnosticTail) text() string {
	if tail.cause != "" && !strings.Contains(tail.tail, tail.cause) {
		return tail.cause + "\n" + tail.tail
	}
	return tail.tail
}

// FailedTests opens the line that names the tests and packages a run failed, a test as "package: test" and a package
// that failed before any test by its path: a commit's refusal, a verify's and a lane's output carry it, and the worklist
// counts a refusal by the tests after it.
const FailedTests = "failed tests/packages: "

// FailureSummary names failed tests and packages from a mixed verifier stream
// and appends each failed name's retained assertion tail, so a caller shows the
// final failing lines rather than the whole output wall. It is diagnostic only:
// callers still use the process exit code as authority, and keep the raw stream
// (its digest is report.StreamDigest) as the evidence of record. A stream no
// go test wrote has none (ErrNoEvents); one whose events do not read says why.
func FailureSummary(out string) (string, error) {
	report, err := failureReport(out)
	return Failures(report), err
}

func failureReport(out string) (GoTestReport, error) {
	report, err := readGoTestJSON(strings.NewReader(out), false, true, clioptions.DiagnosticTailBytes, nil, nil)
	if err != nil && !errors.Is(err, ErrNoEvents) {
		return GoTestReport{}, err
	}
	return report, nil
}

const unfinished = " (did not finish)"

// SummaryTests separates failed and interrupted tests on a summary's
// first line. Package names and diagnostic tails belong to neither list.
func SummaryTests(summary string) (failed, interrupted []string) {
	line, _, _ := strings.Cut(summary, "\n")
	for item := range strings.SplitSeq(line, ", ") {
		name := strings.TrimSpace(item)
		if pkg, test, ok := strings.Cut(name, ": "); !ok || pkg == "" || test == "" {
			continue
		}
		if test, stopped := strings.CutSuffix(name, unfinished); stopped {
			interrupted = append(interrupted, test)
		} else {
			failed = append(failed, name)
		}
	}
	return failed, interrupted
}

// VerifierFailure returns the failure diagnostics and whether a named test
// failed. Only commands without structured failures need their summary read.
func VerifierFailure(out string) (string, bool, error) {
	report, err := failureReport(out)
	if err != nil {
		return "", false, err
	}
	if summary := Failures(report); summary != "" {
		return summary, slices.ContainsFunc(report.Failed, func(name string) bool { return strings.Contains(name, ": ") }), nil
	}
	for line := range strings.Lines(out) {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), FailedTests)
		summary := strings.TrimSpace(rest)
		if !ok || summary == "" {
			continue
		}
		failed, _ := SummaryTests(summary)
		return summary, len(failed) != 0, nil
	}
	return "", false, nil
}

// Failures is report's failed tests and packages and the tests that started and never ended, each name's retained tail
// on the lines after them; empty when none failed or was left unfinished. A test that never ended is where a run hung,
// and its tail is what it was doing when its process was ended (no-endless-loops: a browser lane hung 80 minutes and
// its goroutine dump, the tail of the test it hung in, was left out as no failure's).
func Failures(report GoTestReport) string {
	if len(report.Failed)+len(report.Unfinished) == 0 {
		return ""
	}
	failed := make(map[string]bool, len(report.Failed)+len(report.Unfinished))
	heads := slices.Clone(report.Failed)
	for _, name := range report.Failed {
		failed[name] = true
	}
	for _, name := range report.Unfinished {
		failed[name] = true
		heads = append(heads, name+unfinished)
	}
	summary := []string{strings.Join(heads, ", ")}
	for _, diagnostic := range report.Diagnostics {
		if name, _, ok := strings.Cut(diagnostic, ":\n"); ok && failed[name] {
			summary = append(summary, diagnostic)
		}
	}
	return strings.Join(summary, "\n")
}

// VerifyGoTestEvidence accepts a passing explicit -run oracle or a complete
// broad run that executed tests. Targeted runs do not credit unrelated skips;
// broad runs own and therefore reject every skip or unavailable fixture.
func VerifyGoTestEvidence(command, out string) error {
	parsed, err := verifycmd.ParseVerify(command)
	if err != nil {
		return err
	}
	targets, short, auxiliary := parsed.Targets(), parsed.Short(), auxiliaryOutput(parsed)
	if len(targets) == 0 {
		report, err := goTestJSONReport(out, short, auxiliary)
		if err != nil {
			return err
		}
		if err := RequireComplete(report); err != nil {
			return err
		}
		if report.PassedTests == 0 || report.PassedPackages == 0 {
			return fmt.Errorf("go test verifier executed no complete passing test package")
		}
		return nil
	}
	reports, err := goTestInvocationReports(out, short, auxiliary)
	if err != nil {
		return err
	}
	if len(reports) == 0 {
		return fmt.Errorf("go test selectors require complete per-invocation evidence: targets=%d packages=%d", len(targets), len(reports))
	}
	return verifyInvocations(parsed.GoTests(), reports)
}

func verifyTarget(target *verifycmd.GoTestTarget, report GoTestReport, names map[string]bool) error {
	if len(report.Failed) != 0 {
		return fmt.Errorf("go test failed: %s", strings.Join(report.Failed, ", "))
	}
	passed := false
	for _, result := range report.tests {
		if !target.MatchString(result.Name) {
			continue
		}
		if result.ineligible || !report.packages[result.Package].passed {
			return fmt.Errorf("%s:%s has incomplete package evidence", result.Package, result.Name)
		}
		switch result.Action {
		case "pass":
			passed = true
			if len(target.Names) == 0 || !strings.Contains(result.Name, "/") {
				names[result.Name] = true
			}
		case "skip":
			return fmt.Errorf("%s:%s skipped", result.Package, result.Name)
		case "fail":
			return fmt.Errorf("%s:%s failed", result.Package, result.Name)
		default:
			return fmt.Errorf("%s:%s unfinished", result.Package, result.Name)
		}
	}
	if !passed && len(target.Names) == 0 {
		return fmt.Errorf("go test -run %q matched no passing test", target.Pattern)
	}
	return nil
}

// auxiliaryOutput permits explicitly mixed shell verifiers to carry ordinary
// output between structured go-test event streams: any segment other than a
// bare go test, an environment-prefixed one included, may write it. JSON-
// looking lines remain strict so malformed test events cannot disappear as
// auxiliary output.
func auxiliaryOutput(parsed verifycmd.VerifyCommand) bool {
	return slices.ContainsFunc(parsed.Segments, func(segment verifycmd.VerifySegment) bool {
		return segment.Kind != verifycmd.SegmentGoTest || len(segment.Env) != 0
	})
}

// ownsReport matches a named import, relative directory, package subtree or Go source file to its report.
func ownsReport(segment verifycmd.VerifySegment, pkg string) bool {
	if len(segment.Packages) == 0 {
		return true
	}
	for _, arg := range segment.Packages {
		if arg == "." || arg == "./..." || arg == "..." || strings.HasSuffix(arg, ".go") && pkg == "command-line-arguments" {
			return true
		}
		base, tree := strings.CutSuffix(arg, "/...")
		relative := strings.HasPrefix(base, "./")
		base = strings.TrimPrefix(base, "./")
		if pkg == base || relative && SamePackage(base, pkg) {
			return true
		}
		if tree && (strings.HasPrefix(pkg, base+"/") || relative && strings.Contains(pkg, "/"+base+"/")) {
			return true
		}
	}
	return false
}

// verifyInvocations pairs each package report with the invocation that ran it
// and judges it by that invocation's contract: a selector must match a passing
// test, a broad invocation must complete with a pass. Every invocation must
// have produced a report.
func verifyInvocations(segments []verifycmd.VerifySegment, reports []GoTestReport) error {
	// Reports arrive in invocation order. A report stays with the current
	// invocation until that invocation has one and this report is either a
	// package it does not name or a package it already reported, which is
	// the next invocation of the same package.
	if len(segments) == 0 {
		return fmt.Errorf("go test evidence has no invocation")
	}
	passed := make([]map[string]bool, len(segments))
	consumed := map[string]bool{}
	index := 0
	for _, report := range reports {
		pkg := ""
		for name := range report.packages {
			pkg = name
		}
		if index+1 < len(segments) && passed[index] != nil && (!ownsReport(segments[index], pkg) || consumed[pkg]) {
			index++
			consumed = map[string]bool{}
		}
		if passed[index] == nil {
			passed[index] = map[string]bool{}
		}
		consumedAlready := consumed[pkg]
		consumed[pkg] = true
		if target := segments[index].Target; target != nil {
			if len(target.Names) > 0 && (!ownsReport(segments[index], pkg) || consumedAlready) {
				return fmt.Errorf("unexpected package %q for go test -run %q", pkg, target.Pattern)
			}
			if err := verifyTarget(target, report, passed[index]); err != nil {
				return err
			}
			continue
		}
		if err := RequireComplete(report); err != nil {
			return err
		}
		if report.PassedTests == 0 {
			return fmt.Errorf("go test invocation for %s executed no passing test", pkg)
		}
	}
	for position, names := range passed {
		if names == nil {
			return fmt.Errorf("go test selectors require complete per-invocation evidence: invocation %d produced no report", position+1)
		}
		if target := segments[position].Target; target != nil {
			if len(names) == 0 {
				return fmt.Errorf("go test -run %q matched no passing test", target.Pattern)
			}
			if err := target.RequireNames(names); err != nil {
				return err
			}
		}
	}
	return nil
}
