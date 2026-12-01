// Command webui-lane runs selected real-browser acceptance tests.
// The first-run test prepares its own served models; layout and transport
// tests need only a browser.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
	"overgo/internal/webuilane"
)

func main() {
	clioptions.MainNamed("webui lane", run)
}

func run() error {
	flags := flag.NewFlagSet("webui-lane", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	run := flags.String("run", "^"+webuilane.BrowserTestPrefix, "the browser tests to run, as go test -run takes them; a named test that skips fails the lane")
	journeys := flags.Bool("journeys", false, "run the model journeys ("+webuilane.ModelJourneyPrefix+"*), which build, serve or hash models, instead of the page acceptances")
	screens := flags.String("screens", "", "write the captures (every tab and the picker, desktop and phone) as PNGs into this directory")
	pageURL := flags.String("url", "", "capture and audit a running server's page at this address instead of running the tests")
	design := flags.Bool("design", false, "derive "+webuilane.DesignDocumentPath+" from "+webuilane.StylesheetPath+" and write it, instead of running the tests")
	wait := flags.Duration("wait", 0, "a limit you set on each wait for one answer from the page, past which the wait fails with what the page showed; none by default")
	var required []string
	flags.Func("leg", "a leg a passing test must record (repeatable), named as the test's webuilane.Leg call names it", func(leg string) error { required = append(required, leg); return nil })
	usage := errors.New("usage: webui-lane [-run <pattern>] [-leg <name>]... [-wait <duration>] [-screens <dir>] [-url <address>] [package ...] | -design")
	if err := flags.Parse(os.Args[1:]); err != nil {
		return usage
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if *pageURL != "" {
		if flags.NArg() != 0 {
			return usage
		}
		return captureLive(ctx, os.Stdout, *pageURL, *screens)
	}
	if *design {
		if flags.NArg() != 0 {
			return usage
		}
		return writeDesign()
	}
	packages, err := selectedPackages(flags.Args())
	if err != nil {
		return err
	}
	var extra []string
	// A wait for the page's answer ends at the page's answer, or its browser's end, or a limit the user set with -wait,
	// where the failure says what the page showed; no go test timeout ends the lane (no-clocks/own-budgets).
	if *journeys {
		if *run == "^"+webuilane.BrowserTestPrefix {
			*run = "^" + webuilane.ModelJourneyPrefix
		}
		// A journey runs the recorded models and stores it names, so it
		// opts into the store acceptances its fixtures are held behind.
		extra = append(extra, webuilane.ModelJourneyEnvironment+"=1", testskip.StoreAcceptanceEnv+"=1")
	}
	if *wait > 0 {
		extra = append(extra, webuilane.WaitBudgetEnvironment+"="+wait.String())
	}
	if *screens != "" {
		absolute, err := filepath.Abs(*screens)
		if err != nil {
			return err
		}
		extra = append(extra, "OVERGO_WEBUI_LANE_SCREENS="+absolute)
	}
	return runLane(ctx, os.Stdout, *run, packages, extra, required)
}

// captureLive captures and audits a running server's page: every tab and
// the picker at each viewport, the captures written when dir is set, the
// findings listed; a finding is the error.
func captureLive(ctx context.Context, stdout io.Writer, pageURL, dir string) error {
	browser, err := webuilane.FindBrowser(os.Getenv("OVERGO_BROWSER"))
	if err != nil {
		return err
	}
	page, err := webuilane.Open(ctx, browser, pageURL)
	if err != nil {
		return err
	}
	defer page.Close()
	states, findings, err := webuilane.CaptureStates(ctx, page, dir)
	if err != nil {
		return err
	}
	for _, finding := range findings {
		fmt.Fprintln(stdout, finding)
	}
	fmt.Fprintln(stdout, "screens leg: "+webuilane.CaptureSummary(states, findings))
	if len(findings) > 0 {
		return fmt.Errorf("webui lane: %d layout finding(s) at %s", len(findings), pageURL)
	}
	return nil
}

// runLane runs the browser self-check and the acceptance tests run names in
// packages, writing each package's verdict to stdout as it lands, and judges
// the run by its typed report and leg records against the required legs, so a
// plan verify naming the lane gets evidence, never a silent pass. No browser is
// a typed unavailable outcome, never a pass. extra carries the screens test's
// capture directory and page address. No go test timeout ends it.
func runLane(ctx context.Context, stdout io.Writer, run string, packages, extra, required []string) error {
	browser, err := webuilane.FindBrowser(os.Getenv("OVERGO_BROWSER"))
	if err != nil {
		return runrecord.LaneError(runrecord.LaneUnavailable, fmt.Sprintf("no browser: %v", err))
	}
	probe, err := webuilane.Open(ctx, browser, "data:text/html,<title>overgo-webui-lane</title>")
	if err != nil {
		return err
	}
	// The probe page renders on its own clock: the lane starts beside the
	// test groups, and a loaded host may hand back an empty title before
	// the data page has rendered, so the title is awaited, not read once.
	var title string
	if err := probe.SetViewport(ctx, len(browser), len(browser)); err == nil {
		if err = probe.Eventually(ctx, `document.title === "overgo-webui-lane"`); err == nil {
			err = probe.Evaluate(ctx, "document.title", &title)
		}
	}
	_ = probe.Close()
	if err != nil {
		return fmt.Errorf("browser transport self-check failed: %w", err)
	}
	if title != "overgo-webui-lane" {
		return fmt.Errorf("browser transport self-check returned title %q", title)
	}
	legs, err := os.MkdirTemp("", "webui-lane-legs-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(legs)
	env := append(os.Environ(), "OVERGO_WEBUI_LANE=1", "OVERGO_BROWSER="+browser, webuilane.LegRecordsEnvironment+"="+legs)
	env = append(env, extra...)
	args := append([]string{"test"}, packages...)
	// Browser processes share host transport buffers, so test packages and bodies run serially.
	args = append(args, "-run", run, "-count=1", "-timeout=0", "-json", "-p=1", "-parallel=1")
	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Env: env}, testevidence.GoTestOptions{
		DiagnosticBytes: clioptions.DiagnosticTailBytes,
		Progress: func(done testevidence.PackageProgress) {
			fmt.Fprintf(stdout, "%s\t%s\t%s\n", done.Action, done.Package, done.Elapsed)
		},
	})
	// The landing names a refusal of this lane by the tests this line names.
	if failures := testevidence.Failures(report); failures != "" {
		fmt.Fprintln(stdout, testevidence.FailedTests+failures)
	}
	records, err := webuilane.ReadLegRecords(legs)
	if err := errors.Join(runErr, err, webuilane.LaneVerdict(report, records, required)); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "webui lane: PASS browser=%s\n", browser)
	return nil
}

var browserTestPackages = []string{"overgo/internal/server", "overgo/internal/webuilane", "overgo/internal/audioparity"}

// selectedPackages resolves explicit package arguments against
// browserTestPackages, returning all declared packages when none are given.
func selectedPackages(requested []string) ([]string, error) {
	if len(requested) == 0 {
		return slices.Clone(browserTestPackages), nil
	}
	var packages []string
	for _, arg := range requested {
		normalized := strings.TrimSuffix(arg, "/")
		if rest, ok := strings.CutPrefix(normalized, "./"); ok {
			normalized = "overgo/" + rest
		}
		if !slices.Contains(browserTestPackages, normalized) {
			return nil, fmt.Errorf("unknown browser test package %q (declared: %s)", arg, strings.Join(browserTestPackages, ", "))
		}
		if !slices.Contains(packages, normalized) {
			packages = append(packages, normalized)
		}
	}
	return packages, nil
}

// writeDesign derives the design document from the stylesheet, run from the
// repository root, and writes it where the design test compares it.
func writeDesign() error {
	stylesheet, err := os.ReadFile(filepath.FromSlash(webuilane.StylesheetPath))
	if err != nil {
		return err
	}
	document, err := webuilane.ParseDesign(string(stylesheet))
	if err != nil {
		return err
	}
	encoded, err := webuilane.EncodeDesign(document)
	if err != nil {
		return err
	}
	return clioptions.WriteOutputFile(filepath.FromSlash(webuilane.DesignDocumentPath), encoded)
}
