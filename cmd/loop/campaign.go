package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/landing"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
)

// campaignTool runs the package pkg of the checkout at root, built there, with arguments, its standard output to output,
// and is its failure where it exits nonzero, saying why (runValidate).
type campaignTool func(ctx context.Context, output io.Writer, root, pkg string, arguments ...string) error

// campaignCheck is one check a campaign's verdict runs: what it certifies, in words, the package of the checkout it
// runs and its arguments.
type campaignCheck struct {
	what      string
	pkg       string
	arguments []string
}

// The tools a campaign's checks run, each a package of the checkout.
const (
	validateTool  = "./cmd/validate"
	benchmarkTool = "./cmd/benchmark"
)

// campaignVerdict runs loop -check-campaign in the checkout at root, against the closing baseline its plan names
// (plan.ClosingBaseline), reading and writing nothing but what its checks print, and granting nothing
// (linux-evidence/audit). It reports the campaign's history from the plan's baseline
// commit (landing.CampaignHistory), each violation of a close's zero targets in it named, and never refuses for it: a
// close cannot take back what has happened. It certifies current behaviour apart, refusing for any of:
//   - a restoration control check of load-time or first-output that fails (validate -check-restoration-controls, the
//     verdict -gap, the close and the replay share)
//   - a paired protocol the plan names whose credit the rule frozen with it does not support (benchmark -check-paired)
//   - a measured cell of the newest published record that rests on an attempt whose record lost part of what it
//     measured (scorecard.History.LostReadings)
//   - an obligation of the plan's (plan.CampaignObligation) whose test kept no pass since its fix, or one kept with no
//     functions its run and its processes executed: a package-reach fallback, or a reach kept before the fix
//
// and, in full, where preflight is false, also for: no measurement run on record; a publication that does not hold
// against baseline, the rolling reference and every restoration target (validate -check-cycle); the lanes not having
// passed whole at the run's commit (validate -lanes-passed-at); and any violation of the zero targets from the run's
// start on (landing.History.Current). The preflight, before a cycle, requires no publication of one.
func campaignVerdict(ctx context.Context, output io.Writer, root string, preflight bool, tool campaignTool) error {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return err
	}
	document, err := plan.Load(filepath.Join(root, plan.Path))
	if err != nil {
		return err
	}
	closing, err := document.Closing()
	if err != nil {
		return err
	}
	baseline := closing.Name
	history, opened, err := landing.CampaignHistory(ctx, root, time.Now())
	if err != nil {
		return err
	}
	mode := "the full verdict"
	if preflight {
		mode = "the preflight"
	}
	fmt.Fprintf(output, "loop -check-campaign %s, %s: reads and writes nothing, and grants no cycle credit\n", baseline, mode)
	fmt.Fprintf(output, "history since %s, reported and not certified: %s\n", opened, cmp.Or(history.String(), "nothing recorded"))
	for _, violation := range history.Violations() {
		fmt.Fprintf(output, "  history: %s\n", violation)
	}
	var failed []string
	judged := func(what string, err error) {
		if err == nil {
			fmt.Fprintf(output, "held: %s\n", what)
			return
		}
		said, _, _ := strings.Cut(err.Error(), "\n")
		fmt.Fprintf(output, "refused: %s: %s\n", what, said)
		failed = append(failed, what+": "+said)
	}
	checks := []campaignCheck{
		{"the restoration controls of load-time", validateTool, []string{"-check-restoration-controls", "load-time"}},
		{"the restoration controls of first-output", validateTool, []string{"-check-restoration-controls", "first-output"}},
	}
	for _, protocol := range document.PairedEvidence {
		checks = append(checks, campaignCheck{"the paired credit of " + protocol, benchmarkTool, []string{"-check-paired", protocol}})
	}
	if !preflight {
		run, recorded, err := plan.ReadMeasurementRun(trunk)
		switch {
		case err != nil:
			return err
		case !recorded:
			judged("a measurement run on record", errors.New("none is: the full verdict certifies the cycle a run measured"))
		default:
			checks = append(checks, campaignCheck{"the publication against " + baseline, validateTool, []string{"-check-cycle", baseline}},
				campaignCheck{fmt.Sprintf("the re-test evidence: the lanes passed whole at %.12s", run.Commit), validateTool, []string{"-lanes-passed-at", run.Commit}})
		}
		switch {
		case history.Current == nil:
			judged("the zero targets since the measurement run", errors.New("no measurement run started in the campaign's window, so no cycle is certified"))
		default:
			judged(fmt.Sprintf("the zero targets since the measurement run of %s", history.CertifiedSince.Format("2006-01-02 15:04")),
				joinedViolations(history.Current.Violations()))
		}
	}
	for _, check := range checks {
		fmt.Fprintf(output, "== %s: %s %s\n", check.what, strings.TrimPrefix(check.pkg, "./cmd/"), strings.Join(check.arguments, " "))
		judged(check.what, tool(ctx, output, root, check.pkg, check.arguments...))
	}
	lost, err := lostObservations(ctx)
	if err != nil {
		return err
	}
	judged("the observations of the newest published record", joinedViolations(lost))
	unmet, err := unmetObligations(ctx, trunk, root, document.Obligations)
	if err != nil {
		return err
	}
	judged(fmt.Sprintf("the %d obligations of the plan", len(document.Obligations)), joinedViolations(unmet))
	if len(failed) > 0 {
		return fmt.Errorf("loop -check-campaign %s: %s refuses %d of its checks:\n  %s", baseline, mode, len(failed), strings.Join(failed, "\n  "))
	}
	fmt.Fprintf(output, "loop -check-campaign %s: %s holds; the history above is reported, not certified\n", baseline, mode)
	return nil
}

// joinedViolations is an error naming each of said, the first and how many, none where said is empty.
func joinedViolations(said []string) error {
	if len(said) == 0 {
		return nil
	}
	return fmt.Errorf("%d: %s", len(said), strings.Join(said, "; "))
}

// lostObservations names each measured cell of the newest record published beside the data root's store that rests on
// an attempt whose record lost part of what it measured (scorecard.History.LostReadings), reading the store read-only.
func lostObservations(ctx context.Context) ([]string, error) {
	roots, err := dataroot.Resolve()
	if err != nil {
		return nil, err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return nil, err
	}
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(roots.Store))
	if err != nil {
		return nil, errors.Join(err, store.Close())
	}
	lost, err := history.LostReadings()
	return lost, errors.Join(err, store.Close())
}

// unmetObligations names each obligation (plan.CampaignObligation) the trunk's kept results and reaches do not meet: its
// test kept no result, its last one failed, yielded or was declared inapplicable, or passed at a commit that does not
// descend from its fix; its pass kept no reach that names functions it executed, a reach that spawned processes
// whose code no coverage read (the package-reach fallback), or one kept at a commit before its fix; or its pass no
// longer stands in the checkout at root (landing.CurrentPasses).
func unmetObligations(ctx context.Context, trunk processlock.Trunk, root string, obligations []plan.CampaignObligation) ([]string, error) {
	if len(obligations) == 0 {
		return nil, nil
	}
	results, err := plan.ReadTestResults(trunk)
	if err != nil {
		return nil, err
	}
	reaches, err := plan.ReadTestReach(trunk)
	if err != nil {
		return nil, err
	}
	current, err := landing.CurrentPasses(ctx, root, trunk, results)
	if err != nil {
		return nil, err
	}
	follows := func(fix, commit string) bool {
		_, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", fix, commit)
		return commit != "" && err == nil
	}
	var unmet []string
	for _, obligation := range obligations {
		at := strings.LastIndex(obligation.Test, ".")
		key := plan.PassedTest(obligation.Test[:at], obligation.Test[at+1:])
		result, held := results[key]
		reach, reached := reaches[key]
		why := ""
		switch {
		case !held:
			why = "no result kept"
		case result.Failed || result.Yielded || result.Inapplicable:
			why = fmt.Sprintf("its last result at %.12s did not pass", result.Commit)
		case !follows(obligation.Since, result.Commit):
			why = fmt.Sprintf("it last passed at %.12s, which does not follow its fix %.12s", result.Commit, obligation.Since)
		case !reached || len(reach.Executed) == 0:
			why = "its pass kept no functions it executed"
		case reach.Spawns:
			why = "its pass started processes whose code no coverage read, so only its package's reach stands for it"
		case !follows(obligation.Since, reach.Commit):
			why = fmt.Sprintf("what it executed was kept at %.12s, before its fix %.12s", reach.Commit, obligation.Since)
		case !current(obligation.Test[:at], obligation.Test[at+1:]):
			why = fmt.Sprintf("its pass at %.12s no longer stands: what it ran, read or ran on has changed since", result.Commit)
		default:
			continue
		}
		unmet = append(unmet, fmt.Sprintf("%s (%s): %s", obligation.Test, obligation.Why, why))
	}
	return unmet, nil
}

// builtTool runs a package of a checkout as a campaign's checks do (campaignTool): built there once a run by binaries,
// under the data root this process resolves, its failure said as a validate's is (runValidate).
func builtTool(binaries *gosource.Binaries) campaignTool {
	return func(ctx context.Context, output io.Writer, root, pkg string, arguments ...string) error {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		env := dataroot.EnvWith(loopEnvironment(), filepath.Dir(roots.Store))
		binary, err := binaries.Binary(ctx, root, env, pkg)
		if err != nil {
			return err
		}
		return runValidate(ctx, processcontrol.Command{Path: binary, Dir: root, Env: env, Args: arguments, Stdout: output, Stderr: os.Stderr})
	}
}
