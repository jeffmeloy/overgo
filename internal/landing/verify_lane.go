package landing

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/plan"
	"overgo/internal/planverify"
	"overgo/internal/runrecord"
	"overgo/internal/testevidence"
)

// verifyLane uses the re-test's covered runner only for one whole test
// with the same tags and environment. Discovery can decline before execution.
// Once the test starts its verdict stands, even if coverage is unavailable.
func (l *landing) verifyLane(ctx context.Context, temp GateTemp, test runrecord.VerifySegment) (ran bool, err error) {
	if len(test.Env) != 0 || test.Short || len(test.Packages) != 1 || test.Target == nil || len(test.Target.Names) != 1 ||
		len(test.Flags) != 2 || !slices.Contains(test.Flags, "-count=1") || slices.Contains(test.Fields, "-args") || os.Getenv(clioptions.RecordExactPinsEnvironment) != "" {
		return false, nil
	}
	tags := buildTags(test.Flags)
	if tags != cudaTag && tags != CycleTags {
		return false, nil
	}
	root := l.stageRoot()
	selected, err := selectLaneTests(ctx, root, test.Packages, tags, test.Target.Pattern)
	if err != nil {
		fmt.Fprintf(l.Log, "land: verifying %s without lane credit, discovery failed: %v\n", test.Target.Pattern, err)
		return false, nil
	}
	if len(selected.whole) != 1 || len(selected.partial) != 0 {
		return false, nil
	}
	one := selected.whole[0]
	if one.pkg != test.Packages[0] || one.test != test.Target.Names[0] || one.lane.Tags != tags ||
		!slices.Equal(one.lane.Command, retestRun) || !slices.Equal(one.lane.Environment, []string{cudaTestEnvironment}) {
		return false, nil
	}
	env, err := laneEnvironment(temp, lane{environment: one.lane.Environment})
	if err != nil {
		fmt.Fprintf(l.Log, "land: verifying %s without lane credit, environment unavailable: %v\n", one.key, err)
		return false, nil
	}
	result, err := RunLaneTest(ctx, LaneTest{
		Root: root, Module: selected.module, Scratch: l.scratch, Lane: one.lane,
		Package: one.pkg, Test: one.test, Reads: true, Environment: l.commandEnvironment(root, env),
		Options: testevidence.GoTestOptions{Tests: testProgress(l.Log, "verify")},
	})
	report := result.Report
	if err != nil {
		class := planverify.ErrFailed
		if _, failed, _ := plan.ReportResults(report); slices.Contains(failed, one.key) {
			class = planverify.ErrAssertion
		} else if len(report.Skipped)+len(report.ClassifiedSkipped) > 0 {
			class = planverify.ErrVacuous
		}
		return true, fmt.Errorf("%w: %s: %w\n%s", class, one.key, err, strings.Join(report.Diagnostics, "\n"))
	}
	passed, _, _ := plan.ReportResults(report)
	if !slices.Contains(passed, one.key) || len(report.Skipped)+len(report.ClassifiedSkipped) != 0 {
		return true, fmt.Errorf("%w: %s did not pass in full", planverify.ErrVacuous, one.key)
	}
	if result.ReachErr != nil || result.ReadsErr != nil || result.Reads == nil || len(result.Reach.Functions) == 0 || result.Reach.Machine != plan.MachineIdentity() {
		fmt.Fprintf(l.Log, "land: %s passed without complete lane evidence, leaving it for re-test\n", one.key)
		return true, nil
	}
	if l.verified == nil {
		l.verified = map[string]plan.TestResult{}
	}
	l.verified[one.key] = plan.TestResult{Lane: one.lane.Name, Reads: result.Reads, Ended: time.Now()}
	l.keepReach(one.key, result.Reach)
	return true, nil
}
