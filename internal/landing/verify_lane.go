package landing

import (
	"context"
	"fmt"
	"go/ast"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/gosource"
	"overgo/internal/plan"
	"overgo/internal/planverify"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
)

// sameLaneBuild allows one cycle tag to stand for both only if Go selects
// the same executable inputs apart from idle sibling tests. Keep native
// code, embedded data and imports. Unknown builds keep the original check.
func (l *landing) sameLaneBuild(ctx context.Context, root, pkg, tags, laneTags string) bool {
	if tags == laneTags {
		return true
	}
	if laneTags != CycleTags || !slices.Contains(strings.Split(CycleTags, ","), tags) {
		return false
	}
	check, err := gosource.ListGraph(ctx, root, true, "-test", "-tags="+tags, pkg)
	if err != nil {
		fmt.Fprintf(l.Log, "land: cannot check %s for lane credit: %v\n", pkg, err)
		return false
	}
	if len(check) == 0 {
		return false
	}
	lane, err := gosource.ListGraph(ctx, root, true, "-test", "-tags="+laneTags, pkg)
	// go list -test can repeat a path once for production and again
	// for a test file. Compare the distinct dependencies.
	imports := func(paths []string) []string { slices.Sort(paths); return slices.Compact(paths) }
	return err == nil && slices.EqualFunc(check, lane, func(a, b gosource.Package) bool {
		return a.ImportPath == b.ImportPath && a.Dir == b.Dir && slices.Equal(imports(a.Imports), imports(b.Imports)) &&
			l.sameLaneSources(a, b) && slices.Equal(a.EmbedFiles, b.EmbedFiles)
	})
}

// Go regenerates the test main when the list of tests changes. Only run
// the lane build when it retains every requested file and adds no hooks,
// methods, or active initializers. Imports are compared across both graphs.
func (l *landing) sameLaneSources(a, b gosource.Package) bool {
	before, after := a.Compiled(), b.Compiled()
	if slices.Equal(before, after) {
		return true
	}
	if strings.HasSuffix(a.ImportPath, ".test") && len(before) == 1 && len(after) == 1 && filepath.IsAbs(before[0]) && filepath.IsAbs(after[0]) {
		return true
	}
	if len(after) <= len(before) {
		return false
	}
	added := 0
	for _, name := range after {
		if slices.Contains(before, name) {
			continue
		}
		if !strings.HasSuffix(name, "_test.go") {
			return false
		}
		file, err := (treeAt{root: b.Dir}).syntax(name)
		if err != nil {
			fmt.Fprintf(l.Log, "land: cannot check initialization in %s for lane credit: %v\n", name, err)
			return false
		}
		for _, decl := range file.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if d.Recv != nil || d.Name.Name == "init" || d.Name.Name == "TestMain" {
					return false
				}
			case *ast.GenDecl:
				if d.Tok == token.VAR && effectful(d, file) {
					return false
				}
			}
		}
		added++
	}
	return len(before)+added == len(after)
}

// verifyLane uses the re-test's covered runner only for one whole test
// with an equivalent build. Discovery can decline before execution.
// Once the test starts its verdict stands, even if coverage is unavailable.
func (l *landing) verifyLane(ctx context.Context, temp GateTemp, test verifycmd.VerifySegment, began func()) (ran bool, err error) {
	if len(test.Env) != 0 || test.Short || len(test.Packages) != 1 || test.Target == nil || len(test.Target.Names) != 1 ||
		len(test.Flags) != 2 || !slices.Contains(test.Flags, "-count=1") || slices.Contains(test.Fields, "-args") || os.Getenv(clioptions.RecordExactPinsEnvironment) != "" {
		return false, nil
	}
	tags := verifycmd.BuildTags(test.Flags)
	if !test.BuildsCardTags() {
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
	host := one.lane.Name == "models-host" && one.lane.Tags == CycleTags && len(one.lane.Environment) == 0
	if one.pkg != test.Packages[0] || one.test != test.Target.Names[0] || !slices.Equal(one.lane.Command, retestRun) ||
		!host && !slices.Equal(one.lane.Environment, []string{cudaTestEnvironment}) ||
		!l.sameLaneBuild(ctx, root, one.pkg, tags, one.lane.Tags) {
		return false, nil
	}
	env, err := laneEnvironment(temp, lane{environment: one.lane.Environment})
	if err != nil {
		fmt.Fprintf(l.Log, "land: verifying %s without lane credit, environment unavailable: %v\n", one.key, err)
		return false, nil
	}
	progress := testProgress(l.Log, "verify")
	result, err := RunLaneTest(ctx, LaneTest{
		Root: root, Module: selected.module, Scratch: l.scratch, Lane: one.lane,
		Package: one.pkg, Test: one.test, Reads: true, Environment: l.commandEnvironment(root, env),
		Options: testevidence.GoTestOptions{Tests: func(event testevidence.TestProgress) {
			if event.Action == "run" && began != nil {
				began()
			}
			progress(event)
		}},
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
	l.keepLanePass(one.key, one.lane.Name, result)
	return true, nil
}
