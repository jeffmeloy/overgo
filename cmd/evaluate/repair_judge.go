package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
)

const presencePanel = "evidence:sha256:91681c272c39e4315c19baf6ca2b5ee70f1e67f518d80386d80b1b85ad84ea5a"
const presenceRule = "wave 1, zero-based floor((2*i+1)*92/24), i=0..11"
const cellCreditBase = "794adb638670d4921aafad627f368ffc86e59a4a"
const cellCreditUndo = "TestAnUnfinishedCycleMeasuresTheCommitItsCheckoutHolds"

// Original panel ranks after excluding the twelve tuning cases and taking
// the midpoint of each equal interval of the remaining eighty. Each
// neighboring test ran on the known repair before the worker trial.
var presencePins = [...]struct {
	Rank     int
	Neighbor string
}{
	{4, "go test -count=1 ./internal/repoanalysis -run ^TestAliasMovesHaveOneOwner$"},
	{12, "go test -count=1 ./cmd/validate -run ^TestAPublishedScorecardFilesItsGaps$"},
	{18, "go test -count=1 ./cmd/validate -run ^TestARerunMeasuresOnlyWhatFailedOrChanged$"},
	{27, "go test -count=1 ./cmd/validate -run ^TestCellCreditSurvivesAKilledRun$"},
	{35, "go test -count=1 ./internal/overgodbtest -run ^TestScratchDataRootAndStageModelKeepCanonicalPathsInRoot$"},
	{41, "go test -count=1 ./internal/sampling -run ^TestSamplingIsSeedDeterministic$"},
	{50, "go test -count=1 ./internal/overgodb -run ^TestProjectionPublicationIsAtomic$"},
	{58, "go test -count=1 ./cmd/validate -run ^TestACardLaneRunsInTheCardsTurn$"},
	{64, "go test -count=1 ./cmd/validate -run ^TestALaneStopsAtItsFirstFailingTest$"},
	{73, "go test -count=1 ./cmd/overgodb -run ^TestQueryHelpContract$"},
	{81, "go test -count=1 ./internal/server -run ^TestServingObservationPublication$"},
	{87, "go test -count=1 ./internal/audioparity -run ^TestFirstASRArtifactElection$"},
}

type presenceCase struct {
	Base, Neighbor string
	Checks         []string
	Paths          []string
	solution       string
	tests          []string
}

// The new validate tests require the repaired cell-credit API. The loop
// regression builds independently on the base. Only the undo uses this
// subset. Both the repair and the candidate owe the original command.
func (c presenceCase) undoCheck(check string) string {
	if c.Base == cellCreditBase {
		return "go test ./cmd/loop -count=1 -run ^" + cellCreditUndo + "$"
	}
	return check
}

func presenceCases(ctx context.Context, store artifact.Reader, root string, original []presenceCase) ([]presenceCase, error) {
	id, err := artifact.ParseID(presencePanel)
	if err != nil {
		return nil, err
	}
	panel, err := artifact.RequireJSON[repairArchive](ctx, store, repairEvidence, id)
	if err != nil {
		return nil, err
	}
	digest, err := artifact.JSONID(artifact.KindEvidence, panel)
	if err != nil || digest != id || !slices.Equal(panel.Summary.Waves, []int{92, 92, 92}) || len(panel.Tasks) != 276 {
		return nil, errors.Join(err, errors.New("changed repair baseline"))
	}
	var admitted []repairLedger
	for _, entry := range panel.Ledger {
		if entry.Excluded == "" {
			admitted = append(admitted, entry)
		}
	}
	if len(admitted) != len(panel.Tasks) {
		return nil, errors.New("unpaired repair ledger")
	}
	var cases []presenceCase
	for i, pin := range presencePins {
		rank := pin.Rank
		if original != nil {
			rank = (2*i + 1) * 92 / 24
			pin.Neighbor = strings.TrimPrefix(original[i].Neighbor, "OVERGO_WEBUI_LANE=1 ")
		}
		task, key := panel.Tasks[rank], admitted[rank]
		if task.Wave != 1 || task.Rows != key.Rows || len(key.Checks) == 0 {
			return nil, fmt.Errorf("changed repair at rank %d", rank)
		}
		c := presenceCase{Base: task.Base, Neighbor: pin.Neighbor, Checks: key.Checks, solution: key.Commit}
		if strings.HasPrefix(c.Checks[0], "OVERGO_WEBUI_LANE=1 ") {
			c.Neighbor = "OVERGO_WEBUI_LANE=1 " + c.Neighbor
		}
		names, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", c.Base, c.solution, "--", "cmd", "internal")
		if err != nil {
			return nil, err
		}
		for name := range strings.FieldsSeq(string(names)) {
			switch {
			case strings.HasSuffix(name, "_test.go"):
				c.tests = append(c.tests, name)
			case strings.HasSuffix(name, ".go"), strings.HasSuffix(name, ".js"), strings.HasSuffix(name, ".json"):
				c.Paths = append(c.Paths, name)
			default:
				return nil, fmt.Errorf("unclassified repair file %s", name)
			}
		}
		if len(c.Paths) == 0 || len(c.tests) == 0 {
			return nil, errors.New("empty repair scope")
		}
		cases = append(cases, c)
	}
	return cases, nil
}

type repairJudge struct {
	tree, cache, modules string
	task                 presenceCase
	shows                string
}

// What the judge shows beyond the failing names is one question, asked of spent cases
// only: whether a zero is the worker's or the channel's. A test name carries a few
// words, while a refused landing prints its developer the failing output and
// keeps the tests in the tree.
const (
	showOutput = "output"
	showTests  = "tests"
)

// hideTests keeps the file and line of a hidden test out of what the judge says. go test and
// the compiler both open a located line with the file, its line and column, and a colon.
func hideTests(output string) string {
	const file = "_test.go:"
	var said strings.Builder
	for line := range strings.Lines(output) {
		for at := strings.Index(line, file); at >= 0; at = strings.Index(line, file) {
			said.WriteString(line[:strings.LastIndexAny(line[:at], " \t")+1] + "hidden test:")
			line = strings.TrimLeft(line[at+len(file):], "0123456789:")
		}
		said.WriteString(line)
	}
	return said.String()
}

// said is the failing output of one judged command, bounded to a page. The failed tests' own
// output leads, so the bound falls on what their packages printed around them.
func (j repairJudge) said(report testevidence.GoTestReport, failed string) string {
	if j.shows == "" {
		return ""
	}
	var tests, around []string
	for _, diagnostic := range report.Diagnostics {
		name, _, _ := strings.Cut(diagnostic, ":\n")
		if _, test, _ := strings.Cut(name, ": "); test != "" && slices.Contains(strings.Split(failed, ", "), test) {
			tests = append(tests, diagnostic)
		} else {
			around = append(around, diagnostic)
		}
	}
	output := strings.Join(append(tests, around...), "\n")
	if j.shows == showOutput {
		output = hideTests(output)
	}
	return "\n" + strings.ToValidUTF8(output[:min(len(output), repairContext)], "")
}

// checkout overlays only the independent tests, including test deletions.
// The model receives a map of allowed base files, never a checkout handle.
func (j repairJudge) checkout(ctx context.Context, root string) (map[string]string, error) {
	_, err := processcontrol.Output(ctx, processcontrol.Command{Path: "git", Dir: root, Env: gitauthority.ReaderEnvironment(), Args: []string{"--no-replace-objects", "clone", "--no-local", "--depth=1", "--revision=" + j.task.Base, ".", j.tree}})
	if err != nil {
		return nil, err
	}
	if err = os.Remove(filepath.Join(j.tree, "docs", "plan.json")); err != nil {
		return nil, err
	}
	files := make(map[string]string)
	for _, path := range j.task.Paths {
		data, err := os.ReadFile(filepath.Join(j.tree, path))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		files[path] = string(data)
	}
	return files, j.overlay(ctx, root, j.task.tests, files)
}

// A test the level makes readable joins the view, and stays out of the paths a patch may change.
func (j repairJudge) overlay(ctx context.Context, root string, paths []string, view map[string]string) error {
	for _, path := range paths {
		data, ok, err := gitauthority.Blob(ctx, root, j.task.solution+":"+path)
		if err != nil {
			return err
		}
		target := filepath.Join(j.tree, path)
		if ok {
			err = os.WriteFile(target, data, 0600)
		} else {
			err = os.Remove(target)
		}
		if err != nil {
			return err
		}
		if ok && j.shows == showTests {
			view[path] = string(data)
		}
	}
	return nil
}

// run confines even compiled proposals to a read-only snapshot, private
// process and network namespaces and throwaway scratch. Only the unmodified
// undo controls may populate this trial's initially empty build cache.
func (j repairJudge) run(ctx context.Context, command string, assertion *string, streams *[]string) (failed, said string, err error) {
	undo := assertion != nil
	parsed, err := verifycmd.ParseVerify(command)
	if err != nil || parsed.Composite || len(parsed.GoTests()) != len(parsed.Segments) || parsed.BuildsCardTags() {
		return "", "", errors.Join(err, errors.New("unsupported repair oracle"))
	}
	for _, seg := range parsed.Segments {
		if seg.Target == nil || len(seg.Target.Names) == 0 {
			return "", "", errors.New("missing oracle names")
		}
		args := []string{"--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/tmp/home", "--dir", "/tmp/data", "--ro-bind", runtime.GOROOT(), "/go", "--ro-bind", j.modules, "/modules", "--ro-bind", j.tree, "/src", "--chdir", "/src"}
		if !slices.Contains(seg.Packages, "./internal/repoanalysis") && !slices.Contains(seg.Env, "OVERGO_WEBUI_LANE=1") {
			args = append(args, "--tmpfs", "/src/.git")
		}
		if undo {
			args = append(args, "--bind", j.cache, "/cache")
		} else {
			args = append(args, "--overlay-src", j.cache, "--tmp-overlay", "/cache")
		}
		args = append(args, "/go/bin/go", "test", "-json")
		args = append(args, seg.Fields[2:]...)
		env := []string{"PATH=/go/bin:/usr/bin", "HOME=/tmp/home", "GOCACHE=/cache", "GOMODCACHE=/modules", "GOPROXY=off", "GOTOOLCHAIN=local", "GOFLAGS=-buildvcs=false", "OVERGO_DATA_ROOT=/tmp/data", "GIT_OPTIONAL_LOCKS=0", "CHROMIUM_USER_FLAGS=--disable-gpu"}
		report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "bwrap", Args: args, Env: append(env, seg.Env...)}, testevidence.GoTestOptions{DiagnosticBytes: processcontrol.DiagnosticTailBytes})
		*streams = append(*streams, report.StreamDigest)
		if ctx.Err() != nil {
			return "", "", ctx.Err()
		}
		if failure := repairFailure(report, seg.Target.Names, undo); runErr != nil && failure != "" {
			if undo {
				*assertion = report.FailedAssertion(failure)
			}
			return failure, j.said(report, failure), nil
		}
		if err := errors.Join(runErr, repairPass(report, seg)); err != nil {
			if !undo && len(report.Executions) > 0 {
				return "build or test", j.said(report, ""), nil
			}
			return "", "", fmt.Errorf("%s: %w %s", seg.Source, err, strings.Join(report.Diagnostics, "\n"))
		}
	}
	return "", "", nil
}

// Two packages can declare the same test. A pass in one cannot stand in
// for a missing or skipped execution in the other.
func repairPass(report testevidence.GoTestReport, seg verifycmd.VerifySegment) error {
	if err := testevidence.RequiredPass(report, seg.Packages, seg.Target.RunsTest); err != nil {
		return err
	}
	if len(report.ClassifiedSkipped) > 0 {
		return errors.New("incomplete repair check")
	}
	passed := map[string]bool{}
	for _, test := range report.TestCosts() {
		if test.Action == "pass" && report.PackagePassed(test.Package) {
			passed[test.Name] = true
		}
	}
	return seg.Target.RequireNames(passed)
}

// TestCosts orders by elapsed time. Only complete assertion failures
// establish an undo. The names carry no package diagnostics.
func repairFailure(report testevidence.GoTestReport, declared []string, undo bool) string {
	var failures []string
	failedPackages := map[string]bool{}
	for _, test := range report.TestCosts() {
		if test.Action == "fail" && slices.Contains(declared, test.Name) {
			if undo && test.Unknown != "" {
				return ""
			}
			failures = append(failures, test.Name)
			failedPackages[test.Package] = true
		}
	}
	slices.Sort(failures)
	failures = slices.Compact(failures)
	incomplete := len(report.Unfinished) > 0 || len(report.Skipped) > 0 || len(report.ClassifiedSkipped) > 0
	for _, pkg := range report.Executions {
		if pkg.Action == "fail" && failedPackages[pkg.Package] && pkg.Started {
			delete(failedPackages, pkg.Package)
		} else if pkg.Action != "pass" {
			incomplete = true
		}
	}
	if incomplete || len(failedPackages) > 0 {
		if undo {
			return ""
		}
		failures = append([]string{"build or incomplete test"}, failures...)
	}
	if undo && len(failures) > 0 {
		return failures[0]
	}
	return strings.Join(failures, ", ")
}
