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

// Keep the midpoint of each equal chronological interval, including batches.
// Each base pins one adjacent regression test outside the worker's view.
var presencePins = [...]struct{ Base, Neighbor string }{
	{"df83a03fe92c685c72b546e90aba57f483d74ed8", "./internal/landing -run ^TestARedVerdictBlocksOnlyWhileItsTestsFail$"},
	{cellCreditBase, "./cmd/validate -run ^TestCellCreditSurvivesAKilledRun$"},
	{"7d0c7a8699dfea95b5e779c641f022101dd79e78", "./internal/server -run ^TestWebUIBrowserAgentThread$"},
	{"a3c70fd546db05c387bdd250b46b14f61d638f3e", "./cmd/loop -run ^TestAPublishedScorecardFilesItsGaps$"},
	{"e63129e1a78e0447e61a349ab7eaca148d71830c", "./internal/scorecard -run ^TestServingCountsWhatUsersHit$"},
	{"b43fea2dcc8723d07fa70d050854e53bcd59d9d2", "./internal/landing -run ^TestCleanCandidateCommitsOnlyItsDiff$"},
	{"ef58a8fff24b5d21259fb42e79c12633789d954a", "./cmd/validate -run ^TestALaneStopsAtItsFirstFailingTest$"},
	{"e9d7a1d530aab0dc529502c24342d068d56f3697", "./cmd/validate -run ^TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged$"},
	{"ea90e51dc7dffc06a51ef1ccb9d6976ad726cb84", "./cmd/benchmark -run ^TestPairedComparison$"},
	{"f484c2e2a7d34a0abe69d7df02bacd0cecaf4873", "./cmd/evaluate -run ^TestAPresetVerdictRefusesArmsOfAnotherRequest$"},
	{"b8cddadacd8d4aeec6077b856c8a581dbe3088ae", "./internal/landing -run ^TestLandingSpaceCountsOwnWrittenBytes$"},
	{"769a05d424ddd56f43619318b42a1d98b13c65e4", "./internal/evaluation -run ^TestMatchChoiceLetterReadsTheFirstStandaloneLetter$"},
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

func presenceCases(ctx context.Context, store artifact.Reader, root string) ([]presenceCase, error) {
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
		rank := (2*i + 1) * 92 / 24
		task, key := panel.Tasks[rank], admitted[rank]
		if task.Wave != 1 || task.Base != pin.Base || task.Rows != key.Rows || len(key.Checks) == 0 {
			return nil, fmt.Errorf("changed repair at rank %d", rank)
		}
		c := presenceCase{Base: pin.Base, Neighbor: "go test -count=1 " + pin.Neighbor, Checks: key.Checks, solution: key.Commit}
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
	return files, j.overlay(ctx, root, j.task.tests)
}

func (j repairJudge) overlay(ctx context.Context, root string, paths []string) error {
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
	}
	return nil
}

// Apply the key only in a disposable copy of the tested base. Like a
// proposal, it can read the base cache but writes to a throwaway overlay.
func (j repairJudge) positive(ctx context.Context, root string, streams *[]string) error {
	dir, err := os.MkdirTemp(filepath.Dir(j.tree), "positive-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	if err := os.CopyFS(dir, os.DirFS(j.tree)); err != nil {
		return err
	}
	j.tree = dir
	if err := j.overlay(ctx, root, j.task.Paths); err != nil {
		return err
	}
	status, err := j.verify(ctx, streams)
	if err != nil || status != "verified" {
		return errors.Join(err, fmt.Errorf("positive control %s: %s", j.task.Base, status))
	}
	return nil
}

// run confines even compiled proposals to a read-only snapshot, private
// process and network namespaces and throwaway scratch. Only the unmodified
// undo controls may populate this trial's initially empty build cache.
func (j repairJudge) run(ctx context.Context, command string, undo bool, streams *[]string) (string, error) {
	parsed, err := verifycmd.ParseVerify(command)
	if err != nil || parsed.Composite || len(parsed.GoTests()) != len(parsed.Segments) || parsed.BuildsCardTags() {
		return "", errors.Join(err, errors.New("unsupported repair oracle"))
	}
	for _, seg := range parsed.Segments {
		if seg.Target == nil || len(seg.Target.Names) == 0 {
			return "", errors.New("missing oracle names")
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
			return "", ctx.Err()
		}
		if failure := repairFailure(report, seg.Target.Names, undo); runErr != nil && failure != "" {
			return failure, nil
		}
		if err := errors.Join(runErr, repairPass(report, seg)); err != nil {
			if !undo && len(report.Executions) > 0 {
				return "build or test", nil
			}
			return "", fmt.Errorf("%s: %w %s", seg.Source, err, strings.Join(report.Diagnostics, "\n"))
		}
	}
	return "", nil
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
// establish an undo. Never send package diagnostics to the worker.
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
