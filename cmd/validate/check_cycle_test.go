package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// measuredCycle is a full measurement run on a fixture: the checkout it measured, the data root it measured into and
// the record it keeps of itself in the checkout's process state, where validate -check-cycle reads it.
type measuredCycle struct {
	repo, record string
	roots        dataroot.Roots
}

// run reads the run's record, has change change it, and keeps it.
func (cycle measuredCycle) run(t *testing.T, change func(*plan.MeasurementRun)) {
	t.Helper()
	var run plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(cycle.record, &run))
	change(&run)
	testcheck.NoError(t, jsonfile.Write(cycle.record, run, clioptions.PrivateFileMode))
}

// edit reads the run's record as the file it is, has change change it, and keeps it: what a phase's process writes
// into it, kept as written.
func (cycle measuredCycle) edit(t *testing.T, change func(phases []map[string]any)) {
	t.Helper()
	var run map[string]any
	testcheck.NoError(t, jsonfile.Decode(cycle.record, &run))
	var phases []map[string]any
	for _, phase := range run["phases"].([]any) {
		phases = append(phases, phase.(map[string]any))
	}
	change(phases)
	testcheck.NoError(t, jsonfile.Write(cycle.record, run, clioptions.PrivateFileMode))
}

// published is the path of the run's publication.
func (cycle measuredCycle) published(t *testing.T) string {
	t.Helper()
	records := testcheck.Must(scorecard.OpenHistory(t.Context(), cycle.roots.Store))(t).Records()
	return filepath.Join(scorecard.Directory(cycle.roots.Store), records[len(records)-1].Name)
}

// closing has the measured checkout's plan name its closing baseline: the run's publication as it is published (its
// name, commit and digest), each as change leaves it, or no baseline where change is nil.
func (cycle measuredCycle) closing(t *testing.T, change func(baseline map[string]string)) {
	t.Helper()
	document := map[string]any{"campaign": "fixture", "items": []any{}}
	if change != nil {
		records := testcheck.Must(scorecard.OpenHistory(t.Context(), cycle.roots.Store))(t).Records()
		newest := records[len(records)-1]
		baseline := map[string]string{"name": newest.Name, "commit": newest.Commit, "digest": newest.Digest}
		change(baseline)
		document["closing_baseline"] = baseline
	}
	testcheck.WriteTextFile(t, cycle.repo, "docs/plan.json", string(testcheck.Must(json.Marshal(document))(t))+"\n")
}

// commit commits text at path in the measured checkout.
func (cycle measuredCycle) commit(t *testing.T, path, text string) {
	t.Helper()
	testcheck.WriteTextFile(t, cycle.repo, path, text)
	runTestGit(t, cycle.repo, "add", "-A")
	runTestGit(t, cycle.repo, "commit", "-q", "-m", "after the cycle")
}

// measureFixtureCycle runs a cycle's phases on the scorecard fixture as the loop runs them, its cells phase and its
// publication by validate itself, so the coverage the check reads is the one the cells phase keeps and the publication
// the one the publication names: a checkout holding the commands a cycle measures, its preflight and lanes passed, its
// cells and its publication run under the run's record, and the fill after them.
func measureFixtureCycle(t *testing.T) measuredCycle {
	t.Helper()
	ctx := t.Context()
	roots := scorecardFixture(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	repo := selectionRoot(t)
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range []string{"evaluate", "train", "longform", "recipe", "server", "validate"} {
		testcheck.WriteTextFile(t, repo, filepath.Join("cmd", command, "main.go"), "package main\n\nfunc main() {}\n")
	}
	runTestGit(t, repo, "add", "-A")
	runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "measured")
	runTestGit(t, repo, "config", "user.name", "fixture")
	runTestGit(t, repo, "config", "user.email", "fixture@example.com")
	head := runTestGit(t, repo, "rev-parse", "HEAD")
	record := testcheck.Must(processlock.MeasurementRun.Place(testcheck.Must(processlock.TrunkOf(ctx, repo))(t)))(t)
	cycle := measuredCycle{repo: repo, record: record, roots: roots}
	began := time.Now().Add(-time.Hour)
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: head, Started: began, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: began, Ended: began, Passed: true},
		{Name: "lanes", Started: began, Ended: began, Passed: true},
		{Name: "cells", Started: began},
	}}, clioptions.PrivateFileMode))
	ctx = withRecords(ctx, runRecords{record: record, credit: filepath.Join(t.TempDir(), processlock.CycleCredit.Name())})
	var output bytes.Buffer
	if err := runArgsIn(ctx, roots, []string{"-run", "-cells", "-reached", "-root", repo}, &output); err != nil {
		t.Fatalf("the fixture's cells phase: %v\n%s", err, output.String())
	}
	cycle.run(t, func(run *plan.MeasurementRun) {
		run.Phases[2].Ended, run.Phases[2].Passed = time.Now(), true
		run.Phases = append(run.Phases, plan.MeasurementPhase{Name: "publication", Started: time.Now()})
	})
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output); err != nil {
		t.Fatalf("the fixture's publication: %v\n%s", err, output.String())
	}
	cycle.run(t, func(run *plan.MeasurementRun) {
		run.Phases[3].Ended, run.Phases[3].Passed = time.Now(), true
		run.Phases = append(run.Phases, plan.MeasurementPhase{Name: "fill", Started: time.Now(), Ended: time.Now(), Passed: true})
		run.Ended = time.Now()
	})
	return cycle
}

// progress is the cells phase's progress the run's record keeps, which the fixture's cells phase began.
func progress(t *testing.T, run *plan.MeasurementRun) *plan.CellProgress {
	t.Helper()
	if run.Phases[2].Cells == nil {
		t.Fatalf("the fixture's cells phase kept no progress: %+v", run.Phases[2])
	}
	return run.Phases[2].Cells
}

// TestFullPublicationBindsTheMeasuredCycle holds validate -check-cycle to the publication of a whole measurement run,
// read from the run's record, the publication and the data root alone, each refusal saying what it found:
//   - a partial run: one not ended, without its lanes, or whose cells did not pass or ended a cell failed
//   - a hand publication: a record published beside the run, a published record changed since, or a credited publication
//     that named another record
//   - stale credit: a cells phase credited from a run that measured other inputs
//   - a record that no longer covers what a cycle measures: the data root its cells read rewritten since, a cell more
//     measured than one chosen now, a commit since that moved what a cycle measures, a HEAD that does not descend
//     from the measured commit
//
// The run's own publication, its cells phase's coverage kept by that phase and its publication named by the
// publication, passes. Given an argument, the check judges the campaign's close against the closing baseline the
// checkout's plan names (plan.ClosingBaseline): it takes no argument but that baseline's name, and refuses a plan that
// names none, one not well formed, or one not published as the plan names it, by name, commit or digest; the plan
// naming the run's publication as it is published holds it as the baseline.
func TestFullPublicationBindsTheMeasuredCycle(t *testing.T) {
	// Serial: the fixture's cells phase sets GOFLAGS for its builds, and it and its onboarding read OVERGO_DATA_ROOT.
	t.Setenv("GOFLAGS", "-trimpath")
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	// The store path is part of the measured inputs. Keep it fixed and
	// restore each data edit before the next case. Every checkout is private.
	measured := measureFixtureCycle(t)
	record := testcheck.Must(filepath.Rel(measured.repo, measured.record))(t)
	unchanged := func(map[string]string) {}
	for name, test := range map[string]struct {
		change func(*testing.T, measuredCycle)
		args   []string
		want   string
		// closing is what the checkout's plan names as its closing baseline, as an edit of the run's publication
		// (measuredCycle.closing), where the plan names one; closingName passes the plan's name as the argument, and
		// pastBaseline says the baseline holds: the check goes on to the publication and the campaign behind it.
		closing      func(map[string]string)
		closingName  bool
		pastBaseline bool
	}{
		"the run's full publication": {},
		"unrelated data arrived": {change: func(t *testing.T, cycle measuredCycle) {
			for _, tree := range []string{cycle.roots.Datasets, cycle.roots.RoleRoot(dataroot.RoleReferences)} {
				testcheck.WriteTextFile(t, tree, "sibling", "new")
				t.Cleanup(func() { testcheck.NoError(t, os.Remove(filepath.Join(tree, "sibling"))) })
			}
		}},
		"the reference changed": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) {
				progress(t, run).Reads["references/pin"] = testcheck.Must(plan.TreeDigest(filepath.Dir(cycle.roots.Store), "references/pin"))(t)
			})
			testcheck.WriteTextFile(t, cycle.roots.RoleRoot(dataroot.RoleReferences), "pin/more", "new")
			t.Cleanup(func() {
				testcheck.NoError(t, os.Remove(filepath.Join(cycle.roots.RoleRoot(dataroot.RoleReferences), "pin/more")))
			})
		}, want: "the data root no longer holds what its cells read"},
		"a legacy dataset root changed": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) {
				progress(t, run).Reads["datasets"] = testcheck.Must(plan.TreeDigest(filepath.Dir(cycle.roots.Store), "datasets"))(t)
			})
			testcheck.WriteTextFile(t, cycle.roots.Datasets, "more", "new")
			t.Cleanup(func() { testcheck.NoError(t, os.Remove(filepath.Join(cycle.roots.Datasets, "more"))) })
		}, want: "the data root no longer holds what its cells read"},
		"a resumed phase added another command": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.edit(t, func(phases []map[string]any) {
				delete(phases[2], "passed")
				phases[2]["credited"] = true
				cells := phases[2]["cells"].(map[string]any)
				cells["cell_commands"] = map[string]string{"other": "unexpected"}
			})
		}, want: "stale credit:"},
		"a run that has not ended": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Ended = time.Time{} })
		}, want: "a partial run: the measurement run at"},
		"a run without its lanes": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Phases = slices.Delete(run.Phases, 1, 2) })
		}, want: "a partial run"},
		"a run whose cells did not pass": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { run.Phases[2].Passed, run.Phases[2].Cause = false, "a cell failed" })
		}, want: "did not pass its cells phase: a cell failed"},
		"a cells phase that ended a cell failed": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { progress(t, run).Failed = 1 })
		}, want: "kept no coverage of every cell it chose passed"},
		"a record published beside the run": {change: func(t *testing.T, cycle measuredCycle) {
			data := testcheck.Must(os.ReadFile(cycle.published(t)))(t)
			dir := scorecard.Directory(cycle.roots.Store)
			const name = "scorecard-29991231T000000Z.json"
			testcheck.WriteTextFile(t, dir, name, string(data))
			t.Cleanup(func() { testcheck.NoError(t, os.Remove(filepath.Join(dir, name))) })
		}, want: "a hand publication: the newest record is scorecard-29991231T000000Z.json"},
		"a record changed since its publication": {change: func(t *testing.T, cycle measuredCycle) {
			path := cycle.published(t)
			original := testcheck.Must(os.ReadFile(path))(t)
			t.Cleanup(func() { testcheck.NoError(t, os.WriteFile(path, original, 0o644)) })
			testcheck.NoError(t, os.WriteFile(path, append(original, '\n'), 0o644))
		}, want: "a hand publication"},
		"a credited publication of another record": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.edit(t, func(phases []map[string]any) {
				delete(phases[3], "passed")
				delete(phases[3], "ended")
				phases[3]["credited"] = true
				phases[3]["publication"] = "scorecard-20261211T004147Z.json 1a2446819a6df245f2183810516830bfa0cf8401db32c651efb36dda74869f3e"
			})
		}, want: "a hand publication"},
		"cells credited from a run that measured other inputs": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.edit(t, func(phases []map[string]any) {
				delete(phases[2], "passed")
				delete(phases[2], "ended")
				phases[2]["credited"] = true
				cells, kept := phases[2]["cells"].(map[string]any)
				if !kept {
					t.Fatalf("the fixture's cells phase kept no progress: %v", phases[2])
				}
				cells["inputs"] = "the inputs of another commit"
			})
		}, want: "stale credit: "},
		"a data root rewritten since its cells read it": {change: func(t *testing.T, cycle measuredCycle) {
			const name = "written-since.txt"
			testcheck.WriteTextFile(t, cycle.roots.Libraries(), name, "rewritten\n")
			t.Cleanup(func() { testcheck.NoError(t, os.Remove(filepath.Join(cycle.roots.Libraries(), name))) })
		}, want: "the data root no longer holds what its cells read"},
		"a cell more measured than a cycle chooses now": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.run(t, func(run *plan.MeasurementRun) { progress(t, run).Total, progress(t, run).Done = 1, 1 })
		}, want: "does not cover what a cycle measures now: its cells phase measured 1 cells"},
		"a commit since that moved what a cycle measures": {change: func(t *testing.T, cycle measuredCycle) {
			cycle.commit(t, "cmd/server/main.go", "package main\n\nfunc main() { println() }\n")
		}, want: "what a cycle measures moved in 1 commit(s)"},
		"a HEAD that does not descend from the measured commit": {change: func(t *testing.T, cycle measuredCycle) {
			runTestGit(t, cycle.repo, "checkout", "-q", "--orphan", "elsewhere")
			cycle.commit(t, "notes.md", "another history\n")
		}, want: "is not an ancestor of HEAD"},
		"an argument other than the plan's closing baseline": {closing: unchanged, args: []string{"scorecard-20261212T035053Z.json"},
			want: "-check-cycle takes no argument but the plan's closing baseline, scorecard-"},
		"an argument where the plan names no closing baseline": {args: []string{"scorecard-20261212T035053Z.json"}, want: "no closing baseline is named"},
		"a closing baseline not well formed": {closing: func(baseline map[string]string) { baseline["digest"] = strings.ToUpper(baseline["digest"]) },
			closingName: true, want: "names no scorecard file, full commit and lower-case SHA-256"},
		"a closing baseline published under another name": {closing: func(baseline map[string]string) { baseline["name"] = "scorecard-20261212T035053Z.json" },
			closingName: true, want: "the closing baseline scorecard-20261212T035053Z.json is not published as the plan names it"},
		"a closing baseline published at another commit": {closing: func(baseline map[string]string) { baseline["commit"] = strings.Repeat("0", 40) },
			closingName: true, want: "is not published as the plan names it, at 000000000000"},
		"a closing baseline published with other bytes": {closing: func(baseline map[string]string) { baseline["digest"] = strings.Repeat("0", 64) },
			closingName: true, want: "is not published as the plan names it"},
		"the run's publication as the plan's closing baseline": {closing: unchanged, closingName: true, pastBaseline: true},
	} {
		t.Run(name, func(t *testing.T) {
			cycle := measured
			cycle.repo = t.TempDir()
			cycle.record = filepath.Join(cycle.repo, record)
			testcheck.NoError(t, os.CopyFS(cycle.repo, os.DirFS(measured.repo)))
			if test.change != nil {
				test.change(t, cycle)
			}
			if test.closing != nil || len(test.args) > 0 {
				cycle.closing(t, test.closing)
			}
			args := test.args
			if test.closingName {
				var named struct {
					ClosingBaseline struct{ Name string } `json:"closing_baseline"`
				}
				testcheck.NoError(t, jsonfile.Decode(filepath.Join(cycle.repo, "docs", "plan.json"), &named))
				args = []string{named.ClosingBaseline.Name}
			}
			var output bytes.Buffer
			err := runArgsIn(t.Context(), cycle.roots, append([]string{"-check-cycle", "-root", cycle.repo}, args...), &output)
			switch {
			case test.pastBaseline:
				// The fixture's checkout holds no plan history to read restoration targets from, so the close may refuse
				// after the baseline: but never for it, and only once the publication itself held.
				if !strings.Contains(output.String(), "is the full Linux publication of the run") || err != nil && strings.Contains(err.Error(), "closing baseline") {
					t.Fatalf("validate -check-cycle with the plan's closing baseline printed %q and returned %v; want the publication held and the baseline with it", output.String(), err)
				}
			case test.want == "" && err != nil:
				t.Fatalf("validate -check-cycle refused the run's own publication: %v", err)
			case test.want == "" && !strings.Contains(output.String(), "is the full Linux publication of the run"):
				t.Fatalf("validate -check-cycle passed the run's publication saying %q; want it named as the run's", output.String())
			case test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)):
				t.Fatalf("validate -check-cycle returned %v; want a refusal saying %q", err, test.want)
			}
		})
	}
}

// TestCampaignReplayPreservesEveryFiledTargetAndWritesNothing holds -replay-campaign to every restoration target the
// plan has held since its pinned revision, and to reading alone. The fixture's plan pins one decline's target; a later
// revision files a second decline with its target, and the next lands it, so its row leaves the plan: the close's
// targets keep both (restorationTargets), and the replay lists both, each under what found it. The replay of the store's
// record against an earlier publication, and of that publication against itself, runs while another process holds the
// store's writer lock, and leaves every file of the data root and of the checkout as it found them: it takes no lock,
// writes nothing, and says it grants no cycle credit.
func TestCampaignReplayPreservesEveryFiledTargetAndWritesNothing(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	const pinnedKey, leftKey = "scorecard-regressed-0123456789abcdef", "scorecard-regressed-1123456789abcdef"
	row := func(key, target string) string {
		return `{"id": "` + key + `", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap ` + key + ` -target ` + target + `"}]}`
	}
	document := func(rows ...string) string { return `{"items": [` + strings.Join(rows, ", ") + `]}` + "\n" }
	repo, _ := fixtureRepository(t)
	commit := func(plan, message string) string {
		testcheck.WriteTextFile(t, repo, "docs/plan.json", plan)
		runTestGit(t, repo, "add", "-A")
		runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", message)
		return runTestGit(t, repo, "rev-parse", "HEAD")
	}
	pinned := commit(document(row(pinnedKey, "2.5")), "pinned")
	commit(document(row(pinnedKey, "2.5"), row(leftKey, "7e-05")), "filed")
	commit(document(row(pinnedKey, "2.5")), "landed")
	if targets, err := restorationTargets(ctx, repo, pinned); err != nil || !maps.Equal(targets, map[string]scorecard.Target{pinnedKey: {Value: 2.5}, leftKey: {Value: 7e-05}}) {
		t.Fatalf("restoration targets after the second decline's row left = %v, %v; want both declines at the targets they were filed with", targets, err)
	}

	roots := scorecardFixture(t)
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish"}, &output))
	directory := scorecard.Directory(roots.Store)
	own := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()[0]
	published, _ := own.Published()
	earlier := testcheck.Must(scorecard.Publish(directory, published.Add(-time.Hour), own))(t)
	baseline := filepath.Base(earlier)
	lock := testcheck.Must(processlock.Acquire(roots.Store+".lock", 0o644))(t)
	defer lock.Close()
	before := map[string]string{}
	for _, tree := range []string{filepath.Dir(roots.Store), repo} {
		maps.Copy(before, filesUnder(t, tree))
	}
	for _, at := range []string{own.Name, baseline} {
		output.Reset()
		if err := runArgsIn(ctx, roots, []string{"-root", repo, "-replay-campaign", at, baseline, pinned}, &output); err != nil {
			t.Fatalf("the replay of %s against %s: %v", at, baseline, err)
		}
		for _, want := range []string{at + " (commit", "against the frozen baseline " + baseline, "2 restoration targets", "A replay grants no cycle credit",
			"restoration, unknown, no cell carries the key: 2", pinnedKey + " is open: no measured cell carries its key", leftKey + " is open: no measured cell carries its key"} {
			if !strings.Contains(output.String(), want) {
				t.Errorf("the replay of %s against %s printed %q; want it to say %q", at, baseline, output.String(), want)
			}
		}
	}
	after := map[string]string{}
	for _, tree := range []string{filepath.Dir(roots.Store), repo} {
		maps.Copy(after, filesUnder(t, tree))
	}
	if !maps.Equal(before, after) {
		for path, state := range after {
			if before[path] != state {
				t.Errorf("the replay changed %s: %q to %q", path, before[path], state)
			}
		}
		for path := range before {
			if _, kept := after[path]; !kept {
				t.Errorf("the replay removed %s", path)
			}
		}
	}
}

// filesUnder is each file and directory beneath tree, by its path, with its mode, size, modification time and the
// SHA-256 of a file's bytes.
func filesUnder(t *testing.T, tree string) map[string]string {
	t.Helper()
	files := map[string]string{}
	testcheck.NoError(t, filepath.WalkDir(tree, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		state := fmt.Sprintf("%s %d %d", info.Mode(), info.Size(), info.ModTime().UnixNano())
		if entry.Type().IsRegular() {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			state += fmt.Sprintf(" %x", sha256.Sum256(data))
		}
		files[path] = state
		return nil
	}))
	return files
}

// TestARefiledKeyIsHeldByItsNewestFiling holds a campaign's close (restorationTargets) to the newest filing of a key
// the plan filed again (linux-evidence/refiled-keys): the loop files a decline whose row has landed again under the key
// and the record it was found on, at the target that record files, which the close had refused as a target moved, so a
// decline found again after its row landed failed the whole close. A key filed at its pinned target, landed, and filed
// again from a later record, naming it, is held at the newest filing's target, its first filing named or not, and the
// older filing stays in the key's life in the plan (planLives). A target moved while its row stands, a key filed again
// naming no record, and one key held to two filings in one plan stay refused.
func TestARefiledKeyIsHeldByItsNewestFiling(t *testing.T) {
	t.Parallel()
	const key = "scorecard-regressed-4123456789abcdef"
	row := func(id, target string) string {
		return `{"id": "` + id + `", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap ` + key + ` -target ` + target + `"}]}`
	}
	document := func(rows ...string) string { return `{"items": [` + strings.Join(rows, ", ") + `]}` + "\n" }
	landed := document(`{"id": "other", "steps": [{"id": "do", "verify": "go test ./internal/plan"}]}`)
	const first, again, later = "2.5 -filed scorecard-a.json@aa", "3.5 -filed scorecard-b.json@bb", "4.5 -filed scorecard-c.json@cc"
	for name, test := range map[string]struct {
		pinned  string
		plans   []string
		want    scorecard.Target
		refused string
	}{
		"filed, landed, filed again from a later record": {pinned: first, plans: []string{landed, document(row(key+"-20261214t000000z", again))},
			want: scorecard.Target{Value: 3.5, Record: "scorecard-b.json", Digest: "bb"}},
		"filed naming no record, landed, filed again from a later record": {pinned: "2.5", plans: []string{landed, document(row(key+"-20261214t000000z", again))},
			want: scorecard.Target{Value: 3.5, Record: "scorecard-b.json", Digest: "bb"}},
		"filed again twice, landing between": {pinned: first, plans: []string{landed, document(row(key+"-b", again)), landed, document(row(key+"-c", later))},
			want: scorecard.Target{Value: 4.5, Record: "scorecard-c.json", Digest: "cc"}},
		"filed again naming no record": {pinned: first, plans: []string{landed, document(row(key+"-again", "3.5"))}, refused: key + " is held to 3.5 in "},
		"moved while its row stands":   {pinned: first, plans: []string{document(row(key, again))}, refused: key + " is held to 3.5 filed by scorecard-b.json (sha256 bb) in "},
		"filed again beside its standing row": {pinned: first, plans: []string{document(row(key, first), row(key+"-20261214t000000z", again))},
			refused: key + " is held to 2.5 filed by scorecard-a.json (sha256 aa) and to 3.5 filed by scorecard-b.json (sha256 bb)"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			repo, _ := fixtureRepository(t)
			commit := func(plan, message string) string {
				testcheck.WriteTextFile(t, repo, "docs/plan.json", plan)
				runTestGit(t, repo, "add", "-A")
				runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", message)
				return runTestGit(t, repo, "rev-parse", "HEAD")
			}
			revisions := []string{commit(document(row(key, test.pinned)), "pinned")}
			for index, plan := range test.plans {
				revisions = append(revisions, commit(plan, fmt.Sprintf("plan %d", index)))
			}
			targets, err := restorationTargets(t.Context(), repo, revisions[0])
			switch {
			case test.refused != "":
				if err == nil || !strings.Contains(err.Error(), test.refused) {
					t.Fatalf("restoration targets %v, %v; want a refusal saying %q", targets, err, test.refused)
				}
				return
			case err != nil || !maps.Equal(targets, map[string]scorecard.Target{key: test.want}):
				t.Fatalf("restoration targets %v, %v; want %s held by its newest filing, %v", targets, err, key, test.want)
			}
			life := testcheck.Must(planLives(t.Context(), repo, []string{key}))(t)[key].say()
			pinned := testcheck.Must(scorecard.ParseTarget(2.5, strings.TrimPrefix(strings.TrimPrefix(test.pinned, "2.5"), " -filed ")))(t)
			if want := fmt.Sprintf("filed at %v in %.12s; left out in %.12s; filed at ", pinned, revisions[0], revisions[1]); !strings.HasPrefix(life, want) || !strings.HasSuffix(life, fmt.Sprintf("filed at %v in %.12s", test.want, revisions[len(revisions)-1])) {
				t.Errorf("the key's life in the plan reads %q; want its first filing, its leaving and each filing after, beginning %q and ending with the newest", life, want)
			}
		})
	}
}

// TestCoverageChecksTheLastReaderOfEachTree holds a phase to a path even when only its first cell read it.
func TestCoverageChecksTheLastReaderOfEachTree(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"datasets/panel", "references/pin", "datasets", "references"} {
		t.Run(name, func(t *testing.T) {
			base := t.TempDir()
			record := filepath.Join(t.TempDir(), "run.json")
			began := time.Now()
			testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Started: began, Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
			ctx := withRecords(t.Context(), runRecords{record: record})
			credit := testcheck.Must(openCellCredit(filepath.Join(t.TempDir(), "credit.json"), dataroot.ForBase(base).Store, codeOf("v1")))(t)
			cell := servingCells(t, "cycle")
			selected := Plan{Run: []Selected{cell("reader"), cell("other")}}
			testcheck.WriteTextFile(t, base, name+"/deep/file", "before")
			credit.noted = &notes{files: []string{name}}
			testcheck.NoError(t, credit.record(selected.Run[0].ModelValidation, false))
			testcheck.NoError(t, credit.record(selected.Run[1].ModelValidation, false))
			root := t.TempDir()
			testcheck.NoError(t, keepCoverage(ctx, root, selected, credit))
			var run plan.MeasurementRun
			testcheck.NoError(t, jsonfile.Decode(record, &run))
			if got := run.Phases[0].Cells.Reads[name]; got != testcheck.Must(plan.TreeDigest(base, name))(t) {
				t.Fatalf("coverage lost %q: %v", name, run.Phases)
			}
			tree, _, subtree := strings.Cut(name, "/")
			testcheck.WriteTextFile(t, base, tree+"/sibling", "arrival")
			if subtree {
				testcheck.NoError(t, keepCoverage(ctx, root, selected, credit))
				testcheck.WriteTextFile(t, base, name+"/deep/file", "changed data")
			}
			if err := keepCoverage(ctx, root, selected, credit); err == nil || !strings.Contains(err.Error(), name) {
				t.Fatalf("coverage after %s changed: %v", name, err)
			}
		})
	}
}

// TestACellsPhaseKeepsWhenItsCycleBegan holds a cells phase whose every cell passed to keep, with what its cells were
// measured under (keepCoverage), when the earliest run of a cell it measured or credited ended, by its name in the run's
// record: its publication carries no reading the cycle's credit holds from the record before the cycle
// (TestACycleCarriesNoReadingItsCreditHolds), which it finds by that end. A pass kept under inputs a cell no longer has
// ended no run the phase stands on, and is no part of it.
func TestACellsPhaseKeepsWhenItsCycleBegan(t *testing.T) {
	t.Parallel()
	record := filepath.Join(t.TempDir(), "run.json")
	began := time.Now().Add(-time.Hour)
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Started: began,
		Phases: []plan.MeasurementPhase{{Name: "cells", Started: began}}}, clioptions.PrivateFileMode))
	ctx := withRecords(t.Context(), runRecords{record: record})
	path, store := filepath.Join(t.TempDir(), "cycle_credit.json"), filepath.Join(t.TempDir(), "absent", "store")
	cell := servingCells(t, "cycle")
	stale, first, second := cell("stale"), cell("first"), cell("second")
	testcheck.NoError(t, testcheck.Must(openCellCredit(path, store, codeOf("v0")))(t).record(stale.ModelValidation, false))
	credit := testcheck.Must(openCellCredit(path, store, codeOf("v1")))(t)
	testcheck.NoError(t, credit.record(first.ModelValidation, false))
	testcheck.NoError(t, credit.record(second.ModelValidation, false))
	earliest := credit.Cells[cellIdentity(first.ModelValidation)].Ended
	testcheck.NoError(t, keepCoverage(ctx, t.TempDir(), Plan{Run: []Selected{stale, first, second}}, credit))
	var run struct {
		Phases []struct {
			Cells *struct {
				Inputs      string    `json:"inputs"`
				EarliestEnd time.Time `json:"earliest_end"`
			} `json:"cells"`
		} `json:"phases"`
	}
	testcheck.NoError(t, jsonfile.Decode(record, &run))
	if kept := run.Phases[0].Cells; kept == nil || kept.Inputs == "" || !kept.EarliestEnd.Equal(earliest) {
		t.Fatalf("the cells phase kept %+v; want its coverage and %v, when its earliest standing cell ended", kept, earliest)
	}
}
