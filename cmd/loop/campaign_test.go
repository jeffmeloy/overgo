package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// campaignFakeTool is the source of the fixture checkout's validate and benchmark: each says it held, or exits 1 with
// the words refusals.json maps the start of its arguments to, and logs its arguments to calls.log, both in its folder.
const campaignFakeTool = `package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

func main() {
	said := strings.Join(os.Args[1:], " ")
	calls, err := os.OpenFile("calls.log", os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		panic(err)
	}
	fmt.Fprintln(calls, said)
	if err := calls.Close(); err != nil {
		panic(err)
	}
	refusals := map[string]string{}
	if data, err := os.ReadFile("refusals.json"); err == nil {
		if err := json.Unmarshal(data, &refusals); err != nil {
			panic(err)
		}
	}
	for start, why := range refusals {
		if strings.HasPrefix(said, start) {
			fmt.Fprintln(os.Stderr, why)
			os.Exit(1)
		}
	}
	fmt.Println("fixture: held")
}
`

// campaignBaseline is the closing baseline a fixture's plan names, which its verdict is judged against.
const campaignBaseline = "scorecard-baseline.json"

// campaignFixture is a checkout whose validate and benchmark are campaignFakeTool, whose plan stamps its baseline commit
// and holds one obligation, a test passed since its fix with what it executed kept, and one paired protocol; a data root
// whose store is empty; and a measurement run started two hours ago. Its tests set the process's data root.
type campaignFixture struct {
	t                *testing.T
	repo             string
	trunk            processlock.Trunk
	now              time.Time
	fix, passed, key string
}

func newCampaignFixture(t *testing.T) *campaignFixture {
	t.Helper()
	fixture := &campaignFixture{t: t, repo: t.TempDir(), now: time.Now().Truncate(time.Second)}
	files := map[string]string{"go.mod": "module campaignfixture\n\ngo 1.22\n", "cmd/validate/main.go": campaignFakeTool, "cmd/benchmark/main.go": campaignFakeTool,
		"docs/verification/paired.json": "{}\n", "docs/plan.json": `{"campaign":"fixture","items":[]}` + "\n", ".gitignore": "calls.log\nrefusals.json\n.overgo-runtime/\n",
		"work/work.go": "// Package work is the fixture's work.\npackage work\n", "work/work_test.go": "package work\n\nimport \"testing\"\n\nfunc TestJourney(t *testing.T) {}\n"}
	fixture.git(fixture.at(-48), "init", "-q")
	base := fixture.commit(fixture.at(-48), files, "base")
	fixture.fix = fixture.commit(fixture.at(-40), map[string]string{"work/fixed.txt": "fixed\n"}, "the fix")
	fixture.passed = fixture.commit(fixture.at(-30), map[string]string{"work/after.txt": "after\n"}, "after the fix")
	fixture.key = plan.PassedTest("campaignfixture/work", "TestJourney")
	document := map[string]any{"campaign": "fixture", "items": []any{}, "baseline": map[string]any{"commit": base, "production": 1, "test": 1, "doctrine": 1},
		"campaign_obligations":     []map[string]string{{"test": "campaignfixture/work.TestJourney", "since": fixture.fix, "why": "SQA-812"}},
		"campaign_paired_evidence": []string{"docs/verification/paired.json"},
		"closing_baseline":         map[string]string{"name": campaignBaseline, "commit": strings.Repeat("ab", 20), "digest": strings.Repeat("cd", 32)}}
	fixture.commit(fixture.at(-29), map[string]string{"docs/plan.json": string(testcheck.Must(json.Marshal(document))(t)) + "\n"}, "the campaign's plan")
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Store, 0o755))
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	fixture.trunk = testcheck.Must(processlock.TrunkOf(t.Context(), fixture.repo))(t)
	fixture.pass(fixture.passed, false)
	fixture.measure(fixture.at(-2))
	return fixture
}

// at is the moment hours from the fixture's now.
func (fixture *campaignFixture) at(hours float64) time.Time {
	return fixture.now.Add(time.Duration(hours * float64(time.Hour)))
}

// git runs git in the fixture's checkout at the moment at, its author's and committer's.
func (fixture *campaignFixture) git(at time.Time, arguments ...string) string {
	fixture.t.Helper()
	command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
	command.Dir = fixture.repo
	stamp := at.Format(time.RFC3339)
	command.Env = append(os.Environ(), "GIT_AUTHOR_DATE="+stamp, "GIT_COMMITTER_DATE="+stamp)
	output, err := command.CombinedOutput()
	if err != nil {
		fixture.t.Fatalf("git %v: %v: %s", arguments, err, output)
	}
	return strings.TrimSpace(string(output))
}

// commit writes files and commits them at the moment at, returning the commit.
func (fixture *campaignFixture) commit(at time.Time, files map[string]string, message string) string {
	fixture.t.Helper()
	for name, content := range files {
		testcheck.WriteTextFile(fixture.t, fixture.repo, name, content)
	}
	fixture.git(at, "add", "-A")
	fixture.git(at, "commit", "-q", "-m", message)
	return fixture.git(at, "rev-parse", "HEAD")
}

// pass keeps the obligation's test as passed at commit, with what it executed, its processes' code unread where spawns,
// in place of whatever the records kept, which keep no older pass over a newer one.
func (fixture *campaignFixture) pass(commit string, spawns bool) {
	fixture.t.Helper()
	for _, entry := range []processlock.TrunkEntry{processlock.TestResults, processlock.TestReach} {
		if err := os.Remove(entry.Path(fixture.trunk)); err != nil && !errors.Is(err, fs.ErrNotExist) {
			fixture.t.Fatal(err)
		}
	}
	testcheck.NoError(fixture.t, plan.RecordEachTestResult(fixture.trunk, map[string]plan.TestResult{fixture.key: {Commit: commit, Ended: fixture.at(-25), Reads: map[string]string{}}}))
	testcheck.NoError(fixture.t, plan.RecordTestReaches(fixture.trunk, map[string]plan.ExecutedReach{fixture.key: {Commit: commit, Machine: plan.MachineIdentity(), Spawns: spawns,
		Functions: []string{"work/work.go Journey"}}}))
}

// measure records the measurement run as started at the moment at, of the commit after the fix.
func (fixture *campaignFixture) measure(at time.Time) {
	fixture.t.Helper()
	path := processlock.MeasurementRun.Path(fixture.trunk)
	testcheck.NoError(fixture.t, os.MkdirAll(filepath.Dir(path), 0o755))
	testcheck.NoError(fixture.t, os.WriteFile(path, testcheck.Must(json.Marshal(map[string]any{"commit": fixture.passed, "process": 1, "started": at, "phases": []any{},
		"chosen": nil}))(fixture.t), 0o644))
}

// refuse makes the fixture's tools refuse a call whose arguments start with each key, saying its value.
func (fixture *campaignFixture) refuse(refusals map[string]string) {
	fixture.t.Helper()
	testcheck.NoError(fixture.t, os.WriteFile(filepath.Join(fixture.repo, "refusals.json"), testcheck.Must(json.Marshal(refusals))(fixture.t), 0o644))
}

// refusal records a refused gate run of row at the moment at, which the trunk moved under: a refusal unrelated to its
// change, a violation of a close's zero targets.
func (fixture *campaignFixture) refusal(row string, at time.Time) {
	fixture.t.Helper()
	var runs, refusals []map[string]any
	for _, record := range []struct {
		name string
		into *[]map[string]any
	}{{"landing_waits.json", &runs}, {"landing_refusals.json", &refusals}} {
		if data, err := os.ReadFile(filepath.Join(fixture.repo, ".overgo-runtime", record.name)); err == nil {
			testcheck.NoError(fixture.t, json.Unmarshal(data, record.into))
		}
	}
	runs = append(runs, map[string]any{"reference": row, "started": at, "ended": at.Add(time.Minute), "outcome": "gate", "kind": "commit", "heard": at.Add(time.Minute)})
	refusals = append(refusals, map[string]any{"reference": row, "class": "gate", "by": []string{"gate"}, "run_started": at,
		"cause": "the trunk refs/heads/master changed since 0123456789ab, which this change was written on, files this change also changes: docs/plan.json"})
	for name, entries := range map[string][]map[string]any{"landing_waits.json": runs, "landing_refusals.json": refusals} {
		testcheck.WriteTextFile(fixture.t, fixture.repo, filepath.Join(".overgo-runtime", name), string(testcheck.Must(json.Marshal(entries))(fixture.t)))
	}
}

// verdict runs loop -check-campaign against the baseline the fixture's plan names, the preflight where preflight says
// so, returning what it printed, the tool calls it made and its error.
func (fixture *campaignFixture) verdict(preflight bool) (string, []string, error) {
	fixture.t.Helper()
	_ = os.Remove(filepath.Join(fixture.repo, "calls.log"))
	args := []string{"-check-campaign", "-root", fixture.repo}
	if preflight {
		args = append(args, "-preflight")
	}
	reader, writer, piped := os.Pipe()
	testcheck.NoError(fixture.t, piped)
	saved := os.Stdout
	os.Stdout = writer
	var printed bytes.Buffer
	done := make(chan struct{})
	go func() {
		_, _ = io.Copy(&printed, reader)
		close(done)
	}()
	err := run(args)
	os.Stdout = saved
	testcheck.NoError(fixture.t, writer.Close())
	<-done
	var calls []string
	if data, readErr := os.ReadFile(filepath.Join(fixture.repo, "calls.log")); readErr == nil {
		calls = strings.Split(strings.TrimSpace(string(data)), "\n")
	}
	return printed.String(), calls, err
}

// called says calls hold one starting with start.
func called(calls []string, start string) bool {
	for _, call := range calls {
		if strings.HasPrefix(call, start) {
			return true
		}
	}
	return false
}

// TestCampaignVerdictRequiresPublishedAndRetestEvidence holds loop -check-campaign, in full, to certifying the cycle a
// measurement run measured by its publication and its re-test evidence (linux-evidence/audit): it holds where validate
// -check-cycle holds against the baseline, the lanes passed whole at the run's commit, and the plan's obligation passed
// since its fix with what it executed kept; it refuses, naming the check, where the publication does not hold, where
// the lanes did not pass, where no measurement run is on record, and where the obligation's pass came before its fix,
// kept only its package's reach, its processes' code unread, or ran code that changed since (SQA-937).
func TestCampaignVerdictRequiresPublishedAndRetestEvidence(t *testing.T) {
	fixture := newCampaignFixture(t)
	printed, calls, err := fixture.verdict(false)
	if err != nil || called(calls, "-check-restoration-controls") || !called(calls, "-check-cycle "+campaignBaseline) || !called(calls, "-lanes-passed-at "+fixture.passed) || !called(calls, "-check-paired docs/verification/paired.json") {
		t.Fatalf("the full verdict ended %v, calling %q:\n%s\nwant it to hold, having checked the publication, the lanes at %.12s and the paired credit", err, calls, printed, fixture.passed)
	}
	for _, test := range []struct {
		name, says string
		refusals   map[string]string
		change     func()
	}{
		{name: "a publication that does not hold", says: "the publication against " + campaignBaseline, refusals: map[string]string{"-check-cycle": "the run's cells phase did not pass"}},
		{name: "lanes that did not pass", says: "the re-test evidence", refusals: map[string]string{"-lanes-passed-at": "TestJourney did not pass at the commit"}},
		{name: "no measurement run", says: "a measurement run on record", change: func() { testcheck.NoError(t, os.Remove(processlock.MeasurementRun.Path(fixture.trunk))) }},
		{name: "a pass from before the fix", says: "does not follow its fix", change: func() { fixture.pass(fixture.git(fixture.now, "rev-parse", "HEAD~3"), false) }},
		{name: "a pass that kept its package's reach alone", says: "only its package's reach stands for it", change: func() { fixture.pass(fixture.passed, true) }},
		{name: "a pass whose code changed since", says: "no longer stands", change: func() {
			fixture.commit(fixture.now, map[string]string{"work/work.go": "// Package work is the fixture's work.\npackage work\n\n// Journey is what the test ran.\nfunc Journey() int { return 2 }\n"}, "what the test ran")
		}},
	} {
		fixture.refuse(test.refusals)
		if test.change != nil {
			test.change()
		}
		if printed, _, err := fixture.verdict(false); err == nil || !strings.Contains(err.Error(), test.says) {
			t.Errorf("%s: the full verdict ended %v:\n%s\nwant it refused for %q", test.name, err, printed, test.says)
		}
		fixture.refuse(nil)
		fixture.pass(fixture.passed, false)
		fixture.measure(fixture.at(-2))
	}
}

// A prior refusal stays on the report. Rechecking recovered process
// history can never change the capability output.
func TestCampaignPreflightSeparatesHistoryFromNewMeasurements(t *testing.T) {
	fixture := newCampaignFixture(t)
	fixture.refusal("row/old", fixture.at(-20))
	for _, preflight := range []bool{true, false} {
		printed, calls, err := fixture.verdict(preflight)
		if err != nil || !strings.Contains(printed, "history: an unrelated refusal: ") || !strings.Contains(printed, "reported and not certified") {
			t.Fatalf("with a refusal before the measurement run the verdict (preflight %t) ended %v:\n%s\nwant it to hold, the refusal named as history", preflight, err, printed)
		}
		if called(calls, "-check-restoration-controls") || preflight && (called(calls, "-check-cycle") || called(calls, "-lanes-passed-at")) {
			t.Errorf("the preflight called %q; want no publication or lanes of a cycle checked before it runs", calls)
		}
	}
	fixture.refusal("row/new", fixture.at(-1))
	if printed, _, err := fixture.verdict(false); err != nil || !strings.Contains(printed, "an unrelated refusal") {
		t.Errorf("unrelated history changed the verdict or disappeared: %v\n%s", err, printed)
	}
}

// Paired evidence named in the plan remains an obligation.
func TestCampaignRejectsUnsupportedPairedCredit(t *testing.T) {
	fixture := newCampaignFixture(t)
	fixture.refuse(map[string]string{"-check-paired docs/verification/paired.json": "throughput is inconclusive under the frozen rule"})
	if printed, _, err := fixture.verdict(true); err == nil || !strings.Contains(err.Error(), "the paired credit of docs/verification/paired.json") ||
		!strings.Contains(err.Error(), "inconclusive under the frozen rule") {
		t.Errorf("with unsupported paired credit the preflight ended %v:\n%s\nwant it refused for it", err, printed)
	}
}
