package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// restorationLoad is one cell of a restoration fixture: its row's name, the column its timing is in, the start its
// attempts record and the commit they name, none where they name none; and, where a test sets them, the eight readings
// its records hold in place of the fixture's (restorationReadings) and the commit each record's attempt names.
type restorationLoad struct {
	name     string
	column   metric.Name
	start    runrecord.LoadStart
	commit   string
	readings []float64
	commitAt func(index int) string
	// register, where given, registers the load's model and activates its recipe in the fixture's store, answering both,
	// so a freeze finds the cell its targets were set on.
	register func(*testing.T, dataroot.Roots, *overgodb.Store) (model, recipe artifact.ID)
}

// restorationReadings are a fixture load's eight readings: six near 100 ms, then 130 ms, a decline, then 95 ms.
var restorationReadings = []float64{100, 101, 99, 100, 102, 100, 130, 95}

// restorationFixture is a data root whose published records file a decline of each of its loads, six readings near
// 100 ms and then 130 ms, and read 95 ms after; a repository whose plan holds each decline's restoration target from its
// first commit, the pinned revision; and the store's matched controls of the keys a test freezes.
type restorationFixture struct {
	t           *testing.T
	ctx         context.Context
	roots       dataroot.Roots
	repo        string
	pinned      string
	environment artifact.ID
	keys        map[string]string
	targets     map[string]float64
	models      map[string]artifact.ID
	scopes      map[string]artifact.ID
	columns     map[string]metric.Name
	historical  string
	frozen      time.Time
	rows        []string
	protocols   map[string]runrecord.RestorationProtocol
	// inputs are the file a key's control loads where a test gives one in place of the fixture's (freeze).
	inputs map[string]runrecord.RestorationInput
	// machine is the machine a control is frozen on where a test gives one in place of the fixture's (freeze).
	machine string
	// start is the page-cache start a control is frozen from where a test gives one in place of the fixture's (freeze).
	start runrecord.LoadStart
}

// newRestorationFixture publishes the loads' records and commits the plan that files their declines.
func newRestorationFixture(t *testing.T, loads []restorationLoad) *restorationFixture {
	t.Helper()
	ctx := t.Context()
	fixture := &restorationFixture{t: t, ctx: ctx, roots: scorecardFixture(t), keys: map[string]string{}, targets: map[string]float64{}, models: map[string]artifact.ID{},
		scopes: map[string]artifact.ID{}, columns: map[string]metric.Name{}, historical: strings.Repeat("a", 40), frozen: time.Now().Add(-2 * time.Hour),
		protocols: map[string]runrecord.RestorationProtocol{}}
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	fixture.environment = testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t).ID
	for _, load := range loads {
		fixture.columns[load.name] = load.column
		if load.register != nil {
			fixture.models[load.name], fixture.scopes[load.name] = load.register(t, fixture.roots, store)
			continue
		}
		fixture.models[load.name] = testutil.ArtifactID(t, artifact.KindModel, "restoration check "+load.name)
		fixture.scopes[load.name] = testutil.ArtifactID(t, artifact.KindRecipe, "restoration check recipe "+load.name)
		testutil.PublishArtifact(t, store, fixture.models[load.name])
		testutil.PublishArtifact(t, store, fixture.scopes[load.name])
	}
	attempts := 0
	machine := runrecord.Machine{Host: "restoration-check", OS: "linux", Arch: "amd64"}
	published := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for index := range restorationReadings {
		record := scorecard.Record{Commit: fixture.historical, Machine: machine}
		for _, load := range loads {
			attempts++
			value, commit := restorationReadings[index], load.commit
			if load.readings != nil {
				value = load.readings[index]
			}
			if load.commitAt != nil {
				commit = load.commitAt(index)
			}
			observation := runrecord.ServingObservation{Version: artifact.InitialDocumentVersion, Model: fixture.models[load.name], Recipe: fixture.scopes[load.name],
				Environment: fixture.environment, Task: recipe.TaskForecast, Outcome: runrecord.OutcomeSucceeded, CodeCommit: commit,
				StartedUnixNS: time.Unix(int64(attempts), 0).UnixNano(), MeasuredNS: uint64(time.Second)}
			if load.start == runrecord.LoadStartDropped {
				observation.LoadCache = runrecord.LoadCache{FileBytes: 1000}
			}
			// Each attempt reads the record's value, as its load phase or as its whole output, the cell's reading.
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(value * float64(time.Millisecond))}}
			if load.column == metric.FirstOutput {
				observation.MeasuredNS = uint64(value * float64(time.Millisecond))
			}
			read := testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
			row := scorecard.Row{Model: fixture.models[load.name], Name: load.name, Task: recipe.TaskForecast, Cells: map[metric.Name]scorecard.Cell{}}
			for _, column := range metric.Columns {
				row.Cells[column] = scorecard.Cell{Reason: "not read by this test"}
			}
			measure := "load phase"
			if load.column == metric.FirstOutput {
				measure = "time to the whole output"
			}
			row.Cells[load.column] = scorecard.Cell{Value: value, Unit: "ms", Environment: fixture.environment, Start: load.start, Source: read, Repeats: []float64{value},
				RepeatSources: []artifact.ID{read}, RunRepeats: 1, Contract: scorecard.Contract{Metric: measure, Origin: "serving", Scope: fixture.scopes[load.name]}}
			record.Rows = append(record.Rows, row)
		}
		testcheck.Must(scorecard.Publish(scorecard.Directory(fixture.roots.Store), published.Add(time.Duration(index)*time.Hour), record))(t)
	}
	testcheck.NoError(t, store.Close())
	history := testcheck.Must(scorecard.OpenHistory(ctx, fixture.roots.Store))(t)
	records := history.Records()
	filing, _ := history.Through(records[6].Name)
	for _, gap := range records[6].Gaps(scorecard.Reference(filing)) {
		if gap.Kind == metric.Regressed {
			name := strings.Fields(gap.Title)[1]
			fixture.keys[name], fixture.targets[name] = gap.Key, gap.Target
		}
	}
	if len(fixture.keys) != len(loads) {
		t.Fatalf("130 ms after six readings near 100 ms filed %v; want a decline of each of the %d loads", fixture.keys, len(loads))
	}
	fixture.repo, _ = fixtureRepository(t)
	for _, load := range loads {
		fixture.rows = append(fixture.rows, `{"id": "row-`+load.name+`", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap `+fixture.keys[load.name]+
			` -target `+strconv.FormatFloat(fixture.targets[load.name], 'g', -1, 64)+`"}]}`)
	}
	fixture.pinned = fixture.commitPlan("the plan files the declines", "")
	return fixture
}

// writePlan writes the plan of the fixture's rows with extra, the plan's decisions or replacements as JSON members.
func (fixture *restorationFixture) writePlan(extra string) {
	fixture.t.Helper()
	members := []string{`"items": [` + strings.Join(fixture.rows, ", ") + `]`}
	if extra != "" {
		members = append(members, extra)
	}
	testcheck.WriteTextFile(fixture.t, fixture.repo, "docs/plan.json", "{"+strings.Join(members, ", ")+"}\n")
}

// commitPlan writes the plan with extra and commits it, returning the commit.
func (fixture *restorationFixture) commitPlan(message, extra string) string {
	fixture.t.Helper()
	return fixture.commitPlanAt(message, extra, time.Now())
}

// commitPlanAt is commitPlan committed at at, the time the trunk's history says the commit was made.
func (fixture *restorationFixture) commitPlanAt(message, extra string, at time.Time) string {
	fixture.t.Helper()
	fixture.writePlan(extra)
	runTestGit(fixture.t, fixture.repo, "add", "-A")
	command := exec.Command("git", "-C", fixture.repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", message)
	command.Env = append(os.Environ(), "GIT_COMMITTER_DATE="+fmt.Sprintf("@%d +0000", at.Unix()))
	if said, err := command.CombinedOutput(); err != nil {
		fixture.t.Fatalf("git commit: %v\n%s", err, said)
	}
	return runTestGit(fixture.t, fixture.repo, "rev-parse", "HEAD")
}

// freeze publishes a matched control of name's key, and of together's with it where a test names them, its margin 10 ms
// a key, frozen when fixture.frozen says.
func (fixture *restorationFixture) freeze(name string, together ...string) runrecord.RestorationProtocol {
	fixture.t.Helper()
	return fixture.freezeWithMargin(name, 10, together...)
}

// freezeWithMargin freezes the fixture control with the given allowance in milliseconds.
func (fixture *restorationFixture) freezeWithMargin(name string, margin float64, together ...string) runrecord.RestorationProtocol {
	fixture.t.Helper()
	var comparisons []runrecord.RestorationComparison
	for _, decided := range append([]string{name}, together...) {
		reading := runrecord.ReadingLoad
		if fixture.columns[decided] == metric.FirstOutput {
			reading = runrecord.ReadingWholeOutput
		}
		comparisons = append(comparisons, runrecord.RestorationComparison{Key: fixture.keys[decided], Reading: reading, Target: fixture.targets[decided], Margin: margin})
	}
	protocol := runrecord.RestorationProtocol{
		Version: artifact.InitialDocumentVersion, Comparisons: comparisons,
		Model: fixture.models[name], Recipe: fixture.scopes[name], Task: recipe.TaskForecast, Inputs: []runrecord.RestorationInput{cmp.Or(fixture.inputs[name], runrecord.RestorationInput{Path: "/models/" + name, Bytes: 1000})},
		Machine: cmp.Or(fixture.machine, testcheck.Must(controlMachine())(fixture.t)), Control: fixture.historical, Package: "./cmd/recipe", Arguments: []string{"measure", "-task", "forecast", "/models/" + name},
		Start: cmp.Or(fixture.start, runrecord.LoadStartDropped), Trials: scorecard.RestorationTrials, Order: runrecord.RestorationAlternating, Protected: runrecord.RestorationCosts,
		Stop: runrecord.RestorationEveryTrial, FrozenUnixNS: fixture.frozen.UnixNano(), Sources: map[string]string{},
	}
	for _, field := range []string{"comparisons", "model", "recipe", "task", "user_size", "preset", "policy", "inputs", "machine", "control", "package", "arguments", "start",
		"trials", "order", "protected", "stop", "frozen_unix_ns"} {
		protocol.Sources[field] = "the fixture"
	}
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(fixture.t)
	defer func() { testcheck.NoError(fixture.t, store.Close()) }()
	protocol = testcheck.Must(runrecord.PublishRestorationProtocol(fixture.ctx, store, protocol))(fixture.t)
	for _, decided := range append([]string{name}, together...) {
		fixture.protocols[decided] = protocol
	}
	return protocol
}

// measure publishes a run of name's frozen control for candidate, every trial in its order, the candidate's first
// beginning at started: the control's loads at 100 ms of 200, the candidate's at candidateLoad of 210, all from dropped
// files; trials keeps the run's leading trials alone.
func (fixture *restorationFixture) measure(name, candidate string, candidateLoad float64, started time.Time, trials int) {
	fixture.t.Helper()
	fixture.measureWith(name, candidate, candidateLoad, started, trials, nil)
}

// measureWith publishes a run as measure does, with change applied to each trial before the record is published.
func (fixture *restorationFixture) measureWith(name, candidate string, candidateLoad float64, started time.Time, trials int, change func(*runrecord.RestorationTrial)) {
	fixture.t.Helper()
	protocol := fixture.protocols[name]
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(fixture.t)
	defer func() { testcheck.NoError(fixture.t, store.Close()) }()
	record := runrecord.RestorationRecord{Version: artifact.InitialDocumentVersion, Protocol: protocol.ID, Candidate: candidate,
		Builds: []runrecord.RestorationBuild{{Arm: runrecord.ArmControl, Commit: protocol.Control, SetupNS: 1}, {Arm: runrecord.ArmCandidate, Commit: candidate, SetupNS: 1}}}
	for index := range min(trials, 2*protocol.Trials) {
		arm, code, load, whole := runrecord.ArmControl, protocol.Control, 100.0, 200.0
		if index%2 == 1 {
			arm, code, load, whole = runrecord.ArmCandidate, candidate, candidateLoad, 210
		}
		observation := runrecord.ServingObservation{Version: artifact.InitialDocumentVersion, Model: protocol.Model, Recipe: protocol.Recipe, Environment: fixture.environment,
			Task: protocol.Task, CodeCommit: code, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: started.Add(time.Duration(index) * time.Second).UnixNano(),
			MeasuredNS: uint64(whole * float64(time.Millisecond)), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(load * float64(time.Millisecond))}},
			Resources: runrecord.ServingResources{PeakDeviceBytes: 1 << 20}}
		attempt := testcheck.Must(runrecord.PublishServingObservation(fixture.ctx, store, observation))(fixture.t)
		trial := runrecord.RestorationTrial{Sequence: index + 1, Arm: arm, Cache: runrecord.LoadCache{FileBytes: 1000}, SetupNS: 1, Attempt: attempt.ID,
			WallNS: uint64(time.Second), UserNS: uint64(time.Second), SystemNS: 1, PeakHostBytes: 1 << 30}
		if change != nil {
			change(&trial)
		}
		record.Trials = append(record.Trials, trial)
	}
	testcheck.Must(runrecord.PublishRestorationRecord(fixture.ctx, store, record))(fixture.t)
}

// replacement is a replacement of name's pin as a plan writes it, by decision, of pin and control, with reason.
func (fixture *restorationFixture) replacement(name, decision string, pin float64, control artifact.ID, reason string) map[string]any {
	return map[string]any{"key": fixture.keys[name], "pin": pin, "control": control.String(), "reason": reason, "decision": decision}
}

// planMembers is the plan's members holding approvals, each approved, and decisions, each open, as JSON.
func planMembers(t *testing.T, approvals []map[string]any, decisions []map[string]any) string {
	t.Helper()
	var members []string
	if len(approvals) > 0 {
		members = append(members, `"replacements": `+string(testcheck.Must(json.Marshal(approvals))(t)))
	}
	if len(decisions) > 0 {
		members = append(members, `"decisions": `+string(testcheck.Must(json.Marshal(decisions))(t)))
	}
	return strings.Join(members, ", ")
}

// check runs -check-restoration-controls column against the pinned revision, returning what each key's control says by
// the load's name, what its history says, the output and the error.
func (fixture *restorationFixture) check(column metric.Name) (controls, histories map[string]string, output string, err error) {
	fixture.t.Helper()
	var said bytes.Buffer
	err = runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-check-restoration-controls", string(column), fixture.pinned}, &said)
	controls, histories = map[string]string{}, map[string]string{}
	names := map[string]string{}
	for name, key := range fixture.keys {
		names[key] = name
	}
	var current string
	for line := range strings.Lines(said.String()) {
		switch {
		case strings.HasPrefix(line, "- "):
			current = names[strings.Fields(line)[1]]
			if _, twice := controls[current]; twice {
				fixture.t.Errorf("the check lists %s twice", current)
			}
			controls[current] = ""
		case strings.HasPrefix(line, "  history: ") && current != "":
			histories[current] = strings.TrimSpace(strings.TrimPrefix(line, "  history: "))
		case strings.HasPrefix(line, "  control: ") && current != "":
			controls[current] = strings.TrimSpace(strings.TrimPrefix(line, "  control: "))
		}
	}
	return controls, histories, said.String(), err
}

// TestFiledLoadControlPreservesHistory checks the single-key path used by a live gap. Both loads recorded their
// starts, and history still reads 140 ms. Only the approved pair with its original allowance can restore the gap.
func TestFiledLoadControlPreservesHistory(t *testing.T) {
	t.Parallel()
	names := []string{"matched", "other", "loss", "short", "cost", "wider", "late", "refiled"}
	var loads []restorationLoad
	for _, name := range names {
		loads = append(loads, restorationLoad{name: name, column: metric.Load, start: runrecord.LoadStartDropped,
			commit: strings.Repeat("a", 40), readings: []float64{100, 101, 99, 100, 102, 100, 130, 140}})
	}
	fixture := newRestorationFixture(t, loads)
	history := testcheck.Must(scorecard.OpenHistory(fixture.ctx, fixture.roots.Store))(t)
	filed := history.Records()[6]
	targets := map[string]scorecard.Target{}
	var approvals []map[string]any
	for _, name := range names {
		key := fixture.keys[name]
		target := scorecard.Target{Value: fixture.targets[name], Record: filed.Name, Digest: filed.Digest}
		targets[key] = target
		original := testcheck.Must(history.Restorations(map[string]scorecard.Target{key: target}))(t)[0]
		if !original.OpenByValue() || len(original.Sources) != 1 {
			t.Fatalf("%s history = %+v, want a filed decline by value", name, original)
		}
		margin := original.Sources[0].Allowed
		if name == "wider" {
			margin++
		}
		protocol := fixture.freezeWithMargin(name, margin)
		if name != "other" {
			approval := fixture.replacement(name, "replace-"+name, target.Value, protocol.ID, "compare like starts")
			if name == "refiled" {
				target.Digest = strings.Repeat("b", 64)
			}
			approval["filing"] = target.Filing()
			approvals = append(approvals, approval)
		}
	}
	head := fixture.commitPlan("approve the filed comparisons", planMembers(t, approvals, nil))
	for _, name := range names {
		load, started, trials := 95.0, time.Now().Add(time.Minute), 2*scorecard.RestorationTrials
		switch name {
		case "loss":
			load = 140
		case "short":
			trials--
		case "late":
			started = time.Now().Add(-time.Minute)
		}
		fixture.measureWith(name, head, load, started, trials, func(trial *runrecord.RestorationTrial) {
			if name == "cost" && trial.Arm == runrecord.ArmCandidate {
				trial.PeakHostBytes *= 2
			}
		})
	}
	store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	defer func() { testcheck.NoError(t, store.Close()) }()
	current, _ := history.Newest()
	for _, name := range names {
		key := fixture.keys[name]
		one := map[string]scorecard.Target{key: targets[key]}
		replaced := testcheck.Must(replacedRestorations(fixture.ctx, fixture.repo, store, history.Live(current.Rows), one, head, fixture.pinned))(t)
		got := history.WithReplacements(replaced).Restored(current.Rows, one)
		if (got == nil) != (name == "matched") || !strings.Contains(replaced[0].Open, "reads 140") || history.Restored(current.Rows, one) == nil {
			t.Errorf("%s gap: %v, control %s (%s), history %q, want only the matched gap restored and the original reading preserved",
				name, got, replaced[0].Outcome, replaced[0].Why, replaced[0].Open)
		}
	}
}

// TestRestorationControlsRequireTheExactScopeDecision holds a matched control to standing in for a pin only under an
// explicit decision that approved replacing exactly that pin with exactly that control, on the trunk before
// the candidate was measured (linux-evidence/decisions). Nine loads' pins cannot be verified, their attempts having
// recorded no start, and each control shows its candidate back. One approval, held by the trunk before the candidate's
// first trial, restores its key. A control with no decision, one whose decision is still open, one whose approval names
// another pin, one whose approval names another control, one approved only after its candidate began, one approved only
// in the checkout, on no commit, one whose approval the trunk dropped, and one the trunk dropped after its candidate began
// and holds again, its approval counted from when it was given again (restoration-evidence/admission), each restores
// nothing and fails the check by name. A blanket approval, of two keys at once, is refused outright.
func TestRestorationControlsRequireTheExactScopeDecision(t *testing.T) {
	t.Parallel()
	names := []string{"approved", "undecided", "open", "pin", "control", "late", "local", "revoked", "reapproved"}
	var loads []restorationLoad
	for _, name := range names {
		loads = append(loads, restorationLoad{name: name, column: metric.Load, commit: strings.Repeat("a", 40)})
	}
	fixture := newRestorationFixture(t, loads)
	for _, name := range names {
		fixture.freeze(name)
	}
	another := testutil.ArtifactID(t, artifact.KindEvidence, "another control")
	reason := "its load start was never recorded"
	approvals := []map[string]any{
		fixture.replacement("approved", "replace-approved", fixture.targets["approved"], fixture.protocols["approved"].ID, reason),
		fixture.replacement("pin", "replace-pin", fixture.targets["pin"]+1, fixture.protocols["pin"].ID, reason),
		fixture.replacement("control", "replace-control", fixture.targets["control"], another, reason),
	}
	dropped := []map[string]any{
		fixture.replacement("revoked", "replace-revoked", fixture.targets["revoked"], fixture.protocols["revoked"].ID, reason),
		fixture.replacement("reapproved", "replace-reapproved", fixture.targets["reapproved"], fixture.protocols["reapproved"].ID, reason),
	}
	open := []map[string]any{openDecision(fixture, "open", reason)}
	// The trunk held the approvals two hours ago; the reapproved load's candidate began ninety minutes ago, the trunk dropped
	// two approvals eighty minutes ago, and held one of them again seventy minutes ago.
	now := time.Now()
	fixture.commitPlanAt("the owner approves five replacements and asks of a sixth", planMembers(t, slices.Concat(approvals, dropped), open), now.Add(-2*time.Hour))
	fixture.measure("reapproved", strings.Repeat("0", 40), 105, now.Add(-90*time.Minute), 2*scorecard.RestorationTrials)
	fixture.commitPlanAt("the owner withdraws two approvals", planMembers(t, approvals, open), now.Add(-80*time.Minute))
	approvals = append(approvals, dropped[1])
	fixture.commitPlanAt("the owner approves one of them again", planMembers(t, approvals, open), now.Add(-70*time.Minute))
	// The late load's candidate began an hour before its approval reached the trunk; the others' begin a minute after.
	fixture.measure("late", strings.Repeat("0", 40), 105, time.Now().Add(-time.Hour), 2*scorecard.RestorationTrials)
	late := append(slices.Clone(approvals), fixture.replacement("late", "replace-late", fixture.targets["late"], fixture.protocols["late"].ID, reason))
	head := fixture.commitPlan("the owner approves the late replacement", planMembers(t, late, open))
	testcheck.NoError(t, rewriteCandidate(fixture, "late", head))
	testcheck.NoError(t, rewriteCandidate(fixture, "reapproved", head))
	for _, name := range names {
		if name != "late" && name != "reapproved" {
			fixture.measure(name, head, 105, time.Now().Add(time.Minute), 2*scorecard.RestorationTrials)
		}
	}
	local := append(slices.Clone(late), fixture.replacement("local", "replace-local", fixture.targets["local"], fixture.protocols["local"].ID, reason))
	fixture.writePlan(planMembers(t, local, open))

	controls, histories, output, err := fixture.check(metric.Load)
	if len(controls) != len(names) {
		t.Fatalf("-check-restoration-controls load-time listed %v (%v):\n%s\nwant each of the %d loads once", slices.Sorted(maps.Keys(controls)), err, output, len(names))
	}
	for name, want := range map[string]string{
		"approved": "restored: ", "undecided": "unapproved: no decision approves", "open": "unapproved: ", "pin": "unapproved: ",
		"control": "unapproved: ", "late": "approved late: the trunk first held replace-late's approval", "local": "unapproved: ", "revoked": "unapproved: ",
		"reapproved": "approved late: the trunk first held replace-reapproved's approval",
	} {
		if !strings.HasPrefix(controls[name], want) {
			t.Errorf("the %s load's control says %q; want %q", name, controls[name], want)
		}
		if !strings.Contains(histories[name], "timed its load from a state its attempts did not record") {
			t.Errorf("the %s load's history reads %q; want what its history says, that its start was never recorded", name, histories[name])
		}
	}
	if err == nil || strings.Contains(err.Error(), fixture.keys["approved"]) || slices.ContainsFunc(names[1:], func(name string) bool { return !strings.Contains(err.Error(), fixture.keys[name]) }) {
		t.Errorf("the check ends %v; want it to fail naming every load but the approved one", err)
	}

	blanket := append(slices.Clone(local), map[string]any{"key": fixture.keys["undecided"] + "," + fixture.keys["open"], "pin": fixture.targets["undecided"],
		"control": fixture.protocols["undecided"].ID.String(), "reason": reason, "decision": "replace-both"})
	fixture.writePlan(planMembers(t, blanket, open))
	if _, _, _, err := fixture.check(metric.Load); err == nil || !strings.Contains(err.Error(), "names one restoration key") {
		t.Errorf("a blanket approval of two keys is read as %v; want it refused", err)
	}
}

// openDecision is the lead's open question whether to replace name's pin with its frozen control, blocking the step
// that judges its key (plan.ReplacementGates).
func openDecision(fixture *restorationFixture, name, reason string) map[string]any {
	return map[string]any{"id": "replace-" + name, "question": "Replace the pin of the " + name + " load with its matched control?",
		"options": []string{"replace the pin with the matched control", "keep the pin"}, "recommendation": "replace the pin with the matched control", "asked": "2026-12-13",
		"blocks":   []string{"row-" + name + "/do"},
		"replaces": map[string]any{"key": fixture.keys[name], "pin": fixture.targets[name], "control": fixture.protocols[name].ID.String(), "reason": reason}}
}

// rewriteCandidate republishes name's newest record as measured for candidate: the late load's control was measured
// before the commit that approved it, which is the commit later judged, so its record names that commit.
func rewriteCandidate(fixture *restorationFixture, name, candidate string) error {
	store, err := overgodb.Open(fixture.roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	records, err := runrecord.RestorationRecordsOf(fixture.ctx, store, fixture.protocols[name].ID)
	if err != nil || len(records) != 1 {
		return fmt.Errorf("the late load holds records %v (%v)", records, err)
	}
	record := records[0]
	record.ID, record.Candidate = artifact.ID{}, candidate
	record.Builds[1].Commit = candidate
	for index, trial := range record.Trials {
		if trial.Arm != runrecord.ArmCandidate {
			continue
		}
		observation, err := runrecord.RequireServingObservation(fixture.ctx, store, trial.Attempt)
		if err != nil {
			return err
		}
		observation.ID, observation.CodeCommit = artifact.ID{}, candidate
		published, err := runrecord.PublishServingObservation(fixture.ctx, store, observation)
		if err != nil {
			return err
		}
		record.Trials[index].Attempt = published.ID
	}
	_, err = runrecord.PublishRestorationRecord(fixture.ctx, store, record)
	return err
}

// TestRestorationControlCheckAccountsForEveryKeyOfTheMetric holds -check-restoration-controls to accounting for every
// restoration target of its column once, by its key, and granting nothing (linux-evidence/decisions). Of eight loads,
// seven are load timings and one a whole output. Each load timing is listed once with what its history says beside what
// its control says: one its history holds; one an approved control restores; one blocked, its attempts naming no commit
// to build a control from, a recorded reason; one with no control and no reason though its cell now reads faster than
// its pin, an omission; one frozen and never measured; one whose approved control shows a loss; and one whose record is
// short of its trials. An interrupted calibration's claim open on the omitted key's cell is said with the run that
// clears it. The check fails naming exactly the omitted, unmeasured, lost and short keys; the whole output is
// accounted for by the first-output check alone, which it passes. A second run says the same: the check writes nothing.
// Its subtest holds a decline's -gap to the rows the store reads now, a key the newest publication held included
// (SQA-854).
func TestRestorationControlCheckAccountsForEveryKeyOfTheMetric(t *testing.T) {
	t.Parallel()
	commit := strings.Repeat("a", 40)
	loads := []restorationLoad{
		{name: "held", column: metric.Load, start: runrecord.LoadStartDropped, commit: commit}, {name: "restored", column: metric.Load, commit: commit},
		{name: "blocked", column: metric.Load}, {name: "omitted", column: metric.Load, commit: commit}, {name: "unmeasured", column: metric.Load, commit: commit},
		{name: "lost", column: metric.Load, commit: commit}, {name: "short", column: metric.Load, commit: commit}, {name: "output", column: metric.FirstOutput, commit: commit},
	}
	fixture := newRestorationFixture(t, loads)
	for _, name := range []string{"restored", "unmeasured", "lost", "short", "output"} {
		fixture.freeze(name)
	}
	reason := "its load start was never recorded"
	var approvals []map[string]any
	for _, name := range []string{"restored", "lost", "short", "output"} {
		approvals = append(approvals, fixture.replacement(name, "replace-"+name, fixture.targets[name], fixture.protocols[name].ID, reason))
	}
	const rounds = 16
	capID := capDecision(fixture.keys["restored"])
	answered := fixture.answerCalibrations(capID, rounds)
	head := fixture.commitPlan("the owner approves four replacements", planMembers(t, approvals, nil))
	started := time.Now().Add(time.Minute)
	fixture.measure("restored", head, 105, started, 2*scorecard.RestorationTrials)
	fixture.measure("output", head, 105, started, 2*scorecard.RestorationTrials)
	fixture.measure("lost", head, 140, started, 2*scorecard.RestorationTrials)
	fixture.measure("short", head, 105, started, 2*scorecard.RestorationTrials-1)
	// A calibration of the omitted key, stopped at its third trial, left that trial's claim open on its cell: the check
	// says it among the claims it reads, the claim naming a calibration and not a protocol, which had failed every claim's
	// line and the check with it (SQA-833), and accounts for the keys as before.
	store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
	terms := fixture.protocols["unmeasured"]
	terms.Comparisons = []runrecord.RestorationComparison{{Key: fixture.keys["omitted"], Reading: runrecord.ReadingLoad, Target: fixture.targets["omitted"]}}
	terms.Model, terms.Recipe = fixture.models["omitted"], fixture.scopes["omitted"]
	calibration := fixture.publishCalibration(store, terms, "practical-cap-"+strings.TrimPrefix(fixture.keys["omitted"], "scorecard-regressed-")[:12], fixture.pinned)
	_, after := store.Head()
	claim := testcheck.Must(runrecord.OpenRestorationClaim(fixture.ctx, store, runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: calibration,
		Arm: runrecord.ArmControl, Sequence: 3, Model: terms.Model, Recipe: terms.Recipe, Commit: terms.Control, After: after}))(t)
	testcheck.NoError(t, store.Close())

	controls, histories, output, err := fixture.check(metric.Load)
	if !strings.Contains(output, "open restoration claim "+claim.ID.String()+": trial 3 (control arm) of "+calibration.String()) ||
		!strings.Contains(output, "-restoration-controls run -keys "+fixture.keys["omitted"]) {
		t.Errorf("-check-restoration-controls load-time said (%v):\n%s\nwant the open claim of the omitted key's calibration said, with the run that clears it", err, output)
	}
	want := map[string]string{"held": "held by its history: ", "restored": "restored: ", "blocked": "blocked: ", "omitted": "omitted: ", "unmeasured": "unmeasured: ",
		"lost": "regressed: ", "short": "inconclusive: "}
	if !slices.Equal(slices.Sorted(maps.Keys(controls)), slices.Sorted(maps.Keys(want))) {
		t.Fatalf("-check-restoration-controls load-time listed %v (%v):\n%s\nwant each load timing once, and no whole output", slices.Sorted(maps.Keys(controls)), err, output)
	}
	for name, prefix := range want {
		if !strings.HasPrefix(controls[name], prefix) {
			t.Errorf("the %s load's control says %q; want %q", name, controls[name], prefix)
		}
	}
	if histories["held"] != "it holds its cell back at its target" || !strings.Contains(histories["restored"], "timed its load from a state its attempts did not record") {
		t.Errorf("the histories read %q and %q; want the held load's history holding it and the restored load's saying its start was never recorded, beside its control",
			histories["held"], histories["restored"])
	}
	failing := []string{"omitted", "unmeasured", "lost", "short"}
	if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("%d of 7 keys are not accounted for", len(failing))) ||
		slices.ContainsFunc(failing, func(name string) bool { return !strings.Contains(err.Error(), fixture.keys[name]) }) ||
		slices.ContainsFunc([]string{"held", "restored", "blocked"}, func(name string) bool { return strings.Contains(err.Error(), fixture.keys[name]) }) {
		t.Errorf("the check ends %v; want it to fail naming exactly %v", err, failing)
	}
	if !strings.Contains(output, "the accounting grants no restoration and no cycle credit") {
		t.Errorf("the check says %q; want it to say its accounting grants nothing", output)
	}
	if _, _, again, _ := fixture.check(metric.Load); again != output {
		t.Errorf("a second check says\n%s\nwant what the first said, the check writing nothing:\n%s", again, output)
	}

	controls, _, output, err = fixture.check(metric.FirstOutput)
	if err != nil || len(controls) != 1 || !strings.HasPrefix(controls["output"], "restored: ") {
		t.Errorf("-check-restoration-controls first-output listed %v (%v):\n%s\nwant the whole output alone, restored", controls, err, output)
	}

	t.Run("replacement no longer calibrated", func(t *testing.T) {
		terms := fixture.protocols["restored"]
		key := fixture.keys["restored"]
		terms.Comparisons = []runrecord.RestorationComparison{{Key: key, Reading: runrecord.ReadingLoad, Target: fixture.targets["restored"]}}
		terms.Trials = rounds
		machine := testcheck.Must(controlMachine())(t)
		for _, check := range []struct {
			offset int64
			host   string
			stands bool
		}{{-3, machine, true}, {-2, "a previous machine", false}, {-1, machine, true}, {1, machine, false}} {
			terms.FrozenUnixNS = fixture.protocols["restored"].FrozenUnixNS + check.offset
			terms.Machine = check.host
			store := testcheck.Must(overgodb.Open(fixture.roots.Store))(t)
			calibration := fixture.publishCalibration(store, terms, capID, answered)
			testcheck.NoError(t, store.Close())
			controls, _, output, err := fixture.check(metric.Load)
			if check.stands {
				if !strings.HasPrefix(controls["restored"], "restored: ") {
					t.Errorf("a current calibration invalidated a later comparison: %v\n%s", err, output)
				}
				continue
			}
			if err == nil || !strings.Contains(err.Error(), key) || !strings.HasPrefix(controls["restored"], "unmeasured: ") ||
				!strings.Contains(controls["restored"], calibration.String()) {
				t.Errorf("comparison with calibration offset %d still counted or left unexplained: %v\n%s", check.offset, err, output)
			}
		}
	})

	// SQA-854: a decline's -gap judges the rows the store reads now, whatever its newest publication held. The store's
	// forecast first output, after five lower readings, files a decline; a newer publication reads the cell back at its
	// target, so its history holds the key; the store still reads the cell where the decline found it, so the gap is
	// open. Its replacements had been decided for the newest publication, and its held key read the gap closed.
	t.Run("a key the newest publication held that the store reads regressed", func(t *testing.T) {
		roots := scorecardFixture(t)
		var said bytes.Buffer
		testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish"}, &said))
		directory := scorecard.Directory(roots.Store)
		measured := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t).Records()
		at := slices.IndexFunc(measured[0].Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
		if len(measured) != 1 || at < 0 || !measured[0].Rows[at].Cells[metric.FirstOutput].Measured() {
			t.Fatalf("the store's scorecard has no measured forecast first output: %+v", measured)
		}
		now := measured[0].Rows[at].Cells[metric.FirstOutput].Value
		published, _ := measured[0].Published()
		// reading publishes the store's record at when, its forecast first output reading value.
		reading := func(value float64, when time.Time) {
			read := measured[0]
			read.Rows = slices.Clone(read.Rows)
			read.Rows[at].Cells = maps.Clone(read.Rows[at].Cells)
			cell := read.Rows[at].Cells[metric.FirstOutput]
			cell.Value = value
			read.Rows[at].Cells[metric.FirstOutput] = cell
			testcheck.Must(scorecard.Publish(directory, when, read))(t)
		}
		readings := []float64{10, 10.4, 10.1, 10.6, 10.2}
		for index, value := range readings {
			reading(value, published.Add(-time.Duration(len(readings)-index)*time.Hour))
		}
		history := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t)
		filing, _ := history.Newest()
		gaps := slices.DeleteFunc(filing.Gaps(scorecard.Reference(history)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
		if len(gaps) != 1 || gaps[0].Target >= now {
			t.Fatalf("the publication's declines = %+v, want the forecast first output's, to be restored below %g ms", gaps, now)
		}
		decline := gaps[0]
		reading(decline.Target, published.Add(time.Hour))
		said.Reset()
		err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-gap", decline.Key, "-target", strconv.FormatFloat(decline.Target, 'g', -1, 64)}, &said)
		if err == nil || !strings.Contains(err.Error(), decline.Key+" is open") {
			t.Errorf("-gap of the decline its newest publication held, the store reading %g ms against its target %g, = (%v, %q); want it open", now, decline.Target, err,
				said.String())
		}
	})
}

// TestAControlRebuildsTheCommitItsTargetWasReadFrom holds a restoration control to the code that set its target: the
// commit of the attempt whose reading is the target's value, never the newest that the target's reference read. A load
// read 100 ms at an old commit and then near 101 to 104 ms at a new one has its reference's level, the lowest median of
// three consecutive readings, at the old commit's 100 ms, so its control is drafted from the old commit, though the new
// one ran the newest attempt; on Un-0's picture the newest commit was already past the slowdown the target was filed
// against, and a candidate as slow as it would have read restored. A load whose value two commits' attempts read has no
// one commit that set it: no control is drafted, and why is said. A protocol frozen from another commit is no control
// of its key: the plan says to freeze it again, and the check reads the key unmeasured.
func TestAControlRebuildsTheCommitItsTargetWasReadFrom(t *testing.T) {
	t.Parallel()
	old, current, other := strings.Repeat("1", 40), strings.Repeat("2", 40), strings.Repeat("3", 40)
	fixture := newRestorationFixture(t, []restorationLoad{
		{name: "stepped", column: metric.Load, readings: []float64{100, 101, 99, 103, 102, 104, 130, 95}, commitAt: func(index int) string {
			if index == 0 {
				return old
			}
			return current
		}},
		{name: "twice", column: metric.Load, readings: []float64{100, 101, 99, 100, 102, 104, 130, 95}, commitAt: func(index int) string {
			switch index {
			case 0:
				return old
			case 3:
				return other
			}
			return current
		}},
	})
	targets := map[string]scorecard.Target{}
	for name, key := range fixture.keys {
		targets[key] = scorecard.Target{Value: fixture.targets[name]}
	}
	store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
	history := testcheck.Must(scorecard.ReadHistory(fixture.ctx, store, scorecard.Directory(fixture.roots.Store)))(t)
	drafts, unresolved, err := controlDrafts(fixture.ctx, store, testcheck.Must(history.Restorations(targets))(t), "")
	testcheck.NoError(t, store.Close())
	testcheck.NoError(t, err)
	at := slices.IndexFunc(drafts, func(draft controlDraft) bool { return slices.Contains(draft.keys(), fixture.keys["stepped"]) })
	if at < 0 || drafts[at].control != old {
		t.Fatalf("the stepped load's control is drafted as %+v (unresolved %v); want it built from %.12s, whose attempt read its target's value, not %.12s, the newest",
			drafts, unresolved, old, current)
	}
	if why := unresolved[fixture.keys["twice"]]; !strings.Contains(why, "attempts of 2 commits read its target's value 100") {
		t.Errorf("the load whose value two commits' attempts read is unresolved for %q; want no control drafted, naming both commits", why)
	}

	// A protocol frozen from another commit than the one whose attempt set the target, as the newest attempt's rule froze
	// eight, is no control of it: the plan says to freeze it again, and the check judges nothing by it.
	frozen := fixture.freeze("stepped")
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-restoration-controls", "plan", fixture.pinned}, &output))
	stale := fmt.Sprintf("its frozen protocol %s builds %.12s, not %.12s, whose attempt set its target: freeze it again", frozen.ID, frozen.Control, old)
	if !strings.Contains(output.String(), stale) {
		t.Errorf("-restoration-controls plan said:\n%s\nwant it to say %q", output.String(), stale)
	}
	controls, _, checked, _ := fixture.check(metric.Load)
	if controls["stepped"] != "unmeasured: "+stale {
		t.Errorf("-check-restoration-controls said:\n%s\nwant the stepped load unmeasured: %q", checked, stale)
	}
}

// TestAControlShortOnlyByWorkBesideItStandsForNoCommit holds the rule every reader of a control's records shares
// (standingRecords) to SQA-831: a record short only by the work measured beside its trials stands for no commit, kept
// among the rest and saying why, which -check-restoration-controls prints among what it does not count, so a clean
// restored record after it stands alone and conflicts with nothing. It is set
// aside only where every guard holds: a record beside the work that is short for any other cause, with a trial failed,
// too few trials, a trial beside no work left uncompared or missing its processor time, stands as the inconclusive
// record it is.
func TestAControlShortOnlyByWorkBesideItStandsForNoCommit(t *testing.T) {
	t.Parallel()
	candidate := strings.Repeat("c", 40)
	// beside runs trials 5, 6, 8 and 9 beside a compile, then applies also.
	beside := func(also func(*runrecord.RestorationTrial)) func(*runrecord.RestorationTrial) {
		return func(trial *runrecord.RestorationTrial) {
			if slices.Contains([]int{5, 6, 8, 9}, trial.Sequence) {
				trial.Competing = []string{"compile", "go"}
			}
			if also != nil {
				also(trial)
			}
		}
	}
	at := func(sequence int, change func(*runrecord.RestorationTrial)) func(*runrecord.RestorationTrial) {
		return func(trial *runrecord.RestorationTrial) {
			if trial.Sequence == sequence {
				change(trial)
			}
		}
	}
	for _, test := range []struct {
		name   string
		change func(*runrecord.RestorationTrial)
		trials int
		rerun  bool
		aside  bool
	}{
		{name: "short only by a compile beside four trials", change: beside(nil), trials: 10, aside: true},
		{name: "a clean restored record after it", change: beside(nil), trials: 10, rerun: true, aside: true},
		{name: "a trial failed beside the compile", change: beside(at(9, func(trial *runrecord.RestorationTrial) { trial.Failure = "exit 1: device lost" })), trials: 10},
		{name: "a trial short of the frozen ones", change: beside(nil), trials: 9},
		{name: "a trial beside no work from another start", change: beside(at(1, func(trial *runrecord.RestorationTrial) { trial.Cache.ResidentBytes = 10 })), trials: 10},
		{name: "a trial beside no work missing its processor time", change: beside(at(3, func(trial *runrecord.RestorationTrial) { trial.UserNS, trial.SystemNS = 0, 0 })), trials: 10},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			fixture := newRestorationFixture(t, []restorationLoad{{name: "load", column: metric.Load, commit: strings.Repeat("a", 40)}})
			protocol := fixture.freeze("load")
			fixture.measureWith("load", candidate, 100, time.Now(), test.trials, test.change)
			if test.rerun {
				fixture.measure("load", candidate, 100, time.Now().Add(time.Minute), 2*protocol.Trials)
			}
			store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
			defer func() { testcheck.NoError(t, store.Close()) }()
			standing, others, err := standingRecords(fixture.ctx, store, nil, protocol, candidate)
			testcheck.NoError(t, err)
			said := func(records []judgedRecord) []string {
				var outcomes []string
				for _, one := range records {
					outcomes = append(outcomes, fmt.Sprintf("%s (%s)", one.verdict.Outcome, one.why))
				}
				return outcomes
			}
			switch {
			case test.aside && !test.rerun && (len(standing) != 0 || len(others) != 1 || !strings.Contains(others[0].why, "short only by the work measured beside it") ||
				!strings.Contains(others[0].why, "trial 5 beside compile, go")):
				t.Fatalf("the records standing read %q and the rest %q; want none standing, the contended one kept beside them, saying the work beside its trials alone kept it short", said(standing), said(others))
			case test.aside && !test.rerun:
				if _, _, checked, _ := fixture.check(metric.Load); !strings.Contains(checked, "not counted: record "+others[0].verdict.Record.String()+", inconclusive: short only by the work measured beside it") {
					t.Errorf("the check says %q; want the contended record not counted, saying the work beside its trials alone kept it short", checked)
				}
			case test.aside && test.rerun && (len(standing) != 1 || standing[0].verdict.Outcome != scorecard.ControlRestored || standingConflict(standing) != "" || len(others) != 1 ||
				others[0].verdict.Outcome != scorecard.ControlInconclusive):
				t.Fatalf("the records standing read %q and the rest %q; want the restored one standing alone, in conflict with nothing, the contended one kept beside it", said(standing), said(others))
			case !test.aside && (len(standing) != 1 || standing[0].verdict.Outcome != scorecard.ControlInconclusive || len(others) != 0):
				t.Fatalf("the records standing read %q and the rest %q; want the inconclusive record standing", said(standing), said(others))
			}
		})
	}
}

// TestAnAcceptedValueHoldsOnlyOnceALandingAnsweredIt holds an owner's accepted value to standing in a decline's
// target's place only once a landing on the trunk recorded the answer to the decision that asked it, filed in an earlier
// landing, and only within the value (linux-close/peak-acceptance, SQA-852). Two loads whose starts their attempts
// record, so their history verifies each target and no key is open for an unrecorded start, read 130 ms after six near
// 100 ms, a decline each, and now 128 ms and 129 ms; the owner is asked to accept 128 ms for each. While the decisions
// are open a decline's -gap and the replayed close find both keys open. Answered, the first key holds in each, its
// inventory saying the decision, the landing that recorded the answer and the reason, and the second, past the value
// accepted, stays open. A plan whose trunk holds an acceptance no landing answered is refused.
func TestAnAcceptedValueHoldsOnlyOnceALandingAnsweredIt(t *testing.T) {
	t.Parallel()
	names := []string{"accepted", "risen"}
	var loads []restorationLoad
	for index, name := range names {
		loads = append(loads, restorationLoad{name: name, column: metric.Load, start: runrecord.LoadStartDropped, commit: strings.Repeat("a", 40),
			readings: []float64{100, 101, 99, 100, 102, 100, 130, float64(128 + index)}})
	}
	fixture := newRestorationFixture(t, loads)
	reason := "the load reads the shards through one more verified pass"
	// acceptance is the replacement accepting 128 ms for name's key, by its decision once answered.
	acceptance := func(name string, answered bool) map[string]any {
		replaces := map[string]any{"key": fixture.keys[name], "pin": 128, "reason": reason}
		if answered {
			replaces["decision"] = "replace-pin-" + name
		}
		return replaces
	}
	question := func(name string) string { return "Accept 128 ms as the pin of the " + name + " load?" }
	var asked []map[string]any
	var approved []map[string]any
	answer := "the owner answers\n\n"
	for _, name := range names {
		asked = append(asked, map[string]any{"id": "replace-pin-" + name, "question": question(name), "options": []string{"accept the value as the pin", "keep the pin"},
			"recommendation": "accept the value as the pin", "asked": "2026-12-14", "owners_act": "scope-change", "blocks": []string{"row-" + name + "/do"},
			"replaces": acceptance(name, false)})
		approved = append(approved, acceptance(name, true))
		answer += "- decision replace-pin-" + name + " answered: " + question(name) + " Answer: accept the value as the pin\n"
	}
	records := testcheck.Must(scorecard.OpenHistory(fixture.ctx, fixture.roots.Store))(t).Records()
	// judged says, for each load, whether a decline's -gap of its key alone finds it open, as openGap judges it
	// (replacedRestorations, then Restored), and the replayed close's findings and inventory.
	judged := func() (open map[string]bool, findings, inventory string, err error) {
		store := testcheck.Must(overgodb.OpenReadOnly(fixture.roots.Store))(t)
		defer func() { testcheck.NoError(t, store.Close()) }()
		history := testcheck.Must(scorecard.ReadHistory(fixture.ctx, store, scorecard.Directory(fixture.roots.Store)))(t)
		newest, _ := history.Newest()
		open = map[string]bool{}
		for _, name := range names {
			targets := map[string]scorecard.Target{fixture.keys[name]: {Value: fixture.targets[name]}}
			replaced, err := replacedRestorations(fixture.ctx, fixture.repo, store, history, targets, newest.Commit, fixture.pinned)
			if err != nil {
				return nil, "", "", err
			}
			open[name] = history.WithReplacements(replaced).Restored(newest.Rows, targets) != nil
		}
		var said bytes.Buffer
		err = runArgsIn(fixture.ctx, fixture.roots, []string{"-root", fixture.repo, "-replay-campaign", records[len(records)-1].Name, records[0].Name, fixture.pinned}, &said)
		findings, inventory, _ = strings.Cut(said.String(), "\nrestoration inventory: ")
		return open, findings, inventory, err
	}
	fixture.commitPlan("the plan asks to accept the values", planMembers(t, nil, asked))
	if open, findings, _, err := judged(); err != nil || !open["accepted"] || !open["risen"] || !strings.Contains(findings, fixture.keys["accepted"]+" is open") {
		t.Fatalf("with the acceptances asked and unanswered -gap finds %v and the replay %q (%v); want both open", open, findings, err)
	}
	landing := fixture.commitPlan(answer, planMembers(t, approved, nil))
	open, findings, inventory, err := judged()
	if err != nil || open["accepted"] || !open["risen"] {
		t.Fatalf("with the acceptances answered -gap finds %v (%v); want the accepted load held and the risen one, past its value, open", open, err)
	}
	if strings.Contains(findings, fixture.keys["accepted"]+" is open") || !strings.Contains(findings, fixture.keys["risen"]+" is open") {
		t.Errorf("with the acceptances answered the replay finds %q; want the accepted load held and the risen one open", findings)
	}
	if !strings.Contains(inventory, "accepted by replace-pin-accepted at "+landing+": "+reason) || !strings.Contains(inventory, "past its accepted value") {
		t.Errorf("the inventory says %q; want the acceptance said with its decision, its landing and its reason, and the risen load past its value", inventory)
	}
	// An acceptance that names an environment is for readings under it alone: the driver changed on 2026-12-19, and a
	// value accepted for the old one says nothing of the new.
	rows := records[len(records)-1].Rows
	at := slices.IndexFunc(rows, func(row scorecard.Row) bool { return row.Cells[metric.Load].Measured() })
	for environment, holds := range map[string]bool{rows[at].Cells[metric.Load].Environment.String(): true, "evidence:sha256:" + strings.Repeat("d", 64): false} {
		named := acceptance("accepted", true)
		named["environment"] = environment
		fixture.commitPlan("the acceptance names "+environment, planMembers(t, []map[string]any{named, approved[1]}, nil))
		if open, _, _, err := judged(); err != nil || open["accepted"] == holds {
			t.Errorf("with the value accepted under %s -gap finds %v (%v); want the accepted load held %t", environment, open, err, holds)
		}
	}
	fixture.commitPlan("the plan claims an acceptance no landing answered", planMembers(t, append(approved, map[string]any{"key": fixture.keys["accepted"] + "0", "pin": 1,
		"reason": reason, "decision": "replace-pin-unasked"}), nil))
	if _, _, _, err := judged(); err == nil || !strings.Contains(err.Error(), "replace-pin-unasked") {
		t.Errorf("an acceptance no landing answered reads %v; want it refused by name", err)
	}
}

// TestArchivedControlKeepsItsApprovalTime checks the real history reader
// across a queue clear and a new campaign without inline replacements.
func TestArchivedControlKeepsItsApprovalTime(t *testing.T) {
	f := newRestorationFixture(t, []restorationLoad{{name: "held", column: metric.Load, commit: strings.Repeat("a", 40)}})
	t.Setenv(dataroot.Env, filepath.Dir(f.roots.Store))
	control := f.freeze("held")
	approved := time.Now().Add(-time.Hour).Truncate(time.Second)
	p := f.replacement("held", "approve-held", f.targets["held"], control.ID, "compare matching starts")
	head := f.commitPlanAt("approve", planMembers(t, []map[string]any{p}, nil), approved)
	d := testcheck.Must(plan.Load(filepath.Join(f.repo, plan.Path)))(t)
	d.Items = nil
	d.ClosingBaseline = &plan.ClosingBaseline{Name: "cycle.json", Commit: strings.Repeat("a", 40), Digest: strings.Repeat("b", 64)}
	d.PairedEvidence = []string{"docs/paired.json"}
	_, trailer, err := plan.FinishQueue(t.Context(), f.repo, head, d)
	testcheck.NoError(t, err)
	f.rows = nil
	f.commitPlan("clear queue\n\n"+trailer, "")
	f.commitPlan("next campaign", `"campaign":"next"`)
	archive := testcheck.Must(plan.Standing(t.Context(), f.repo, "HEAD"))(t)
	if !slices.Equal(archive.PairedEvidence, d.PairedEvidence) || !slices.Equal(archive.Replacements, d.Replacements) {
		t.Fatal("incomplete campaign archive")
	}
	changed := *d.ClosingBaseline
	changed.Digest = strings.Repeat("c", 64)
	if len(archive.Apply(plan.Plan{ClosingBaseline: &changed}).Replacements) != 0 {
		t.Fatal("accepted a replacement against a different publication")
	}
	held, _, err := approvalsOf(t.Context(), f.repo, f.pinned)
	testcheck.NoError(t, err)
	if len(held) != 1 || !held[0].Approved.Equal(approved) || held[0].Decision != "approve-held" {
		t.Fatalf("expected the original approval at %s, got %+v", approved, held)
	}
}
