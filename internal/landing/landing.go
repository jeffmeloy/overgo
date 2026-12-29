// Package landing lands one plan row through the small gate. The dirty tree
// is formatted, modernized by go fix and taken as the candidate, a Git tree
// written through a private index; the candidate is vetted and tested -- go
// test's own cache decides what runs again -- the lanes the change reaches
// run (in the host's lane turn, one landing at a time), a few rules compare
// the changed files with HEAD, the row's own check passes, and a change that
// reaches the benchmark runs the scorecard's inference slice; then that
// candidate, with the row's step removed from its plan, is committed onto
// the HEAD the landing found. The check the row is held to is the one the
// plan at that HEAD gives it, not the one the change carries. Git holds the
// record: the message says what
// the gate measured, and the slice's trailer carries it for the next landing
// to compare against. A run that may commit holds the repository's one turn
// from its start to its end, so the commits begun in a repository's worktrees
// run one at a time (holdTurn). A worktree that is not the trunk's own
// checkout is first brought up to the trunk's tip, its change merged onto
// what landed since it was written (integrate); its commit is then checked on
// that tree by the tip's terms and published onto the trunk, whose checkout
// follows. A refusal names the stage that refused it; the loop
// classes it, an antivirus quarantine as an external prerequisite, and
// records its class in the trunk's process state.
// The landing command's checks open by reading free space, and refuse to
// start below a floor (space).
package landing

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"os/signal"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/envsetting"
	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/planverify"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/repoanalysis"
	"overgo/internal/strictjson"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
	"overgo/internal/worklease"
)

// Options names the row a landing serves, its authored message, and where
// progress goes.
type Options struct {
	Repo string
	Ref  string
	// From names a ref whose change the landing takes in place of the checkout's: a revision the repository resolves,
	// or <clone directory>[:<revision>] fetched from a clone. The change is landed in a worktree of its own, brought up
	// to the trunk and published onto it, and the checkout's own edits stay as they are (enterFrom).
	From    string
	Message []byte
	Log     io.Writer
	// Preflight runs only the stages that are cheap, over the same candidate
	// and with the same refusals, and commits nothing: what the long stages
	// would refuse for a reason the cheap ones know is found in seconds.
	Preflight bool
	// Quiet names the quiet machine a landing that keeps a stage holds its side of, waiting for the timed measurement
	// in progress, from once its scope and kept stages are read to its end; a landing that keeps none, a change to the
	// plan and the review's files alone that no step's check judges, starts no build, test or verifier and takes no
	// side. The landing command names the host's (quietmachine.Current); a fixture names none, so a test of the gate
	// never waits for a cycle's cell, or a machine of its own.
	Quiet string
	// Free reads the bytes free on the volume that holds a directory. With it
	// the checks open with the stage space, which refuses a run below the
	// floor. The landing command gives VolumeFree; a fixture gives none, so a
	// test of the gate is held to no floor of the machine it runs on.
	Free func(directory string) (uint64, error)
	// Dispatch holds the landing to what dispatch would give the role it names, under the plan the change carries: a
	// recorded stop, a step that waits on a prerequisite or a decision and another lane's row are refused
	// (plan.AdmitLanding). The landing command sets it from its environment; a fixture that tests something else leaves
	// it off.
	Dispatch *plan.DispatchRequest
	// HoldScope confines scope changes to the lead's explicit plan landing in the trunk checkout.
	HoldScope bool
}

type landing struct {
	Options
	// head is the commit the landing found and publishes onto; merging are
	// the heads a merge in progress joins to it.
	head    string
	merging []string
	// scratch holds the private index and temporary files the landing writes.
	scratch string
	// roots are the main checkout's resolved absolute data-root bindings passed to nested worktree subprocesses.
	roots   []string
	entries []repoanalysis.DirtyPath
	paths   []string
	// written are the paths the change itself wrote, before the format and fix stages rewrote any (undo).
	written []string
	// scope is what the commit may hold (commitScope), nil for the whole tree; scoped says it was read, left the changed
	// paths it leaves out, and leftNamed that they were named (nameLeft); widened are the paths a worktree's change wrote
	// beyond its steps' lists, which the first step's list widens by (widen).
	scope             []string
	left              []string
	widened           []string
	scoped, leftNamed bool
	// derived holds the bytes each generator derived in the candidate worktree (derive), staged directly into the
	// candidate without writing into the live checkout before commit (SQA-563).
	derived       map[string][]byte
	refreshDesign bool
	measured      []string
	shapeCounts   []string
	// details say what a stage measured beyond its time: the packages the
	// test stage ran rather than replayed, what the scorecard slice found.
	details map[string]string
	// trailers are the scorecard slices' commit trailers, one per slice
	// that measured or failed.
	trailers []string
	// passed are the tests the stages passed (plan.PassedTest), by the build tags of the run that passed them, which say
	// what each is held to of the data (plan.DataHeld), kept once the change lands.
	passed   map[string][]string
	verified map[string]plan.TestResult
	// reaches are what each lane test the stages passed executed (laneTestRuns), recorded once the change lands.
	reaches map[string]plan.ExecutedReach
	reachMu sync.Mutex
	// identity is the identity of the files the stage root tracks, read once a landing (treeIdentity).
	identity func() (string, error)
	// sliceMeasured is the key of the scorecard slice the landing measured (sliceKey), kept once the change lands.
	sliceMeasured string
	// changedTerms are the trailers that state each row's check and count this change alters.
	changedTerms []string
	// home is the trunk's checkout, resolved once as the run starts, where every lock, record and helper worktree of
	// the landing is kept whichever worktree it runs in (SQA-792); branch is the trunk's branch, and onto is that branch
	// when this checkout is not the one that has it, and the commit publishes onto it.
	home         processlock.Trunk
	branch, onto string
	// moved says what the trunk's plan changed of the rows' terms between
	// the commit the change was written on and the tip it was brought up to.
	moved string
	// card gives back the reservation for a verifier and its undo run (holdCard).
	card func() error
	// candidate is the tree the checks validate and the commit publishes.
	candidate string
	// first is the tree the landing first captured, the source of its commit, and wrote the paths the gate's own
	// stages wrote into the checkout since (gofmt, go fix, a rename's citations, a lowered ceiling), which a later
	// capture takes onto it; later are the paths anything else changed since, left in the checkout for their own step
	// (landing-snapshot, SQA-494: every capture had taken the checkout afresh, so an edit written for the next step
	// entered this landing's commit, checked by fewer stages than the rest).
	// firstOn is the commit the first capture was staged onto: where the landing builds on another, it captures afresh.
	first, firstOn string
	wrote          map[string]bool
	later          []string
	laterNamed     bool
	// turn gives back the repository's commit turn while the run holds it (holdTurn); the card's wait gives it up and
	// takes it again (holdCard).
	turn func() error
	// tree is the worktree of its own the candidate is checked out in, where the generators derive from it and every
	// stage after format and fix reads it (checkOut); treeHolds is the candidate it holds, and treeHeld gives the
	// worktree back for the next landing.
	tree      string
	treeHolds string
	treeHeld  func() error
	// planned is the plan the candidate holds and advanced is it with the
	// landed steps removed. verifiers are the landed steps' checks as the
	// carried plan states them (SQA-624).
	planned          []byte
	advanced         plan.Plan
	results          map[string]string
	trialRetirements []plan.Retirement
	checkOnly        bool
	verifiers        []string
	// checkFiles are the files the steps a check judges list, by the check: the undo run restores the production the
	// change wrote among them for that check alone (undo-every-check/per-step). A check one of whose steps lists no
	// files is held to every file the change wrote, as that step's landing takes every changed path; it maps to nil.
	checkFiles map[string][]string
	// spent is where the run's time went, for the trunk's record.
	spent spent
	// cpuAt is the processor time the process and its waited children had spent as the run began (spent.CPU), none
	// where it could not be read.
	cpuAt *time.Duration
	// fall reads the greatest fall of free space since the run started, nil where nothing reads free space.
	fall func() uint64
	// passedWalls is the wall each check took with the change, which bounds its undo run (undo).
	passedWalls map[string]time.Duration
	// composed is the message the landing wrote for the change (compose), before what the gate measured; undone is
	// what the change's checks did with its production Go restored (undo).
	composed string
	undone   []string
	// unevidenced are the checks that did not build with the change's production Go restored, so no assertion of
	// theirs is shown to catch the change's absence (undo).
	unevidenced []string
	// resolveOnce and resolution are the lanes the change reaches, resolved once for every stage that asks (resolveLanes),
	// and censusOnce and documents the candidate's document census, taken once for every discovery of it (SQA-674).
	resolveOnce sync.Once
	resolution  struct {
		resolved []resolvedLane
		skipped  []string
		err      error
		// stood are the kept results the one rule found still holding in the candidate, and judged the candidate's tree
		// where the folder judged held exactly it (judgedTree), which the landed commit keeps as their evidence
		// (keepStood).
		stood  map[string]plan.TestResult
		judged string
	}
	censusOnce sync.Once
	documents  census
}

// PlanOnlyRef names a landing that changes only docs/plan.json and docs/sqa_findings.json without naming a step.
const PlanOnlyRef = "plan"

// IsPlanOnlyRef reports whether reference selects a plan-and-register-only landing with no named step.
func IsPlanOnlyRef(reference string) bool {
	trimmed := strings.TrimSpace(reference)
	return trimmed == "" || trimmed == PlanOnlyRef
}

// Run lands the row and returns the commit. Every check runs over the
// candidate; the first that fails refuses the landing and nothing is
// committed.
func Run(ctx context.Context, options Options) (landed string, err error) {
	// The gate's checks run in a candidate's checkout, which is thrown away: none records a pin there, whatever the
	// session that started the landing set.
	if err := clioptions.ChecksRecordNothing(); err != nil {
		return "", err
	}
	if _, err := rows(options.Ref); err != nil {
		return "", err
	}
	root, err := filepath.Abs(options.Repo)
	if err != nil {
		return "", err
	}
	options.Repo = root
	if err := creditsNoCoAuthor(options.Message); err != nil {
		return "", err
	}
	// The trunk's checkout keeps what the run records and holds, a preflight's and a linked worktree's among them; it is
	// read whatever ended the run, as the record of how the run ended is kept after the signal that ended it.
	home, err := processlock.TrunkOf(context.WithoutCancel(ctx), root)
	if err != nil {
		return "", err
	}
	// The lead owns the trunk checkout in both interactive and unattended runs.
	// A code landing, implicit plan reference or imported change cannot widen scope.
	if options.HoldScope && options.Ref == PlanOnlyRef && options.Dispatch != nil && options.From == "" && root == home.Checkout() {
		if _, err := plan.ExecutionMode(options.Dispatch.Mode); err != nil {
			return "", err
		}
		options.HoldScope = false
	}
	if IsPlanOnlyRef(options.Ref) {
		options.Ref = PlanOnlyRef
	}
	// The trees a landing makes fresh build trimmed, so they share the cache (gate-trimpath/do).
	if err := TrimBuilds(); err != nil {
		return "", err
	}
	// The landing holds the gate's folder for its run, its scratch kept there between stages, when it starts nothing
	// that names the folder (SQA-788).
	gateTemp, err := HoldGateTemp(nil)
	if err != nil {
		return "", err
	}
	defer func() { err = errors.Join(err, gateTemp.Release()) }()
	scratch, err := os.MkdirTemp(gateTemp.Dir(), "overgo-landing-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(scratch)
	l := &landing{Options: options, home: home, scratch: scratch, details: map[string]string{}}
	// The worktree the stages read the candidate in is kept for the next landing, and given back.
	defer func() {
		if l.treeHeld != nil {
			if released := l.treeHeld(); released != nil {
				fmt.Fprintf(options.Log, "land: the worktree %s the stages read is still held: %v\n", l.tree, released)
			}
		}
	}()
	ctx, stopSignals := stopOnSignals(ctx)
	defer stopSignals()
	// Where the run's time went is recorded as it starts, as each stage starts, and as it ends however it ends; a run
	// ended from outside is read from where it was last heard (settled).
	l.spent = spent{Reference: options.Ref, Started: time.Now(), Outcome: gateClass, Kind: runKind(options.Preflight), Stages: map[string]time.Duration{},
		Process: os.Getpid(), Worktree: root}
	canonical, err := pathidentity.Canonical(root)
	if err != nil {
		return "", err
	}
	l.spent.Worktree = canonical
	l.spent.Began, _ = processcontrol.ProcessStart(l.spent.Process)
	if cpu, err := processmeasure.ReadTreeCPU(); err != nil {
		fmt.Fprintf(l.Log, "land: the run's processor time is not measured: %v\n", err)
	} else {
		l.cpuAt = &cpu
	}
	l.writeSpent(ctx)
	defer func() {
		// How the run ended is recorded after the signal that ended it, if one did: a second signal ends the process
		// (processcontrol.SignalContext).
		ended := context.WithoutCancel(ctx)
		l.spent.Ended = time.Now()
		if err != nil && landed == "" {
			refusal := Classify(options.Ref, err.Error())
			if refusal.Class == gateClass && l.spent.Outcome != "" && l.spent.Outcome != outcomeLanded && l.spent.Outcome != outcomePreflight {
				refusal.Class = l.spent.Outcome
				if len(refusal.By) == 0 {
					refusal.By = []string{l.spent.Outcome}
				}
			}
			refusal.DryRun = options.Preflight
			refusal.RunStarted = l.spent.Started
			if _, recErr := RecordRefusal(ended, l.home, refusal); recErr != nil {
				fmt.Fprintf(options.Log, "land: the refusal was not recorded: %v\n", recErr)
			}
		}
		l.writeSpent(ended)
	}()
	// What the landing writes is counted from its own scratch bytes rather than
	// whole-volume free-space deltas, without overriding GOTMPDIR (which would
	// bust Go's test cache across landings) (SQA-565).
	if options.Free != nil {
		fall, stop, watched := watchWritten(scratch)
		if watched != nil {
			fmt.Fprintf(options.Log, "land: the run's written bytes are not watched: %v\n", watched)
		} else {
			l.fall = fall
			defer func() {
				if _, unwatched := stop(); unwatched != nil {
					fmt.Fprintf(options.Log, "land: the watch of the run's written bytes ended with %v\n", unwatched)
				}
			}()
		}
	}
	// A change from a ref is landed in a worktree of its own, given back as the run ends (enterFrom).
	if options.From != "" {
		release, err := l.enterFrom(ctx)
		if release != nil {
			defer func() {
				if released := release(); released != nil {
					fmt.Fprintf(options.Log, "land: the worktree of %s is still held: %v\n", options.From, released)
				}
			}()
		}
		if err != nil {
			return "", err
		}
	}
	// A run that may commit takes the repository's one turn first, and releases it once it can no longer commit.
	if !options.Preflight {
		if l.turn, err = l.holdTurn(ctx); err != nil {
			return "", err
		}
		defer func() { _ = l.releaseTurn() }()
	}
	// Under the turn the trunk stands still: a worktree that is behind it is brought up to it. A change from a ref is
	// brought up to it for a preflight too, which would otherwise read nothing of it.
	if !options.Preflight || options.From != "" {
		if err := l.integrate(ctx); err != nil {
			return "", err
		}
	}
	if err := l.hooked(ctx); err != nil {
		return "", err
	}
	if err := Authored(ctx, l.Repo); err != nil {
		return "", err
	}
	if err := l.parents(ctx); err != nil {
		return "", err
	}
	// refused adds, to a refusal, the paths the commit left out and the command that lists them (leftOut), and, to the
	// refusal of a change brought up to a trunk whose plan moved its rows' terms, what moved.
	refused := func(err error) error {
		if note := l.leftOut(); note != "" {
			err = fmt.Errorf("%w\n%s", err, note)
		}
		if l.moved == "" {
			return err
		}
		return fmt.Errorf("%w\nland: since this change was written the trunk's plan moved its terms: %s", err, l.moved)
	}
	if err := l.shipSet(ctx); err != nil {
		if landed := l.landedAs(ctx); landed != "" {
			fmt.Fprintf(options.Log, "land: %s had landed as %.12s, and nothing of it is left here to commit\n", options.Ref, landed)
			l.spent.Outcome = outcomeLanded
			return landed, nil
		}
		return "", refused(err)
	}
	// Only a device verifier reserves priority over background card work
	// during the checks. Decide from the integrated candidate (SQA-892).
	deviceCheck := l.spent.ModelVerify
	if !options.Preflight && deviceCheck {
		attempt, err := HoldAttemptTurn(options.Repo, options.Ref, options.Log)
		if err != nil {
			return "", err
		}
		defer func() { err = errors.Join(err, attempt()) }()
	}
	// A preflight runs the cheap stages, and a landing every stage.
	checks := l.checks()
	if options.Preflight {
		checks = slices.DeleteFunc(checks, func(check check) bool { return !check.cheap })
	}
	// A change to the plan alone is data the row read above has validated;
	// nothing compiles it, so only the row's verify can speak to it, and
	// the tests that read the plan run with the next code landing.
	if l.planOnly() {
		checks = slices.DeleteFunc(checks, func(check check) bool { return check.name != "verify" || len(l.verifiers) == 0 })
	}
	// The scope and the stages kept are read before the quiet machine is waited for: a landing that keeps none
	// writes a commit and nothing else beside a timed cell, and an empty or invalid change was refused above at once,
	// where both had waited out the cell (SQA-774). Every other landing takes its side before its first build, test,
	// verifier or reach probe (checkRedRetest), as before.
	if options.Quiet != "" && !options.Preflight && len(checks) != 0 {
		release, err := l.holdQuiet(ctx, options.Quiet)
		if err != nil {
			return "", err
		}
		defer func() { err = errors.Join(err, release()) }()
	}
	// Cover an early return while taking back the checkout or running a verifier.
	defer func() {
		if l.card != nil {
			err = errors.Join(err, l.card())
		}
	}()
	if err := l.checkRedRetest(ctx); err != nil {
		return "", refused(err)
	}
	if options.Preflight {
		l.reportPreflightHolders(ctx)
	}
	// Free space is read first whatever the run keeps: a preflight and a
	// change to the plan alone build too.
	if l.Free != nil {
		checks = slices.Insert(checks, 0, check{name: spaceClass, run: l.space, cheap: true})
	}
	// failures are what a dry run found in the stages it went on past (judgesAlone), and failed the first of those
	// stages, which the run is recorded as having ended in.
	var failures []error
	failed := ""
	paired := false
	for index, check := range checks {
		if paired {
			if check.name == "lanes" {
				continue
			}
			index++ // lanes already started alongside test
		}
		// A refused preflight continues its independent checks, without rebuilding the generators.
		if failed != "" && check.name == "derive" {
			continue
		}
		if readsCandidate(check.name) {
			if err := l.checkOut(ctx); err != nil {
				failures = append(failures, fmt.Errorf("%scandidate worktree: %w", stagePrefix, err))
				failed = cmp.Or(failed, gateClass)
				break
			}
		}
		// The stage is the outcome from before its card turn is taken, so a wait for the turn, and a refusal in it, is
		// the stage's own: one set after the hold recorded a 130-minute wait on 2026-11-14 under the stage before it.
		l.spent.Outcome = check.name
		l.writeSpent(ctx)
		if !options.Preflight && l.onCard(check.name) {
			if err := l.holdCard(ctx); err != nil {
				return "", refused(fmt.Errorf("%scard turn: %w", stagePrefix, err))
			}
		}
		// Each stage is said as it starts, by its count, so a reader knows how far the landing has come without a clock.
		fmt.Fprintf(options.Log, "land: stage %d of %d: %s\n", index+1, len(checks), check.name)
		if check.name == "test" && l.pairBrowser(ctx) {
			paired = true
			fmt.Fprintf(options.Log, "land: stage %d of %d: lanes (beside test)\n", index+2, len(checks))
			parts := l.parallelGate(ctx)
			for _, part := range parts {
				l.spent.Stages[part.name] = part.wall
				if part.err != nil {
					failed = cmp.Or(failed, part.name)
					failures = append(failures, fmt.Errorf("%s%s: %w", stagePrefix, part.name, part.err))
				} else {
					l.reportStage(part.name, part.wall)
				}
			}
			if failed != "" {
				break
			}
			continue
		}
		started := time.Now()
		err := check.run(ctx)
		// Only the verifier uses the device. Leave the checkout locked
		// through the host lanes and publication, but let another draw start.
		if l.card != nil {
			err = errors.Join(err, l.card())
			l.card = nil
		}
		wall := time.Since(started).Round(time.Millisecond)
		if l.spent.Stages[check.name] = wall; err != nil {
			failures = append(failures, fmt.Errorf("%s%s: %w", stagePrefix, check.name, err))
			failed = cmp.Or(failed, check.name)
			// A dry run goes on past a stage that judges the change by itself, and says every failure at its end.
			if options.Preflight && slices.Contains(judgesAlone, check.name) {
				fmt.Fprintf(options.Log, "land: %s failed; the dry run goes on to the stages after it\n", check.name)
				continue
			}
			if check.name == "rules" && !options.Preflight {
				if err := l.analysisAfterRules(ctx); err != nil {
					failures = append(failures, err)
				}
			}
			break
		}
		l.reportStage(check.name, wall)
	}
	if len(failures) != 0 {
		l.spent.Outcome = failed
		return "", refused(errors.Join(failures...))
	}
	if options.Preflight {
		l.spent.Outcome = outcomePreflight
		return "", nil
	}
	// Every stage passed: a refusal from here is the commit's.
	l.spent.Outcome = outcomeConflict
	if landed, err = l.publish(ctx, deviceCheck); landed != "" {
		l.spent.Outcome = outcomeLanded
		l.spent.Commit = landed
		l.fileLeftOut(ctx, landed)
		// The tests that passed in the stages passed at the commit the change landed as, which a claim reads
		// (single-source/claim-record).
		if kept := l.recordPasses(ctx, landed); kept != nil {
			fmt.Fprintf(options.Log, "land: the passes of %s's tests are not kept: %v\n", l.Ref, kept)
		}
		if kept := l.recordReaches(landed); kept != nil {
			fmt.Fprintf(options.Log, "land: what %s's lane tests executed is not kept: %v\n", l.Ref, kept)
		}
		if kept := l.keepStood(); kept != nil {
			fmt.Fprintf(options.Log, "land: where %s's kept passes stood is not kept: %v\n", l.Ref, kept)
		}
	}
	return landed, err
}

// publish keeps background workers from starting a test on the old
// commit between advancing the trunk and naming its successor (SQA-658).
// A host landing reserves priority for just this interval.
func (l *landing) publish(ctx context.Context, priority bool) (landed string, err error) {
	if l.planOnly() {
		return l.commit(ctx)
	}
	if !priority {
		release, err := HoldAttemptTurn(l.Repo, l.Ref, l.Log)
		if err != nil {
			return "", err
		}
		defer func() { err = errors.Join(err, release()) }()
	}
	landed, err = l.commit(ctx)
	if landed != "" {
		err = errors.Join(err, NameLanesDue(l.home, landed))
	}
	return landed, err
}

// recordPasses records, in the trunk's record, each test the stages passed as passing at landed, the commit the change
// landed as, held to the data as its run's build tags say (plan.DataHeld): a verified lane test already holds the paths it read.
// Other gate tests cannot read the data root (SQA-744). The record drops the
// tests the landed checkout no longer holds and the lanes the re-test no longer runs (RetestLaneNames, SQA-749).
func (l *landing) recordPasses(ctx context.Context, landed string) error {
	digest, ended := sync.OnceValues(plan.CurrentDataDigest), time.Now()
	each := map[string]plan.TestResult{}
	for tags, tests := range l.passed {
		reads, data, err := plan.DataHeld(tags, digest)
		if err != nil {
			return err
		}
		for _, test := range tests {
			each[test] = plan.TestResult{Commit: landed, DataDigest: data, Reads: reads, Ended: ended}
		}
	}
	for key, pass := range l.verified {
		pass.Commit = landed
		each[key] = pass
	}
	return plan.RecordEachTestResult(l.home, each, RetestLaneNames(ctx)...)
}

// keepStood keeps, on each kept result the lanes' resolution found still holding, the tree it was judged in
// (plan.KeepStood), so the next landing reads the changes since that tree alone (judgedFrom). It keeps none where the
// folder judged held no tree exactly (judgedTree). The commit the candidate lands as holds the plan's advance besides,
// which no stage judged, so the evidence names the candidate's tree and never the commit's.
func (l *landing) keepStood() error {
	return plan.KeepStood(l.home, l.resolution.stood, plan.StoodAt{Tree: l.resolution.judged, Judge: judgedBy()})
}

// judgedTree is the candidate's tree where the folder the stages read holds exactly it as the one rule reads the
// folder: no path git follows differs from the candidate's, and git follows every file of the folder that it does not
// ignore. A judgment of such a folder is a judgment of that tree; one of any other is evidence of no tree, and names
// none.
func (l *landing) judgedTree(ctx context.Context) string {
	if l.candidate == "" {
		return ""
	}
	for _, arguments := range [][]string{{"diff", "--name-only", l.candidate}, {"ls-files", "--others", "--exclude-standard"}} {
		listed, err := gitauthority.Query(ctx, l.stageRoot(), arguments...)
		if err != nil || len(bytes.TrimSpace(listed)) != 0 {
			return ""
		}
	}
	return l.candidate
}

// keepPassed keeps the tests a run built with tags passed (passed).
func (l *landing) keepPassed(tags string, tests ...string) {
	if l.passed == nil {
		l.passed = map[string][]string{}
	}
	l.passed[tags] = append(l.passed[tags], tests...)
}

// judgesAlone are the stages that each judge the change by itself: the style and growth rules, the form of the step's
// check, the check, and the repository's own rules. A dry run goes on past a failure of
// one and says every failure it found at its end, so one dry run tells all that is wrong with a change: stopping at
// the first, a change with a fault in two of them took a dry run for each, minutes apart (clone-process/dry-run-all:
// page-voice/hears-stop took three on 2026-11-28, a comment the rules wanted and then a catch the page's review
// wanted). A failure of an earlier stage, a file that does not format or code that does not build, ends the dry run
// there, since the stages after it would say only that. A commit attempt stops at its first failure. After a rules refusal it can
// still report independent repository findings on the captured tree without holding the commit turn.
var judgesAlone = []string{"rules", "form", "verify", "invariants"}

// check is one stage of the gate; cheap says the preflight runs it.
type check struct {
	name  string
	run   func(context.Context) error
	cheap bool
	// tests says the stage runs tests, whose refusal speaks for the change only where it names what failed (testStage).
	tests bool
}

// checks are the gate's stages in the order they run; a refusal names the
// stage that refused, and Classify reads the name back. The cheap ones are
// the stages that take seconds and refuse what the change itself got wrong:
// the files' form, the style and growth rules, the form of each step's check
// whatever it runs on (cheap-first/form), the step's own check, its undo evidence
// included, and the invariant tests the repository holds itself to
// (invariants). Run a host check first, and leave a device check until
// both host suites pass. The ordinary suite catches recurring source
// rule violations before building the separate whole-tree tests.
func (l *landing) checks() []check {
	early := []check{
		{name: "format", run: l.format, cheap: true}, {name: "fix", run: l.fix, cheap: true},
		{name: "rules", run: l.rules, cheap: true}, {name: "form", run: l.form, cheap: true}, {name: "vet", run: l.vet, cheap: true},
		{name: "derive", run: l.derive, cheap: true},
	}
	onCard := slices.ContainsFunc(l.verifiers, plan.OnTheCard)
	verify, invariants := check{name: "verify", run: l.verify, cheap: !onCard}, check{name: "invariants", run: l.invariants, cheap: true, tests: true}
	test, lanes := check{name: "test", run: l.test, tests: true}, check{name: "lanes", run: l.lanes, tests: true}
	if onCard {
		return slices.Concat(early, []check{test, invariants, verify, lanes})
	}
	return slices.Concat(early, []check{verify, test, invariants, lanes})
}

// onCard says a stage uses the card: a step's check that runs on it, and no other. A landing runs no lane on the card
// and no benchmark: every card package it reaches is re-tested after its commit, which every landing of code names due
// (landings-leave-the-card, the owner's answer of 2026-12-08: the card lanes held 325 of the day's 479 gate minutes,
// and a landing that reached one waited for the card behind a measurement or a re-test). A check on the card that held
// no turn took the card per context and waited out a render's clip at each: tabfm-cases/do's waited on its first
// context for a Wan clip while its trainer, run with the turn held, takes 11.5 minutes in all (check-turn/do).
func (l *landing) onCard(stage string) bool {
	return stage == "verify" && slices.ContainsFunc(l.verifiers, plan.OnTheCard)
}

// stagePrefix opens the refusal of a stage, before the stage's name.
const stagePrefix = "land: "

// The phrases of the refusals of what a landing asks for and the plan or the gate refuses, which the history puts down
// to the request (saidCauses): a message crediting a co-author, a plan losing a step it does not land, and a landing of
// the plan alone that changes nothing.
const (
	creditsCoAuthor   = "the message credits a co-author"
	removedUnlanded   = "from the plan without landing it"
	planOnlyUnchanged = "plan-only landing has no changes to"
)

// creditsNoCoAuthor refuses the lead's words when a line of them credits a co-author: a landing's message carries none.
// The landing writes the rest of the message itself (compose).
func creditsNoCoAuthor(message []byte) error {
	for line := range strings.Lines(string(message)) {
		if strings.HasPrefix(strings.ToLower(strings.TrimSpace(line)), "co-authored-by:") {
			return fmt.Errorf("land: %s; a landing's message carries none", creditsCoAuthor)
		}
	}
	return nil
}

// parents reads the commit the landing publishes onto, seeding the private
// index from it, and the heads a merge in progress joins to it: a merge
// lands as the merge.
func (l *landing) parents(ctx context.Context) error {
	head, err := gitauthority.Query(ctx, l.Repo, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	l.head = strings.TrimSpace(string(head))
	if _, err := l.staged(ctx, "read-tree", l.head); err != nil {
		return err
	}
	merge, err := gitauthority.Query(ctx, l.Repo, "rev-parse", "--path-format=absolute", "--git-path", "MERGE_HEAD")
	if err != nil {
		return err
	}
	merging, err := os.ReadFile(strings.TrimSpace(string(merge)))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	l.merging = strings.Fields(string(merging))
	return nil
}

// builtOn names the commit a change is read against: the one the landing
// found and publishes onto, which a worktree that was brought up to the trunk
// has as its HEAD, or HEAD itself for a stage run before it is read.
func (l *landing) builtOn() string { return cmp.Or(l.head, "HEAD") }

// shipSet takes the dirty tree as the candidate, then reads the paths it
// changes; a path that changes after the capture is one more path the
// checks read and the commit refuses. An untracked top-level entry HEAD does
// not hold is refused: a new root belongs in a change of its own.
func (l *landing) shipSet(ctx context.Context) error {
	var err error
	if !l.scoped {
		if l.scope, err = l.commitScope(ctx); err != nil {
			return err
		}
		l.scoped = true
	}
	if l.first != "" && l.firstOn != l.builtOn() {
		l.first, l.wrote = "", nil
	}
	recapture := l.first != ""
	if l.candidate, err = l.capture(ctx); err != nil {
		return err
	}
	// The run's inputs, the tree it checks and the commit it publishes onto, are kept with its record, so a run of the
	// same row after a refusal reads as changed or not (History.retry).
	l.spent.Tree, l.spent.Base = l.candidate, l.head
	if !recapture {
		l.first, l.firstOn = l.candidate, l.builtOn()
	}
	changed, err := dirtyTree(ctx, l.Repo)
	if err != nil {
		return err
	}
	generated, err := l.generated()
	if err != nil {
		return err
	}
	entries, left := l.held(changed, generated)
	if recapture {
		entries = l.sinceFirst(entries)
	}
	l.nameLeft(left, generated)
	l.paths = nil
	for _, entry := range entries {
		l.paths = append(l.paths, entry.Path)
		if entry.OriginalPath != "" {
			l.paths = append(l.paths, entry.OriginalPath)
		}
	}
	for _, name := range slices.Sorted(maps.Keys(l.derived)) {
		if !slices.Contains(l.paths, name) {
			l.paths = append(l.paths, name)
			entries = append(entries, repoanalysis.DirtyPath{Path: name, IndexStatus: "M"})
		}
	}
	// The first reading is what the change wrote, before the format and fix stages rewrite anything (undo).
	if l.written == nil {
		l.written = l.paths
	}
	if err := l.row(ctx); err != nil {
		return err
	}
	tracked, err := gitauthority.Query(ctx, l.Repo, "ls-tree", "--name-only", l.builtOn())
	if err != nil {
		return err
	}
	tops := strings.Split(strings.TrimSpace(string(tracked)), "\n")
	for _, entry := range entries {
		top, _, _ := strings.Cut(entry.Path, "/")
		if entry.IndexStatus == "?" && !slices.Contains(tops, top) {
			return fmt.Errorf("land: the dirty tree adds the untracked top-level entry %q; track it in its own change or remove it", top)
		}
	}
	l.entries = entries
	return nil
}

// findingsRegister is the independent review register included in a landing.
const findingsRegister = plan.FindingsRegister

// reviewProcess is the document the reviewer reviews by, which the reviewer edits as the register and the lead commits
// with the next landing, as it does the register: no step lists it (owner, 2026-12-07).
const reviewProcess = "docs/sqa.md"

// reviewerFiles are the files every landing commits where they changed, whatever its step lists: the plan, the findings
// register and the review process.
var reviewerFiles = []string{plan.Path, findingsRegister, reviewProcess}

// planOnly reports a change to the plan alone, or to the plan and the files a review left uncommitted.
func (l *landing) planOnly() bool {
	return onlyReviewerFiles(l.paths)
}

func onlyReviewerFiles(paths []string) bool {
	return !slices.ContainsFunc(paths, func(changed string) bool { return !slices.Contains(reviewerFiles, changed) })
}

// PlanOnlyCommit reports whether a landing changed only reviewer files
// relative to its first parent, regardless of the step that named it.
func PlanOnlyCommit(ctx context.Context, root, commit string) (bool, error) {
	paths, err := gitauthority.Query(ctx, root, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "-z", "--no-renames", "-m", "--first-parent", commit, "--")
	if err != nil {
		return false, err
	}
	return onlyReviewerFiles(slices.Collect(strings.FieldsFuncSeq(string(paths), func(r rune) bool { return r == 0 }))), nil
}

// capture writes the working tree, as git add -A stages it, through the
// landing's private index and returns its tree; a scoped landing stages only
// the changed paths its scope holds, so whatever else the checkout holds stays
// as it stands and outside the commit. The index the checkout's own git
// commands use is neither read nor written.
func (l *landing) capture(ctx context.Context) (string, error) {
	// The first capture stages onto the commit the landing builds on: a path the change deletes is staged as gone once.
	// A later capture stages onto the first, and takes from the checkout only what the gate's own stages wrote since
	// (landing-snapshot, SQA-494).
	base := l.builtOn()
	if l.first != "" {
		base = l.first
	}
	if _, err := l.staged(ctx, "read-tree", base); err != nil {
		return "", err
	}
	// A generator's file the checkout holds is staged only as derive wrote it (held): a scoped landing names what it
	// holds, and an open one takes the whole tree but that file.
	arguments := []string{"add", "-A"}
	changed, err := dirtyTree(ctx, l.Repo)
	if err != nil {
		return "", err
	}
	generated, err := l.generated()
	if err != nil {
		return "", err
	}
	l.widen(changed, generated)
	held, left := l.held(changed, generated)
	if l.first != "" {
		arguments = append(arguments, "--")
		for _, entry := range held {
			if l.gateWrote(entry.Path) {
				arguments = append(arguments, entry.Path)
			}
		}
	} else if l.scope != nil {
		arguments = append(arguments, "--")
		for _, entry := range held {
			arguments = append(arguments, entry.Path)
			if entry.OriginalPath != "" {
				arguments = append(arguments, entry.OriginalPath)
			}
		}
	} else if len(left) != 0 {
		arguments = append(arguments, "--", ".")
		for _, name := range left {
			arguments = append(arguments, ":(exclude)"+name)
		}
	}
	if !slices.Equal(arguments, []string{"add", "-A", "--"}) {
		if _, err := l.staged(ctx, arguments...); err != nil {
			return "", err
		}
	}
	for _, name := range slices.Sorted(maps.Keys(l.derived)) {
		stagedFile := filepath.Join(l.scratch, "derived.blob")
		if err := os.WriteFile(stagedFile, l.derived[name], clioptions.PrivateFileMode); err != nil {
			return "", err
		}
		blob, err := l.staged(ctx, "hash-object", "-w", "--path="+name, stagedFile)
		if err != nil {
			return "", err
		}
		if _, err := l.staged(ctx, "update-index", "--add", "--cacheinfo", regularFile+","+strings.TrimSpace(blob)+","+name); err != nil {
			return "", err
		}
	}
	tree, err := l.staged(ctx, "write-tree")
	return strings.TrimSpace(tree), err
}

// row reads the plan the candidate holds, which the commit publishes with the
// landed steps removed, and the checks the change is judged by from that carried
// plan (SQA-624): any retyped check or file list is recorded old and new in the
// landing commit's Changed-Check / Changed-Files trailers (termsChanged), and
// every production-growing change still proves its check through the undo run.
func (l *landing) row(ctx context.Context) error {
	data, err := gitauthority.Query(ctx, l.Repo, "cat-file", "blob", l.candidate+":"+plan.Path)
	if err != nil {
		return err
	}
	document, err := plan.Parse(data)
	if err != nil {
		return err
	}
	held, holds, err := gitauthority.Blob(ctx, l.Repo, l.head+":"+plan.Path)
	if err != nil {
		return err
	}
	// A plan the commit it builds on does not hold has no terms to change.
	var before plan.Plan
	if holds {
		if before, err = plan.Parse(held); err != nil {
			return err
		}
	}
	if err := plan.ValidateNewVerifiers(before, document.Items); err != nil {
		return err
	}
	if holds {
		l.changedTerms = termsChanged(before, l.widenedTerms(document))
		if err := l.landedAgain(ctx, before, document); err != nil {
			return err
		}
		// A merge's removed steps are the other line's landings, carried with their own trailers.
		if len(l.merging) == 0 {
			if err := preserveChecks(before, document); err != nil {
				return err
			}
			if changes := plan.ScopeChanges(before, document); l.HoldScope && len(changes) > 0 {
				return fmt.Errorf("land: the plan %s: the lead agent edits %s in the trunk checkout and runs go run ./cmd/loop -land plan", strings.Join(changes, "; "), plan.Path)
			}
			for _, row := range rowChanges(before, document) {
				retired := slices.ContainsFunc(document.Retired, func(record plan.Retirement) bool {
					return row == record.Row || strings.HasPrefix(row, record.Row+"/")
				})
				if !retired && !strings.Contains(string(l.Message), row) {
					return fmt.Errorf("land: the change removes %s %s: retire it with go run ./cmd/plan -retire -reason <why> %s", row, removedUnlanded, row)
				}
				l.changedTerms = append(l.changedTerms, retiredRowTrailer+": "+row)
			}
		}
		if err := l.awaitsLanded(ctx, before, document); err != nil {
			return err
		}
	}
	named, err := rows(l.Ref)
	if err != nil {
		return err
	}
	if l.results, err = trialResults(string(l.Message), named); err != nil {
		return err
	}
	if len(named) == 0 && len(l.paths) == 0 {
		return fmt.Errorf("land: %s %s or %s", planOnlyUnchanged, plan.Path, findingsRegister)
	}
	if l.Dispatch != nil && len(named) > 0 {
		refs := make([]plan.Ref, len(named))
		for index, row := range named {
			refs[index] = plan.Ref{Item: row.item, Step: row.step}
		}
		if err := plan.AdmitLanding(ctx, l.Repo, document, *l.Dispatch, refs); err != nil {
			return fmt.Errorf("land: %w", err)
		}
	}
	// A step is judged by the files it was widened to (widen): the undo run restores the production its change wrote
	// beyond its list too, and the message says the widened list as the plan's change.
	judged := l.widenedTerms(document)
	l.advanced, l.verifiers, l.checkFiles = document, nil, map[string][]string{}
	for _, row := range named {
		step, found := plan.ExactStep(judged, row.item, row.step)
		if !found {
			return fmt.Errorf("land: %s is not a step of the plan this change carries", row)
		}
		if _, present := plan.ExactStep(l.advanced, row.item, row.step); !present {
			return fmt.Errorf("land: %s cannot run after a failed prerequisite in this batch", row)
		}
		l.judgeBy(step)
		// A named check may run before its prerequisites. It has no trial
		// result and cannot publish a plan or satisfy a dependency.
		if l.checkOnly {
			// With only plan or review edits there is nothing to undo.
			// The check has just passed on the baseline itself.
			if step.RequiresWin && l.planOnly() {
				return fmt.Errorf("land: %s requires a win, but its check already passes on the unchanged candidate", row)
			}
			continue
		}
		if l.advanced, err = plan.Advance(l.advanced, row.item, row.step, l.results[row.String()]); err != nil {
			return fmt.Errorf("land: %s cannot leave the plan: %w", row, err)
		}
	}
	l.trialRetirements = l.advanced.Retired[len(document.Retired):]
	for _, retirement := range l.trialRetirements {
		l.changedTerms = append(l.changedTerms, retiredRowTrailer+": "+retirement.Row)
	}
	judged.Retired = l.advanced.Retired
	// The message says the retirements, so the plan the commit publishes holds them no more.
	l.spent.ModelVerify = slices.ContainsFunc(l.verifiers, plan.OnTheCard)
	l.advanced.Retired, l.advanced.Answered, l.planned = nil, nil, data
	l.composed, err = l.compose(ctx, before, judged, named)
	return err
}

// landedAgain refuses a change whose plan holds a step the trunk's plan does not, which a landing on the trunk
// already removed: its plan is from before that landing, as a landing killed between its ref's move and its plan's
// save leaves the checkout's, and publishing it would file the landed step again. A step retired is no landing, so a
// retired step filed again is held to nothing here.
func (l *landing) landedAgain(ctx context.Context, before, document plan.Plan) error {
	var added []string
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if _, held := plan.ExactStep(before, item.ID, step.ID); !held {
				added = append(added, item.ID+"/"+step.ID)
			}
		}
	}
	landed, err := landedRows(ctx, l.Repo, added, l.builtOn())
	if err != nil {
		return err
	}
	for _, row := range added {
		if commit, again := landed[row]; again {
			return fmt.Errorf("land: the change's plan holds %s, which landed as %.12s: the plan is from before that landing, as a landing killed before it saved its plan leaves it; take the trunk's plan (git checkout HEAD -- %s), make this change's own plan edits again, and file new work under a new step", row, commit, plan.Path)
		}
	}
	return nil
}

// awaitsLanded refuses a change that leaves an open step awaiting, or an open decision blocking, a step the plan does
// not hold and no Landed-Row trailer names: a misspelled reference, or one to a step retired or deleted without
// landing, which dispatch counts as done (SQA-816: planokeys-replay/select awaited the retired planokeys-pilot/capture
// and was dispatched ahead of the step that carried its work). A reference the trunk's plan already left outside it
// was proven by the landing that left it so; only those the change leaves are searched, in the history of the commits
// it builds on and merges, once per landing and never per dispatch.
func (l *landing) awaitsLanded(ctx context.Context, before, document plan.Plan) error {
	settled := plan.AbsentReferences(before)
	var unproven []string
	for _, ref := range plan.AbsentReferences(document) {
		if !slices.Contains(settled, ref) {
			unproven = append(unproven, ref.String())
		}
	}
	landed, err := landedRows(ctx, l.Repo, unproven, append([]string{l.builtOn()}, l.merging...)...)
	if err != nil {
		return err
	}
	for _, row := range unproven {
		if _, proven := landed[row]; !proven {
			return fmt.Errorf("land: the plan still awaits %s, a step removed %s or never filed: name the open step that carries its work instead, as go run ./cmd/plan -retire -into <item>/<step> does, or none where no step does", row, removedUnlanded)
		}
	}
	return nil
}

// landedRows are those of rows, each item/step, that a Landed-Row trailer of a commit reachable from revisions names,
// each with the newest commit that landed it, found by one search of the history. The search finds the trailer's text
// anywhere in a message; a row landed only where a parsed trailer names it whole, so a row whose name merely contains
// another's, or prose quoting it, is no landing.
func landedRows(ctx context.Context, repo string, rows []string, revisions ...string) (map[string]string, error) {
	landed := map[string]string{}
	if len(rows) == 0 {
		return landed, nil
	}
	arguments := []string{"log", "--fixed-strings", "--format=%H %(trailers:key=" + plan.LandedRowTrailer + ",valueonly,separator=%x1f)"}
	for _, row := range rows {
		arguments = append(arguments, "--grep="+plan.LandedRowTrailer+": "+row)
	}
	found, err := gitauthority.Query(ctx, repo, append(arguments, revisions...)...)
	if err != nil {
		return nil, err
	}
	for line := range strings.Lines(string(found)) {
		commit, values, _ := strings.Cut(strings.TrimSpace(line), " ")
		for value := range strings.SplitSeq(values, trailerSeparator) {
			if _, newer := landed[value]; !newer && slices.Contains(rows, value) {
				landed[value] = commit
			}
		}
	}
	return landed, nil
}

// trialResults reads only explicit, row-bound results. The check still
// has to pass for any attempt to be published.
func trialResults(message string, named []ref) (map[string]string, error) {
	results := map[string]string{}
	for line := range strings.Lines(message) {
		value, found := strings.CutPrefix(strings.TrimSpace(line), "Trial-Result:")
		if !found {
			continue
		}
		fields := strings.Fields(value)
		if len(fields) != 2 {
			return nil, fmt.Errorf("land: expected Trial-Result: item/step positive|negative|stop, got %q", value)
		}
		at := slices.IndexFunc(named, func(row ref) bool { return row.String() == fields[0] })
		if at < 0 || results[fields[0]] != "" {
			return nil, fmt.Errorf("land: unknown or repeated trial row %q", fields[0])
		}
		results[fields[0]] = fields[1]
	}
	return results, nil
}

// ref names one plan step a landing checks.
type ref struct{ item, step string }

// String is the step as a landing names it, item/step.
func (r ref) String() string { return r.item + "/" + r.step }

// rows reads the steps a landing names: item/step, or several of them joined by commas, which
// land together in one commit, each with its trailer, under one gate run. A step named twice, or
// a name that is not item/step, is refused.
func rows(reference string) ([]ref, error) {
	if IsPlanOnlyRef(reference) {
		return nil, nil
	}
	var named []ref
	for part := range strings.SplitSeq(reference, ",") {
		item, step, found := strings.Cut(strings.TrimSpace(part), "/")
		if !found || item == "" || step == "" || strings.Contains(step, "/") {
			return nil, fmt.Errorf("land: %q is not item/step, or item/step steps joined by commas", reference)
		}
		next := ref{item, step}
		if slices.Contains(named, next) {
			return nil, fmt.Errorf("land: %s is named twice in %q", next, reference)
		}
		named = append(named, next)
	}
	return named, nil
}

func dirtyTree(ctx context.Context, repo string) ([]repoanalysis.DirtyPath, error) {
	raw, err := gitauthority.Query(ctx, repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
	if err != nil {
		return nil, err
	}
	return repoanalysis.ParseDirtyStatus(raw)
}

// goPackages are the directories of changed Go files that still exist.
func (l *landing) goPackages() []string {
	var directories []string
	for _, name := range l.paths {
		if !strings.HasSuffix(name, ".go") || slices.Contains(strings.Split(name, "/"), "testdata") {
			continue
		}
		if _, err := os.Stat(filepath.Join(l.Repo, filepath.FromSlash(name))); errors.Is(err, fs.ErrNotExist) {
			continue
		}
		directories = append(directories, "./"+path.Dir(name))
	}
	slices.Sort(directories)
	return slices.Compact(directories)
}

func (l *landing) format(ctx context.Context) error {
	packages := l.goPackages()
	if len(packages) == 0 {
		return nil
	}
	return l.recordWrites(packages, func() error {
		_, err := l.run(ctx, nil, "go", append([]string{"fmt"}, packages...)...)
		return err
	})
}

// fix applies go fix's modernizers to the changed packages, as format
// applies gofmt: a legacy form go fix can rewrite is rewritten, not refused.
// A directory whose files this platform's build excludes, or that does not
// compile, has no package to fix; vet reports the latter. Both rewrite
// whole packages, so a file they rewrote that the change left untouched
// joins the ship set here rather than reading as a tree that moved.
func (l *landing) fix(ctx context.Context) error {
	directories := l.goPackages()
	if len(directories) != 0 {
		listed, err := l.run(ctx, nil, "go", append([]string{"list", "-e", "-tags", checkedTags, "-f", "{{if not .Error}}{{.ImportPath}}{{end}}"}, directories...)...)
		if err != nil {
			return err
		}
		if packages := strings.Fields(listed); len(packages) != 0 {
			// go fix keeps what it fixed under the names of the files it was given, in an entry whose
			// key forgets the directory once a build is trimmed. Another checkout of the same bytes
			// would then have the first checkout's files written and its own left as they were. So
			// it is never trimmed, whatever the environment asks of the others (untrimmedBuilds).
			if err := l.recordWrites(directories, func() error {
				_, err := l.run(ctx, nil, "go", append([]string{"fix", untrimmedBuilds, "-tags", checkedTags}, packages...)...)
				return err
			}); err != nil {
				return err
			}
		}
		// The test files the change wrote say what two rules would refuse (rewriteTests), as go fix is applied.
		if err := l.recordWrites(directories, l.rewriteTests); err != nil {
			return err
		}
		// A renamed test's citations follow it (followRenames), as go fix is applied.
		if err := l.followRenames(ctx); err != nil {
			return err
		}
	}
	return l.shipSet(ctx)
}

// vet reads the candidate with every tag, untrimmed, so its cgo check parses the candidate's own files (untrimmedBuilds).
func (l *landing) vet(ctx context.Context) error {
	// Overgo is built and run on Linux alone, which the host is (linux-only/windows-code-goes).
	_, err := l.runIn(ctx, l.stageRoot(), nil, "go", "vet", untrimmedBuilds, "-tags", checkedTags, "./...")
	return err
}

// test runs every package; go test's cache replays a package whose inputs did not change, and go test's default
// per-package timeout bounds hangs. No test it runs reads the real data: a test built without the cycle's tags cannot
// open the live data root (dataroot's testReach), and the tagged ones run in the cycle's lanes after the commit. The
// stage had run the tests a record named reading the real data only where the change edited their package, put the rest
// off to a lane of the re-test of their own, and kept the record from notes four helpers wrote, which missed the
// readers in nine packages (SQA-707). It runs as its stage comes, in no turn of the machine: the commit turn runs one
// landing at a time (holdTurn), build constraints keep its tests from the card and the live data, and the quiet machine
// a landing holds shared keeps them from a timed cell. It had waited for a test turn a run of the lanes held for each
// of its tests, 97.1 of the test stages' 186.8 minutes on 2026-12-09 behind single GPU model tests (no-test-turn,
// SQA-732).
func (l *landing) test(ctx context.Context) error {
	output, err := l.goTests(ctx, "test", []string{"./..."})
	if err != nil {
		return err
	}
	l.collectShapeCounts(output)
	return nil
}

const analysisPackage = "./internal/repoanalysis"

func (l *landing) analysisAfterRules(ctx context.Context) error {
	if err := l.releaseTurn(); err != nil {
		return fmt.Errorf("land: releasing the commit turn: %w", err)
	}
	if _, err := os.Stat(filepath.Join(l.stageRoot(), analysisPackage)); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	fmt.Fprintln(l.Log, "land: the checkout is free, checking repository rules on the refused candidate")
	if _, err := l.goTests(ctx, "invariants", []string{"-tags", wholeTreeTag, analysisPackage}); err != nil {
		return fmt.Errorf("%sinvariants: %w", stagePrefix, err)
	}
	return nil
}

// invariantPackages are the packages whose tests hold the repository to its
// own rules: what may be written where, which commands and documents refer to
// what, and how a landing and the plan are shaped. A preflight runs them as a
// stage of their own, a change that breaks one refused in minutes; a landing
// runs them once, in its test stage with every other package (invariants).
// internal/repoanalysis holds the rule over other suites' test files (TestSuitesRunInParallel), which had stood in
// internal/testutil, among them for it alone: met only in a landing's test stage, it refused a commit after that commit
// had waited for the machine's test turn (2026-11-25, page-baseline/load). internal/webuilane is among them for the
// rules its tests hold over the page's scripts and stylesheet.
var invariantPackages = []string{analysisPackage, "./internal/commanddoc", "./internal/landing", "./internal/plan", "./internal/webuilane"}

// invariants runs the whole-tree tests (WholeTreeRun), which the test stage's ./... does not build, in a tree that has
// the invariant packages: a tree without them, a fixture's, has no invariant to hold. A preflight, which has no test
// stage, runs the invariant packages' suites with them.
// A landing runs those suites in its test stage alone: run here too, the test stage ran them again,
// internal/landing 252 s here and 292 s there at ff47d11d6, the dispatch refusal test 47 s and 41 s at 6862d5287
// (SQA-516).
func (l *landing) invariants(ctx context.Context) error {
	// The estimate and invariant tests only read the candidate. Join before
	// publication and keep the estimate out of the tests' output stream.
	if l.Log != nil && l.home.Checkout() != "" && slices.ContainsFunc(l.paths, func(p string) bool { return strings.HasSuffix(p, ".go") }) {
		var log strings.Builder
		var work sync.WaitGroup
		work.Go(func() {
			if err := l.retestImpact(ctx, &log); err != nil {
				fmt.Fprintf(&log, "land: slow test estimate unavailable: %v\n", err)
			}
		})
		defer func() { work.Wait(); fmt.Fprint(l.Log, log.String()) }()
	}
	held := slices.DeleteFunc(slices.Clone(invariantPackages), func(pattern string) bool {
		_, err := os.Stat(filepath.Join(l.stageRoot(), filepath.FromSlash(pattern)))
		return err != nil
	})
	if len(held) == 0 {
		return nil
	}
	whole, err := WholeTreeRun(l.stageRoot())
	if err != nil {
		return err
	}
	if !l.Preflight {
		output, err := l.goTests(ctx, "invariants", whole)
		if err == nil {
			l.collectShapeCounts(output)
		}
		return err
	}
	output, err := l.goTests(ctx, "invariants", held, whole)
	if err != nil {
		return err
	}
	l.collectShapeCounts(output)
	return nil
}

// collectShapeCounts extracts whole-tree code-shape count lines logged by
// invariant suites (testevidence.ShapeCountPrefix) for inclusion in the
// landing's commit message without rewriting any file in the checkout.
func (l *landing) collectShapeCounts(output string) {
	for line := range strings.Lines(output) {
		var event struct{ Output string }
		_ = json.Unmarshal([]byte(line), &event)
		_, rest, found := strings.Cut(event.Output, testevidence.ShapeCountPrefix)
		if !found {
			continue
		}
		if metric := strings.TrimSpace(rest); metric != "" && !slices.Contains(l.shapeCounts, metric) {
			l.shapeCounts = append(l.shapeCounts, metric)
		}
	}
	slices.Sort(l.shapeCounts)
}

// testFailure is a failed run's refusal: the tests and packages it failed, from go test's -json output or from the line
// a lane printed for them, else err (refusedBy).
func testFailure(output string, err error) error {
	summary, unread := testevidence.FailureSummary(output)
	if unread != nil {
		return errors.Join(err, fmt.Errorf("its go test events are unread: %w", unread))
	}
	if summary != "" {
		return errors.New(testevidence.FailedTests + summary)
	}
	if _, failures, found := strings.Cut(output, testevidence.FailedTests); found {
		return errors.New(testevidence.FailedTests + failures)
	}
	return err
}

// Cancel at the package failure, after go test has emitted the failing
// tests and their diagnostics. A single test failure can precede cleanup.
type packageFailure struct {
	cancel context.CancelFunc
	line   []byte
}

func (f *packageFailure) Write(p []byte) (int, error) {
	size := len(p)
	for len(p) > 0 {
		part, rest, complete := bytes.Cut(p, []byte{'\n'})
		f.line = append(f.line, part...)
		if !complete {
			break
		}
		if bytes.Contains(f.line, []byte(`"fail"`)) {
			var event struct{ Action, Package, Test string }
			if err := json.Unmarshal(f.line, &event); err != nil {
				return size - len(rest), err
			}
			if event.Action == "fail" && event.Package != "" && event.Test == "" {
				f.cancel()
			}
		}
		f.line = f.line[:0]
		p = rest
	}
	return size, nil
}

// runGoTests cancels one go command as soon as a package reports failure.
func (l *landing) runGoTests(ctx context.Context, environment, arguments []string) (string, error) {
	run, cancel := context.WithCancel(ctx)
	defer cancel()
	output, err := l.runMirrored(run, &packageFailure{cancel: cancel}, l.stageRoot(), environment, "go", append([]string{"test", "-json"}, arguments...)...)
	if err != nil {
		return "", testFailure(output, err)
	}
	return output, nil
}

// goTests runs each set of arguments and reports which packages ran rather than replayed over them all.
func (l *landing) goTests(ctx context.Context, stage string, runs ...[]string) (_ string, err error) {
	gateTemp, err := HoldGateTemp(nil)
	if err != nil {
		return "", err
	}
	defer func() { err = errors.Join(err, gateTemp.Release()) }()
	environment, err := stableTestEnvironment(gateTemp, nil)
	if err != nil {
		return "", err
	}
	// Every stage that runs tests gives them the tree's identity, which a test that runs the tree's code in a child
	// process reads (SQA-692: the invariants' whole-tree runs had gone without it).
	tree, err := l.treeIdentity(ctx)
	if err != nil {
		return "", err
	}
	environment = append(environment, envsetting.TreeIdentity+"="+tree)
	var outputs strings.Builder
	for _, arguments := range runs {
		if len(arguments) == 0 {
			continue
		}
		var output string
		if stage == "test" && slices.Equal(arguments, []string{"./..."}) {
			output, err = l.hostTests(ctx, environment)
		} else {
			output, err = l.runGoTests(ctx, environment, arguments)
		}
		if err != nil {
			return "", err
		}
		outputs.WriteString(output)
		passed, err := passedTests(output)
		if err != nil {
			return "", err
		}
		l.keepPassed(verifycmd.BuildTags(arguments), passed...)
	}
	l.details[stage] = ranPackages(outputs.String())
	return outputs.String(), nil
}

// treeIdentity is the identity of what a go command loads from the stage root, by its bytes, read once a landing: the
// module's go.mod and go.sum and every file git does not ignore under a directory holding a Go file, a package's own
// with its test data and embedded files. It is the setting a test that starts go on the module's packages reads
// (envsetting.TreeIdentity), so go test's cache keys its pass on the code that child builds, tests or lists, which it
// does not otherwise see (native-go-test/in-process-commands, SQA-692: the commands' build identity missed the test
// files a child go test compiles; every tracked file after it, 451 MB of assets, fixtures and docs, ran every such
// test again on an edit to the plan).
func (l *landing) treeIdentity(ctx context.Context) (string, error) {
	if l.identity == nil {
		root := l.stageRoot()
		l.identity = sync.OnceValues(func() (string, error) {
			listed, err := gitauthority.Query(ctx, root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
			if err != nil {
				return "", err
			}
			files := slices.DeleteFunc(strings.Split(string(listed), "\x00"), func(file string) bool { return file == "" })
			packages := map[string]bool{}
			for _, file := range files {
				if strings.HasSuffix(file, ".go") {
					packages[path.Dir(file)] = true
				}
			}
			loaded := func(file string) bool {
				for directory := path.Dir(file); ; directory = path.Dir(directory) {
					if packages[directory] {
						return true
					}
					if directory == "." {
						return file == "go.mod" || file == "go.sum"
					}
				}
			}
			named := sha256.New()
			for _, file := range slices.DeleteFunc(files, func(file string) bool { return !loaded(file) }) {
				data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(file)))
				// A tracked file the change removed is absent from the tree it tests.
				if errors.Is(err, fs.ErrNotExist) {
					continue
				}
				if err != nil {
					return "", err
				}
				fmt.Fprintf(named, "%s %d\n", file, len(data))
				named.Write(data)
			}
			return hex.EncodeToString(named.Sum(nil)), nil
		})
	}
	return l.identity()
}

// stableTestEnvironment builds an environment for gate go test runs, in the held gate's folder, whose PATH and temp
// directories come from the host rather than the invoking session, so unchanged packages replay from Go's test cache
// across sessions (SQA-613), without the folder the caller's shell stood in, and without the session's lane role, worker and mode: a test that dispatches or lands in a
// fixture took them for its own, and go test kept each package's pass under their values (SQA-923). GOFLAGS is the one
// build setting it takes from the caller, whose value a run is judged by: the go command's own settings file and a
// workspace would change what is compiled unseen (SQA-1030).
func stableTestEnvironment(held GateTemp, base []string) ([]string, error) {
	if base == nil {
		base = os.Environ()
	}
	path, err := stableGatePath(base)
	if err != nil {
		return nil, err
	}
	environment := withSettings(held.Environment(worklease.WithoutSession(base)), [][2]string{{"PATH", path}, {"GOENV", "off"}, {"GOWORK", "off"}})
	// The folder the caller's shell stood in is no input of a test, and go test keys a pass on PWD wherever a test asks
	// for its folder: a landing from the trunk reran what a preflight from a linked worktree had just passed (SQA-989).
	// Nor is the caller's opting into the card or a probe the gate's: a lane that owns the card adds its own, after
	// this, and a preflight from a shell that exported one ran the host's tests under it (SQA-990).
	card, _, _ := strings.Cut(cudaTestEnvironment, "=")
	return slices.DeleteFunc(environment, func(entry string) bool {
		name, _, _ := strings.Cut(entry, "=")
		return slices.ContainsFunc([]string{"PWD", "OLDPWD", card, "OVERGO_PROBE_TEST"}, func(held string) bool { return strings.EqualFold(held, name) })
	}), nil
}

// withSettings returns base without any entry naming one of settings, in any case, followed by settings in order.
func withSettings(base []string, settings [][2]string) []string {
	kept := make([]string, 0, len(base)+len(settings))
	for _, entry := range base {
		name, _, _ := strings.Cut(entry, "=")
		if !slices.ContainsFunc(settings, func(setting [2]string) bool { return strings.EqualFold(setting[0], name) }) {
			kept = append(kept, entry)
		}
	}
	for _, setting := range settings {
		kept = append(kept, setting[0]+"="+setting[1])
	}
	return kept
}

func envLookup(env []string, key string) string {
	value := ""
	for _, entry := range env {
		if name, rest, ok := strings.Cut(entry, "="); ok && strings.EqualFold(name, key) {
			value = rest
		}
	}
	return value
}

// stableGatePath is the PATH a gate's go test runs with: the folder of go, of git, and the system's folders, each once
// and each a folder that is there. A folder this process may not read holds nothing it can start, as exec.LookPath
// passes it over; one that cannot be read otherwise is an error.
func stableGatePath(base []string) (string, error) {
	present := func(path string) (os.FileInfo, bool, error) {
		info, held, err := pathidentity.Present(path)
		if errors.Is(err, fs.ErrPermission) {
			return nil, false, nil
		}
		return info, held, err
	}
	hasTool := func(dir string, names ...string) (bool, error) {
		if dir == "" {
			return false, nil
		}
		for _, name := range names {
			info, held, err := present(filepath.Join(dir, name))
			if err != nil || held && !info.IsDir() {
				return err == nil, err
			}
		}
		return false, nil
	}
	findToolDir := func(preferred []string, names ...string) (string, error) {
		for _, dir := range slices.Concat(preferred, filepath.SplitList(envLookup(base, "PATH"))) {
			if found, err := hasTool(dir, names...); found || err != nil {
				return dir, err
			}
		}
		return "", nil
	}
	var goCandidates []string
	for _, root := range []string{envLookup(base, "GOROOT"), runtime.GOROOT()} {
		if root != "" {
			goCandidates = append(goCandidates, filepath.Join(root, "bin"))
		}
	}
	systemDirs := []string{
		"/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin", "/opt/cuda/bin",
	}
	goDir, err := findToolDir(goCandidates, "go")
	if err != nil {
		return "", err
	}
	gitDir, err := findToolDir(systemDirs, "git")
	if err != nil {
		return "", err
	}
	candidates := append([]string{goDir, gitDir}, systemDirs...)
	seen := make(map[string]bool, len(candidates))
	kept := make([]string, 0, len(candidates))
	for _, dir := range candidates {
		if dir == "" {
			continue
		}
		cleaned := filepath.Clean(dir)
		key := strings.ToLower(cleaned)
		if seen[key] {
			continue
		}
		info, held, err := present(cleaned)
		if err != nil {
			return "", err
		}
		if !held || !info.IsDir() {
			continue
		}
		seen[key] = true
		kept = append(kept, cleaned)
	}
	return strings.Join(kept, string(os.PathListSeparator)), nil
}

// passedTests names the tests go test's -json output says passed, a replayed pass among them, as their passes are
// kept (plan.PassedTest); a subtest is its parent's. A line that is no event, as go's own words beside them, names no
// test; an event that does not decode is an error.
func passedTests(output string) ([]string, error) {
	var passed []string
	for line := range strings.Lines(output) {
		if strictjson.Kind([]byte(line)) != strictjson.KindObject {
			continue
		}
		var event struct{ Action, Package, Test string }
		if err := json.Unmarshal([]byte(line), &event); err != nil {
			return nil, fmt.Errorf("go test's event %q: %w", strings.TrimSpace(line), err)
		}
		if event.Action == "pass" && event.Test != "" && !strings.Contains(event.Test, "/") {
			passed = append(passed, plan.PassedTest(event.Package, event.Test))
		}
	}
	return passed, nil
}

// measuredLine opens the line of a landing's message that says what each stage took and measured.
const measuredLine = "Measured by the gate: "

// reportedRuns is how many of the packages go test ran, and of their tests,
// the measurement names: the slowest few are where a landing's test time went.
const reportedRuns = 5

// cachedMarker ends go test's line for a package it replayed from its cache
// rather than ran.
const cachedMarker = "\t(cached)"

// ranPackages names the packages go test ran rather than replayed from its
// cache, slowest first, and the slowest of their tests, so the measured test
// time says what it was spent on and which tests took it.
func ranPackages(output string) string {
	type event struct {
		Action, Package, Test, Output string
		Elapsed                       float64
	}
	cached := map[string]bool{}
	var ran []event
	for line := range strings.Lines(output) {
		// go test writes its build's output beside its events, and a line of it is no event.
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var parsed event
		if err := json.Unmarshal([]byte(line), &parsed); err != nil {
			return "go test's events do not read: " + err.Error()
		}
		// A subtest's time is its parent's too, so it is left to its parent.
		if strings.Contains(parsed.Test, "/") {
			continue
		}
		switch {
		case parsed.Test == "" && parsed.Action == "output" && strings.Contains(parsed.Output, cachedMarker):
			cached[parsed.Package] = true
		case parsed.Action == "pass" || parsed.Action == "fail":
			ran = append(ran, parsed)
		}
	}
	slices.SortFunc(ran, func(left, right event) int { return cmp.Compare(right.Elapsed, left.Elapsed) })
	// Named by kind, a package's runs apart from its tests'; a replayed package's tests come before the line that
	// says it was replayed, so they are left out once every line is read.
	named := map[bool][]string{}
	for _, run := range ran {
		if !cached[run.Package] {
			named[run.Test == ""] = append(named[run.Test == ""], fmt.Sprintf("%s %.0fs", strings.TrimSpace(strings.TrimPrefix(run.Package, "overgo/")+" "+run.Test), run.Elapsed))
		}
	}
	packages, tests := named[true], named[false]
	return fmt.Sprintf("ran %d packages: %s; slowest tests: %s", len(packages),
		strings.Join(packages[:min(len(packages), reportedRuns)], ", "), strings.Join(tests[:min(len(tests), reportedRuns)], ", "))
}

func (l *landing) verify(ctx context.Context) error {
	// Each check runs as its step was accepted with it (SQA-378): a test of its name elsewhere earns nothing, and a moved
	// test is a check changed in the plan, recorded as one.
	for _, verifier := range l.verifiers {
		// A check passed on the change already (JudgeCheck, after plan -verify ran it) is not run again.
		if _, ran := l.passedWalls[verifier]; ran || strings.TrimSpace(verifier) == "" {
			continue
		}
		// The check shows its progress in the landing's log as it runs, as each stage does.
		started := time.Now()
		check := planverify.Verifier{Shown: l.Log}
		if _, err := executeCheck(ctx, l.stageRoot(), verifier, l.commandEnvironment(l.stageRoot(), []string{}), check, l); err != nil {
			return err
		}
		if l.passedWalls == nil {
			l.passedWalls = map[string]time.Duration{}
		}
		l.passedWalls[verifier] = time.Since(started)
	}
	return l.undo(ctx)
}

// judgeBy takes a landed step's check among the landing's, with the files its step lists.
func (l *landing) judgeBy(step plan.Step) {
	files, seen := l.checkFiles[step.Verify]
	switch {
	case seen && files == nil:
	case len(step.Files) == 0:
		l.checkFiles[step.Verify] = nil
	default:
		l.checkFiles[step.Verify] = append(files, step.Files...)
	}
	if !seen {
		l.verifiers = append(l.verifiers, step.Verify)
	}
}

// regularFile is the Git mode the advanced plan is staged with.
const regularFile = "100644"

// settled holds the commit to the candidate the checks passed, which the stages read in a worktree of its own
// (checkOut): the commit publishes it whatever the checkout holds by then, which is left as edited.
func (l *landing) settled(ctx context.Context) error {
	_, err := l.staged(ctx, "read-tree", l.candidate)
	return err
}

// commit publishes the candidate the checks passed, its plan advanced past
// the row, onto the HEAD the landing found. What the checkout holds by then
// stays out of it (settled), and HEAD moves by
// one compare-and-set, so a refusal writes nothing: the plan keeps its row
// and any edit made meanwhile. Only a landed commit advances the working
// plan (planLeft).
func (l *landing) commit(ctx context.Context) (landed string, err error) {
	lock, err := authoritylock.AcquireContext(ctx, l.Repo)
	if err != nil {
		return "", err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	if err := l.settled(ctx); err != nil {
		return "", err
	}
	if len(l.results) != 0 {
		evidence, err := plan.PublishTrial(ctx, l.home.Checkout(), l.candidate, l.results)
		if err != nil {
			return "", fmt.Errorf("land: record trial results: %w", err)
		}
		l.trailers = append(l.trailers, evidence)
	}
	if l.Ref != PlanOnlyRef {
		var evidence string
		l.advanced, evidence, err = plan.FinishQueue(ctx, l.Repo, l.head, l.advanced)
		if err != nil {
			return "", err
		}
		if evidence != "" {
			l.trailers = append(l.trailers, evidence)
		}
	}
	advanced := filepath.Join(l.scratch, "plan.json")
	if err := plan.Save(advanced, l.advanced); err != nil {
		return "", err
	}
	blob, err := l.staged(ctx, "hash-object", "-w", "--path="+plan.Path, advanced)
	if err != nil {
		return "", err
	}
	if _, err := l.staged(ctx, "update-index", "--cacheinfo", regularFile+","+strings.TrimSpace(blob)+","+plan.Path); err != nil {
		return "", err
	}
	tree, err := l.staged(ctx, "write-tree")
	if err != nil {
		return "", err
	}
	message := filepath.Join(l.scratch, "message.txt")
	if err := os.WriteFile(message, []byte(l.message()), clioptions.PrivateFileMode); err != nil {
		return "", err
	}
	arguments := []string{"commit-tree", strings.TrimSpace(tree), "-F", message, "-p", l.head}
	for _, parent := range l.merging {
		arguments = append(arguments, "-p", parent)
	}
	commit, err := l.git(ctx, arguments...)
	if err != nil {
		return "", err
	}
	landed = strings.TrimSpace(commit)
	// From a worktree that is not the trunk's own checkout the trunk moves
	// first, and only if its checkout can follow with what the lead has
	// uncommitted there kept (trunkFollows); the checkout follows next, and
	// the worktree's own HEAD moves last, so a commit stopped anywhere after
	// the trunk moved is found on it when begun again.
	// Once the trunk has moved the commit is published, and whatever fails after it is said beside the commit,
	// never in its place (SQA-697: a plan written during the landing read as a refusal of a commit on the trunk).
	var followed error
	published := ""
	if l.onto != "" {
		follow, err := l.trunkFollows(ctx, landed)
		if err != nil {
			return "", err
		}
		if _, err := l.moveRef(ctx, "-m", "land "+l.Ref, l.onto, landed, l.head); err != nil {
			return "", errors.Join(fmt.Errorf("land: publish %s onto the trunk %s at %.12s: %w", l.Ref, l.onto, l.head, err), follow(false))
		}
		published = landed
		if followed = follow(true); followed != nil {
			followed = fmt.Errorf("land: %s landed as %.12s, but the trunk's checkout %s did not follow it and holds the files of %.12s: %w", l.Ref, landed, l.home.Checkout(), l.head, followed)
		}
	}
	if _, err := l.moveRef(ctx, "-m", "land "+l.Ref, "HEAD", landed, l.head); err != nil {
		return published, errors.Join(fmt.Errorf("land: publish %s onto %.12s: %w", l.Ref, l.head, err), followed)
	}
	planPath := filepath.Join(l.Repo, filepath.FromSlash(plan.Path))
	held, err := os.ReadFile(planPath)
	if err == nil {
		var left plan.Plan
		if left, err = l.planLeft(held); err != nil {
			err = fmt.Errorf("land: %s landed as %.12s, but %s was written during the landing so that its change cannot be made to it, and is left as written; reconcile it with HEAD's: %w", l.Ref, landed, plan.Path, err)
		} else {
			err = plan.Save(planPath, left)
		}
	}
	derivedErr := l.syncDerived(ctx)
	// The checkout's index follows the commit in the commit's paths (indexFollows), and a merge it concluded ends with
	// the whole index following it.
	synced := l.indexFollows(ctx, l.Repo, landed)
	if len(l.merging) > 0 {
		_, synced = l.git(ctx, "reset", "-q")
	}
	return landed, errors.Join(err, derivedErr, followed, synced)
}

// stopOnSignals ends the landing's context on an interrupt or a stop, and keeps the process alive where what it writes
// to has gone: a stop of the loop's service ends the loop that reads the gate's output beside the gate, and the gate's
// next line to the closed pipe killed it by SIGPIPE before it wrote its end, so a landing hung 1h39m in its lanes was
// recorded as ending when its test stage did (2026-12-08). A write to the closed pipe fails instead, and the landing
// records where its time went to its end.
func stopOnSignals(ctx context.Context) (context.Context, context.CancelFunc) {
	signal.Ignore(syscall.SIGPIPE)
	return processcontrol.SignalContext(ctx)
}

// trailerSeparator joins a commit's trailers of one key on one log line (%x1f); no trailer holds it.
const trailerSeparator = "\x1f"

// message is the composed message, what the undo run found, what the gate measured, and the trailers:
// the scorecard slices, then the landed row.
func (l *landing) message() string {
	trailers := slices.Concat(l.trailers, l.changedTerms)
	named, _ := rows(l.Ref)
	for _, row := range named {
		key := plan.LandedRowTrailer
		if _, open := plan.ExactStep(l.advanced, row.item, row.step); open || slices.ContainsFunc(l.trialRetirements, func(r plan.Retirement) bool { return r.Row == row.String() }) {
			key = plan.TrialRowTrailer
		}
		trailers = append(trailers, key+": "+row.String())
	}
	composed := l.composed
	if len(l.unevidenced) > 0 {
		trailers = append(trailers, undoEvidenceTrailer+": none")
		const change = "Change:\n"
		if strings.Contains(composed, change) {
			composed = strings.Replace(composed, change, change+l.unevidencedNote()+"\n", 1)
		} else {
			composed += "\n\n" + l.unevidencedNote()
		}
	}
	// What the landing cost, beside what it measured: the gate's run. The worker attempts it had counted too were the
	// retired driver's record, which nothing has written since it went (974b962ec).
	gate := time.Since(l.spent.Started)
	costLine := fmt.Sprintf("Cost: the gate took %s.", gate.Round(time.Second))
	trailers = append(trailers, fmt.Sprintf("Gate-Wall-Seconds: %d", int64(gate.Seconds())))
	shapeSection := ""
	if len(l.shapeCounts) > 0 {
		shapeSection = "\n\nShape counts: " + strings.Join(l.shapeCounts, ", ")
	}
	return composed + l.section(undoSection, l.undone) + "\n\n" + costLine + shapeSection + "\n\n" + measuredLine + strings.Join(l.measured, ", ") +
		"\n\n" + strings.Join(trailers, "\n") + "\n"
}

func (l *landing) git(ctx context.Context, arguments ...string) (string, error) {
	return l.run(ctx, gitauthority.RepositoryEnvironment(), "git", gitauthority.WriterArguments(arguments...)...)
}

// moveRef moves a ref as a landing, which the trunk's hook admits.
func (l *landing) moveRef(ctx context.Context, arguments ...string) (string, error) {
	environment := append(gitauthority.RepositoryEnvironment(), trunkMoveEnvironment+"=1")
	return l.run(ctx, environment, "git", gitauthority.WriterArguments(append([]string{"update-ref"}, arguments...)...)...)
}

// hooked refuses a repository that carries the trunk's hook with the hook off: nothing in a checkout sets core.hooksPath, so
// a clone runs without it until its setup switches it on (HookTrunk). The refusal names go run ./cmd/loop -init.
func (l *landing) hooked(ctx context.Context) error {
	if carried, on := trunkHooked(ctx, l.Repo); carried && !on {
		return errors.New("land: the trunk's hook is off, so a raw commit could move it: go run ./cmd/loop -init switches it on")
	}
	return nil
}

// trunkHooked says whether the repository at repo carries the trunk's hook, and whether git runs it against a
// configured trunk branch. The setting is read as git reads it, a relative path from the repository's root, and holds
// the hook exactly when it names the hook's folder, however it is written, and overgo.trunk names a branch ref.
func trunkHooked(ctx context.Context, repo string) (carried, on bool) {
	folder := filepath.Join(repo, filepath.FromSlash(trunkHookDirectory))
	if _, err := os.Stat(filepath.Join(folder, trunkHook)); errors.Is(err, fs.ErrNotExist) {
		return false, false
	}
	set, _ := gitauthority.Query(ctx, repo, "config", "core.hooksPath")
	named := strings.TrimSpace(string(set))
	if !filepath.IsAbs(named) {
		named = filepath.Join(repo, named)
	}
	hooks, namedErr := os.Stat(named)
	want, wantErr := os.Stat(folder)
	if namedErr != nil || wantErr != nil || !os.SameFile(hooks, want) {
		return true, false
	}
	trunk, _ := gitauthority.Query(ctx, repo, "config", "--get", trunkBranchConfig)
	return true, strings.HasPrefix(strings.TrimSpace(string(trunk)), "refs/heads/")
}

// detectedTrunkRef resolves the repository's trunk branch ref from its main
// worktree, falling back to HEAD's symbolic ref for an unborn clone.
func detectedTrunkRef(ctx context.Context, repo string) (string, error) {
	_, branch, err := trunkOf(ctx, repo)
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(branch, "refs/heads/") {
		return branch, nil
	}
	// A detached HEAD is symbolic-ref -q's silent exit 1, no error (Matches).
	sym, err := gitauthority.Matches(ctx, repo, "symbolic-ref", "-q", "HEAD")
	if ref := strings.TrimSpace(string(sym)); err == nil && strings.HasPrefix(ref, "refs/heads/") {
		return ref, nil
	}
	return "", err
}

// HookTrunk switches the trunk's hook on in the repository at repo, configures overgo.trunk to the repository's trunk
// branch when unset, and says whether the repository carries the hook and whether this call changed its configuration.
func HookTrunk(ctx context.Context, repo string) (carried, switched bool, err error) {
	carried, on := trunkHooked(ctx, repo)
	if !carried || on {
		return carried, false, nil
	}
	setConfig := func(key, value string) error {
		var diagnostics bytes.Buffer
		receipt, err := processcontrol.Run(ctx, processcontrol.Command{
			Path: "git", Args: gitauthority.WriterArguments("config", key, value), Dir: repo,
			Env: gitauthority.RepositoryEnvironment(), Stderr: &diagnostics,
		})
		if err == nil && receipt.ExitCode != 0 {
			err = fmt.Errorf("exit %d: %s", receipt.ExitCode, strings.TrimSpace(diagnostics.String()))
		}
		return err
	}
	if err := setConfig("core.hooksPath", trunkHookDirectory); err != nil {
		return true, false, fmt.Errorf("land: switching the trunk's hook on: %w", err)
	}
	existing, err := gitauthority.Matches(ctx, repo, "config", "--get", trunkBranchConfig)
	if err != nil {
		return true, false, err
	}
	if !strings.HasPrefix(strings.TrimSpace(string(existing)), "refs/heads/") {
		ref, err := detectedTrunkRef(ctx, repo)
		if err != nil {
			return true, false, err
		}
		if ref != "" {
			if err := setConfig(trunkBranchConfig, ref); err != nil {
				return true, false, fmt.Errorf("land: recording the trunk branch %s: %w", ref, err)
			}
		}
	}
	return true, true, nil
}

// Authored refuses a repository git can author no commit in. A landing's commit is written with the name and the email
// git holds for the checkout, which a clone does not copy from the repository it came from: the clone's fourth commit
// attempt passed every stage and failed as git wrote the commit (2026-11-25). Git's own answer is asked (git var, which
// refuses what writing a commit refuses), in the environment the commit is written in, before the first stage.
func Authored(ctx context.Context, repo string) error {
	for _, identity := range []string{"GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"} {
		if _, err := gitauthority.Query(ctx, repo, "var", identity); err != nil {
			// Git's own words are left out: they carry the name and the address it guessed from the machine.
			return errors.New("land: git can author no commit in this checkout, holding no name or no email for it: give both, " +
				"git config user.name <name> and git config user.email <email>")
		}
	}
	return nil
}

// staged runs git over the landing's private index.
func (l *landing) staged(ctx context.Context, arguments ...string) (string, error) {
	return l.indexCommand(ctx, "index", arguments...)
}

func (l *landing) indexCommand(ctx context.Context, index string, arguments ...string) (string, error) {
	environment := append(gitauthority.RepositoryEnvironment(), "GIT_INDEX_FILE="+filepath.Join(l.scratch, index))
	return l.run(ctx, environment, "git", gitauthority.WriterArguments(arguments...)...)
}

// run executes one command at the repository root and returns its standard
// output; a failure carries the tail of both streams. Each stream has its
// own buffer: the two are drained concurrently.
func (l *landing) run(ctx context.Context, environment []string, name string, arguments ...string) (string, error) {
	return l.runIn(ctx, l.Repo, environment, name, arguments...)
}

// stageRoot is the directory the stages read the candidate in: the worktree it was checked out in once the checkout
// was let go (letGo), or the checkout.
func (l *landing) stageRoot() string { return cmp.Or(l.tree, l.Repo) }

// commandEnvironment is the environment a command of the landing runs in in directory: environment, or this process's,
// marked as held, so a measurement it runs does not wait for this landing, with the landing's data roots where it runs
// outside the repository.
func (l *landing) commandEnvironment(directory string, environment []string) []string {
	if environment == nil {
		environment = os.Environ()
	}
	environment = append(slices.Clone(environment), quietmachine.HeldEnvironment+"="+quietmachine.HeldShared)
	if directory != l.Repo {
		environment = append(environment, l.roots...)
	}
	return environment
}

// runIn is run in the directory named.
func (l *landing) runIn(ctx context.Context, directory string, environment []string, name string, arguments ...string) (string, error) {
	return l.runMirrored(ctx, nil, directory, environment, name, arguments...)
}

// runMirrored is runIn whose command's output is also written to mirror as it comes, where one is given.
func (l *landing) runMirrored(ctx context.Context, mirror io.Writer, directory string, environment []string, name string, arguments ...string) (string, error) {
	var output, diagnostics bytes.Buffer
	var stdout io.Writer = &output
	if mirror != nil {
		stdout = io.MultiWriter(&output, mirror)
	}
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: name, Args: arguments, Dir: directory, Env: l.commandEnvironment(directory, environment), Stdout: stdout, Stderr: &diagnostics,
	})
	if err == nil && receipt.ExitCode != 0 {
		// The reason comes first, the line the command ended on, then its exit and itself, so the refusal leads with
		// why the command failed instead of its arguments.
		said := output.String() + diagnostics.String()
		err = fmt.Errorf("%s (exit %d, %s %s)\n%s", cmp.Or(planverify.CauseLine(said), "it said nothing"), receipt.ExitCode, name, strings.Join(arguments, " "),
			clioptions.Tail(said, clioptions.DiagnosticTailBytes))
	}
	return output.String(), err
}

func (l *landing) reportStage(name string, wall time.Duration) {
	if name == "test" || name == "verify" || name == "invariants" || name == "lanes" && len(l.spent.LaneWalls) > 0 {
		l.spent.PassedStages = append(l.spent.PassedStages, name)
	}
	entry := name + " " + wall.String()
	if detail := l.details[name]; detail != "" {
		entry += " (" + detail + ")"
	}
	l.measured = append(l.measured, entry)
	// What a stage measured is said as it passes, so a preflight shows it too.
	fmt.Fprintf(l.Log, "land: %s ok %s\n", name, strings.TrimPrefix(entry, name+" "))
}
