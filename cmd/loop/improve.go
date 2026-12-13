package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
)

// improvement closes the loop each time the plan empties: the scorecard run
// measures, each cell is judged against what its earlier readings
// held, and the gaps return as rows of the plan at path
// plan. root is the checkout whose HEAD is measured and whose plan mutation
// lock is taken; store is the store a decline of a held-out quality is judged
// from, beside which the scorecards are published (scorecard.Directory).
type improvement struct {
	// ctx is the run's: a signal that ends it ends each lock the cycle waits for and each tool it runs (SQA-736).
	ctx               context.Context
	root, plan, store string
	// trunk is the trunk's checkout, whose lanes the cycle holds as a runner does (holdingTheLanes), and which keeps the
	// cycle's checkout, its lock, state and credit whichever worktree the cycle starts in (SQA-795).
	trunk processlock.Trunk
	// measure runs the stale validations the scorecard compares and publishes
	// it; fill runs the stale ones it does not compare. Each runs
	// in the cycle checkout it is given.
	measure func(checkout string, published func() error) error
	fill    func(checkout string) error
	// surface reads the packages a cycle's commands depend on; nil reads them with go list.
	surface func(ctx context.Context, root string) (map[string]bool, error)
	// watch says the loop gates its cycles on what moved: an empty plan with nothing moved since
	// the last cycle that completed starts none. The loop's world sets it; a bare improvement
	// runs a cycle whenever the plan empties, as before.
	watch bool
	// run keeps the cycle's record of itself (plan.MeasurementRun); nil keeps none.
	run *runRecorder
}

// runRecorder keeps a measurement run's record of itself in the process state of the trunk's checkout as the run
// goes, whichever worktree it starts in (SQA-795): its start, each phase's start and end, the rows it filed and its
// end; and the validate the run starts, built once for the run (validating), which goes as the run ends.
type runRecorder struct {
	trunk processlock.Trunk
	run   plan.MeasurementRun
	// fall and stopFall read and end the watch of the run's fall of free space (landing.WatchFall), nil where the
	// volume's free space cannot be read.
	fall     func() uint64
	stopFall func() (uint64, error)
	// validate is the validate the run's dry run, phases and fill start (validating).
	validate validateBuilds
}

// validating is ctx carrying the run's validate builds, so every validate the run starts under it (validateTo), the
// dry run, each phase and the fill, runs the one build; ctx itself where no run is kept.
func (r *runRecorder) validating(ctx context.Context) context.Context {
	if r == nil {
		return ctx
	}
	return context.WithValue(ctx, validateBuildsKey{}, &r.validate)
}

// begin starts the record of a run at commit, and the watch of its fall of free space, which a landing's space floor
// reads from the record.
func (r *runRecorder) begin(commit string) {
	if r == nil {
		return
	}
	start, _ := processcontrol.ProcessStart(os.Getpid())
	r.run = plan.MeasurementRun{Commit: commit, Process: os.Getpid(), ProcessStart: start, Started: time.Now()}
	r.fall, r.stopFall, _ = landing.WatchFall(r.trunk.Checkout(), landing.VolumeFree)
	r.write()
}

// phase records the phase named as begun and returns what records its end: passed where it ends with no cause, and
// otherwise the cause it ended on.
func (r *runRecorder) phase(name string) func(cause error) {
	if r == nil {
		return func(error) {}
	}
	begun := plan.MeasurementPhase{Name: name, Started: time.Now()}
	r.run.Phases = append(r.run.Phases, begun)
	at := len(r.run.Phases) - 1
	r.write()
	return func(cause error) {
		r.run.Phases[at].Ended, r.run.Phases[at].Passed = time.Now(), cause == nil
		if cause != nil {
			r.run.Phases[at].Cause = cause.Error()
		}
		r.write()
	}
}

// environment is what a phase's validate is given to record its failures in this run's record; none where no record
// is kept. A phase runs in the cycle checkout, and the record is named by its path in the trunk's checkout, which
// TrunkOf makes absolute: named relative to the main checkout, as on 2026-11-08, a phase found no record there.
func (r *runRecorder) environment() []string {
	if r == nil {
		return nil
	}
	return []string{clioptions.MeasurementRunEnvironment + "=" + processlock.MeasurementRun.Path(r.trunk)}
}

// credited records the phase named as one an interrupted run's credit stood for, with what the phase kept in that run's
// record as it ran (records).
func (r *runRecorder) credited(name string, records plan.PhaseRecords) {
	if r != nil {
		r.run.Phases = append(r.run.Phases, plan.MeasurementPhase{Name: name, Started: time.Now(), Credited: true, PhaseRecords: records})
		r.write()
	}
}

// kept is what the run's newest phase kept in its record as it ran (plan.PhaseRecords), as the recorder read it back
// when it wrote the phase's end; none where no run is kept.
func (r *runRecorder) kept() plan.PhaseRecords {
	if r == nil || len(r.run.Phases) == 0 {
		return plan.PhaseRecords{}
	}
	return r.run.Phases[len(r.run.Phases)-1].PhaseRecords
}

// filed counts the rows filed in the measurement run's record kept: the run's own where the recorder has begun one,
// and where it has not, as loop -publish-scorecard's has not, the kept run's, whose cycle the publication files for. It
// had written the count into the recorder's own record, which held no start, matched no kept record and wrote over the
// kept one with a blank one holding only the count (publish-keeps-run-record). Rows filed where no such record is kept,
// or where the kept one cannot be read, are counted in none, and that is said.
func (r *runRecorder) filed(rows int) {
	if r == nil || rows == 0 {
		return
	}
	kept, read, err := plan.ReadMeasurementRun(r.trunk)
	switch {
	case err != nil:
		fmt.Fprintf(os.Stderr, "loop: the rows filed (%d) are counted in no measurement run's record: %v\n", rows, err)
	case !read:
		fmt.Fprintf(os.Stderr, "loop: the rows filed (%d) are counted in no measurement run's record: none is kept\n", rows)
	case !r.run.Started.IsZero() && !kept.Started.Equal(r.run.Started):
		fmt.Fprintf(os.Stderr, "loop: the rows filed (%d) are counted in no measurement run's record: the one kept is a run begun %s, not this one\n", rows, kept.Started)
	default:
		kept.Filed += rows
		r.keep(kept)
	}
}

// end records the run's end and its fall of free space, and removes the validate built for it. Every run that began
// ends here, one a signal ended among them (processcontrol.SignalContext ends its context): a run that published
// nothing as its measurement returns, and one that did as its fill returns.
func (r *runRecorder) end() {
	if r != nil {
		if err := r.validate.remove(); err != nil {
			fmt.Fprintf(os.Stderr, "loop: the run's validate build is not removed: %v\n", err)
		}
		if r.stopFall != nil {
			_, _ = r.stopFall()
		}
		r.run.Ended = time.Now()
		r.write()
	}
}

// write keeps the record; a record that cannot be kept leaves the run as it is, and one that cannot be read is left as
// it is, never written over with what the run holds alone (SQA-685). A recorder that has begun no run writes none: a
// record with no start matches no kept record, and had written over the kept one (publish-keeps-run-record).
func (r *runRecorder) write() {
	if r.run.Started.IsZero() {
		fmt.Fprintln(os.Stderr, "loop: no measurement run has begun, so no record of one is written")
		return
	}
	if r.fall != nil {
		r.run.Fall = r.fall()
	}
	// What the run's phases wrote into the record as they ran is kept whole (plan.PhaseRecords): each phase's failed
	// tests, packages and cell progress. A run begun again is a record of its own.
	kept, read, err := plan.ReadMeasurementRun(r.trunk)
	if err != nil {
		fmt.Fprintf(os.Stderr, "loop: the measurement run's record is left as it is, unread and unwritten: %v\n", err)
		return
	}
	if read && kept.Started.Equal(r.run.Started) {
		for at := range min(len(kept.Phases), len(r.run.Phases)) {
			r.run.Phases[at].PhaseRecords = kept.Phases[at].PhaseRecords
		}
		// The choice the cells phase kept (plan.RecordChosen) is kept with them: rewritten without it, the publication
		// read none and fell back to the list (run-record-chosen, SQA-527).
		if kept.Chosen != nil {
			r.run.Chosen = kept.Chosen
		}
		// The rows counted in the record are kept too: filed counts them there, a publication by hand among them.
		r.run.Filed = kept.Filed
	}
	r.keep(r.run)
}

// keep writes run as the trunk's measurement run's record; a record that cannot be kept leaves it as it is, and that
// is said.
func (r *runRecorder) keep(run plan.MeasurementRun) {
	path, err := processlock.MeasurementRun.Place(r.trunk)
	if err == nil {
		err = jsonfile.Write(path, run, cycleStateMode)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "loop: the measurement run's record is not kept: %v\n", err)
	}
}

// chosen is the choice the run's cells phase kept in its record, nil where it kept none, and an error where the record
// cannot be read, whose choice the publication would otherwise read as none and fall back to the list (SQA-527, SQA-685).
func (r *runRecorder) chosen() ([]string, error) {
	if r == nil {
		return nil, nil
	}
	kept, read, err := plan.ReadMeasurementRun(r.trunk)
	if err != nil || !read || !kept.Started.Equal(r.run.Started) {
		return nil, err
	}
	return kept.Chosen, nil
}

// choose keeps in the run's record the choice a credited cells phase made in an earlier run of the key, for its
// publication to read.
func (r *runRecorder) choose(chosen []string) {
	if r == nil || chosen == nil {
		return
	}
	r.run.Chosen = chosen
	r.write()
}

// movedSince is the commit of the newest scorecard published and how many commits since it
// moved what a cycle measures.
func (w *improvement) movedSince() (last string, moved int, err error) {
	read := scorecard.SurfaceClosure
	if w.surface != nil {
		read = w.surface
	}
	closure, err := read(w.ctx, w.root)
	if err != nil {
		return "", 0, err
	}
	return scorecard.LandingsThatMovedTheSurface(w.ctx, w.root, scorecard.Directory(w.store), closure)
}

// measurementPhases is what a measurement run holds the card's turn for, which a process waiting on it reads.
const measurementPhases = "a measurement run's timed cells on the card"

// cardTurn runs work of the run under ctx holding the card's whole turn (landing.HoldLaneTurn): the timed cells and the
// background benchmarks alone take it. The dry run, the preflight and the publication run on the host, and the cycle's
// lanes take the card a test at a time (landing.ShareLaneTurn), so a landing beside the run takes turns with them; the
// whole run had held it, a landing waiting 2 h 9 min behind 13 min of host work and the untimed lanes (SQA-693).
func cardTurn(ctx context.Context) func(work func() error) error {
	return func(work func() error) error { return landing.HoldLaneTurn(ctx, measurementPhases, work) }
}

// onTheHost runs work in no turn of the card: a phase of the measurement nothing times (cardTurn).
func onTheHost(work func() error) error { return work() }

// improvementFor builds the loop's improvement world over store: this checkout's plan, the store's published
// scorecards, the scorecard run and the background validations.
func improvementFor(ctx context.Context, trunk processlock.Trunk, store string) improvement {
	run := &runRecorder{trunk: trunk}
	return improvement{
		ctx: ctx, watch: true, root: loopWorktree, trunk: trunk, plan: plan.Path, store: store, run: run,
		measure: func(checkout string, published func() error) error {
			return measureScorecard(ctx, checkout, store, published, run, trunk, validateTo, cardTurn(ctx))
		},
		fill: func(checkout string) error {
			return cardTurn(ctx)(func() error { return fillCycle(ctx, checkout, store, run, validateTo) })
		},
	}
}

// Measure runs the scorecard at root's HEAD in the cycle checkout and returns the record published at that commit and
// the reference its cells are compared with (scorecard.Reference). A cycle the run before this one left unfinished
// continues at HEAD, the cells it measured credited where their inputs are as they were (cellCredit,
// cells-resume-by-inputs): it had continued at the commit it began at, so a fix that landed since was not measured,
// and its cells were credited by that commit alone. Rows land in root while it runs: the claims it records bind the
// commit the cycle checkout holds. A failed validation returns its error beside the record; a run that published
// nothing at the commit returns none, and so does one whose records the store cannot judge, whose error it returns: an
// unjudged record is compared with nothing (SQA-764).
//
// The run holds the lanes as a close's runner does (holdingTheLanes) from before it reads HEAD: it had read HEAD and then
// waited 3 h 19 min on a runner's lanes, measuring a commit superseded while it waited (SQA-693). A signal that ends the
// run while it waits ends the wait, and nothing is measured (SQA-736).
func (w improvement) Measure() (*scorecard.Record, *scorecard.Record, error) {
	var commit string
	before := 0
	announced := false
	measured := holdingTheLanes(w.ctx, w.trunk, os.Stdout, func() error {
		head, err := gitauthority.Query(w.ctx, w.root, "rev-parse", "HEAD")
		if err != nil {
			return err
		}
		commit = strings.TrimSpace(string(head))
		w.run.begin(commit)
		before, _ = scorecard.PublishedCount(scorecard.Directory(w.store))
		return w.inCycle(commit, func(checkout string) error {
			return w.measure(checkout, func() error { announced = true; return w.file(commit) })
		})
	}, func() error { return startLanesRunner(w.ctx, w.trunk) })
	if commit == "" {
		return nil, nil, measured
	}
	// The loop holds no store: the records are read as the store judges them over one read-only open of it.
	history, err := scorecard.OpenHistory(w.ctx, w.store)
	newest, published := history.Newest()
	// The cycle answers with a record only it published: one it wrote, or the publication of its interrupted run it
	// credited, which it announces (own-record, SQA-474). The newest record at the cycle's commit had answered whoever
	// published it, so a cycle whose lane failed at a commit an earlier cycle published filed that one's gaps and ran
	// the fill, which removed its own state and credit.
	ours := announced || len(history.Records()) > before
	if err != nil || !ours || !published || newest.Commit != commit {
		// A run that published nothing, or whose record cannot be judged, ends here: no fill follows it.
		w.run.end()
		return nil, nil, errors.Join(measured, err)
	}
	return &newest, scorecard.Reference(history), measured
}

// unfinished says a run left a cycle unfinished, cut short before its decision: its state is kept beside the cycle
// checkout from its lanes on, which a cycle that reaches its decision removes (Fill), and the cycle continues, crediting
// the cells it measured where their inputs are as they were. A cycle that reached its decision with failed cells is
// finished, its credit kept for the next: it had read as unfinished and started again at once (SQA-688). A state that
// records its publication is a decided cycle's whatever stranded it: a fill cut short had left one, and it had read as
// unfinished and forced a whole cycle on work no cycle judges (SQA-738). A state that cannot be read is an error, never
// read as either (SQA-685).
func (w improvement) unfinished() (bool, error) {
	state, kept, err := keptCycleState(processlock.CycleState.Path(w.trunk))
	return kept && !state.Published, err
}

// file writes the gaps of the record published for commit as rows, as the cycle's
// proposals do, but as soon as the scorecard is published: a cycle cut short after
// its publication loses nothing it found, and the proposals after it find those
// rows held already.
func (w improvement) file(commit string) error {
	history, err := scorecard.OpenHistory(w.ctx, w.store)
	newest, published := history.Newest()
	if err != nil || !published || newest.Commit != commit {
		return err
	}
	_, err = w.Propose(newest, newest.Gaps(scorecard.Reference(history)))
	return err
}

// publishThenFile publishes the scorecard of what the store holds at head, as a run the loop started
// (plan.PublishedByTheLoopEnvironment), and files its gaps as rows once it is published (file): a scorecard published
// by hand at 948e194a4 had filed none of its five Wan reference gaps (SQA-648). A publication that fails files nothing.
func publishThenFile(head string, publish func(environment []string) error, file func(commit string) error) error {
	if err := publish([]string{plan.PublishedByTheLoopEnvironment + "=1"}); err != nil {
		return err
	}
	return file(head)
}

// gitWrite runs one git command that writes the checkout at directory, under ctx.
func gitWrite(ctx context.Context, directory string, arguments ...string) error {
	var output bytes.Buffer
	if err := runToolEnv(ctx, gitauthority.RepositoryEnvironment(), nil, &output, &output, append([]string{"git", "-C", directory}, gitauthority.WriterArguments(arguments...)...)...); err != nil {
		return fmt.Errorf("git %s: %w: %s", arguments[0], err, strings.TrimSpace(output.String()))
	}
	return nil
}

// Propose appends a row for each gap the plan does not hold, owned by the
// plan's lane and verified by the gap closing on the scorecard the store
// holds, and reports how many it added. A row that exists is never rewritten,
// so a decline's row keeps the value it was first to be restored to and the
// record it was filed from, whatever record is published after. A
// decline of a held-out quality its readings' cases do not support is
// printed and not filed (scorecard.Supported), and so is a gap the plan's
// campaign does not take (leftBecause).
func (w improvement) Propose(published scorecard.Record, gaps []scorecard.Gap) (added int, err error) {
	gaps, dropped := scorecard.Supported(w.ctx, w.store, gaps)
	for _, line := range dropped {
		fmt.Printf("loop: %s\n", line)
	}
	lock, err := authoritylock.AcquireContext(w.ctx, w.root)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	document, err := plan.Load(w.plan)
	if err != nil {
		return 0, err
	}
	for _, gap := range gaps {
		if slices.ContainsFunc(document.Items, func(item plan.Item) bool {
			return item.ID == gap.Key || slices.Contains(gap.Aliases, item.ID) || slices.ContainsFunc(item.Steps, func(step plan.Step) bool { return verifiesGap(step.Verify, gap.Key) })
		}) {
			continue
		}
		if why := leftBecause(document, gap); why != "" {
			fmt.Printf("loop: %s (%s) is not filed: %s\n", gap.Key, gap.Title, why)
			continue
		}
		verify := "go run ./cmd/validate -scorecard -gap " + gap.Key
		if gap.Restore {
			// A decline's target is bound to the record it was filed from, by its name and the SHA-256 of its bytes: that
			// filing's reference, as the history judges it, alone sets the target (scorecard.History.Restored), however the
			// row moves or leaves the plan. A record not read from its published bytes binds nothing, and files no decline.
			if published.Name == "" || published.Digest == "" {
				return added, fmt.Errorf("%s (%s) is not filed: the record %q it was found on was not read from its published bytes, so nothing binds its target", gap.Key, gap.Title, published.Name)
			}
			verify += " -target " + strconv.FormatFloat(gap.Target, 'g', -1, targetBits) + " -filed " + scorecard.Target{Record: published.Name, Digest: published.Digest}.Filing()
		}
		// A gap that opens again after its row landed is filed under its key and the scorecard it was found on: under the
		// key alone, a landing refuses the row as a landed step reopened, and nine rows the measurement at 3a7b3877d filed
		// so refused every landing after it (propose-landed-key).
		id := gap.Key
		if landed, _ := gitauthority.Query(w.ctx, w.root, "log", "-1", "--format=%h", "--fixed-strings", "--grep=Landed-Row: "+gap.Key+"/"); len(bytes.TrimSpace(landed)) > 0 {
			id = gap.Key + "-" + strings.ToLower(strings.TrimSuffix(strings.TrimPrefix(published.Name, "scorecard-"), ".json"))
		}
		document.Items = append(document.Items, plan.Item{ID: id, Title: gap.Title, Steps: []plan.Step{{
			ID: proposalStep, Title: gap.Title, Verify: verify, Files: []string{plan.Path},
			Rationale: conciseGapRationale(gap.Detail, published.Name),
		}}})
		added++
	}
	if added == 0 {
		return 0, nil
	}
	if err := plan.Save(w.plan, document); err != nil {
		return added, err
	}
	w.run.filed(added)
	return added, nil
}

// leftBecause says why the plan's campaign takes no row for gap, empty where it takes one. A gap of a kind the campaign
// does not declare it takes (plan.Plan.TakesGap) is the work of the campaign that does, filed by a publication once that
// campaign's plan is the plan: the publication of 2026-12-10 had filed twelve held-out evaluations to build and a
// training target into the cleanup campaign. An unmeasured cell is no row while a step whose check reads the whole
// scorecard is open (plan.JudgedByEveryModel), since that step's measurement measures it: the same publication had filed
// three such rows beside the baseline's own measurement step.
func leftBecause(document plan.Plan, gap scorecard.Gap) string {
	if !document.TakesGap(gap.Kind) {
		return fmt.Sprintf("a gap of kind %s is the work of the campaign that takes it, and this one takes %v", gap.Kind, document.CampaignGaps)
	}
	if gap.Kind != metric.Unmeasured {
		return ""
	}
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if plan.JudgedByEveryModel(step.Verify) {
				return fmt.Sprintf("%s/%s is open, whose measurement measures every cell", item.ID, step.ID)
			}
		}
	}
	return ""
}

// conciseGapRationale formats a proposed gap step's rationale within
// plan.MaxStepRationaleBytes, leaving full detail to the published scorecard
// that the step's verifier reads (SQA-574). It asks for no plan edit before
// work: the landing of the change widens the step's files by what it writes in
// the same commit (SQA-804).
func conciseGapRationale(detail, scorecardName string) string {
	suffix := "Scorecard " + scorecardName + "; verifier reads the stored scorecard."
	detail = strings.TrimSpace(detail)
	if detail == "" {
		return truncateUTF8(suffix, plan.MaxStepRationaleBytes)
	}
	budget := plan.MaxStepRationaleBytes - len(suffix) - 1
	if budget <= 0 {
		return truncateUTF8(suffix, plan.MaxStepRationaleBytes)
	}
	if len(detail) > budget {
		detail = truncateUTF8(detail, budget-3) + "..."
	}
	return detail + "\n" + suffix
}

func truncateUTF8(text string, limit int) string {
	if limit <= 0 {
		return ""
	}
	if len(text) <= limit {
		return text
	}
	end := 0
	for index := range text {
		if index > limit {
			break
		}
		end = index
	}
	return strings.TrimSpace(text[:end])
}

// verifiesGap says a step's check is the gap's: validate -scorecard -gap naming that key, whatever the row's id.
func verifiesGap(verify, key string) bool {
	fields := strings.Fields(verify)
	at := slices.Index(fields, "-gap")
	return at >= 0 && at+1 < len(fields) && fields[at+1] == key
}

// targetBits is the precision a decline's restoration target is written in, the float64 it is read as.
const targetBits = 64

// proposalStep is the one step a proposed row has.
const proposalStep = "do"

// Fill runs the background validations, the suites the scorecard
// does not compare, after the cycle's decision: their evidence flows
// without delaying the gaps the scorecard filed, and a failure is reported
// here and changes nothing the cycle decided. They run in the cycle
// checkout at the measured commit, as the scorecard did, so the claims they
// record bind that commit and rows land in the main checkout while they
// run.
func (w improvement) Fill(commit string, finished bool) {
	// The cycle has reached its decision, so no run continues it. One whose every cell measured leaves no credit and the
	// next measures afresh; one whose cells did not keeps the credit of those that passed, which the cycle after it reads
	// by their inputs, the failed first, once what it measures has moved (HandStartDue). Both had gone with any cycle's
	// end, so a rerun after a fix to one failing cell measured every cell again (SQA-688). The state goes before the fill,
	// which never reads it: removed after, a fill cut short left it standing (SQA-738). The credit goes after, since the
	// fill's background cells read it (fillCycle).
	if err := os.Remove(processlock.CycleState.Path(w.trunk)); err != nil && !errors.Is(err, fs.ErrNotExist) {
		fmt.Printf("loop: the decided cycle's state stands: %v\n", err)
	}
	if finished {
		defer os.Remove(processlock.CycleCredit.Path(w.trunk))
	}
	filled := w.run.phase(plan.PhaseFill)
	err := w.inCycle(commit, func(checkout string) error {
		fmt.Printf("loop: filling the background validations at %.12s in %s\n", commit, checkout)
		return w.fill(checkout)
	})
	filled(err)
	w.run.end()
	if err != nil {
		fmt.Printf("loop: the background validations failed: %v\n", err)
	}
}

// cycleLockMode keeps the cycle checkout's lock private to the checkout's owner.
const cycleLockMode = 0o600

// inCycle moves the cycle checkout to commit and runs run in it, holding
// the checkout's lock throughout: another cycle refuses rather than move
// the checkout under a run. The checkout is the detached worktree the cycle
// measures and fills in, kept in the process state of the trunk's checkout
// whichever worktree the loop runs in (processlock.Cycle), with its lock beside
// it: kept in a linked worktree's, a cycle there took a lock of its own beside
// the trunk's cycle and left a worktree nested in it (SQA-795). It is the same
// directory every cycle, so go reuses the builds and test results it keys by
// package directory. The state directory ignores everything in it and go's
// ./... skips a directory whose name starts with a dot, so neither a landing
// nor a walk of cmd and internal ever reaches it.
func (w improvement) inCycle(commit string, run func(checkout string) error) (err error) {
	locked, err := processlock.CycleLock.Place(w.trunk)
	if err != nil {
		return err
	}
	lock, err := processlock.Acquire(locked, cycleLockMode)
	if err != nil {
		return fmt.Errorf("another cycle holds the cycle checkout: %w", err)
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	checkout := processlock.Cycle.Path(w.trunk)
	if err := w.moveCycle(checkout, commit); err != nil {
		return err
	}
	return run(checkout)
}

// moveCycle checks the cycle checkout out at commit, adding the worktree on
// first use. A checkout holding changes refuses, as does one holding an
// ignored file that commit tracks: a run left them, and nothing here
// discards them. Nothing removes the checkout either, so what a run leaves
// among its ignored files stays, as it does in the main checkout. Child
// processes run there receive the main checkout's resolved absolute data roots
// through validateTo (dataroot.ResolveEnvironment), without copying local-models.json.
func (w improvement) moveCycle(checkout, commit string) error {
	if _, err := os.Lstat(filepath.Join(checkout, ".git")); errors.Is(err, fs.ErrNotExist) {
		return gitWrite(w.ctx, w.root, "worktree", "add", "--quiet", "--detach", checkout, commit)
	}
	status, err := gitauthority.Query(w.ctx, checkout, "status", "--porcelain")
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(status)) > 0 {
		return fmt.Errorf("the cycle checkout %s holds changes a run left; keep or remove them by hand:\n%s", checkout, bytes.TrimRight(status, "\n"))
	}
	return gitWrite(w.ctx, checkout, "checkout", "--quiet", "--detach", "--no-overwrite-ignore", commit)
}

// cycleState is how far the cycle for one key got, kept beside the cycle
// checkout: a run that ends before it finishes, the time limit of whoever
// started it among the causes, is continued by running the cycle again, which
// starts at the first phase not passed instead of acquiring every cell again.
// The key names what the credit is for: the commit, the store the cells and
// the scorecard go to, and the obligations the dry-run plan names, so a
// different store or an obligation that changed since (a model activated, a
// recipe replaced, a file a cell's command is given changed) starts over. Only a phase that passed is recorded, so a
// failure runs again. The lanes are recorded too: unrecorded, a retry whose cells had passed and whose publication had
// not ran them all again, 9 h 14 min in the close of 2026-11-25 (SQA-502).
type cycleState struct {
	Key       string `json:"key"`
	Lanes     bool   `json:"lanes"`
	Cells     bool   `json:"cells"`
	Published bool   `json:"published"`
	// Records is what each phase kept in the run's record as it ran (plan.PhaseRecords), which a run of the key that
	// credits the phase keeps in its own: the run begun again writes a record of its own, in which a credited cells phase
	// had stood with no progress and a credited publication with no record named (cmd/validate -check-cycle).
	Records map[string]plan.PhaseRecords `json:"records,omitempty"`
	// Chosen is the choice the cells phase kept in the run's record when it ran (plan.MeasurementRun.Chosen), which a
	// run of the key that credits the phase gives its publication; nil where it kept none.
	Chosen []string `json:"chosen"`
}

// cycleStateMode keeps the cycle's records private to the checkout's owner.
const cycleStateMode = 0o600

// cycleCreditEnvironment is the setting that has a validate run of this cycle keep and read
// the cells it acquired in the state directory beside the cycle's checkout, beside the
// cycle's state (processlock.CycleCredit), so a run cut short continues from the cell it
// stopped at.
func cycleCreditEnvironment(stateDirectory string) string {
	return clioptions.CycleCreditEnvironment + "=" + filepath.Join(stateDirectory, processlock.CycleCredit.Name())
}

// readCycleState is the state kept for key: none, for another key or when nothing is kept, and an error where what is
// kept cannot be read, which the phases would otherwise write over (SQA-685).
func readCycleState(path, key string) (cycleState, error) {
	state, kept, err := keptCycleState(path)
	if err != nil {
		return cycleState{}, err
	}
	if !kept || state.Key != key {
		return cycleState{Key: key}, nil
	}
	return state, nil
}

// keptCycleState is the state kept at path, of whatever key, and whether any is kept; an error where what is kept
// cannot be read (SQA-685).
func keptCycleState(path string) (cycleState, bool, error) {
	var state cycleState
	err := jsonfile.DecodeStrict(path, &state)
	if errors.Is(err, fs.ErrNotExist) {
		return cycleState{}, false, nil
	}
	if err != nil {
		return cycleState{}, false, fmt.Errorf("the cycle's state %s cannot be read: %w", path, err)
	}
	return state, true, nil
}

// obligationsDigest names what the dry-run plan asks of a cycle: the model,
// task, validation, protocol, recipe and location of every cell it runs or
// leaves to the background, the root its inventory was registered from, the
// committed data its projection run reads (grounding, projector), the command
// its training proof re-runs (recorded), what validate found the files its command is given to be
// (consumed) or which of them it could not judge (withheld), and why it is scheduled so, without what a run itself
// changes (the cost it measured). Validate finds the same files the same while their bytes are, so a cycle retried
// over unchanged models resumes at its first unpassed phase (SQA-755).
func obligationsDigest(plan []byte) (string, error) {
	var decoded struct {
		Run        []map[string]any `json:"run"`
		Background []map[string]any `json:"background"`
	}
	if err := json.Unmarshal(plan, &decoded); err != nil {
		return "", err
	}
	var lines []string
	for bucket, cells := range map[string][]map[string]any{"run": decoded.Run, "background": decoded.Background} {
		for _, cell := range cells {
			parts := []string{bucket}
			for _, field := range []string{"model", "kind", "validation", "protocol", "recipe", "location", "directory", "grounding", "recorded", "projector", "consumed", "withheld", "promotion"} {
				parts = append(parts, fmt.Sprint(cell[field]))
			}
			lines = append(lines, strings.Join(parts, "\x00"))
		}
	}
	slices.Sort(lines)
	sum := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	return hex.EncodeToString(sum[:]), nil
}

// measureScorecard runs, from checkout, the checks the cells depend on (their
// preflight, and the cycle lanes once a key), then measures again the validations the
// scorecard compares and publishes the scorecard of store with what moved
// since the previous one. A failed lane ends the cycle before its first
// cell. A failed validation does not discard the others' numbers: the
// scorecard publishes regardless and the failure is returned beside it with
// the final error the command wrote to its error file, so the cycle names
// each cell or check validate -run acquired nothing for, and why. Every
// validate it starts (start, validateTo in a run) is given the run's record.
// The files its cells bind are judged through the store's digest memo, so an
// unchanged file is read once and not once a phase: the dry run that keys the
// cycle had read every model file again beside the preflight, 311 paths and
// 233.8 GB by size at 3a7b3877d (SQA-525, SQA-756).
// validateStart starts cmd/validate from checkout into store under ctx, as validateTo does.
type validateStart func(ctx context.Context, output io.Writer, checkout, store string, environment []string, arguments ...string) error

// measureScorecard runs the cycle's phases in checkout into store (measureCyclePhases), keyed by the commit, the store
// and the dry run's obligations, and refused while a test fails on the trunk (failedLanesRefusal). The timed
// cells phase alone runs in turn, which holds the card's whole turn where the loop runs it (cardTurn). The dry run and
// every phase start the one validate the run built (runRecorder.validating).
func measureScorecard(ctx context.Context, checkout, store string, published func() error, run *runRecorder, trunk processlock.Trunk, start validateStart, turn func(work func() error) error) error {
	ctx = run.validating(ctx)
	if err := failedLanesRefusal(ctx, trunk); err != nil {
		return err
	}
	head, err := gitauthority.Query(ctx, checkout, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	absolute, err := filepath.Abs(store)
	if err != nil {
		return err
	}
	var plan bytes.Buffer
	if err := start(ctx, &plan, checkout, store, run.environment()); err != nil {
		return fmt.Errorf("loop: the dry-run plan the cycle's phases are keyed by: %w", err)
	}
	obligations, err := obligationsDigest(plan.Bytes())
	if err != nil {
		return err
	}
	key := strings.Join([]string{strings.TrimSpace(string(head)), absolute, obligations}, "|")
	return measureCyclePhases(ctx, filepath.Join(filepath.Dir(checkout), processlock.CycleState.Name()), key, os.Stdout, published, run, func(ctx context.Context, environment []string, arguments ...string) error {
		return start(ctx, os.Stdout, checkout, store, environment, arguments...)
	}, turn)
}

// fillCycle runs the background validations of the cycle checkout into store, under the cycle's credit and the run's
// record (SQA-525), with the validate the run built (runRecorder.validating).
func fillCycle(ctx context.Context, checkout, store string, run *runRecorder, start validateStart) error {
	environment := append([]string{cycleCreditEnvironment(filepath.Dir(checkout))}, run.environment()...)
	return start(run.validating(ctx), os.Stdout, checkout, store, environment, "-run", "-background")
}

// measureCyclePhases runs the cycle's phases for key, the preflight, the lanes,
// the cells and the publication, in that order, skipping the lanes, the cells and the
// publication the state at statePath records as passed for that key. The
// preflight and the lanes are the checks the cells depend on: the preflight always runs, since it measures nothing,
// and a failed preflight ends the cycle there (SQA-618) before spending card time on lanes or cells. The lanes run
// once a key, so a retry runs no lane it has passed (SQA-502), running what the changes since each test's kept pass
// reach (validate -reached), and stopping at the first failing test. The cells run again whenever they did not pass,
// and the scorecard publishes again after them, since it then holds fresher numbers.
// When the publication is in hand, published runs, so what the scorecard
// found is filed. The report says what a resumed cycle credited and, for each
// phase it ran, how long it took and whether it passed. The cells, which are timed, run in turn; the other phases in
// none (cardTurn).
func measureCyclePhases(ctx context.Context, statePath, key string, report io.Writer, published func() error, run *runRecorder, validate func(ctx context.Context, environment []string, arguments ...string) error, turn func(work func() error) error) error {
	// Each measurement writes its phases' causes to a file of its own: named by the process alone, measurements in one
	// process, as the loop's tests run them side by side, removed each other's causes before they were read.
	made, err := os.CreateTemp("", "overgo-loop-measure-*.error")
	if err != nil {
		return err
	}
	errorFile := made.Name()
	defer os.Remove(errorFile)
	if err := made.Close(); err != nil {
		return err
	}
	state, err := readCycleState(statePath, key)
	if err != nil {
		return err
	}
	var failed []error
	phase := func(name string, held func(work func() error) error, arguments ...string) bool {
		_ = os.Remove(errorFile)
		started, ended := time.Now(), run.phase(name)
		env := append([]string{clioptions.ErrorFileEnvironment + "=" + errorFile, cycleCreditEnvironment(filepath.Dir(statePath)),
			plan.PublishedByTheLoopEnvironment + "=1"}, run.environment()...)
		err := held(func() error { return validate(ctx, env, arguments...) })
		if err != nil {
			err = fmt.Errorf("validate %s failed: %w: %s", strings.Join(arguments, " "), err, clioptions.CommandCause(errorFile, ""))
		}
		ended(err)
		if state.Records == nil {
			state.Records = map[string]plan.PhaseRecords{}
		}
		state.Records[name] = run.kept()
		verdict := "passed"
		if err != nil {
			verdict = "did not pass"
			failed = append(failed, fmt.Errorf("loop: the plan is empty, but %w", err))
		}
		fmt.Fprintf(report, "loop: cycle phase %s %s in %s\n", name, verdict, time.Since(started).Round(time.Millisecond))
		return err == nil
	}
	remember := func() {
		if err := jsonfile.Write(statePath, state, cycleStateMode); err != nil {
			failed = append(failed, err)
		}
	}
	credit := func(name string) {
		run.credited(name, state.Records[name])
		fmt.Fprintf(report, "loop: cycle phase %s credited from the interrupted run of this key: not run again\n", name)
	}
	if !phase(plan.PhasePreflight, onTheHost, "-run", "-preflight") {
		return errors.Join(failed...)
	}
	if state.Lanes {
		credit(plan.PhaseLanes)
	} else {
		if state.Lanes = phase(plan.PhaseLanes, onTheHost, "-run", "-lanes", "-reached"); !state.Lanes {
			return errors.Join(failed...)
		}
		remember()
	}
	remeasured := !state.Cells
	if remeasured {
		state.Cells = phase(plan.PhaseCells, turn, "-run", "-cells", "-reached")
		chosen, err := run.chosen()
		if err != nil {
			return errors.Join(append(failed, err)...)
		}
		state.Chosen = chosen
		remember()
	} else {
		credit(plan.PhaseCells)
		run.choose(state.Chosen)
	}
	if remeasured || !state.Published {
		state.Published = phase(plan.PhasePublication, onTheHost, "-scorecard", "-publish")
		remember()
	} else {
		credit(plan.PhasePublication)
	}
	if published != nil && state.Published {
		if err := published(); err != nil {
			failed = append(failed, err)
		}
	}
	return errors.Join(failed...)
}

// failedLanesRefusal stops a measurement run before its dry run and preflight while a test fails on the trunk
// (landing.FailingTests), read once the run holds the lanes (SQA-633), whichever worktree started the cycle (SQA-796).
// It had read the raw records, refusing a run after a fix to a failure the trunk no longer read as failing (SQA-694).
func failedLanesRefusal(ctx context.Context, trunk processlock.Trunk) error {
	failed, err := landing.FailingTests(ctx, trunk)
	if err != nil {
		return err
	}
	if len(failed) != 0 {
		return fmt.Errorf("loop: failed lane tests remain on record: %s", strings.Join(failed, ", "))
	}
	return nil
}

// validateTo runs cmd/validate with arguments from checkout into store under ctx, with environment added and the
// command's output sent to output. The checkout holds none of the main checkout's ignored files, so the data root
// holding store is bound for it explicitly via OVERGO_DATA_ROOT. It runs the validate the measurement run ctx carries
// built (runRecorder.validating), or, started outside one, a validate built for this run of it alone.
func validateTo(ctx context.Context, output io.Writer, checkout, store string, environment []string, arguments ...string) (err error) {
	if strings.TrimSpace(store) == "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		store = roots.Store
	}
	store, err = filepath.Abs(store)
	if err != nil {
		return err
	}
	// The built binary and every build and test it starts keep their files in the gate's temporary folder, not in the
	// session's, which a session that ends takes with it: the runner at dce1fd7a1 lost its own binary's folder (SQA-647).
	env := slices.Concat(dataroot.EnvWith(loopEnvironment(), filepath.Dir(store)), environment)
	builds, held := ctx.Value(validateBuildsKey{}).(*validateBuilds)
	if !held {
		builds = &validateBuilds{}
		defer func() { err = errors.Join(err, builds.remove()) }()
	}
	env, err = builds.hold(env)
	if err != nil {
		return err
	}
	binary, err := builds.binary(ctx, checkout, env)
	if err != nil {
		return err
	}
	// A context that ends asks validate to end and waits while it keeps the results its run has buffered (SQA-723).
	return runValidate(ctx, processcontrol.Command{Path: binary, Dir: checkout, Env: env, Args: arguments, Stdout: output, Stderr: os.Stderr})
}

// validateBuilds is cmd/validate as one measurement run starts it: built once for each checkout at its commit, into a
// folder of the run's own in the gate's temporary folder (gosource.Binaries), and started directly for every validate
// of the run there, the cycle's dry run, its phases and its fill. Each had counted the checkout's identities and built
// and linked validate again, six times a cycle (SQA-756).
type validateBuilds struct {
	binaries gosource.Binaries
	// built is the binary of each checkout at its commit.
	built map[string]string
	// gateTemp is the gate's folder the binaries are kept in, held from the run's first validate until remove: between
	// two phases the run starts no process that names the folder, and the sweep of a runner the cycle of 2026-12-11
	// started as it let the lanes go emptied it between publication and fill, so the fill found no validate (SQA-788).
	gateTemp landing.GateTemp
}

// hold is env with the temporary folders of the run's builds and every process it starts in the gate's, held from the
// first ask until remove (landing.HoldGateTemp). A run keeps one data root, so the folder of its first ask is the
// folder of every later one.
func (builds *validateBuilds) hold(env []string) ([]string, error) {
	if builds.gateTemp.Dir() == "" {
		gateTemp, err := landing.HoldGateTemp(env)
		if err != nil {
			return nil, err
		}
		builds.gateTemp = gateTemp
	}
	return builds.gateTemp.Environment(env), nil
}

// validateBuildsKey is the key a measurement run's context keeps its validate builds under (runRecorder.validating).
type validateBuildsKey struct{}

// binary is validate built from checkout under env at the commit the checkout holds, built on the first ask for that
// commit. A plain build records no execution identity, and a process without one gives again nothing an earlier
// process answered, so the checkout's identities are counted and linked into the build, which links them into each
// command it starts with go run in turn (cmd/validate runTool). It is built and run directly rather than through go
// run (SQA-644): go run swallows child exit codes like IncompleteRunExitCode (76) and ResourceBusyExitCode (75) and
// exits 1, which turned yielded re-tests into false red verdicts.
func (builds *validateBuilds) binary(ctx context.Context, checkout string, env []string) (string, error) {
	head, err := gitauthority.Query(ctx, checkout, "rev-parse", "HEAD")
	if err != nil {
		return "", err
	}
	at := checkout + "@" + strings.TrimSpace(string(head))
	if binary, built := builds.built[at]; built {
		return binary, nil
	}
	// Counting the identities lists the checkout's packages with go, and the build compiles and links, so both share the
	// machine (quietmachine.Run), saying on standard error where they wait for a timed measurement, and no measurement
	// starts beside them: a lanes runner's validate built beside Wan's rerun 363e5eb0 (SQA-830).
	var binary string
	err = quietmachine.Run(ctx, "the build of validate", os.Stderr, func() error {
		identities, err := inferencesurface.LinkFlag(ctx, checkout)
		if err == nil {
			binary, err = builds.binaries.Binary(ctx, checkout, env, "-ldflags="+identities, "./cmd/validate")
		}
		return err
	})
	if err != nil {
		return "", err
	}
	if builds.built == nil {
		builds.built = map[string]string{}
	}
	builds.built[at] = binary
	return binary, nil
}

// remove removes what the run built and gives up the gate's folder.
func (builds *validateBuilds) remove() error {
	builds.built = nil
	err := errors.Join(builds.binaries.Remove(), builds.gateTemp.Release())
	builds.gateTemp = landing.GateTemp{}
	return err
}

// runValidate runs a built validate as command says and, where it exits nonzero, says why. Its first line is the exit
// status, which a caller tells a yield and contention by (toolExit), and what validate ended on, on one line
// (clioptions.CommandCause, from the error file validate writes as it fails): the failures it named, so the line a
// re-test's record and status lead with names the failed tests, where it had read "exit status 1" (SQA-747). The last
// of what validate printed follows, its go test FAIL lines and the failed tests' output (SQA-675: the status alone made
// lanes_verdict.json read "exit status 1" with no failed test, which a fix could not reach); of its standard error,
// which holds the error it ended on and its waits for a turn, the cause stands alone. A caller that names the error file
// itself, as a measurement's phases do (measureCyclePhases), keeps it; otherwise it is this run's own.
func runValidate(ctx context.Context, command processcontrol.Command) (err error) {
	errorFile := ""
	for _, variable := range command.Env {
		if named, found := strings.CutPrefix(variable, clioptions.ErrorFileEnvironment+"="); found {
			errorFile = named
		}
	}
	if errorFile == "" {
		made, madeErr := os.CreateTemp("", "overgo-loop-validate-*.error")
		if madeErr != nil {
			return madeErr
		}
		errorFile = made.Name()
		defer func() { err = errors.Join(err, os.Remove(errorFile)) }()
		if closeErr := made.Close(); closeErr != nil {
			return closeErr
		}
		if command.Env == nil {
			command.Env = os.Environ()
		}
		command.Env = append(slices.Clone(command.Env), clioptions.ErrorFileEnvironment+"="+errorFile)
	}
	said, complained := new(processcontrol.TailWriter), new(processcontrol.TailWriter)
	command.Stdout, command.Stderr = io.MultiWriter(command.Stdout, said), io.MultiWriter(command.Stderr, complained)
	receipt, err := processcontrol.Run(ctx, command)
	if err == nil && receipt.ExitCode != 0 {
		ended := error(toolExit(receipt.ExitCode))
		if cause := clioptions.CommandCause(errorFile, complained.Tail()); cause != "" {
			ended = fmt.Errorf("%w: %s", ended, cause)
		}
		err = fmt.Errorf("%w\n%s", ended, strings.TrimSpace(said.Tail()))
	}
	return err
}
