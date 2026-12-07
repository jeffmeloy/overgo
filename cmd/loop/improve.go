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

	"overgo/internal/artifact"
	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
)

// improvement closes the loop each time the plan empties: the scorecard run
// measures, each cell is judged against what its earlier readings
// held, and the gaps return as rows of the plan at path
// plan. root is the checkout whose HEAD is measured and whose plan mutation
// lock is taken; records is the directory the scorecards are published in,
// beside the store a decline of a held-out quality is judged from.
type improvement struct {
	root, plan, records, store string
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

// runRecorder keeps a measurement run's record of itself in the process state of the checkout at root as the run
// goes: its start, each phase's start and end, the rows it filed and its end.
type runRecorder struct {
	root string
	run  plan.MeasurementRun
	// fall and stopFall read and end the watch of the run's fall of free space (landing.WatchFall), nil where the
	// volume's free space cannot be read.
	fall     func() uint64
	stopFall func() (uint64, error)
}

// begin starts the record of a run at commit, and the watch of its fall of free space, which a landing's space floor
// reads from the record.
func (r *runRecorder) begin(commit string) {
	if r == nil {
		return
	}
	start, _ := processcontrol.ProcessStart(os.Getpid())
	r.run = plan.MeasurementRun{Commit: commit, Process: os.Getpid(), ProcessStart: start, Started: time.Now()}
	r.fall, r.stopFall, _ = landing.WatchFall(r.root, landing.VolumeFree)
	r.write()
}

// phase records the phase named as begun and returns what records its end and verdict.
func (r *runRecorder) phase(name string) func(passed bool) {
	if r == nil {
		return func(bool) {}
	}
	begun := plan.MeasurementPhase{Name: name, Started: time.Now()}
	r.run.Phases = append(r.run.Phases, begun)
	at := len(r.run.Phases) - 1
	r.write()
	return func(passed bool) {
		r.run.Phases[at].Ended, r.run.Phases[at].Passed = time.Now(), passed
		r.write()
	}
}

// environment is what a phase's validate is given to record its failures in this run's record; none where no record
// is kept. A phase runs in the cycle checkout, so the record is named by its absolute path: a relative one names a
// file there that no one keeps, and where no absolute path can be had, no record is named.
func (r *runRecorder) environment() []string {
	if r == nil {
		return nil
	}
	record, err := filepath.Abs(plan.MeasurementRunPath(r.root))
	if err != nil {
		return nil
	}
	return []string{clioptions.MeasurementRunEnvironment + "=" + record}
}

// credited records the phase named as one an interrupted run's credit stood for.
func (r *runRecorder) credited(name string) {
	if r != nil {
		r.run.Phases = append(r.run.Phases, plan.MeasurementPhase{Name: name, Started: time.Now(), Credited: true})
		r.write()
	}
}

// filed counts rows the run filed.
func (r *runRecorder) filed(rows int) {
	if r != nil && rows != 0 {
		r.run.Filed += rows
		r.write()
	}
}

// end records the run's end and its fall of free space.
func (r *runRecorder) end() {
	if r != nil {
		if r.stopFall != nil {
			_, _ = r.stopFall()
		}
		r.run.Ended = time.Now()
		r.write()
	}
}

// write keeps the record; a record that cannot be kept leaves the run as it is.
func (r *runRecorder) write() {
	if r.fall != nil {
		r.run.Fall = r.fall()
	}
	// What the run's phases wrote into the record as they ran is kept: each phase's failed tests and packages
	// (plan.RecordFailure, plan.RecordPackage) and the run's file digests (plan.RecordDigests). A run begun again is a
	// record of its own, so it hashes every file again.
	if kept, read := plan.ReadMeasurementRun(r.root); read && kept.Started.Equal(r.run.Started) {
		r.run.Digests = kept.Digests
		for at := range min(len(kept.Phases), len(r.run.Phases)) {
			r.run.Phases[at].Failed, r.run.Phases[at].Packages = kept.Phases[at].Failed, kept.Phases[at].Packages
		}
		// The choice the cells phase kept (plan.RecordChosen) is kept with them: rewritten without it, the publication
		// read none and fell back to the list (run-record-chosen, SQA-527).
		if kept.Chosen != nil {
			r.run.Chosen = kept.Chosen
		}
	}
	if processlock.EnsureStateDirectory(r.root) == nil {
		_ = jsonfile.Write(plan.MeasurementRunPath(r.root), r.run, cycleStateMode)
	}
}

// chosen is the choice the run's cells phase kept in its record, nil where it kept none.
func (r *runRecorder) chosen() []string {
	if r == nil {
		return nil
	}
	if kept, read := plan.ReadMeasurementRun(r.root); read && kept.Started.Equal(r.run.Started) {
		return kept.Chosen
	}
	return nil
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
	ctx := context.Background()
	read := scorecard.SurfaceClosure
	if w.surface != nil {
		read = w.surface
	}
	closure, err := read(ctx, w.root)
	if err != nil {
		return "", 0, err
	}
	return scorecard.LandingsThatMovedTheSurface(ctx, w.root, w.records, closure)
}

// FindingsToFile are the open findings no row names, which an empty plan files as rows before the measurement run
// (loop.FindingsWorld).
func (w *improvement) FindingsToFile() ([]string, error) { return findingsWaiting(w.root, w.plan) }

// CycleWorthRunning says whether a dispatched measurement row's cycle is ready to run: lanes must have no failed tests
// on record, and either no cycle has completed, something it measures moved since the last that did, or the last to
// publish was cut short.
func (w *improvement) CycleWorthRunning() (bool, string, error) {
	if failed := plan.FailedLaneTests(w.root); len(failed) != 0 {
		return false, "failed lane tests remain on record: " + strings.Join(failed, ", "), nil
	}
	if !w.watch {
		return true, "the cycle is not gated on what moved", nil
	}
	last, moved, err := w.movedSince()
	if err != nil {
		return false, "", err
	}
	if last == "" || moved > 0 || last == w.unfinished() {
		return true, "what a cycle measures moved since the last cycle that completed, or the cycle that published last was cut short", nil
	}
	return false, unmovedSince(last), nil
}

// improvementFor is the loop's improvement world over a store: this
// checkout's plan, the store's published scorecards, the scorecard run and
// the background validations.
// measurementPhases is what a measurement run holds the card's turn for, which a process waiting on it reads.
const measurementPhases = "a measurement run's phases on the card"

// improvementFor builds the loop's improvement world over store with
// phaseLimit bounding each cycle phase (none when zero).
func improvementFor(store string, phaseLimit time.Duration) improvement {
	run := &runRecorder{root: loopWorktree}
	return improvement{
		watch: true, root: loopWorktree, plan: plan.Path, records: scorecard.Directory(store), store: store, run: run,
		// The measurement and the fill use the device, so each holds the host's lane turn: a landing beside the run
		// runs its host stages, and its lanes wait for the turn in code (landing.HoldLaneTurn).
		// The measurement holds the lanes as a close's runner does, outside the card's turn (holdingTheLanes).
		measure: func(checkout string, published func() error) error {
			return holdingTheLanes(loopWorktree, os.Stdout, func() error {
				if err := failedLanesRefusal(loopWorktree); err != nil {
					return err
				}
				return landing.HoldLaneTurn(measurementPhases, func() error {
					return measureScorecard(checkout, store, published, run, loopWorktree, phaseLimit, validateTo)
				})
			}, startLanesRunner)
		},
		fill: func(checkout string) error {
			return landing.HoldLaneTurn(measurementPhases, func() error {
				return fillCycle(checkout, store, run, loopWorktree, phaseLimit, validateTo)
			})
		},
	}
}

// Measure runs the scorecard at root's HEAD in the cycle checkout and
// returns the record published at that commit and the reference its cells are
// compared with (scorecard.Reference). A
// cycle the run before this one left unfinished continues where it stopped
// (see cycleState), at the commit it began at and not at the HEAD root has
// moved to since, and the record it published is the one returned. Rows land
// in root while it runs: the claims it records bind the commit the cycle
// checkout holds. A failed validation returns its error beside the record;
// a run that published nothing at the commit returns none.
func (w improvement) Measure() (*scorecard.Record, *scorecard.Record, error) {
	head, err := gitauthority.Query(context.Background(), w.root, "rev-parse", "HEAD")
	if err != nil {
		return nil, nil, err
	}
	commit := strings.TrimSpace(string(head))
	if begun := w.unfinished(); begun != "" && begun != commit {
		fmt.Printf("loop: continuing the cycle a run began at %.12s and left unfinished; the checkout has moved to %.12s, which the next cycle measures\n", begun, commit)
		commit = begun
	}
	w.run.begin(commit)
	before, _ := scorecard.Records(w.records)
	announced := false
	measured := w.inCycle(commit, func(checkout string) error {
		return w.measure(checkout, func() error { announced = true; return w.file(commit) })
	})
	records, err := scorecard.Records(w.records)
	// The cycle answers with a record only it published: one it wrote, or the publication of its interrupted run it
	// credited, which it announces (own-record, SQA-474). The newest record at the cycle's commit had answered whoever
	// published it, so a cycle whose lane failed at a commit an earlier cycle published filed that one's gaps and ran
	// the fill, which removed its own state and credit.
	ours := announced || len(records) > len(before)
	if err != nil || !ours || len(records) == 0 || records[len(records)-1].Commit != commit {
		// A run that published nothing ends here: no fill follows it.
		w.run.end()
		return nil, nil, errors.Join(measured, err)
	}
	return &records[len(records)-1], scorecard.Reference(records), measured
}

// unfinished returns the commit of a cycle a run began and did not finish, or
// nothing: the commit the cells kept beside the cycle checkout were measured
// at. A cycle that reaches its end removes them (Fill), so cells still kept
// are those of a run cut short, by its starter's time limit among the causes,
// and landings since then do not cost the cycle what it measured.
func (w improvement) unfinished() string {
	var kept struct{ Commit string }
	if jsonfile.Decode(filepath.Join(w.root, processlock.StateDirectory, cycleCreditFile), &kept) != nil {
		return ""
	}
	return kept.Commit
}

// file writes the gaps of the record published for commit as rows, as the cycle's
// proposals do, but as soon as the scorecard is published: a cycle cut short after
// its publication loses nothing it found, and the proposals after it find those
// rows held already.
func (w improvement) file(commit string) error {
	records, err := scorecard.Records(w.records)
	if err != nil || len(records) == 0 || records[len(records)-1].Commit != commit {
		return err
	}
	published := records[len(records)-1]
	_, err = w.Propose(published, published.Gaps(scorecard.Reference(records)))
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

// gitWrite runs one git command that writes the checkout at directory.
func gitWrite(directory string, arguments ...string) error {
	var output bytes.Buffer
	if err := runToolEnv(gitauthority.RepositoryEnvironment(), nil, &output, &output, append([]string{"git", "-C", directory}, gitauthority.WriterArguments(arguments...)...)...); err != nil {
		return fmt.Errorf("git %s: %w: %s", arguments[0], err, strings.TrimSpace(output.String()))
	}
	return nil
}

// Propose appends a row for each gap the plan does not hold, owned by the
// plan's lane and verified by the gap closing on the scorecard the store
// holds, and reports how many it added. A row that exists is never rewritten,
// so a decline's row keeps the value it was first to be restored to. A
// decline of a held-out quality its readings' cases do not support is
// printed and not filed (scorecard.Supported).
func (w improvement) Propose(published scorecard.Record, gaps []scorecard.Gap) (added int, err error) {
	gaps, dropped := scorecard.Supported(context.Background(), w.store, gaps)
	for _, line := range dropped {
		fmt.Printf("loop: %s\n", line)
	}
	lock, err := authoritylock.AcquireContext(context.Background(), w.root)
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
		verify := "go run ./cmd/validate -scorecard -gap " + gap.Key
		if gap.Restore {
			verify += " -target " + strconv.FormatFloat(gap.Target, 'g', -1, targetBits)
		}
		// A gap that opens again after its row landed is filed under its key and the scorecard it was found on: under the
		// key alone, a landing refuses the row as a landed step reopened, and nine rows the measurement at 3a7b3877d filed
		// so refused every landing after it (propose-landed-key).
		id := gap.Key
		if landed, _ := gitauthority.Query(context.Background(), w.root, "log", "-1", "--format=%h", "--fixed-strings", "--grep=Landed-Row: "+gap.Key+"/"); len(bytes.TrimSpace(landed)) > 0 {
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

// conciseGapRationale formats a proposed gap step's rationale within
// plan.MaxStepRationaleBytes, leaving full detail to the published scorecard
// that the step's verifier reads (SQA-574).
func conciseGapRationale(detail, scorecardName string) string {
	suffix := "Scorecard " + scorecardName + "; verifier reads the stored scorecard. Triage and scope with plan -setfiles before edits."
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
func (w improvement) Fill(commit string) {
	// The cycle has reached its decision: the next one measures afresh.
	defer os.Remove(filepath.Join(w.root, processlock.StateDirectory, cycleStateFile))
	defer os.Remove(filepath.Join(w.root, processlock.StateDirectory, cycleCreditFile))
	filled := w.run.phase("fill")
	err := w.inCycle(commit, func(checkout string) error {
		fmt.Printf("loop: filling the background validations at %.12s in %s\n", commit, checkout)
		return w.fill(checkout)
	})
	filled(err == nil)
	w.run.end()
	if err != nil {
		fmt.Printf("loop: the background validations failed: %v\n", err)
	}
}

// cycleCheckout is the detached worktree the cycle measures and fills in,
// kept in the process state of the checkout the loop runs in, with its lock
// beside it. It is the same directory every cycle, so go reuses the builds
// and test results it keys by package directory. The state directory
// ignores everything in it and go's ./... skips a directory whose name
// starts with a dot, so neither a landing nor a walk of cmd and internal
// ever reaches it.
const (
	cycleCheckout = "cycle"
	cycleLock     = cycleCheckout + ".lock"
	// cycleLockMode keeps the lock private to the checkout's owner.
	cycleLockMode = 0o600
)

// inCycle moves the cycle checkout to commit and runs run in it, holding
// the checkout's lock throughout: another cycle refuses rather than move
// the checkout under a run.
func (w improvement) inCycle(commit string, run func(checkout string) error) (err error) {
	if err := processlock.EnsureStateDirectory(w.root); err != nil {
		return err
	}
	state := filepath.Join(w.root, processlock.StateDirectory)
	lock, err := processlock.Acquire(filepath.Join(state, cycleLock), cycleLockMode)
	if err != nil {
		return fmt.Errorf("another cycle holds the cycle checkout: %w", err)
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	checkout, err := filepath.Abs(filepath.Join(state, cycleCheckout))
	if err != nil {
		return err
	}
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
		return gitWrite(w.root, "worktree", "add", "--quiet", "--detach", checkout, commit)
	}
	status, err := gitauthority.Query(context.Background(), checkout, "status", "--porcelain")
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(status)) > 0 {
		return fmt.Errorf("the cycle checkout %s holds changes a run left; keep or remove them by hand:\n%s", checkout, bytes.TrimRight(status, "\n"))
	}
	return gitWrite(checkout, "checkout", "--quiet", "--detach", "--no-overwrite-ignore", commit)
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
	// Chosen is the choice the cells phase kept in the run's record when it ran (plan.MeasurementRun.Chosen), which a
	// run of the key that credits the phase gives its publication; nil where it kept none.
	Chosen []string `json:"chosen"`
}

const (
	cycleStateFile = "cycle_state.json"
	cycleStateMode = 0o600
	// cycleCreditFile keeps the cells the cycle's runs acquired, beside the state, which
	// validate -run reads and writes through clioptions.CycleCreditEnvironment so a run
	// cut short continues from the cell it stopped at.
	cycleCreditFile = "cycle_credit.json"
)

// cycleCreditEnvironment is the setting that has a validate run of this cycle keep and read
// the cells it acquired in the state directory beside the cycle's checkout.
func cycleCreditEnvironment(stateDirectory string) string {
	return clioptions.CycleCreditEnvironment + "=" + filepath.Join(stateDirectory, cycleCreditFile)
}

// readCycleState is the state kept for key: none, for another key or when
// nothing is kept.
func readCycleState(path, key string) cycleState {
	var state cycleState
	if err := jsonfile.DecodeStrict(path, &state); err != nil || state.Key != key {
		return cycleState{Key: key}
	}
	return state
}

// obligationsDigest names what the dry-run plan asks of a cycle: the model,
// task, validation, protocol, recipe and location of every cell it runs or
// leaves to the background, the root its inventory was registered from, the
// committed data its training and projection runs read (grounding, objective,
// conditioning, projector), what validate found the files its command is given to be
// (consumed), and why it is scheduled so, without what a run itself changes (the cost it measured).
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
			for _, field := range []string{"model", "kind", "validation", "protocol", "recipe", "location", "directory", "grounding", "objective", "conditioning", "projector", "consumed", "promotion"} {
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
// validate it starts (start, validateTo in a run) is given the run's record,
// which keeps the digests of the files its cells bind, so an unchanged file is
// hashed once a run: the dry run that keys the cycle had been started without
// it and hashed every model file again beside the preflight, 311 paths and
// 233.8 GB by size at 3a7b3877d (SQA-525).
// validateStart starts cmd/validate from checkout into store under ctx, as validateTo does.
type validateStart func(ctx context.Context, output io.Writer, checkout, store string, environment []string, arguments ...string) error

func measureScorecard(checkout, store string, published func() error, run *runRecorder, root string, phaseLimit time.Duration, start validateStart) error {
	if err := failedLanesRefusal(root); err != nil {
		return err
	}
	head, err := gitauthority.Query(context.Background(), checkout, "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	absolute, err := filepath.Abs(store)
	if err != nil {
		return err
	}
	var plan bytes.Buffer
	if err := runLimited(context.Background(), root, "cycle/dry-run", "phase", "dry-run", phaseLimit, func(ctx context.Context) error {
		return start(ctx, &plan, checkout, store, run.environment())
	}); err != nil {
		return fmt.Errorf("loop: the dry-run plan the cycle's phases are keyed by: %w", err)
	}
	obligations, err := obligationsDigest(plan.Bytes())
	if err != nil {
		return err
	}
	key := strings.Join([]string{strings.TrimSpace(string(head)), absolute, obligations}, "|")
	return measurePhasesLimited(filepath.Join(filepath.Dir(checkout), cycleStateFile), key, os.Stdout, published, run, root, phaseLimit, func(ctx context.Context, environment []string, arguments ...string) error {
		return start(ctx, os.Stdout, checkout, store, environment, arguments...)
	})
}

// fillCycle runs the background validations of the cycle checkout into store, under the cycle's credit, the run's
// record (SQA-525), and phaseLimit (none when zero).
func fillCycle(checkout, store string, run *runRecorder, root string, phaseLimit time.Duration, start validateStart) error {
	environment := append([]string{cycleCreditEnvironment(filepath.Dir(checkout))}, run.environment()...)
	return runLimited(context.Background(), root, "cycle/fill", "phase", "fill", phaseLimit, func(ctx context.Context) error {
		return start(ctx, os.Stdout, checkout, store, environment, "-run", "-background")
	})
}

// measurePhases runs the cycle's phases for key, the preflight, the lanes,
// the cells and the publication, in that order, skipping the lanes, the cells and the
// publication the state at statePath records as passed for that key. The
// preflight and the lanes are the checks the cells depend on: the preflight always runs, since it measures nothing,
// and a failed preflight ends the cycle there (SQA-618) before spending card time on lanes or cells. The lanes run
// once a key, so a retry runs no lane it has passed (SQA-502), running what the changes since each test's kept pass
// reach (validate -reached), and stopping at the first failing test. The cells run again whenever they did not pass,
// and the scorecard publishes again after them, since it then holds fresher numbers.
// When the publication is in hand, published runs, so what the scorecard
// found is filed. The report says what a resumed cycle credited and, for each
// phase it ran, how long it took and whether it passed.
// measurePhasesLimited runs the cycle's phases with phaseLimit bounding each
// phase (none when zero) and records limit-ended phases as external refusals
// under root with the phase's name as its stage.
func measurePhasesLimited(statePath, key string, report io.Writer, published func() error, run *runRecorder, root string, phaseLimit time.Duration, validate func(ctx context.Context, environment []string, arguments ...string) error) error {
	errorFile := filepath.Join(os.TempDir(), fmt.Sprintf("overgo-loop-measure-%d.error", os.Getpid()))
	defer os.Remove(errorFile)
	state := readCycleState(statePath, key)
	var failed []error
	phase := func(name string, arguments ...string) bool {
		_ = os.Remove(errorFile)
		started, ended := time.Now(), run.phase(name)
		env := append([]string{clioptions.ErrorFileEnvironment + "=" + errorFile, cycleCreditEnvironment(filepath.Dir(statePath)),
			plan.PublishedByTheLoopEnvironment + "=1"}, run.environment()...)
		err := runLimited(context.Background(), root, "cycle/"+name, "phase", name, phaseLimit, func(ctx context.Context) error {
			return validate(ctx, env, arguments...)
		})
		ended(err == nil)
		verdict := "passed"
		if err != nil {
			verdict = "did not pass"
		}
		fmt.Fprintf(report, "loop: cycle phase %s %s in %s\n", name, verdict, time.Since(started).Round(time.Millisecond))
		if err != nil {
			final, _ := os.ReadFile(errorFile)
			failed = append(failed, fmt.Errorf("loop: the plan is empty, but validate %s failed: %w: %s", strings.Join(arguments, " "), err, bytes.TrimSpace(final)))
		}
		return err == nil
	}
	remember := func() {
		if err := jsonfile.Write(statePath, state, cycleStateMode); err != nil {
			failed = append(failed, err)
		}
	}
	credit := func(name string) {
		run.credited(name)
		fmt.Fprintf(report, "loop: cycle phase %s credited from the interrupted run of this key: not run again\n", name)
	}
	if !phase("preflight", "-run", "-preflight") {
		return errors.Join(failed...)
	}
	if state.Lanes {
		credit("lanes")
	} else {
		if state.Lanes = phase("lanes", "-run", "-lanes", "-reached"); !state.Lanes {
			return errors.Join(failed...)
		}
		remember()
	}
	remeasured := !state.Cells
	if remeasured {
		state.Cells = phase("cells", "-run", "-cells", "-reached")
		state.Chosen = run.chosen()
		remember()
	} else {
		credit("cells")
		run.choose(state.Chosen)
	}
	if remeasured || !state.Published {
		state.Published = phase("publication", "-scorecard", "-publish")
		remember()
	} else {
		credit("publication")
	}
	if published != nil && state.Published {
		if err := published(); err != nil {
			failed = append(failed, err)
		}
	}
	return errors.Join(failed...)
}

// failedLanesRefusal stops a measurement run before taking the card turn or running preflight when recorded lane
// failures remain in root's test_passes.json after waiting on the lanes lock (SQA-633).
func failedLanesRefusal(root string) error {
	if failed := plan.FailedLaneTests(root); len(failed) != 0 {
		return fmt.Errorf("loop: failed lane tests remain on record: %s", strings.Join(failed, ", "))
	}
	return nil
}

// validateTo runs cmd/validate with arguments from checkout into store under ctx, with environment added and the
// command's output sent to output. The checkout holds none of the main checkout's ignored files, so the data root
// holding store is bound for it explicitly via OVERGO_DATA_ROOT.
func validateTo(ctx context.Context, output io.Writer, checkout, store string, environment []string, arguments ...string) error {
	if strings.TrimSpace(store) == "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		store = roots.Store
	}
	store, err := filepath.Abs(store)
	if err != nil {
		return err
	}
	// A plain go run records no execution identity, and a process without one
	// gives again nothing an earlier process answered. The measured checkout's
	// identities are counted here and linked into the command, which links
	// them into each command it starts with go run in turn (cmd/validate
	// runCell).
	identities, err := inferencesurface.LinkFlag(ctx, checkout)
	if err != nil {
		return err
	}
	// Build cmd/validate from checkout and execute the built binary directly
	// rather than via `go run` (SQA-644): `go run` swallows child exit codes
	// like IncompleteRunExitCode (76) and ResourceBusyExitCode (75) and exits 1,
	// which turned yielded re-tests into false red verdicts.
	// The built binary and every build and test it starts keep their files in the gate's temporary folder, not in the
	// session's, which a session that ends takes with it: the runner at dce1fd7a1 lost its own binary's folder (SQA-647).
	env := slices.Concat(dataroot.EnvWith(loopEnvironment(), filepath.Dir(store)), environment)
	gateTemp, err := landing.GateTempDir(env)
	if err != nil {
		return err
	}
	env = landing.WithToolTemp(env, gateTemp)
	buildDir, err := os.MkdirTemp(gateTemp, "overgo-validate-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(buildDir)
	binary := filepath.Join(buildDir, artifact.ExecutableName("validate"))
	if err := runToolEnvContext(ctx, env, nil, output, os.Stderr, "go", "-C", checkout, "build", "-ldflags="+identities, "-o", binary, "./cmd/validate"); err != nil {
		return err
	}
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   binary,
		Dir:    checkout,
		Env:    env,
		Args:   arguments,
		Stdout: output,
		Stderr: os.Stderr,
	})
	if err == nil && receipt.ExitCode != 0 {
		err = toolExit(receipt.ExitCode)
	}
	return err
}

// findingsWaiting are the findings an empty plan at root falls through to before the measurement run
// (plan.FindingsToFile); a checkout with no register has none.
func findingsWaiting(root, planPath string) ([]string, error) {
	register, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(plan.FindingsRegister)))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	document, err := plan.Load(filepath.Join(root, filepath.FromSlash(planPath)))
	if err != nil {
		return nil, err
	}
	return plan.FindingsToFile(document, register)
}
