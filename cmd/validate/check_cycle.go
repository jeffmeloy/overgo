package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/publication"
	"overgo/internal/verifycmd"
)

// restorationPlan is the plan that holds every decline filed since the baseline with the target it was filed with,
// but for the six load-time rows the owner's load-time-targets-cold answer (b8e6d3057) let take the unprimed baseline,
// each on its own matched pair (32725959b): the parent of 11e4f6a25, which closed those six. A target that differs from
// it later is a target moved.
const restorationPlan = "11e4f6a25823bb3834a4601520825f3fe803b69f^"

// measurementPhases are the phases a run's publication rests on, in the order the loop runs them (plan.PhasePreflight);
// the background fill after them supplies none of its evidence.
var measurementPhases = []string{plan.PhasePreflight, plan.PhaseLanes, plan.PhaseCells, plan.PhasePublication}

// checkPublication refuses the newest scorecard published beside the store at storeRoot unless it is the publication
// of the newest measurement run the trunk of root keeps, whole (fullPublication), at a commit HEAD descends from, and
// still covering every cell a cycle measures (uncovered, the rule a cycle's trigger reads too), each one it does not
// named with why. With closing it also judges the record for the campaign's
// close against the plan's closing baseline (checkCampaign). It reads records alone: it measures, admits and keeps
// nothing.
func checkPublication(ctx context.Context, output io.Writer, root, storeRoot string, closing *plan.ClosingBaseline) error {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return err
	}
	run, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return err
	}
	if !recorded {
		return errors.New("validate -check-cycle: no measurement run is on record")
	}
	if storeRoot, err = filepath.Abs(storeRoot); err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return err
	}
	defer store.Close()
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
	if err != nil {
		return err
	}
	record, published := history.Newest()
	if !published {
		return errors.New("validate -check-cycle: no scorecard is published")
	}
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	if err := fullPublication(run, record, machine); err != nil {
		return fmt.Errorf("validate -check-cycle: %w", err)
	}
	if _, err := gitauthority.Query(ctx, root, "merge-base", "--is-ancestor", run.Commit, "HEAD"); err != nil {
		return fmt.Errorf("validate -check-cycle: the measured commit %.12s is not an ancestor of HEAD: %w", run.Commit, err)
	}
	cells := run.Phases[slices.Index(measurementPhases, plan.PhaseCells)]
	due, err := uncovered(ctx, root, storeRoot, store, history, record, &cells)
	if err == nil && len(due) > 0 {
		err = notCovered(record, due)
	}
	if err != nil {
		return fmt.Errorf("validate -check-cycle: %w", err)
	}
	fmt.Fprintf(output, "%s (sha256 %s) is the full Linux publication of the run at %.12s: %d cells measured or credited, %d rows\n",
		record.Name, record.Digest, run.Commit, cells.Cells.Total, len(record.Rows))
	if closing == nil {
		return nil
	}
	return checkCampaign(ctx, output, root, store, history, record.Commit, *closing)
}

// fullPublication refuses record unless the measurement run published it whole on this Linux machine:
//   - a partial run: one not ended, or whose preflight, lanes, cells and publication did not each pass or stand credited
//     from the interrupted run of its key, or whose cells phase kept no coverage or ended a cell failed or unended
//   - a hand publication: a record other than the one the run's publication phase named by its name and digest, or one
//     that names another commit than the run's, or no cycle (scorecard.Record.Cycle)
func fullPublication(run plan.MeasurementRun, record scorecard.Record, machine runrecord.Machine) error {
	if machine.OS != "linux" || record.Machine != machine {
		return fmt.Errorf("%s was read on %+v, not on this Linux machine %+v", record.Name, record.Machine, machine)
	}
	if run.Ended.IsZero() {
		return fmt.Errorf("a partial run: the measurement run at %.12s begun %s has not ended", run.Commit, run.Started)
	}
	phases := run.Phases
	if len(phases) > 0 && phases[len(phases)-1].Name == plan.PhaseFill {
		phases = phases[:len(phases)-1]
	}
	names := make([]string, len(phases))
	for index, phase := range phases {
		names[index] = phase.Name
		if !phase.Passed && !phase.Credited {
			return fmt.Errorf("a partial run: the measurement run at %.12s did not pass its %s phase: %s", run.Commit, phase.Name, phase.Cause)
		}
	}
	if !slices.Equal(names, measurementPhases) {
		return fmt.Errorf("a partial run: the measurement run at %.12s ran %v, not %v", run.Commit, names, measurementPhases)
	}
	if cells := phases[slices.Index(measurementPhases, plan.PhaseCells)].Cells; cells == nil || cells.Inputs == "" || cells.Done != cells.Total || cells.Failed != 0 || cells.Current != "" {
		return fmt.Errorf("a partial run: the cells phase of the measurement run at %.12s kept no coverage of every cell it chose passed: %+v", run.Commit, cells)
	}
	if named := phases[slices.Index(measurementPhases, plan.PhasePublication)].Publication; named != record.Name+" "+record.Digest {
		return fmt.Errorf("a hand publication: the newest record is %s (sha256 %s), and the measurement run at %.12s published %q", record.Name, record.Digest, run.Commit, named)
	}
	if record.Commit != run.Commit || record.Cycle != run.Commit {
		return fmt.Errorf("a hand publication: %s names commit %.12s and cycle %.12s, not the measured commit %.12s", record.Name, record.Commit, record.Cycle, run.Commit)
	}
	return nil
}

// coverage says how record's cells phase (cells) no longer covers what a cells phase would measure now, selected,
// nothing where it does: the cells it would choose and their inputs (cycleInputs) are not those the phase kept, or the
// data root no longer holds what their runs read, the first entry that moved named (cellCredit.moved). Where the phase
// was credited from the interrupted run of its key, the credit is stale.
func coverage(root, storeRoot string, selected Plan, record scorecard.Record, cells plan.MeasurementPhase) (string, error) {
	inputs, err := cycleInputs(selected, root, storeRoot)
	if err != nil {
		return "", err
	}
	stale := ""
	if cells.Credited {
		stale = "stale credit: "
	}
	if !maps.Equal(selected.commands, cells.Cells.Commands) || !maps.Equal(record.Commands, cells.Cells.Commands) {
		return fmt.Sprintf("%s%s does not cover the commands of the current cells phase", stale, record.Name), nil
	}
	if len(selected.Run) != cells.Cells.Total || inputs != cells.Cells.Inputs {
		return fmt.Sprintf("%s%s does not cover what a cycle measures now: its cells phase measured %d cells under inputs %s, and one now measures %d under %s",
			stale, record.Name, cells.Cells.Total, cells.Cells.Inputs, len(selected.Run), inputs), nil
	}
	moved, err := (&cellCredit{Store: storeRoot}).moved(cells.Cells.Reads, cells.Started)
	if err != nil || moved == "" {
		return "", err
	}
	return fmt.Sprintf("%s%s does not cover what a cycle measures now: the data root no longer holds what its cells read: %s changed", stale, record.Name, moved), nil
}

// eligibleCells uses the same catalog and input bindings as a dry run
// without writing the digest memo or registering models.
func eligibleCells(ctx context.Context, root string, store *overgodb.Store, compared *scorecard.Record) (Plan, error) {
	memo := discovery.LoadMemo(ctx, store)
	if err := memo.Unread(); err != nil {
		return Plan{}, err
	}
	registered, err := registeredOver(ctx, store, memo)
	if err != nil {
		return Plan{}, err
	}
	registered = compareContracts(append(registered, upscaleReadingCells(store.DataRoots())...), compared)
	chosen, listed, err := chosenModels(ctx, store, root, registered)
	if err != nil {
		return Plan{}, err
	}
	if err := bindOver(ctx, root, store, registered, memo); err != nil {
		return Plan{}, err
	}
	selected := SelectValidation(Inputs{Registered: registered, Scorecard: compared})
	if listed {
		selected = selected.Chosen(chosen, compared)
	}
	return selected, nil
}

// cycleInputs names what the cells selected runs are measured under, whatever order their cost gives them: the store, the
// machine (plan.MachineIdentity), the record their choice compared with and, for each cell, what it consumes (cellKey)
// and the checkout's files its command reads (repositoryInputs). The code they run is no part of it: a commit that moves
// what a cycle measures is read from the changes since (uncovered), so a plan's edit alone
// keeps a publication's coverage. A cell whose inputs binding could not judge (Withheld) has none to name.
func cycleInputs(selected Plan, root, store string) (string, error) {
	files := map[string]string{}
	keys := make([]string, 0, len(selected.Run))
	for _, sel := range selected.Run {
		key := cellKey(sel.ModelValidation)
		if key == "" {
			return "", fmt.Errorf("%s %s has no inputs to cover: %s", displayName(sel.ModelValidation), sel.Validation, sel.Withheld)
		}
		_, args, _, err := cellCommand(sel.ModelValidation, store)
		if err != nil {
			return "", err
		}
		read, err := repositoryInputs(root, sel.ModelValidation, args, files)
		if err != nil {
			return "", err
		}
		keys = append(keys, key+" "+read)
	}
	slices.Sort(keys)
	sum := sha256.Sum256([]byte(strings.Join([]string{store, plan.MachineIdentity(), selected.Scorecard, strings.Join(keys, "\n")}, "\x00")))
	return hex.EncodeToString(sum[:]), nil
}

// keepCoverage keeps, in the cells phase of the run under ctx, what its cells were measured under (cycleInputs) and
// what their runs read of the data root (plan.CellProgress): every tree the cells are held by, as it is now, and what
// each cell's passing run under the inputs it has now read, which the credit keeps for its ending. A cell that ended no
// such run, as one at a size its model states no size for, read nothing. Two versions of one entry are refused: a cell
// measured before another rewrote what it read stands on a data root that is gone. Outside a run, or with no credit kept,
// nothing is kept.
func keepCoverage(ctx context.Context, root string, selected Plan, credit *cellCredit) error {
	record := recordsOf(ctx).record
	if record == "" || credit.path == "" {
		return nil
	}
	inputs, err := cycleInputs(selected, root, credit.Store)
	if err != nil {
		return err
	}
	credit.trees = nil
	trees, err := credit.heldTrees()
	if err != nil {
		return err
	}
	reads := maps.Clone(trees)
	var earliest time.Time
	for _, sel := range selected.Run {
		end, kept := credit.Cells[cellIdentity(sel.ModelValidation)]
		if !kept || end.Failed {
			continue
		}
		key, err := credit.inputs(sel.ModelValidation, end.Inputs)
		if err != nil {
			return err
		}
		if key != end.Inputs {
			continue
		}
		if earliest.IsZero() || end.Ended.Before(earliest) {
			earliest = end.Ended
		}
		for tree := range trees {
			if _, present := end.Reads[tree]; !present {
				return fmt.Errorf("%s %s has no credit for %s", displayName(sel.ModelValidation), sel.Validation, tree)
			}
		}
		for name, digest := range end.Reads {
			earlier, read := reads[name]
			if !read {
				earlier, err = credit.readDigest(name, digest)
				if err != nil {
					return err
				}
			}
			if earlier != digest {
				return fmt.Errorf("%s %s read %s as the data root no longer holds it", displayName(sel.ModelValidation), sel.Validation, name)
			}
			reads[name] = digest
		}
	}
	return plan.RecordCells(record, func(progress *plan.CellProgress) {
		progress.Inputs, progress.Reads, progress.EarliestEnd = inputs, reads, earliest
		progress.Commands = selected.commands
	})
}

// A target remains in force after its step lands. Start with the plan
// that adopted this baseline, not the first plan the repo ever ran.
// The independent historical replay keeps its own full scope.
func checkCampaign(ctx context.Context, output io.Writer, root string, store artifact.Reader, history scorecard.History, measured string, baseline plan.ClosingBaseline) error {
	if !slices.ContainsFunc(history.Records(), func(record scorecard.Record) bool {
		return record.Name == baseline.Name && record.Commit == baseline.Commit && record.Digest == baseline.Digest
	}) {
		return fmt.Errorf("validate -check-cycle: the closing baseline %s is not published as the plan names it, at %.12s (sha256 %s)", baseline.Name, baseline.Commit, baseline.Digest)
	}
	adoption, err := gitauthority.Query(ctx, root, "log", "--first-parent", "--format=%H", "-S"+baseline.Digest, "--", plan.Path)
	if err != nil {
		return err
	}
	// Removing the inline baseline on archival is also a pickaxe hit.
	// Only its introduction established the set of protected targets.
	var pinned string
	for revision := range strings.FieldsSeq(string(adoption)) {
		data, err := gitauthority.Query(ctx, root, "show", revision+":"+plan.Path)
		if err != nil {
			return err
		}
		var held plan.Verification
		if err := json.Unmarshal(data, &held); err != nil {
			return err
		}
		if held.ClosingBaseline != nil && *held.ClosingBaseline == baseline {
			pinned = revision
			break
		}
	}
	if pinned == "" {
		return errors.New("validate -check-cycle: no committed plan adopted the designated publication")
	}
	targets, err := restorationTargets(ctx, root, pinned)
	if err != nil {
		return fmt.Errorf("validate -check-cycle: %w", err)
	}
	replaced, err := replacedRestorations(ctx, root, store, history, targets, measured, restorationPlan)
	if err != nil {
		return fmt.Errorf("validate -check-cycle: %w", err)
	}
	replacementLines(output, replaced)
	notes, err := history.WithReplacements(replaced).CheckCampaign(baseline.Name, targets)
	for _, note := range notes {
		fmt.Fprintf(output, "advisory: %s\n", note.Error())
	}
	if err != nil {
		return fmt.Errorf("validate -check-cycle: the campaign does not close:\n%w", err)
	}
	now, _ := history.Newest()
	workflows, err := acceptedWorkflows(ctx, root, history, now, "", output)
	if err != nil {
		return err
	}
	fmt.Fprintf(output, "%s meets %d named targets against %s, %d advisory findings\n", now.Name, len(targets)+len(workflows), baseline.Name, len(notes))
	return nil
}

// replayCampaign prints what a campaign's close (scorecard.History.CampaignFindings) finds in the record published beside
// the store at storeRoot that at names, by its file name or a prefix of its commit, as the history stood when it was
// published: against the frozen baseline, the plan's closing baseline or the record args name first, compared with itself
// when at names it; the rolling reference; and each restoration target the plan has held since the pinned revision,
// restorationPlan or the revision args name second, in the checkout at root (restorationTargets). Each problem is listed
// under what found it, its verdict and its kind, by its exact cell, and then each restoration target once, by its key,
// with what set it (restorationInventory). It opens the store read-only, which takes no lock, and reads the plan's
// history with git: it runs, admits and writes nothing, and grants no cycle credit, its counts being diagnostics.
func replayCampaign(ctx context.Context, output io.Writer, root, storeRoot, at string, args []string) error {
	if len(args) > 2 {
		return fmt.Errorf("-replay-campaign takes at most a baseline and a pinned plan revision after the flags, not %q", args)
	}
	pins := []string{"", restorationPlan}
	copy(pins, args)
	baseline, pinned := pins[0], pins[1]
	if baseline == "" {
		closing, err := plan.ReadClosingBaseline(filepath.Join(root, plan.Path))
		if err != nil {
			return fmt.Errorf("-replay-campaign: %w", err)
		}
		baseline = closing.Name
	}
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return err
	}
	defer store.Close()
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
	if err != nil {
		return err
	}
	named := slices.DeleteFunc(history.Records(), func(record scorecard.Record) bool { return record.Name != at && !strings.HasPrefix(record.Commit, at) })
	if len(named) != 1 {
		return fmt.Errorf("-replay-campaign %s names %d published records, not one", at, len(named))
	}
	// A record replayed against itself is the baseline it is compared with, as a close on it compares it
	// (scorecard.History.CampaignFindings).
	replayed, _ := history.Through(named[0].Name)
	targets, err := restorationTargets(ctx, root, pinned)
	if err != nil {
		return err
	}
	replaced, err := replacedRestorations(ctx, root, store, replayed, targets, named[0].Commit, pinned)
	if err != nil {
		return err
	}
	findings, err := replayed.WithReplacements(replaced).CampaignFindings(baseline, targets)
	if err != nil {
		return err
	}
	fmt.Fprintf(output, "%s (commit %.12s) against the frozen baseline %s, the rolling reference and %d restoration targets the plan has held since %s: %d problems. A replay grants no cycle credit; its counts are diagnostics.\n",
		named[0].Name, named[0].Commit, baseline, len(targets), pinned, len(findings))
	type group struct{ against, verdict, cause string }
	var order []group
	grouped := map[group][]scorecard.CampaignFinding{}
	for _, finding := range findings {
		key := group{finding.Against, string(finding.Verdict), finding.Cause}
		if _, seen := grouped[key]; !seen {
			order = append(order, key)
		}
		grouped[key] = append(grouped[key], finding)
	}
	for _, key := range order {
		fmt.Fprintf(output, "%s, %s, %s: %d\n", key.against, key.verdict, key.cause, len(grouped[key]))
		for _, finding := range grouped[key] {
			cell := slices.DeleteFunc([]string{finding.Row, finding.Task, string(finding.Column), strconv.Quote(finding.Measure)}, func(part string) bool { return part == "" || part == `""` })
			fmt.Fprintf(output, "  - %s\n", strings.Join(append(cell, finding.Why), " "))
		}
	}
	return restorationInventory(ctx, output, root, replayed, targets, replaced)
}

// restorationTargets are the declines whose restoration a campaign's close holds, each by its key, at the target the
// plan at revision pinned filed it with, and those every revision of the trunk's plan since, its first parents, and the
// plan in the checkout at root, file at theirs, each with the filing it names: a decline filed since whose row has left
// the plan, landed or retired, keeps its target and its filing, which the checkout's plan alone had lost. A key the plan
// left and a later revision files again, as the loop files a decline whose row has landed under the key and the record
// it was found on, is held by that newest filing where it names the record it was filed from (scorecard.Target): the
// older filing is history, which the key's life in the plan keeps (planLives). A decline a later plan holds to another
// target or filing than an earlier one while its row stands, its filing dropped included, one filed again with no record
// named, one checked with no target, and one key held to two targets in one plan (planTargets) have had their target
// moved, and are refused.
func restorationTargets(ctx context.Context, root, pinned string) (map[string]scorecard.Target, error) {
	revisions, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", "--reverse", pinned+"..HEAD", "--", plan.Path)
	if err != nil {
		return nil, err
	}
	targets := map[string]scorecard.Target{}
	held := map[string]string{}
	var standing []string
	take := func(name string, data []byte) error {
		filed, untargeted, err := planTargets(data, name != plan.Path)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		for _, key := range untargeted {
			if target, kept := targets[key]; kept {
				return fmt.Errorf("%s is checked with no target in %s where %s filed %v", key, name, held[key], target)
			}
		}
		for _, key := range slices.Sorted(maps.Keys(filed)) {
			was, kept := targets[key]
			refiled := !slices.Contains(standing, key) && filed[key].Record != ""
			if kept && was != filed[key] && !refiled {
				return fmt.Errorf("%s is held to %v in %s where %s filed %v", key, filed[key], name, held[key], was)
			}
			if !kept || was != filed[key] {
				targets[key], held[key] = filed[key], name
			}
		}
		standing = append(slices.Collect(maps.Keys(filed)), untargeted...)
		return nil
	}
	for _, revision := range append([]string{pinned}, strings.Fields(string(revisions))...) {
		data, err := gitauthority.Query(ctx, root, "show", revision+":"+plan.Path)
		if err != nil {
			return nil, err
		}
		if err := take(revision+":"+plan.Path, data); err != nil {
			return nil, err
		}
	}
	live, err := os.ReadFile(filepath.Join(root, plan.Path))
	if err != nil {
		return nil, err
	}
	if err := take(plan.Path, live); err != nil {
		return nil, err
	}
	return targets, nil
}

// markTimingTargets keeps an explicitly protected request on the timing
// path even when a functional proof produces its serving observation. A
// target filed by a publication later than compared marks nothing: the
// cycle that compares with compared chose its cells before that
// publication filed it, and the publication is held to the cells chosen
// (coverage), so the target's cell is first measured by the next cycle.
func markTimingTargets(root string, compared *scorecard.Record, cells []Selected) error {
	if compared == nil {
		return nil
	}
	before, dated := compared.Published()
	data, err := os.ReadFile(filepath.Join(root, plan.Path))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	targets, _, err := planTargets(data, false)
	if err != nil {
		return err
	}
	for key, target := range targets {
		if filed, known := publication.Published(target.Record); dated && known && filed.After(before) {
			continue
		}
		model, task, sized := compared.ComparisonRequest(key)
		for i, sel := range cells {
			if model.Valid() && sel.Model == model && sel.Kind == task && userSizeValidation(sel.Validation) == sized {
				cells[i].targeted = true
			}
		}
	}
	return nil
}

// planTargets reads each step of the plan document data whose check is validate's gap verifier (openGap), go run
// ./cmd/validate -scorecard -gap <key> -target <value> -filed <filing> as the loop files a decline: the target of each
// key with the filing it names (scorecard.ParseTarget), none where a decline filed before the loop named its filing
// names none, and the keys checked with none. One key at two targets is refused. A plan of another revision is read
// for its checks alone, as landing reads one for its steps, so a field the plan has gained or lost since does not
// refuse it.
func planTargets(data []byte, historical bool) (targets map[string]scorecard.Target, untargeted []string, err error) {
	var document struct {
		Items []struct {
			ID    string `json:"id"`
			Steps []struct {
				ID     string `json:"id"`
				Verify string `json:"verify"`
			} `json:"steps"`
		} `json:"items"`
	}
	if err := json.Unmarshal(data, &document); err != nil {
		return nil, nil, err
	}
	targets = map[string]scorecard.Target{}
	for _, item := range document.Items {
		for _, step := range item.Steps {
			check, err := verifycmd.ParseVerify(step.Verify)
			if err != nil {
				// A broken test in immutable history must not hide another step's
				// filing (SQA-866). Refuse any possible gap command and every
				// malformed live check. Always parse valid commands in full.
				if historical && strings.HasPrefix(strings.TrimSpace(step.Verify), "go test ") &&
					!strings.Contains(step.Verify, "./cmd/validate") && !strings.Contains(step.Verify, "-gap") {
					continue
				}
				return nil, nil, fmt.Errorf("%s/%s: %w", item.ID, step.ID, err)
			}
			for _, segment := range check.Segments {
				fields := segment.Fields
				if len(fields) < 3 || !slices.Equal(fields[:3], []string{"go", "run", "./cmd/validate"}) {
					continue
				}
				key, target := flagValue(fields, "-gap"), flagValue(fields, "-target")
				switch {
				case key == "":
				case target == "":
					untargeted = append(untargeted, key)
				default:
					value, err := strconv.ParseFloat(target, 64)
					if err != nil {
						return nil, nil, fmt.Errorf("%s/%s: %w", item.ID, step.ID, err)
					}
					filed, err := scorecard.ParseTarget(value, flagValue(fields, "-filed"))
					if err != nil {
						return nil, nil, fmt.Errorf("%s/%s: %w", item.ID, step.ID, err)
					}
					if was, held := targets[key]; held && was != filed {
						return nil, nil, fmt.Errorf("%s is held to %v and to %v", key, was, filed)
					}
					targets[key] = filed
				}
			}
		}
	}
	return targets, untargeted, nil
}

// flagValue is the word after name in fields, empty where none follows it.
func flagValue(fields []string, name string) string {
	if at := slices.Index(fields, name); at >= 0 && at+1 < len(fields) {
		return fields[at+1]
	}
	return ""
}
