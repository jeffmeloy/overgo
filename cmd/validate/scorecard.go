package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/envsetting"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
)

// scorecardHeadings names each scorecard column the way a user reads it.
var scorecardHeadings = map[metric.Name]string{
	metric.FirstOutput: "First output",
	metric.Throughput:  "Throughput",
	metric.Quality:     "Held-out quality",
	metric.Failures:    "Failures",
	metric.Load:        "Load",
	metric.PeakMemory:  "Peak memory",
	metric.SetupSteps:  "Setup steps",
}

const (
	// bytesPerGiB renders device memory in the unit users read it in.
	bytesPerGiB = 1 << 30
	// percent renders a failure fraction as users read it.
	percent = 100
	// millisecondsPerSecond renders a wait of a second or more in seconds.
	millisecondsPerSecond = 1000
)

// errHandPublication refuses a scorecard published outside the loop, which would file none of its gaps as rows.
var errHandPublication = errors.New("validate: a scorecard is published by the loop, which files its gaps as rows: " +
	"go run ./cmd/loop -publish-scorecard publishes what is measured, -improve measures first (SQA-648: a record " +
	"published here by hand at 948e194a4 left five Wan reference gaps unfiled)")

// refuseHandPublication refuses a publication this command was not started by the loop for
// (plan.PublishedByTheLoopEnvironment).
func refuseHandPublication(publish bool) error {
	if publish && envsetting.Neutral(plan.PublishedByTheLoopEnvironment, "marks a run the loop started, which files the gaps of what it publishes") == "" {
		return errHandPublication
	}
	return nil
}

// setAsideSiblings sets aside in the store at storeRoot the observations the measurements of the named contended
// attempts, comma-separated, published after them (scorecard.SetAsideSiblings), and says what each set aside.
func setAsideSiblings(ctx context.Context, output io.Writer, storeRoot, named string) error {
	var attempts []artifact.ID
	for field := range strings.SplitSeq(named, ",") {
		attempt, err := artifact.ParseID(strings.TrimSpace(field))
		if err != nil {
			return fmt.Errorf("validate -set-aside-siblings: %w", err)
		}
		attempts = append(attempts, attempt)
	}
	store, err := overgodb.Open(storeRoot)
	if err != nil {
		return err
	}
	aside, err := scorecard.SetAsideSiblings(ctx, store, attempts)
	for _, siblings := range aside {
		fmt.Fprintf(output, "validate -set-aside-siblings: %s was measured beside %s; set aside the %d observation(s) its measurement published after it: %v\n",
			siblings.Attempt, strings.Join(siblings.Competing, ", "), len(siblings.Observations), siblings.Observations)
	}
	return errors.Join(err, store.Close())
}

// writeScorecard prints the scorecard as a table, one row per activated
// model and task, then, when a served model declares an architecture, the
// share of them a declaration alone supports, then every gap with the reason
// no record measures it. With a records directory it then publishes the
// scorecard there and prints what moved since the previous record; a serving
// cell not measured since the record before its cycle (carriedBefore) is printed and published
// with its newest reading, marked carried and dated (scorecard.Record.Carry), a
// row whose model the measured models list leaves out marked so (markUnchosen),
// and a held-out quality whose evaluation the measurement run publishing it says
// failed as the gap it is. The records are those published beside the store at
// storeRoot, whose earlier readings the store judges (scorecard.ReadHistory)
// before the record is published: a publication whose moves could not be read
// would fail after it, and the loop files no gap of a publication that failed
// (publishThenFile).
func writeScorecard(ctx context.Context, store *overgodb.Store, root, storeRoot string, publish bool, output io.Writer) error {
	records := scorecard.Directory(storeRoot)
	var published scorecard.History
	if publish {
		var err error
		if published, err = scorecard.ReadHistory(ctx, store, records); err != nil {
			return err
		}
	}
	current, err := scorecard.Build(ctx, store)
	if err != nil {
		return err
	}
	_, earlier := published.Newest()
	since, carries, err := carriedBefore(ctx, root, published)
	if err != nil {
		return err
	}
	if carries {
		current = current.Carry(since)
	}
	if current.Rows, err = markUnchosen(ctx, store, root, current.Rows); err != nil {
		return err
	}
	if current.Rows, err = withoutFailedEvaluations(ctx, current.Rows); err != nil {
		return err
	}
	if err := printScorecard(ctx, current, root, output); err != nil {
		return err
	}
	if !publish {
		return scorecard.CheckPublishedCoversSurface(ctx, root, records)
	}
	// The record names the machine it was read on (scorecard.Build), which a later run on that machine compares with
	// (reachedFrom).
	if current.Commit, err = revParse(ctx, root, "HEAD"); err != nil {
		return err
	}
	if current.Cycle, err = cycleOf(ctx, current.Commit); err != nil {
		return err
	}
	path, err := scorecard.Publish(records, time.Now(), current)
	if err != nil {
		return err
	}
	// A measurement run's publication names the record it published, by its name and digest, in the run's record: the
	// one record the run answers for (validate -check-cycle).
	if record := recordsOf(ctx).record; record != "" {
		id, err := artifact.IdentifyFile(artifact.KindFile, path)
		if err != nil {
			return err
		}
		if err := plan.RecordPublication(record, filepath.Base(path)+" "+id.DigestHex()); err != nil {
			return err
		}
	}
	if !earlier {
		_, err = fmt.Fprintf(output, "\nPublished %s, the first record: nothing to compare with.\n", path)
		return err
	}
	if moved := movedLines(scorecard.Moves(published.Then(current))); len(moved) != 0 {
		_, err = fmt.Fprintf(output, "\nPublished %s. Since the previous record:\n%s\n", path, strings.Join(moved, "\n"))
		return err
	}
	_, err = fmt.Fprintf(output, "\nPublished %s: nothing moved since the previous record.\n", path)
	return err
}

// reachedFrom is the scorecard a run at head is compared with: the newest published beside the store of a commit other
// than head, never head's own, whose contracts its re-measurement joins and against which it chooses and reaches the
// cells it measures (reachedCells, Plan.Chosen). A cycle whose cells failed publishes all the same, and its retry at the
// commit had compared with that partial record: it reached its cells from it, found nothing changed and measured no
// cell, and a failed first reading whose model and task another cell's reading there answered was dropped, while its
// cells phase passed (SQA-524). Head is root's checked-out commit; outside a checkout it is the newest record, and nil
// when none is published. Only a record published on this machine is one (runrecord.ThisMachine): the store a dual boot
// shares holds Windows readings, and a Linux run that reached its cells from a Windows record measured none whose inputs
// stood, leaving 159 Windows readings in the first Linux scorecard (linux-baseline). With no record of this machine every
// cell is measured.
func reachedFrom(ctx context.Context, root, storeRoot string) (*scorecard.Record, error) {
	checkedOut, _ := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	head := strings.TrimSpace(string(checkedOut))
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return nil, err
	}
	history, err := scorecard.OpenHistory(ctx, storeRoot)
	if err != nil {
		return nil, err
	}
	return comparedBefore(history, machine, head), nil
}

// comparedBefore is the record a run at head of machine compares with (reachedFrom): the history's newest of machine at
// another commit, whatever head published since, or the newest of machine where no head is known; nil where none is.
func comparedBefore(history scorecard.History, machine runrecord.Machine, head string) *scorecard.Record {
	for _, record := range slices.Backward(history.Records()) {
		if record.Machine == machine && (head == "" || record.Commit != head) {
			return &record
		}
	}
	return nil
}

// modelNamed answers whether a cell is of the model name names: by the name its scorecard row shows, which a decline's
// row carries in its title, the name of the file the catalog finds it by, or its identity; and, when validation is
// given, whether it is a cell of that validation, the one a decline's metric is read from.
func modelNamed(ctx context.Context, store *overgodb.Store, name, validation string) (func(ModelValidation) bool, error) {
	built, err := scorecard.Build(ctx, store)
	if err != nil {
		return nil, err
	}
	return namedIn(built.Rows, name, validation), nil
}

// namedIn is the cells the name answers to, among the scorecard's rows: a row's name, a weights file's or an identity.
func namedIn(rows []scorecard.Row, name, validation string) func(ModelValidation) bool {
	models := map[artifact.ID]bool{}
	for _, row := range rows {
		if row.Name == name {
			models[row.Model] = true
		}
	}
	return func(cell ModelValidation) bool {
		return (models[cell.Model] || cell.ModelName == name || cell.Model.String() == name) &&
			(validation == "" || cell.Validation == validation)
	}
}

// chosenModels is the models measuredModelsFile beneath root names, each as -model names one, and whether the
// checkout holds the list: without it a full run measures every model. A name no registered model answers to refuses,
// so a misspelt name cannot leave a model out unseen.
// chosenThenBound reads measuredModelsFile against the registered cells, where readList asks (a full run's selection,
// neither -inventory nor -model nor -trained), and only then binds the cells (bindCells): a name no registered model
// answers to is refused before a proof is grounded, a suite read or a model's bytes hashed, and a suite missing besides
// cannot hide it behind its own read error (measured-names-first, SQA-478: the full measurement's preflight at 3fe41bfa0
// refused a retired Gemma name about two minutes in). It gives the list's choice and whether the checkout holds one.
func chosenThenBound(ctx context.Context, root string, store *overgodb.Store, registered []ModelValidation, readList bool) (chosen func(ModelValidation) bool, listed bool, err error) {
	if readList {
		if chosen, listed, err = chosenModels(ctx, store, root, registered); err != nil {
			return nil, false, err
		}
	}
	return chosen, listed, bindCells(ctx, root, store, registered)
}

func chosenModels(ctx context.Context, store *overgodb.Store, root string, registered []ModelValidation) (func(ModelValidation) bool, bool, error) {
	names, listed, err := measuredNames(root)
	if err != nil || !listed {
		return nil, false, err
	}
	built, err := scorecard.Build(ctx, store)
	if err != nil {
		return nil, false, err
	}
	var named []func(ModelValidation) bool
	for _, name := range names {
		each := namedIn(built.Rows, name, "")
		if !slices.ContainsFunc(registered, each) {
			return nil, false, fmt.Errorf("%s names %q, which no registered model answers to", measuredModelsFile, name)
		}
		named = append(named, each)
	}
	// The list chooses among models: a cell of no model, the machine's own, is measured as its reach and its reading
	// say (Plan.Chosen, readBefore).
	return func(cell ModelValidation) bool {
		return !cell.Model.Valid() || slices.ContainsFunc(named, func(each func(ModelValidation) bool) bool { return each(cell) })
	}, true, nil
}

// measuredNames are the names measuredModelsFile beneath root lists, each as -model takes one, and whether the
// checkout holds the list: without it a full run measures every model.
func measuredNames(root string) ([]string, bool, error) {
	var list struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := jsonfile.Decode(filepath.Join(root, filepath.FromSlash(measuredModelsFile)), &list); errors.Is(err, fs.ErrNotExist) {
		return nil, false, nil
	} else if err != nil {
		return nil, false, err
	}
	names := make([]string, len(list.Models))
	for index, model := range list.Models {
		names[index] = model.Name
	}
	return names, true, nil
}

// markUnchosen marks each row whose model the measured models list beneath root leaves out (scorecard.Row.Unchosen),
// read against the registered cells: a full run measures such a model only for its first reading, so its carried
// readings stand dated and are owed no measurement (Plan.Chosen; carried-unselected, SQA-527). Without the list a full
// run measures every model, and no row is marked. A name no model answers to marks nothing here: the run refuses it.
func markUnchosen(ctx context.Context, store *overgodb.Store, root string, rows []scorecard.Row) ([]scorecard.Row, error) {
	// Within a run its cells phase's choice decides, which a change-selected run narrows past the list (runChoice).
	if chosen, recorded, err := runChoice(ctx); err != nil || recorded {
		marked := slices.Clone(rows)
		for index := range marked {
			marked[index].Unchosen = !slices.Contains(chosen, choiceOf(marked[index].Model, marked[index].Task))
		}
		return marked, err
	}
	names, listed, err := measuredNames(root)
	if err != nil || !listed {
		return rows, err
	}
	registered, err := registeredCells(ctx, store)
	if err != nil {
		return nil, err
	}
	return unchosen(rows, registered, names), nil
}

// choiceOf is how a run's record names a model and task its cells were chosen for (plan.MeasurementRun.Chosen).
func choiceOf(model artifact.ID, task recipe.Task) string { return model.String() + " " + string(task) }

// noteChosen tells the measurement run of the phase under ctx (recordsOf) which models and tasks its cells were chosen for, the plan's run and
// background cells, for its publication to read which carried readings the run owes (markUnchosen): a change-selected
// run leaves a listed model's cells it does not reach unchosen (Plan.Chosen), as MOSS's image cell after a change
// confined to cmd/server, whose carried first output the list alone had filed as unmeasured (carried-reached, SQA-527).
func noteChosen(ctx context.Context, output io.Writer, run Plan) {
	path := recordsOf(ctx).record
	if path == "" {
		return
	}
	var chosen []string
	for _, sel := range append(slices.Clone(run.Run), run.Background...) {
		if key := choiceOf(sel.Model, sel.Kind); !slices.Contains(chosen, key) {
			chosen = append(chosen, key)
		}
	}
	if err := plan.RecordChosen(path, chosen); err != nil {
		fmt.Fprintf(output, "validate -run: the run record %s does not keep the cells it chose: %v\n", path, err)
	}
}

// runChoice reads from the measurement run of the phase under ctx (runOf) the models and tasks its cells were chosen
// for, and whether its cells phase recorded them; outside a run there is none.
func runChoice(ctx context.Context) ([]string, bool, error) {
	run, _, err := runOf(ctx)
	return run.Chosen, run.Chosen != nil, err
}

// runOf reads the measurement run of the phase under ctx (recordsOf), and whether there is one: outside a run there is
// none.
func runOf(ctx context.Context) (run plan.MeasurementRun, recorded bool, err error) {
	path := recordsOf(ctx).record
	if path == "" {
		return run, false, nil
	}
	if err := jsonfile.Decode(path, &run); err != nil {
		return plan.MeasurementRun{}, false, fmt.Errorf("validate: the run record %s: %w", path, err)
	}
	return run, true, nil
}

// carriedBefore is when a reading the record publishing now carries was read before (scorecard.Record.Carry): the
// publication of the record before the cycle measuring it, none where no record was. The record before the cycle is the
// newest published before the earliest run of a cell the measurement run under ctx at the checkout's HEAD measured or
// credited ended (plan.CellProgress.EarliestEnd), as its cells phase kept it once every cell had passed; outside such a
// run, the newest record published. A cycle keeps the credit of each cell that passed under the inputs and the reach it
// has now across its runs, each of which publishes (cellCredit): carried from its record before, every cell 615967c66's
// run credited from the run before it read as carried, 165 readings, and the close, which finds a carried reading, could
// follow no run after one that published.
func carriedBefore(ctx context.Context, root string, published scorecard.History) (time.Time, bool, error) {
	previous, earlier := published.Newest()
	if !earlier {
		return time.Time{}, false, nil
	}
	since, carries := previous.Published()
	run, recorded, err := runOf(ctx)
	if err != nil || !recorded {
		return since, carries, err
	}
	head, err := revParse(ctx, root, "HEAD")
	if err != nil || run.Commit != head {
		return since, carries, err
	}
	var cycle time.Time
	for _, phase := range slices.Backward(run.Phases) {
		if phase.Name == plan.PhaseCells {
			if phase.Passed && phase.Cells != nil {
				cycle = phase.Cells.EarliestEnd
			}
			break
		}
	}
	if cycle.IsZero() {
		return since, carries, nil
	}
	since, carries = time.Time{}, false
	for _, record := range published.Records() {
		if at, ok := record.Published(); ok && at.Before(cycle) && (!carries || at.After(since)) {
			since, carries = at, true
		}
	}
	return since, carries, nil
}

// cycleOf is the commit the record a publication at head writes names as its cycle (scorecard.Record.Cycle): head, when
// the measurement run of the phase under ctx (runOf) is at head and its newest cells phase passed, or was credited from
// the interrupted run of its key, which had passed. None outside a run, for a run at another commit, and after cells
// that did not pass, whose publication the loop makes all the same (reachedFrom).
func cycleOf(ctx context.Context, head string) (string, error) {
	run, recorded, err := runOf(ctx)
	if err != nil || !recorded || run.Commit != head {
		return "", err
	}
	for _, phase := range slices.Backward(run.Phases) {
		if phase.Name == plan.PhaseCells {
			if phase.Passed || phase.Credited {
				return head, nil
			}
			return "", nil
		}
	}
	return "", nil
}

// unchosen is the rows with each marked Unchosen whose model none of names answers to, as -model reads a name: by the
// name its row shows, the name of the file the catalog finds it by, or its identity, or whose registered cells for the
// row's task are all operator-owned (never run by a measurement cycle).
func unchosen(rows []scorecard.Row, registered []ModelValidation, names []string) []scorecard.Row {
	named := make([]func(ModelValidation) bool, len(names))
	for index, name := range names {
		named[index] = namedIn(rows, name, "")
	}
	marked := slices.Clone(rows)
	for index := range marked {
		row := &marked[index]
		cells := append([]ModelValidation{{Model: row.Model}}, slices.DeleteFunc(slices.Clone(registered), func(cell ModelValidation) bool { return cell.Model != row.Model })...)
		taskCells := slices.DeleteFunc(slices.Clone(registered), func(cell ModelValidation) bool { return cell.Model != row.Model || cell.Kind != row.Task })
		operatorOwned := len(taskCells) > 0 && !slices.ContainsFunc(taskCells, func(cell ModelValidation) bool { return !cell.OperatorOnly })
		row.Unchosen = operatorOwned || !slices.ContainsFunc(named, func(each func(ModelValidation) bool) bool { return slices.ContainsFunc(cells, each) })
	}
	return marked
}

// openGap fails while the gap key names is open on the scorecard the store
// holds now, compared with the measurements published before it: the verifier
// of the row the loop proposed for the gap. A decline's key names one cell and
// target is the value it is to be restored to, which the row carries from the
// cycle that first found the decline, with the record whose decline it was filed
// from; the gap is closed when the cell is back at it, read under the conditions
// of the reading that filing, or where it names none the history, says set it
// (scorecard.History.Restored). A key that names no gap the
// scorecard can propose fails too: it would read as closed for ever. The
// measurements are those published beside the store at storeRoot, as the store
// judges them now (scorecard.ReadHistory).
func openGap(ctx context.Context, store *overgodb.Store, root, storeRoot, key string, target *scorecard.Target, output io.Writer) error {
	if !scorecard.KnownGapKey(key) {
		return fmt.Errorf("%q names no gap: a gap key is scorecard, a kind of gap and a task, or the decline of one cell, as the row the loop proposed carries it", key)
	}
	current, err := scorecard.Build(ctx, store)
	if err != nil {
		return err
	}
	// A reference gap is judged only on a machine one of its references was measured on: elsewhere it is never filed,
	// and would read as closed (references-by-machine).
	if err := current.JudgesReference(key); err != nil {
		return err
	}
	// The rows are read as the scorecard publishes them, a model the list leaves out marked so (markUnchosen).
	if current.Rows, err = markUnchosen(ctx, store, root, current.Rows); err != nil {
		return err
	}
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
	if err != nil {
		return err
	}
	if target != nil {
		targets := map[string]scorecard.Target{key: *target}
		// The code judged is the checkout's: a checkout git cannot read judges none, and no control stands for it. The
		// replacements are decided for the rows the store reads now (scorecard.History.Live), the ones the gap judges, not
		// for the newest publication's: one that held the key had closed a gap the store reads regressed (SQA-854).
		head, _ := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
		replaced, err := replacedRestorations(ctx, root, store, history.Live(current.Rows), targets, strings.TrimSpace(string(head)), restorationPlan)
		if err != nil {
			return err
		}
		if err := claimLines(ctx, output, store); err != nil {
			return err
		}
		replacementLines(output, replaced)
		if err := history.WithReplacements(replaced).Restored(current.Rows, targets); err != nil {
			return err
		}
		_, err = fmt.Fprintf(output, "%s is closed.\n", key)
		return err
	}
	gaps := current.Gaps(scorecard.Reference(history.Then(scorecard.Record{})))
	if at := slices.IndexFunc(gaps, func(gap scorecard.Gap) bool { return gap.Key == key || slices.Contains(gap.Aliases, key) }); at >= 0 {
		return fmt.Errorf("%s is open:\n%s", key, gaps[at].Detail)
	}
	_, err = fmt.Fprintf(output, "%s is closed.\n", key)
	return err
}

// movedLines prints what moved to the record being published since the one before it, as the scorecard compares them
// (scorecard.Moves), one line a move: a row that is new or gone, a cell that gained or lost its measure, one the
// comparison cannot judge and why, and a change on one contract with its difference. The publication had compared the
// rows with the earlier readings of every record before it in a comparison of its own: it printed as gone each row that
// had left an earlier record, not the one before it, and a line for each earlier held-out contract. Over the 58 records
// published by 2026-12-11 it would have printed 422 lines, 9 of them rows gone that had left long before, where the
// comparison moves 34 and none gone (scorecard-history-boundary/one-comparison).
func movedLines(moves []scorecard.Move) []string {
	lines := make([]string, len(moves))
	for index, move := range moves {
		row := "- " + move.Name + " " + move.Task
		cell := row + ", " + scorecardHeadings[move.Column] + promptText(move.Prompt)
		switch move.Kind {
		case scorecard.MoveAdded:
			lines[index] = row + ": new"
		case scorecard.MoveRemoved:
			lines[index] = row + ": gone"
		case scorecard.MoveMeasured:
			lines[index] = fmt.Sprintf("%s: now measured, %.4g %s", cell, move.After, move.Unit)
		case scorecard.MoveUnmeasured:
			lines[index] = cell + ": no longer measured: " + move.Reason
		case scorecard.MoveUnknown:
			lines[index] = cell + ": " + move.Reason
		case scorecard.MoveChanged:
			lines[index] = fmt.Sprintf("%s: %.4g to %.4g %s (%+.4g)", cell, move.Before, move.After, move.Unit, move.After-move.Before)
		}
	}
	return lines
}

// presetText is what a generated picture's or clip's time was a time of, after it: its preset where its attempts
// recorded one, and nothing for any other cell.
func presetText(column metric.Name, cell scorecard.Cell) string {
	if column != metric.FirstOutput || !cell.Preset.Ran() {
		return ""
	}
	return " (" + cell.Preset.String() + ")"
}

// promptText names the prompt of the length given a longer prompt's first output was read at,
// and nothing for every other cell, whose length is zero.
func promptText(prompt int) string {
	if prompt == 0 {
		return ""
	}
	return fmt.Sprintf(" at a %d-token prompt", prompt)
}

// printScorecard writes the record's table, the declaration share, the gaps and the notes beneath them: among them, each
// workflow reference none of the record's readings is compared with, since no reference of its model and task stands
// on the record's machine (scorecard.Record.WorkflowReferenceNotes).
func printScorecard(ctx context.Context, record scorecard.Record, root string, output io.Writer) error {
	rows := record.Rows
	share := ""
	if slices.ContainsFunc(rows, func(row scorecard.Row) bool { return row.Architecture != "" }) {
		packages, err := inferencesurface.Packages(ctx, root)
		if err != nil {
			return err
		}
		named, err := inferencesurface.ServingNames(packages)
		if err != nil {
			return err
		}
		share = "\n" + declarationShare(rows, named)
	}
	var table strings.Builder
	table.WriteString("| Model | Task |")
	for _, column := range metric.Columns {
		table.WriteString(" " + scorecardHeadings[column] + " |")
	}
	table.WriteString("\n| --- | --- |" + strings.Repeat(" --- |", len(metric.Columns)) + "\n")
	var gaps, inapplicable []string
	for _, row := range rows {
		name := row.Name
		if row.Base != "" {
			name += ", trained from " + row.Base
		}
		fmt.Fprintf(&table, "| %s | %s |", name, row.Task)
		for _, column := range metric.Columns {
			cell := row.Cells[column]
			var text strings.Builder
			text.WriteString(cellText(column, cell) + presetText(column, cell))
			// A chat model's first output and peak memory at its longer prompts follow its own.
			for _, length := range row.LengthCells(column) {
				text.WriteString(fmt.Sprintf("; %s at %d tokens", cellText(column, length), length.Prompt))
			}
			// A video model's reading at the size a person asks for follows the small request's.
			for _, sized := range row.Measured(column) {
				if sized.AtUserSize() {
					text.WriteString(fmt.Sprintf("; %s at the size a person asks for%s", cellText(column, sized), presetText(column, sized)))
				}
			}
			table.WriteString(" " + text.String() + " |")
			line := fmt.Sprintf("- %s %s, %s: %s", row.Name, row.Task, scorecardHeadings[column], cell.Reason)
			switch {
			case cell.NotApplicable:
				inapplicable = append(inapplicable, line)
			case !cell.Measured():
				gaps = append(gaps, line)
			}
		}
		table.WriteString("\n")
	}
	text := table.String() + share
	if len(gaps) != 0 {
		text += "\nGaps:\n" + strings.Join(gaps, "\n") + "\n"
	}
	standing, err := pathStanding(rows)
	if err != nil {
		return err
	}
	samples, err := scorecard.ProtocolSamples()
	if err != nil {
		return err
	}
	uses, err := scorecard.ModelUses()
	if err != nil {
		return err
	}
	text += choiceProtocols(rows, samples) + wordCounting(rows) + standing + useStanding(rows, uses) + record.WorkflowReferenceNotes()
	if len(inapplicable) != 0 {
		text += "\nNot applicable:\n" + strings.Join(inapplicable, "\n") + "\n"
	}
	_, err = io.WriteString(output, text)
	return err
}

// choiceProtocols says how the text models' multiple-choice readings were
// asked for: for each prompting protocol an inference reading with a constant
// answer of chance was scored under, the models read that way and what the
// protocol does. A reading under the chat template is a direct answer, and
// one whose maker published a thinking-mode figure is not to be read against
// that figure. Another task's pipeline shapes its own prompt and is not
// described here.
//
// Where some of a reading's questions were also asked another way, the sample
// is set beside the reading: how many of the same questions each way answers,
// how many the two differ on, what the model's maker publishes for the other
// way, and what ran the sample. Every count is counted from the sample's
// outcomes. A sample for a model that is not on the scorecard, or whose
// reading was not scored under the protocol the sample names, is not shown.
func choiceProtocols(rows []scorecard.Row, samples []scorecard.ProtocolSample) string {
	asked := map[string][]string{}
	for _, row := range rows {
		cell := row.Cells[metric.Quality]
		if _, known := evaluation.ChoiceProtocol(cell.Contract.Protocol); known && row.Task == recipe.TaskInference && cell.Measured() && cell.Constant != nil {
			asked[cell.Contract.Protocol] = append(asked[cell.Contract.Protocol], row.Name)
		}
	}
	var text strings.Builder
	for _, protocol := range slices.Sorted(maps.Keys(asked)) {
		words, _ := evaluation.ChoiceProtocol(protocol)
		text.WriteString(fmt.Sprintf("- %s (%s): %s.\n", protocol, strings.Join(asked[protocol], ", "), words))
	}
	if text.String() == "" {
		return ""
	}
	var beside strings.Builder
	for _, sample := range samples {
		if sample.Task != recipe.TaskInference || !slices.Contains(asked[sample.Protocol], sample.Model) {
			continue
		}
		tally := sample.Tally()
		fmt.Fprintf(&beside, "- %s %s, on %d of its questions: %d right (%.4g ±%.2g), where the %s protocol answers %d of the same %d (%.4g ±%.2g); the two differ on %d questions, %d of them right only this way.",
			sample.Model, sample.Way, tally.Cases, tally.Sample, tally.Share(tally.Sample), tally.SampleNoise,
			sample.Protocol, tally.Reading, tally.Cases, tally.Share(tally.Reading), tally.ReadingNoise,
			tally.ReadingOnly+tally.SampleOnly, tally.SampleOnly)
		if sample.Published != 0 {
			fmt.Fprintf(&beside, " Its maker publishes %.4g for the suite (%s).", sample.Published, sample.PublishedBy)
		}
		fmt.Fprintf(&beside, " Asked: %s. A question and its answer ran to %d tokens on average, and %d of the %d ran to the limit of %d tokens. From %s.\n",
			sample.Asked, tally.MeanTokens, tally.Cut, tally.Cases, sample.Limit, sample.ProducedBy)
	}
	if beside.Len() != 0 {
		text.WriteString("\nA reading's questions asked another way, on a sample too small to stand for the suite:\n" + beside.String())
	}
	return "\nHow the multiple-choice readings were asked for:\n" + text.String()
}

// wordCounting says how each word error rate on the scorecard was counted:
// the readings whose reference and transcript were written one way before
// their words were compared, and the readings counted over the words as each
// side wrote them. The two are not one measure, and a reader who sets a rate
// of one kind against a rate of the other is misled, so each way of counting
// names the readings counted by it. A scorecard with no word error rate says
// nothing.
func wordCounting(rows []scorecard.Row) string {
	counted := map[string][]string{}
	for _, row := range rows {
		cell := row.Cells[metric.Quality]
		if words, rate := evaluation.WordCounting(cell.Contract.Metric, cell.Contract.Protocol); rate && cell.Measured() {
			counted[words] = append(counted[words], fmt.Sprintf("%s %s", row.Name, row.Task))
		}
	}
	var text strings.Builder
	for _, words := range slices.Sorted(maps.Keys(counted)) {
		text.WriteString(fmt.Sprintf("- %s: %s.\n", strings.Join(counted[words], ", "), words))
	}
	if text.Len() == 0 {
		return ""
	}
	return "\nHow the word error rates were counted:\n" + text.String()
}

// pathStanding says, for each held-out reading a served path produced, what
// stands between it and being called the model's: the test that compares the
// path a request takes with a reference output and what it holds, the
// recorded reason no comparison is made, or that none is named, in which case
// a fault in the path would read as the model's score. None named is not
// none made: a test may compare a path that the document does not yet name.
func pathStanding(rows []scorecard.Row) (string, error) {
	comparisons, err := scorecard.PathComparisons()
	if err != nil {
		return "", err
	}
	var compared, deferred, unchecked []string
	for _, row := range rows {
		cell, name := row.Cells[metric.Quality], row.Name+" "+string(row.Task)
		at := slices.IndexFunc(comparisons, func(entry scorecard.PathComparison) bool { return entry.Model == row.Name && entry.Task == row.Task })
		switch {
		case row.PathUnchecked():
			unchecked = append(unchecked, "- "+name)
		case cell.Compared != "" && at >= 0:
			compared = append(compared, fmt.Sprintf("- %s: %s holds %s", name, cell.Compared, comparisons[at].Holds))
		case cell.Uncompared != "" && at >= 0:
			deferred = append(deferred, fmt.Sprintf("- %s: %s; reopened by: %s", name, cell.Uncompared, comparisons[at].Reopens))
		}
	}
	var text strings.Builder
	for _, section := range []struct {
		heading string
		lines   []string
	}{
		{"Held-out readings whose served path a test compares with a reference output:", compared},
		{"Held-out readings whose served path is not compared with a reference, by a recorded decision:", deferred},
		{"Held-out readings for whose served path no comparison with a reference output is named, so that a fault in the path would read as the model's score:", unchecked},
	} {
		if len(section.lines) != 0 {
			text.WriteString("\n" + section.heading + "\n" + strings.Join(section.lines, "\n") + "\n")
		}
	}
	return text.String(), nil
}

// useStanding says, for each model on the scorecard whose recorded use its
// held-out quality does not measure, what the model is for and where its
// documentation says so, what is measured in its place, and what a measure of
// its use needs. A model with a reading is listed apart from one with none,
// whose use is recorded because nothing states it. A model whose reading is
// on another measure than the one its recorded use speaks of is read on its
// use and is not listed, and a use recorded for a model the scorecard does
// not hold is not shown.
func useStanding(rows []scorecard.Row, uses []scorecard.ModelUse) string {
	var beside, unread []string
	for _, row := range rows {
		at := slices.IndexFunc(uses, func(entry scorecard.ModelUse) bool { return entry.Model == row.Name && entry.Task == row.Task })
		if at < 0 {
			continue
		}
		line := fmt.Sprintf("- %s %s: it is for: %s (%s). Measured: %s. A measure of its use needs: %s.", row.Name, row.Task, uses[at].Use, uses[at].Source, uses[at].Measured, uses[at].Needs)
		switch cell := row.Cells[metric.Quality]; {
		case !cell.Measured():
			unread = append(unread, line)
		case cell.OutsideUse != "":
			beside = append(beside, line)
		}
	}
	var text strings.Builder
	for _, section := range []struct {
		heading string
		lines   []string
	}{
		{"Held-out readings that measure something other than what their model is for, by the model's own documentation:", beside},
		{"Models with no held-out reading, and what naming a measure of their use waits on:", unread},
	} {
		if len(section.lines) != 0 {
			text.WriteString("\n" + section.heading + "\n" + strings.Join(section.lines, "\n") + "\n")
		}
	}
	return text.String()
}

// declarationShare states how many served models a declaration alone
// supports: of the models whose activated recipe declares an architecture,
// those whose architecture name selects no serving code. Each architecture
// that does is listed with its models and the files that select it, the
// model-specific code a declaration would replace.
func declarationShare(rows []scorecard.Row, named map[string][]string) string {
	served := map[artifact.ID]bool{}
	models := map[string][]string{}
	alone := 0
	for _, row := range rows {
		if row.Architecture == "" || served[row.Model] {
			continue
		}
		served[row.Model] = true
		if len(named[row.Architecture]) == 0 {
			alone++
			continue
		}
		models[row.Architecture] = append(models[row.Architecture], row.Name)
	}
	var text strings.Builder
	fmt.Fprintf(&text, "Supported by declaration alone: %d of %d served models", alone, len(served))
	if len(models) == 0 {
		return text.String() + ".\n"
	}
	text.WriteString("; the architecture of each other selects serving code by name:\n")
	for _, architecture := range slices.Sorted(maps.Keys(models)) {
		text.WriteString(fmt.Sprintf("- %s (%s): %s\n", architecture, strings.Join(models[architecture], ", "), strings.Join(named[architecture], ", ")))
	}
	return text.String()
}

// cellText renders a measured cell with its unit and what it measures, and
// a gap as a dash; the gap's reason prints below the table. A trained model's
// cell has its base's reading beside it.
func cellText(column metric.Name, cell scorecard.Cell) string {
	text := readingText(column, cell)
	if cell.AgainstBase == nil || !cell.Measured() {
		return text
	}
	base := *cell.AgainstBase
	switch {
	case column == metric.Failures:
		return text + fmt.Sprintf(" (base %.3g%%)", base*percent)
	case cell.Unit == "bytes":
		return text + fmt.Sprintf(" (base %.3g GiB)", base/bytesPerGiB)
	case cell.Unit == "ms" && base >= millisecondsPerSecond:
		return text + fmt.Sprintf(" (base %.3g s)", base/millisecondsPerSecond)
	case cell.Unit == "" || column == metric.Quality:
		return text + fmt.Sprintf(" (base %.4g)", base)
	default:
		return text + fmt.Sprintf(" (base %.4g %s)", base, cell.Unit)
	}
}

// readingText renders a cell's own reading.
func readingText(column metric.Name, cell scorecard.Cell) string {
	switch {
	case cell.NotApplicable:
		return "n/a"
	case !cell.Measured():
		return "—"
	case column == metric.Failures:
		return fmt.Sprintf("%.3g%% (%s)", cell.Value*percent, cell.Label)
	case cell.Unit == "bytes":
		return fmt.Sprintf("%.3g GiB", cell.Value/bytesPerGiB)
	case cell.Unit == "ms" && cell.Value >= millisecondsPerSecond:
		return fmt.Sprintf("%.3g s", cell.Value/millisecondsPerSecond)
	case column == metric.Quality:
		return cell.QualityText()
	case cell.Unit == "":
		return fmt.Sprintf("%.4g", cell.Value)
	default:
		return fmt.Sprintf("%.4g %s", cell.Value, cell.Unit)
	}
}
