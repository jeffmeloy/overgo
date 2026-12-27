package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/scorecard/publication"
	"overgo/internal/strictjson"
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
func writeScorecard(ctx context.Context, store *overgodb.Store, root, storeRoot string, publish, baseline bool, output io.Writer) error {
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
	current.MachineIdentity = plan.MachineIdentity()
	if !baseline {
		current.AvatarPlayback, err = avatarPlayback(ctx, root, current.Machine)
		if err != nil {
			return err
		}
	}
	var phase *plan.MeasurementPhase
	var chosen []string
	if publish {
		if current.Commit, err = revParse(ctx, root, "HEAD"); err != nil {
			return err
		}
		if phase, chosen, err = publishingCells(ctx, current.Commit); err != nil {
			return err
		}
		if phase != nil {
			current.Cycle = current.Commit
			if phase.Cells != nil {
				current.Commands = phase.Cells.Commands
			}
		}
	}
	if since, carries := carriedBefore(published, phase); carries {
		if chosen == nil {
			current = current.Carry(since)
		} else {
			current = current.CarrySelected(since, func(row scorecard.Row, cell scorecard.Cell) bool {
				return slices.Contains(chosen, choiceOf(row.Model, row.Task, cell.AtUserSize()))
			})
		}
	}
	if current.Rows, err = markUnchosen(ctx, store, root, current.Rows); err != nil {
		return err
	}
	if current.Rows, err = withoutFailedEvaluations(ctx, current.Rows); err != nil {
		return err
	}
	if baseline {
		if phase == nil || len(chosen) == 0 || len(current.Commands) == 0 {
			return errors.New("no historical measurements to publish")
		}
		current.Rows = baselineRows(current, chosen)
		if len(current.Rows) == 0 {
			return errors.New("no historical request produced a current reading")
		}
	}
	if err := printScorecard(ctx, current, root, output); err != nil {
		return err
	}
	if !publish {
		count, err := scorecard.PublishedCount(records)
		if err == nil && count == 0 {
			return fmt.Errorf("no published scorecard in %s", records)
		}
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
	if _, earlier := published.Newest(); !earlier {
		_, err = fmt.Fprintf(output, "\nPublished %s, the first record: nothing to compare with.\n", path)
		return err
	}
	history := published.Then(current)
	if declines := declineLines(ctx, root, storeRoot, store, history); len(declines) != 0 {
		if _, err := fmt.Fprintf(output, "\nServing declines against earlier measurements:\n%s\n", strings.Join(declines, "\n")); err != nil {
			return err
		}
	}
	if moved := movedLines(scorecard.Moves(history)); len(moved) != 0 {
		_, err = fmt.Fprintf(output, "\nPublished %s. Since the previous record:\n%s\n", path, strings.Join(moved, "\n"))
		return err
	}
	_, err = fmt.Fprintf(output, "\nPublished %s: nothing moved since the previous record.\n", path)
	return err
}

// The model lane and loop -run-tests already keep each test's whole output,
// including the first failed run beside its latest run. Read only the named
// native browser trials. A controlled browser fixture has no live reading.
func avatarPlayback(ctx context.Context, root string, machine runrecord.Machine) ([]publication.AvatarPlayback, error) {
	trunk, err := processlock.RepositoryTrunkOf(ctx, root)
	if err != nil || trunk.Checkout() == "" {
		return nil, err
	}
	const pkg = "./internal/server"
	dir := filepath.Join(processlock.TestOutput.Path(trunk), gomodule.Declared(root), pkg)
	files, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var trials []publication.AvatarPlayback
	for _, file := range files {
		test, ok := strings.CutSuffix(file.Name(), ".txt")
		test = strings.TrimSuffix(test, ".failed")
		if !ok || test == "" || !landing.PlaybackDeadline(pkg, test) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, file.Name()))
		if err != nil {
			return nil, err
		}
		for line := range strings.Lines(string(data)) {
			raw, found := strings.CutPrefix(line, "=== ATTR  "+test+" avatar-playback ")
			if !found {
				continue
			}
			var trial publication.AvatarPlayback
			if err := strictjson.Decode(strings.NewReader(raw), &trial); err != nil {
				return nil, fmt.Errorf("avatar playback in %s: %w", file.Name(), err)
			}
			if trial.Test != test || trial.Ended.IsZero() || trial.Browser == "" || trial.Device == "" || !trial.Recipe.Valid() || len(trial.Turns) == 0 {
				return nil, fmt.Errorf("incomplete avatar playback in %s", file.Name())
			}
			if trial.Machine == machine && gitauthority.ValidObjectID(trial.Commit) {
				trials = append(trials, trial)
			}
		}
	}
	return trials, nil
}

// baselineRows excludes unrelated observations from a historical publication.
// In particular a user-size comparison conveys nothing about the model's proof.
func baselineRows(record scorecard.Record, chosen []string) []scorecard.Row {
	var rows []scorecard.Row
	for _, row := range record.Rows {
		keeps := func(cell scorecard.Cell) bool {
			return cell.Served() && cell.Measured() && cell.CodeCommit == record.Commit &&
				slices.Contains(chosen, choiceOf(row.Model, row.Task, cell.AtUserSize()))
		}
		retain := func(cells []scorecard.Cell) []scorecard.Cell {
			return slices.DeleteFunc(slices.Clone(cells), func(c scorecard.Cell) bool { return !keeps(c) })
		}
		row.Lengths, row.Warm, row.Heldout = retain(row.Lengths), retain(row.Warm), nil
		row.HostPeaks = retain(row.HostPeaks)
		row.Cells = maps.Clone(row.Cells)
		measured := len(row.Lengths)+len(row.Warm) > 0
		for _, column := range metric.Columns {
			if keeps(row.Cells[column]) {
				measured = true
			} else {
				row.Cells[column] = scorecard.Cell{Reason: "outside the historical measurement"}
			}
		}
		if measured {
			if !slices.Contains(chosen, choiceOf(row.Model, row.Task, true)) {
				row.Stages = nil
			}
			rows = append(rows, row)
		}
	}
	return rows
}

// reachedFrom selects the previous record on this machine. A partial
// publication at HEAD cannot change the contracts used for its retry.
func reachedFrom(ctx context.Context, root, storeRoot string) (*scorecard.Record, error) {
	// A checkout git cannot read names no commit to leave out: the newest record is compared (comparedBefore).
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

// choiceOf identifies the serving readings owed by a cycle. A user-size request and the standard request
// have independent measurements, even where they serve the same model and task.
func choiceOf(model artifact.ID, task recipe.Task, userSize bool) string {
	key := model.String() + " " + string(task)
	if userSize {
		return key + " user-size"
	}
	return key
}

// noteChosen records only the work that produces serving readings before publication. An empty choice
// owes no serving measurements. The measured models list still governs comparison of every standing row.
func noteChosen(ctx context.Context, output io.Writer, run Plan) {
	path := recordsOf(ctx).record
	if path == "" {
		return
	}
	var chosen []string
	for _, sel := range run.Run {
		if !readsServing(sel.Validation) {
			continue
		}
		if key := choiceOf(sel.Model, sel.Kind, userSizeValidation(sel.Validation)); !slices.Contains(chosen, key) {
			chosen = append(chosen, key)
		}
	}
	if err := plan.RecordChosen(path, chosen); err != nil {
		fmt.Fprintf(output, "validate -run: the run record %s does not keep the cells it chose: %v\n", path, err)
	}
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
func carriedBefore(published scorecard.History, phase *plan.MeasurementPhase) (time.Time, bool) {
	previous, earlier := published.Newest()
	if !earlier {
		return time.Time{}, false
	}
	if phase == nil || phase.Cells == nil || phase.Cells.EarliestEnd.IsZero() {
		return previous.Published()
	}
	cycle := phase.Cells.EarliestEnd
	var since time.Time
	var carries bool
	for _, record := range published.Records() {
		if at, ok := record.Published(); ok && at.Before(cycle) && (!carries || at.After(since)) {
			since, carries = at, true
		}
	}
	return since, carries
}

// publishingCells reads the latest cells phase and its serving choice together. A failed retry still
// owes its chosen measurements but earns no credit from an earlier pass or a run at another commit.
func publishingCells(ctx context.Context, head string) (*plan.MeasurementPhase, []string, error) {
	run, recorded, err := runOf(ctx)
	if err != nil || !recorded || run.Commit != head {
		return nil, nil, err
	}
	for _, phase := range slices.Backward(run.Phases) {
		if phase.Name == plan.PhaseCells {
			if phase.Passed || phase.Credited {
				return &phase, run.Chosen, nil
			}
			return nil, run.Chosen, nil
		}
	}
	return nil, nil, nil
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

// readHere refuses the gap key while a reading that closes it, one of answers, is not of the code the checkout at root
// holds. A baseline read again today at an old commit is the store's newest reading, and had closed the gap of a HEAD
// nobody had measured (SQA-939).
func readHere(ctx context.Context, store *overgodb.Store, root, storeRoot, key string, answers []scorecard.Answer) error {
	if len(answers) == 0 {
		return nil
	}
	code := commandReach(ctx, root)
	uncommitted, err := code.uncommitted()
	if err != nil {
		return fmt.Errorf("%s is open: the checkout its readings are judged for cannot be read: %w", key, err)
	}
	if code.kept, err = processlock.RepositoryTrunkOf(ctx, root); err != nil {
		return err
	}
	var registered []ModelValidation
	credit := &cellCredit{}
	memo := discovery.LoadMemo(ctx, store)
	if err := memo.Unread(); err != nil {
		return err
	}
	if slices.ContainsFunc(answers, func(answer scorecard.Answer) bool {
		return answer.Cell.Served() || answer.Row.Task == recipe.TaskInference
	}) {
		path := recordsOf(ctx).credit
		if path == "" && code.kept.Checkout() != "" {
			path = processlock.CycleCredit.Path(code.kept)
		}
		inputs := cellCode(ctx, root, storeRoot, func() (*codeReach, error) { return code, nil }, map[string]string{})
		if credit, err = openCellCredit(path, storeRoot, inputs); err != nil {
			return err
		}
		if registered, err = registeredOver(ctx, store, memo); err != nil {
			return err
		}
	}
	var stale []string
	for _, answer := range answers {
		cells := takenBy(registered, answer)
		if err := bindOver(ctx, root, store, cells, memo); err != nil {
			return err
		}
		why, err := code.movedSince(cells, storeRoot, answer.Cell, uncommitted)
		if err == nil && why == "" {
			why, err = credit.servedHere(ctx, store, cells, answer.Cell)
		}
		if err != nil {
			return err
		}
		if why != "" {
			stale = append(stale, fmt.Sprintf("- %s %s %s reads %s, but that reading %s", answer.Row.Name, answer.Row.Task, answer.Column,
				strings.TrimSpace(fmt.Sprintf("%.9g %s", answer.Cell.Value, answer.Cell.Unit)), why))
		}
	}
	if len(stale) == 0 {
		return nil
	}
	return fmt.Errorf("%s is open: what would close it was not read from the code this checkout holds or under its current inputs:\n%s", key, strings.Join(stale, "\n"))
}

// servedHere checks an answering cell's driver and the reads of its
// measurement. A manifest evaluation has its own plan and no serving attempts.
func (credit *cellCredit) servedHere(ctx context.Context, store artifact.Reader, cells []ModelValidation, reading scorecard.Cell) (string, error) {
	if !reading.Environment.Valid() {
		return "has no recorded environment", nil
	}
	environment, err := runrecord.RequireEnvironment(ctx, store, reading.Environment)
	if err != nil {
		return "", err
	}
	device := !environment.Libraries.IsZero() || environment.Backend == "cuda"
	if device && (reading.Driver == "" || reading.Driver != environment.Libraries.Driver || reading.Driver != devicelibraries.DriverReport()) {
		return fmt.Sprintf("was measured under driver %q, not the current driver", reading.Driver), nil
	}
	if !reading.Served() && reading.Source.Kind() == artifact.KindEvaluation {
		if why, err := decoderChanged(ctx, store, reading.Source); err != nil || why != "" {
			return why, err
		}
	}
	for _, cell := range cells {
		end, kept := credit.Cells[cellIdentity(cell)]
		// A manifest may have measured this suite independently. Only the
		// worker that returned this record can speak for its external reads.
		if !kept || !reading.Served() && !slices.Contains(end.Attempts, reading.Source) {
			continue
		}
		if !device {
			// Host measurements have no device dependency. Still require
			// any external programs they recorded to stand.
			if moved, err := credit.moved(end.Reads, end.Ended); err != nil || moved != "" {
				return "no longer has the same inputs: " + moved, err
			}
			continue
		}
		if reading.Served() {
			if !slices.Contains(end.Attempts, reading.Source) {
				continue
			}
			for _, attempt := range reading.RepeatSources[:reading.RunRepeats] {
				if !slices.Contains(end.Attempts, attempt) {
					return "has no current runtime evidence for a contributing attempt", nil
				}
			}
		}
		if pass, _, why, err := credit.judged(cell); err != nil || !pass {
			return "has no current measurement on this machine: " + why, err
		}
		return "", nil
	}
	if device && reading.Served() {
		return "has no machine and runtime evidence for its serving attempt", nil
	}
	return "", nil
}

// decoderChanged checks the decoder held by a manifest's evaluation plan.
// These runs need no cycle entry and pictures alone need no video decoder.
func decoderChanged(ctx context.Context, store artifact.Reader, source artifact.ID) (string, error) {
	plan, err := evaluation.ReadingPlan(ctx, store, source)
	if err != nil {
		return "", err
	}
	var tool artifact.ID
	for _, input := range plan.Bindings().Media {
		if input.Decode.Format != "ffmpeg" {
			continue
		}
		if !tool.Valid() {
			path, err := media.FFmpeg()
			if err != nil {
				return "", err
			}
			tool, err = artifact.IdentifyFile(artifact.KindFile, path)
			if err != nil {
				return "", err
			}
		}
		if input.Decode.Tool != tool {
			return "used another FFmpeg decoder", nil
		}
	}
	return "", nil
}

// takenBy matches a serving request by size and a benchmark by its suite and protocol.
func takenBy(registered []ModelValidation, answer scorecard.Answer) []ModelValidation {
	var cells []ModelValidation
	for _, cell := range registered {
		if cell.Model != answer.Row.Model || cell.Kind != answer.Row.Task {
			continue
		}
		if answer.Cell.Served() {
			if !readsServing(cell.Validation) || userSizeValidation(cell.Validation) != answer.Cell.AtUserSize() {
				continue
			}
		} else {
			contract := answer.Cell.Contract
			if !benchmark(cell) || !ofFamily(contract.Suite, cell.Validation) || cell.Protocol != "" && cell.Protocol != contract.Protocol {
				continue
			}
			cell.Protocol = contract.Protocol
		}
		cells = append(cells, cell)
	}
	return cells
}

// movedSince says why reading is not of the code the checkout holds, nothing where it is: it names no commit, or one HEAD
// neither is nor descends from, or a change since moves a command that takes it, by the rule a cycle chooses its cells by
// (codeReach.reaches). The command is, of a serving reading, each of cells, the ones that take it (takenBy), and of a
// benchmark's or an evaluation's, which no covered run reads, cmd/evaluate. The changes uncommitted are judged by all a
// command builds, since no covered run read them.
func (code *codeReach) movedSince(cells []ModelValidation, storeRoot string, reading scorecard.Cell, uncommitted []string) (string, error) {
	commit := reading.CodeCommit
	if commit == "" {
		return "names no commit of the code it ran", nil
	}
	if _, err := gitauthority.Query(code.ctx, code.root, "merge-base", "--is-ancestor", commit, "HEAD"); err != nil {
		return fmt.Sprintf("is of %.12s, which is no commit the checkout's HEAD descends from: %v", commit, err), nil
	}
	changed, err := code.changed(commit)
	if err != nil {
		return "", err
	}
	if !reading.Served() {
		cells = []ModelValidation{{}}
	} else if len(cells) == 0 {
		return fmt.Sprintf("is of %.12s, and no registered cell takes it now, so what moves it is not known", commit), nil
	}
	for _, cell := range cells {
		args, digest := []string{"run", "./cmd/evaluate"}, ""
		if reading.Served() {
			if args, digest, err = boundCommand(cell, storeRoot); err != nil {
				return fmt.Sprintf("is of %.12s, and its command cannot be formed now: %v", commit, err), nil
			}
		}
		why, err := code.reaches(cell, args, digest, commit, changed)
		if err != nil {
			return "", err
		}
		if why != "" {
			return fmt.Sprintf("is of %.12s, and since then %s", commit, why), nil
		}
		if why, err = code.readsChanged(cell, args, uncommitted); why == "" && err == nil {
			why, err = code.movedBy(commandBuild(args), "HEAD", "HEAD", uncommitted, nil)
		}
		if err != nil {
			return "", err
		}
		if why != "" {
			return fmt.Sprintf("is of %.12s, and the checkout holds changes not committed: %s", commit, why), nil
		}
	}
	return "", nil
}

// openGap fails while the gap key names is open on the scorecard the store
// holds now, compared with the measurements published before it: the verifier
// of the row the loop proposed for the gap. A decline's key names one cell and
// target is the value it is to be restored to, which the row carries from the
// cycle that first found the decline, with the record whose decline it was filed
// from; the gap is closed when the cell is back at it, read under the conditions
// of the reading that filing, or where it names none the history, says set it
// (scorecard.History.Restored). A key that names no gap the
// scorecard can propose fails too: it would read as closed for ever. A gap no reading shows open is closed only by
// readings of the code the checkout at root holds (readHere), or by an approved matched control, judged for that code by
// itself (recordStands). The measurements are those published beside the store at storeRoot, as the store
// judges them now (scorecard.ReadHistory).
func openGap(ctx context.Context, store *overgodb.Store, root, storeRoot, key string, target *scorecard.Target, output io.Writer) error {
	if !scorecard.KnownGapKey(key) {
		return fmt.Errorf("%q names no gap: a gap key is scorecard, a kind of gap and a task, or the decline of one cell, as the row the loop proposed carries it", key)
	}
	current, err := scorecard.Build(ctx, store)
	if err != nil {
		return err
	}
	current.MachineIdentity = plan.MachineIdentity()
	// The rows are read as the scorecard publishes them, a model the list leaves out marked so (markUnchosen).
	if current.Rows, err = markUnchosen(ctx, store, root, current.Rows); err != nil {
		return err
	}
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(storeRoot))
	if err != nil {
		return err
	}
	if scorecard.WorkflowKey(key) {
		answers, err := acceptedWorkflows(ctx, root, history, current, key, output)
		if err != nil {
			return err
		}
		if len(answers) != 0 {
			if err := readHere(ctx, store, root, storeRoot, key, answers); err != nil {
				return err
			}
			_, err = fmt.Fprintf(output, "%s is closed at the accepted value.\n", key)
			return err
		}
		if err := current.JudgesReference(key); err != nil {
			return err
		}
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
		answers := current.Answers(key)
		if slices.ContainsFunc(replaced, func(one scorecard.ReplacedRestoration) bool { return one.Outcome == scorecard.ReplacementRestored }) {
			answers = nil
		}
		if err := readHere(ctx, store, root, storeRoot, key, answers); err != nil {
			return err
		}
		_, err = fmt.Fprintf(output, "%s is closed.\n", key)
		return err
	}
	gaps := current.Gaps(scorecard.Reference(history.Then(scorecard.Record{})))
	if at := slices.IndexFunc(gaps, func(gap scorecard.Gap) bool { return gap.Key == key || slices.Contains(gap.Aliases, key) }); at >= 0 {
		return fmt.Errorf("%s is open:\n%s", key, gaps[at].Detail)
	}
	if err := readHere(ctx, store, root, storeRoot, key, current.Answers(key)); err != nil {
		return err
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
		case scorecard.MoveEnvironment:
			lines[index] = cell + ": environment change, " + move.Reason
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
		if column == metric.PeakMemory {
			table.WriteString(" Peak device memory |")
		} else {
			table.WriteString(" " + scorecardHeadings[column] + " |")
		}
	}
	table.WriteString(" Peak host memory |\n| --- | --- | --- |" + strings.Repeat(" --- |", len(metric.Columns)) + "\n")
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
		fmt.Fprintf(&table, " %s |\n", hostPeakText(row.HostPeaks))
	}
	table.WriteString("\nPeak host memory covers the recipe process from startup through its first request, excluding child processes. Prior values are from matching attempts.\n")
	for _, trial := range record.AvatarPlayback {
		fmt.Fprintf(&table, "\nAvatar playback %s at %.12s, %s, %s, %s, %s, machine hold %q",
			trial.Test, trial.Commit, trial.Ended.Format(time.RFC3339), trial.Machine, trial.Device, trial.Browser, trial.Hold)
		if trial.Failed {
			table.WriteString(" (trial failed)")
		}
		table.WriteByte('\n')
		for _, turn := range trial.Turns {
			fmt.Fprintf(&table, "- %s %dx%d, %d samples at %d Hz, %d unique of %d paints in %s, %.2f fps observed, %.2f effective (target %d), %d late beyond one frame, max late %s, sync error %s, drift %s, %d PCM gaps\n",
				turn.Name, turn.Width, turn.Height, turn.Samples, turn.Rate, turn.Unique, turn.Frames, turn.Span,
				turn.FPS, turn.EffectiveFPS, turn.Target, turn.Missed, turn.Late, turn.WorstSync, turn.Drift, turn.Gaps)
		}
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

func hostPeakText(peaks []scorecard.Cell) string {
	var readings []string
	for _, peak := range peaks {
		text := "unknown"
		if peak.Measured() {
			text = cellText(metric.PeakHostMemory, peak)
			if len(peak.Repeats) > 1 {
				text += fmt.Sprintf(" (prior %.3g GiB)", peak.Repeats[1]/bytesPerGiB)
			}
		}
		if peak.AtUserSize() {
			text += " at the size a person asks for"
		}
		readings = append(readings, text)
	}
	if len(readings) == 0 {
		return "unknown"
	}
	return strings.Join(readings, ", ")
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
