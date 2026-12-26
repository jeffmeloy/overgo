package scorecard

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/scorecard/publication"
	"overgo/internal/tensorstats"
)

const (
	recordDirectoryMode fs.FileMode = 0o755
	recordMode          fs.FileMode = 0o644
)

// Record is a scorecard with its publication identity and measured rows.
type Record publication.Record[Row]

// Directory is where the scorecards of the store at root are published.
func Directory(root string) string { return publication.Directory(root) }

// Publish writes the record as the directory's newest, named by when it was
// published, and returns its path. A record with a cell that no record
// measures and no reason explains is refused, and nothing is written.
func Publish(directory string, published time.Time, record Record) (string, error) {
	if err := record.explained(); err != nil {
		return "", err
	}
	if err := os.MkdirAll(directory, recordDirectoryMode); err != nil {
		return "", err
	}
	path := filepath.Join(directory, publication.Name(published))
	return path, jsonfile.Write(path, record, recordMode)
}

// readRecords reads every record published in directory, oldest first, as published: a serving reading the store has
// set aside since stands in it. Outside the package they reach a caller only judged, as a History (ReadHistory); the
// web UI's history, the README and the record a run reaches its cells from had read them raw, so a reading set aside
// after its record was published stood as a move, a measured figure and a cell read already (SQA-764). A record with
// an unexplained cell is refused, so nothing is judged or proposed from it.
func readRecords(directory string) ([]Record, error) {
	names, err := recordNames(directory)
	if err != nil {
		return nil, err
	}
	var records []Record
	for _, name := range names {
		data, err := os.ReadFile(filepath.Join(directory, name))
		if err != nil {
			return nil, err
		}
		published, err := publication.Decode[Row](name, data)
		if err != nil {
			return nil, err
		}
		record := Record(published)
		if err := record.explained(); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		records = append(records, record)
	}
	return records, nil
}

// PublishedCount is how many records are published in directory, counted by the names Publish gives them: a cycle
// reads it to tell a record published while it ran, and it holds no reading to compare (History).
func PublishedCount(directory string) (int, error) {
	names, err := recordNames(directory)
	return len(names), err
}

// recordNames are the names of the records published in directory, oldest first; an absent directory has none.
func recordNames(directory string) ([]string, error) {
	entries, err := os.ReadDir(directory)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var names []string
	for _, entry := range entries {
		if publication.Matches(entry.Name()) {
			names = append(names, entry.Name())
		}
	}
	return names, nil
}

// Published returns the time of publication for a record read from disk.
func (record Record) Published() (time.Time, bool) { return publication.Published(record.Name) }

// Carry is the record with each serving cell whose newest attempt started before since, when the record before the
// cycle publishing it was published (cmd/validate carriedBefore), marked Carried: its newest reading, dated by its
// newest attempt, and not measured by the cycle. A cell so read once became a gap, so a record published between two full measurement runs blanked every cell not
// read again (two of 2026-11-11 were withdrawn for it); the owner's answer to speed-table-run (2026-11-13) has a
// record hold each cell's newest reading, dated. A comparison reads a carried cell as the reading it repeats, which
// readingsOf counts once by its source. A trained model is measured once, so its reading stands unmarked.
func (record Record) Carry(since time.Time) Record {
	return record.CarrySelected(since, func(Row, Cell) bool { return true })
}

// CarrySelected applies Carry to readings owed by this cycle. Every other reading still participates
// in comparison and keeps its original source and measurement date.
func (record Record) CarrySelected(since time.Time, owed func(Row, Cell) bool) Record {
	record.Rows = slices.Clone(record.Rows)
	for index := range record.Rows {
		row := &record.Rows[index]
		if row.MeasuredOnce {
			continue
		}
		carry := func(cell Cell) Cell {
			if cell.Newest != 0 && cell.Newest < since.UnixNano() && owed(*row, cell) {
				cell.Carried = true
			}
			return cell
		}
		row.Cells = maps.Clone(row.Cells)
		for column, cell := range row.Cells {
			row.Cells[column] = carry(cell)
		}
		row.Lengths, row.Warm = slices.Clone(row.Lengths), slices.Clone(row.Warm)
		for index, cell := range row.Lengths {
			row.Lengths[index] = carry(cell)
		}
		for index, cell := range row.Warm {
			row.Warm[index] = carry(cell)
		}
	}
	return record
}

// NotEvaluated is the record with each held-out quality whose evaluation failed this run, as failed says of its model and
// contract (its suite and protocol), said to be unmeasured: a gap, never a reading, where the older value would read as holding. Age says nothing of a
// quality, since a run asks a model only what the store holds no answer to, so this reads a failed evaluation and not a
// time. A model's other suites are left out as a longer prompt's cell is.
func (record Record) NotEvaluated(failed func(model artifact.ID, contract Contract) bool) Record {
	record.Rows = slices.Clone(record.Rows)
	for index := range record.Rows {
		row := &record.Rows[index]
		if cell := row.Cells[metric.Quality]; cell.Measured() && failed(row.Model, cell.Contract) {
			row.Cells = maps.Clone(row.Cells)
			row.Cells[metric.Quality] = gap(fmt.Sprintf("not measured by this run: its evaluation on %s failed, and the reading before it was %s", cell.Contract.Suite, cell.QualityText()))
		}
		row.Heldout = slices.DeleteFunc(slices.Clone(row.Heldout), func(cell Cell) bool { return failed(row.Model, cell.Contract) })
	}
	return record
}

// explained refuses a row without a cell for every column, and a cell that
// neither names the record that measured it nor states why none does.
func (record Record) explained() error {
	for _, row := range record.Rows {
		for _, column := range metric.Columns {
			if cell := row.Cells[column]; !cell.Source.Valid() && cell.Reason == "" {
				return fmt.Errorf("scorecard: %s %s, %s: no record measures the cell and no reason explains it", row.Name, row.Task, column)
			}
		}
	}
	return nil
}

// Reference is what the cells of the history's newest record are judged against: its earlier
// measurements (Earlier), with each cell of a column that a repeat of the same work
// reads differently replaced by what the cell's own readings say of it. A reading the
// store has set aside since its record was published is none of them (History).
//
// A cell's readings are the values the earlier records hold for it on its contract (a
// serving cell's under any of its model's recipes), environment and direction, each
// source once and oldest first, the newest referenceWindow of them; a zero, a reading
// that sampled nothing, is none. Its value is the best level they held, a level being the
// median of levelReadings consecutive readings: one reading far from its neighbours is
// no level, an improvement is one once two readings hold it, and a run of small
// declines is judged against where the cell stood before them, not against the
// reading before the last. The allowance starts at noiseMultiple times the median
// consecutive distance. A confirmed faster level can narrow it (bestLevel).
// Fewer than fewestReadings say neither, and a cell whose records hold fewer is
// judged the same way by its own attempts (Cell.Repeats), the newest referenceWindow a
// measurement read under its environment, runtime policy and preset, so a run that measured
// a cell fewestReadings times or more judges it from that run on. One with fewer of those
// too holds its newest value and is Unknown, never holding, and allowed nothing another
// cell's readings or the scorecard's printed digits say (fewestReadings). A level
// leaves with the window, so a decline that stands is a decline until then. A held-out
// quality repeats to the digit, so it has no noise to take a median over: it is judged
// against the best of the same newest readings (held), allowed no more than its logits
// state (Cell.allows). Nil when no record is earlier.
func Reference(history History) *Record {
	reference := Earlier(history)
	if reference == nil {
		return nil
	}
	reference.judge(history.records[:len(history.records)-1], false)
	return reference
}

// judge gives each of the record's cells, as a reference, what it holds and how far a later reading may move from it,
// read from the readings earlier holds of it (judged, held). A frozen reference keeps each value as its record published
// it and takes from earlier only what each repeated cell is allowed, so the readings earlier stops at decide the
// allowance and no later level moves the value; a rolling one holds each cell at the best level its readings held
// (Reference).
func (record *Record) judge(earlier []Record, frozen bool) {
	measure := func(row Row, column metric.Name, cell Cell, read func(Row) Cell) Cell {
		result := judged(earlier, row, column, cell, read)
		if frozen {
			result.Value = cell.Value
		}
		if column == metric.PeakMemory && cell.hasWorkingPeak() {
			working := cell.workingPeak()
			reference := judged(earlier, row, column, working, func(one Row) Cell { return read(one).workingPeak() })
			if frozen {
				reference.Value = working.Value
			}
			result.workingReference = &reference
		}
		return result
	}
	for _, row := range record.Rows {
		for _, column := range repeated {
			if cell := row.Cells[column]; cell.Measured() {
				row.Cells[column] = measure(row, column, cell, func(one Row) Cell { return one.Cells[column] })
			}
		}
		// A longer prompt's first output and peak memory are judged on their own readings, as the row's own are, and so
		// are a warm request's cells, each by the column it measures.
		for _, listed := range []struct {
			cells  []Cell
			column func(Cell) metric.Name
			of     func(Row) []Cell
		}{{row.Lengths, lengthColumn, func(one Row) []Cell { return one.Lengths }}, {row.Warm, warmColumn, func(one Row) []Cell { return one.Warm }}} {
			for index, cell := range listed.cells {
				listed.cells[index] = measure(row, listed.column(cell), cell, func(one Row) Cell {
					cells := listed.of(one)
					at := slices.IndexFunc(cells, func(other Cell) bool { return other.Contract.measures(cell.Contract) })
					if at < 0 {
						return Cell{}
					}
					return cells[at]
				})
			}
		}
		if frozen {
			continue
		}
		if cell := row.Cells[metric.Quality]; cell.Measured() {
			row.Cells[metric.Quality] = held(earlier, row, cell)
		}
		for index, cell := range row.Heldout {
			row.Heldout[index] = held(earlier, row, cell)
		}
	}
}

// judged is a reference's measured cell of a repeated column with what it
// holds and how far a later reading may move from it (Reference), from the
// readings the earlier records' rows of its model and task, or of a model it
// took the place of, hold of it, each read by read, or, where those are too
// few, from the cell's own attempts (Cell.Repeats).
func judged(earlier []Record, row Row, column metric.Name, cell Cell, read func(Row) Cell) Cell {
	var readings []float64
	var readFrom, levels []artifact.ID
	var commits []string
	// A zero timing sampled nothing, and is no reading. A zero peak memory is one: a model whose device memory was
	// sampled and never rose above zero runs on the host (peakMemoryCell), and every one of the 644 such cells of the 61
	// records published to 2026-12-12 says so. Read as none, a host model's peak memory had no readings, and stood
	// unjudged, so unknown, in every comparison: 13 cells of the Linux baseline compared with itself.
	for _, one := range readingsOf(earlier, row, cell, read, func(reading Cell) bool { return column == metric.PeakMemory || reading.Value != 0 }) {
		readings, readFrom = append(readings, one.Value), append(readFrom, one.runAttempts()...)
		levels = append(levels, one.Source)
		commits = append(commits, one.CodeCommit)
	}
	if len(readings) < fewestReadings {
		if len(cell.Repeats) < fewestReadings {
			cell.unjudged = fmt.Sprintf("%d earlier readings on its contract and %d attempts of its own, each fewer than the %d that say what it holds and how far it moves",
				len(readings), len(cell.Repeats), fewestReadings)
			return cell
		}
		// A reading of a record is the median of attempts, and an attempt is no reading of one: the cell is judged by
		// its attempts alone, oldest first as readings are.
		readings, readFrom = slices.Clone(cell.Repeats), slices.Clone(cell.RepeatSources)
		slices.Reverse(readings)
		levels = slices.Clone(readFrom)
		slices.Reverse(levels)
		commits = slices.Repeat([]string{cell.CodeCommit}, len(levels))
	}
	cell.readFrom = readFrom
	direction := cmp.Or(cell.Direction, columnDirections[column])
	best := 0
	cell.Value, best, cell.allowed = bestLevel(readings, direction, column != metric.PeakMemory)
	// Equal peaks can span many commits. Use the middle observation of
	// the actual winning window, keeping chronological order through ties.
	if len(levels) == len(readings) {
		order := make([]int, levelReadings)
		for i := range order {
			order[i] = best + i
		}
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(readings[a], readings[b]) })
		cell.levelSource = levels[order[levelReadings/2]]
		cell.levelCommit = commits[order[levelReadings/2]]
	}
	return cell
}

// bestLevel returns the best consecutive median, its window and the loss
// allowance. Two readings can establish a faster level. Only narrow the
// allowance if the old best is outside the new window's own noise and the
// next historical reading also holds the gain. Both precede the candidate.
//
// In 362 published load comparisons (TestAnImprovementDoesNotWidenTheLossAllowance),
// using only same-revision steps let 86 loads double, up from 82. Capping
// at eight median absolute deviations of the winning three without waiting
// for confirmation let 69 double but 12 of 35 declines returned within two
// runs. With confirmation, 78 could double and 8 of 28 returned, versus 8 of 25.
func bestLevel(readings []float64, direction runrecord.Direction, timing bool) (best float64, at int, allowed float64) {
	best = median(slices.Clone(readings[:levelReadings]))
	allowed = ReadingAllowance(readings)
	var gain float64
	for from := 1; from+levelReadings <= len(readings); from++ {
		held := median(slices.Clone(readings[from : from+levelReadings]))
		if advantage, _ := direction.Advantage(held, best); advantage > 0 {
			best, at, gain = held, from, advantage
		}
	}
	if next := at + levelReadings; timing && at > 0 && next < len(readings) {
		local := noiseMultiple * medianDistance(readings[at:next], best)
		if gain > local && !worse(direction, readings[next], best, local) {
			allowed = min(allowed, local)
		}
	}
	return best, at, allowed
}

// ReadingAllowance is how far a later reading may stand from a level read from readings, oldest first: noiseMultiple
// times their consecutive spread (tensorstats.ConsecutiveSpread), the initial allowance a reference gives each decline it
// files (judged), and the noise a control-against-control calibration reads of a target set to a reading by hand
// (JudgeRestorationCalibration), which a comparison of it applies, capped by the owner's practical cap, once.
func ReadingAllowance(readings []float64) float64 {
	return noiseMultiple * tensorstats.ConsecutiveSpread(readings)
}

// readingsOf is what the earlier records hold of a reference's cell (Reference): the newest referenceWindow readings on its
// contract, environment, page-cache start (Cell.Start), direction and preset that counts takes, each source once and
// oldest first.
func readingsOf(earlier []Record, row Row, cell Cell, read func(Row) Cell, counts func(Cell) bool) []Cell {
	var readings []Cell
	seen := make(map[artifact.ID][]float64)
	for _, record := range earlier {
		at := predecessor(record.Rows, row)
		if at < 0 {
			continue
		}
		one := read(record.Rows[at])
		// A reading under another runtime policy is another population; one from before cells named a policy is of
		// none known and joins, or every serving reference would stand unjudged for its window after the field came.
		samePolicy := !one.Policy.Valid() || one.Policy == cell.Policy
		// A load's reading from another page-cache state is another population, and one that recorded none is of none
		// known, which joins no recorded one: it was read as the cell before it left the cache.
		// A median whose attempts its record does not name sets no allowance (unnamedMedian).
		if one.Measured() && !one.unnamedMedian() && counts(one) && one.Contract.measures(cell.Contract) && one.Environment == cell.Environment && samePolicy && one.Start == cell.Start && one.Direction == cell.Direction && one.Preset == cell.Preset && (!one.Source.Valid() || !slices.Contains(seen[one.Source], one.Value)) {
			readings = append(readings, one)
			if one.Source.Valid() {
				seen[one.Source] = append(seen[one.Source], one.Value)
			}
		}
	}
	return readings[max(0, len(readings)-referenceWindow):]
}

// held is a reference's held-out quality as the best of its newest readings, so a run of small declines is judged against
// where the cell stood before them, and by the cases of that reading (judgeQuality), not by the one step from the last.
// A zero counts: it is no sample of a timing, and the best a word error rate can read.
func held(earlier []Record, row Row, cell Cell) Cell {
	direction := cmp.Or(cell.Direction, columnDirections[metric.Quality])
	readings := readingsOf(earlier, row, cell, func(one Row) Cell {
		measured := one.Measured(metric.Quality)
		if at := slices.IndexFunc(measured, func(other Cell) bool { return other.Contract.measures(cell.Contract) }); at >= 0 {
			return measured[at]
		}
		return Cell{}
	}, func(Cell) bool { return true })
	for _, reading := range readings {
		if advantage, _ := direction.Advantage(reading.Value, cell.Value); advantage > 0 {
			cell = reading
		}
	}
	return cell
}

// repeated are the columns a repeat of the same work reads differently: the three
// timings and the device's peak memory. A held-out quality and a count of setup
// steps are what the work gave and repeat to the digit, and the failed share is
// judged by its attempts.
var repeated = []metric.Name{metric.FirstOutput, metric.Throughput, metric.Load, metric.PeakMemory}

// What a cell of a repeated column is judged by (Reference). The four were chosen on
// the 32 records published from 2026-09-30 to 2026-10-13, judged in turn by this code
// with each cell's readings taken as the medians of three that a record publishes
// since 2026-10-13 (a replay the commit that set them describes). At eight times its
// noise the rule files 42 load-time readings on 14 cells, none of them back at its target
// by the cell's next reading: most are the growth of the store's open, which the
// frozen allowances filed 2 of. It files 7 first-output and 2 throughput readings, 1
// of the 9 back at its target by the next reading. At six times it files 17 of those
// two columns with 5 back, and at four times 29 with 7 back. At ten times it files
// 5 with 1 back and loses two of the load-time cells. Those readings were taken
// beside other work, so they are the noisiest the cells will be judged on.
//
// The same replay over the 58 records published to 2026-12-11, each reading as the store
// judges it now, files from four to twelve times the noise 144, 82, 54, 40 and 25 load-time
// readings with 44, 33, 19, 18 and 8 back at target by the next, 69, 41, 30, 25 and 19
// first-output readings with 39, 25, 18, 17 and 12 back, and 21, 13, 12, 10 and 8
// throughput readings with 14, 9, 8, 6 and 5 back. Declines are filed and fixed since
// 2026-10-13, so a reading back by the next is no longer a false decline alone, and no
// multiple in that range parts the two better than eight. The replay of peak memory
// decides none of the four, so it is judged by the four the timings are. A peak memory is
// the bytes the work allocated, and 583 of its 685 consecutive readings repeat to the byte
// where 41 of 906 first outputs do: a cell that repeats has no noise to multiply, and four
// to twelve times file 81, 78, 77, 77 and 76 readings with 17 or 18 back. Five readings
// judge it as three, four or six do (78, 77 and 76 filed, 17 back at each); three hold a
// level where one or two file 8 and 5 more with none fewer back; and a window of thirteen
// files 17 more readings than nine, one of five 7 fewer with 2 fewer back.
//
// Those readings were medians of a cell's three newest attempts, two of them the run before's,
// so consecutive readings shared attempts and stepped by less than a reading moves. A reading is
// now the median of the attempts its own run took (servingSummary.run), three of a short timing,
// and no two share an attempt. Replayed at the same 1614 points of the store's attempts to
// 2026-12-11, each reading judged by its own earlier readings and each decline it files by the
// median of the next three attempts, which no reading judged shares: at eight times the noise,
// readings of three a run file 104 declines with 37 back at target, 23 in 1000 comparisons, where
// the newest three across runs filed 189 with 84 back, 52 in 1000. From two to twelve times,
// 41% to 47% of the declines own-run readings file are back, so no multiple parts the two
// better than eight, and it stays. Readings of one attempt a run, as a training session's and a
// request's at a person's size are (runAttempts), file 114 with 56 back at eight times.
//
// A cell with fewer than fewestReadings readings of its own records is judged by its own
// attempts (Cell.Repeats), where it holds fewestReadings of them, and is Unknown in every
// repeated column otherwise. A rule before it allowed such a cell the median share its
// column's judged cells were allowed, or half a unit of the fourth digit the scorecard prints
// where that was more. It filed 35 declines of young cells in the 58 records; 20 were of cells
// that later had five readings of their own, and 17 of those 20 moved by less than those
// readings allow, where 18 of the 150 declines judged by a cell's own readings did:
// Qwen3.8 Flash Next's first output went from 1128 to 1742 ms against a borrowed 352 ms,
// and its own readings allow it 6703. A peak memory's column allows a share of zero, so its
// young cells were allowed only the printed digit: the 500000 and 5000000 bytes that filed
// Qwen3.5-4B's quiet peaks at 4096 and 16384 tokens in scorecard-20261211T004147Z against
// a newest reading taken beside other work.
//
// Records alone are slow to judge a young cell, and every device cell is young once its
// environment names the driver, CUDA and cuBLASLt it ran on: a record's reading was then the
// median of a cell's three newest attempts, so a record often repeated the reading before it, and
// the 8 records under e97d8405 held 734 distinct readings in 1191, after which 71 of its 194 cells
// had five. A cell's attempts judge it as its readings do. Over the 38 records under
// cbe69d62, the 2111 comparisons both judge, a cell's newest attempts allow a median 1.0
// times what its readings allow (quartiles 1.0 and 1.44 where its readings allow more than
// nothing), and allow nothing in 358 of the 368 where its readings allow nothing; in its 509
// comparisons its readings were too few for, its attempts file 24 declines, 2 of the 17 with
// a later reading back at target by it, where its readings' 152 had 43 of 136 back. A
// measurement run measures a young cell again after its other cells until it holds five
// (OwnAttempts), so a cell judges from the run that first measured it under its environment.
// Its attempts span runs, not only the newest: a repeat of the same work under the same
// environment, policy and preset says how far an attempt moves whatever code it ran, and two
// attempts taken under ten minutes apart moved by less than two taken a run apart.
const (
	// referenceWindow is how many of a cell's newest distinct readings judge it: wide
	// enough that eight small declines in a row are judged against the first, and
	// narrow enough that readings taken beside other work, as all before 2026-10-13
	// were, leave it within nine more.
	referenceWindow = 9
	// levelReadings is how many consecutive readings hold a level, the fewest whose
	// median one reading far from the others does not move.
	levelReadings = 3
	// fewestReadings is the fewest readings that judge a cell: four distances between
	// consecutive readings, whose median neither the largest nor the smallest sets.
	fewestReadings = 5
	// noiseMultiple is how many times its noise a reading may stand worse than its level.
	noiseMultiple = 8
)

// Earlier selects each cell's newest earlier measurement compatible with a current
// value, retaining the newest measured fallback when none is compatible. It keeps
// historical rows, held-out contracts and longer prompts' first outputs absent from
// the previous record so lost current measurements remain Unknown. It never fills a
// current value, and a reading the store has set aside is no measurement (History).
// Nil when no record is earlier.
func Earlier(history History) *Record {
	records := history.records
	if len(records) <= 1 {
		return nil
	}
	earlier, current := records[:len(records)-1], records[len(records)-1]
	newest := earlier[len(earlier)-1]
	reference := Record{Commit: newest.Commit, Name: newest.Name}
	prefer := func(kept, candidate Cell, targets []Cell) bool {
		return candidate.Measured() && (!kept.Measured() && !kept.NotApplicable || slices.ContainsFunc(targets, func(now Cell) bool {
			return now.Measured() && candidate.Contract.measures(now.Contract) && candidate.Environment == now.Environment && candidate.Direction == now.Direction && candidate.Preset == now.Preset && candidate.Start == now.Start &&
				(!kept.Measured() || !kept.Contract.measures(now.Contract) || kept.Environment != now.Environment || kept.Direction != now.Direction || kept.Preset != now.Preset || kept.Start != now.Start)
		}))
	}
	for _, record := range slices.Backward(earlier) {
		for _, row := range record.Rows {
			at := successor(reference.Rows, row)
			if at < 0 {
				at = len(reference.Rows)
				copy := row
				copy.Cells, copy.Heldout, copy.Lengths, copy.Warm = make(map[metric.Name]Cell), nil, nil, nil
				reference.Rows = append(reference.Rows, copy)
			}
			kept := &reference.Rows[at]
			var now Row
			if currentAt := successor(current.Rows, row); currentAt >= 0 {
				now = current.Rows[currentAt]
			}
			for column, cell := range row.Cells {
				if prior, exists := kept.Cells[column]; !exists || prefer(prior, cell, []Cell{now.Cells[column]}) {
					kept.Cells[column] = cell
				}
			}
			for _, cell := range row.Measured(metric.Quality) {
				qualityAt := slices.IndexFunc(kept.Heldout, func(prior Cell) bool { return prior.Contract.measures(cell.Contract) })
				if qualityAt < 0 {
					kept.Heldout = append(kept.Heldout, cell)
				} else if prefer(kept.Heldout[qualityAt], cell, now.Measured(metric.Quality)) {
					kept.Heldout[qualityAt] = cell
				}
			}
			for _, cells := range []struct {
				kept         *[]Cell
				earlier, now []Cell
			}{{&kept.Lengths, row.Lengths, now.Lengths}, {&kept.Warm, row.Warm, now.Warm}} {
				for _, cell := range cells.earlier {
					at := slices.IndexFunc(*cells.kept, func(prior Cell) bool { return prior.Contract.measures(cell.Contract) })
					if at < 0 {
						*cells.kept = append(*cells.kept, cell)
					} else if prefer((*cells.kept)[at], cell, cells.now) {
						(*cells.kept)[at] = cell
					}
				}
			}
		}
	}
	for index := range reference.Rows {
		row := &reference.Rows[index]
		row.Heldout = slices.DeleteFunc(row.Heldout, func(cell Cell) bool { return cell.Contract == row.Cells[metric.Quality].Contract })
		// A measure is read once, by its newest reading: a longer prompt's or a warm request's reading that the row's own
		// cell of its column also measures is one measure read twice, as when the model a row replaced read its warm
		// request in its list and the row reads it in its own cell. MiniCPM5-1B's and Qwen2.5-0.5B's throughput, about
		// 355 and 534 tok/s since 2026-11-07, were filed at 3a7b3877d as 96% and 95% declines from the 8765 and 9838 tok/s
		// their predecessors read on 2026-10-31, from requests that ended at their first token (reference-newest).
		for _, listed := range []struct {
			cells  *[]Cell
			column func(Cell) metric.Name
		}{{&row.Lengths, lengthColumn}, {&row.Warm, warmColumn}} {
			*listed.cells = slices.DeleteFunc(*listed.cells, func(cell Cell) bool {
				column := listed.column(cell)
				own := row.Cells[column]
				if !own.Measured() || !own.Contract.measures(cell.Contract) {
					return false
				}
				if cell.Newest > own.Newest {
					row.Cells[column] = cell
				}
				return true
			})
		}
	}
	return &reference
}

// Verdict is how a record's cell compares with its reference: holding, regressed,
// or Unknown, the verdict a consumer outside the package tells apart from a
// measured change. Only a regression asks for work; an Unknown is reported.
type Verdict string

const (
	holding   Verdict = "holding"
	regressed Verdict = "regressed"
	// EnvironmentChange reports a matched shift without filing a product regression.
	EnvironmentChange Verdict = "environment change"
	// Unknown is the verdict on a cell nothing compares: the record lost the
	// cell, or measured it on another contract than its reference did. It is
	// reported with its reason and files no row.
	Unknown Verdict = "unknown"
)

// Pair is one model and task in a baseline and a record: its row in each,
// nil where that record has none.
type Pair struct{ Before, After *Row }

// Pairs pairs the record's rows with the baseline's by model and task, or
// with the model that took the baseline model's place (successor), never by
// display name, so a renamed or re-converted model keeps its baseline and two
// models sharing a name never trade theirs: the record's rows in order, each
// beside its baseline row, then the baseline's rows the record lacks.
func (record Record) Pairs(baseline Record) []Pair {
	pairs := make([]Pair, len(record.Rows))
	for index := range record.Rows {
		pairs[index].After = &record.Rows[index]
	}
	for index, row := range baseline.Rows {
		at := successor(record.Rows, row)
		if at < 0 || pairs[at].Before != nil {
			at = len(pairs)
			pairs = append(pairs, Pair{})
		}
		pairs[at].Before = &baseline.Rows[index]
	}
	return pairs
}

// successor is the index of the row of rows that is earlier's model and task,
// or else of the one whose model took earlier's model's place (Row.Succeeds),
// or -1. The same model comes first, so models a record holds side by side
// never trade rows.
func successor(rows []Row, earlier Row) int {
	if at := slices.IndexFunc(rows, func(row Row) bool { return row.Model == earlier.Model && row.Task == earlier.Task }); at >= 0 {
		return at
	}
	return slices.IndexFunc(rows, func(row Row) bool { return row.Task == earlier.Task && slices.Contains(row.Succeeds, earlier.Model) })
}

// predecessor is the index of the row of rows that is later's model and task,
// or else of one whose model later's model took the place of, or -1.
func predecessor(rows []Row, later Row) int {
	if at := slices.IndexFunc(rows, func(row Row) bool { return row.Model == later.Model && row.Task == later.Task }); at >= 0 {
		return at
	}
	return slices.IndexFunc(rows, func(row Row) bool { return row.Task == later.Task && slices.Contains(later.Succeeds, row.Model) })
}

// hasWorkingPeak requires the named attempt itself to carry the second ledger.
func (c Cell) hasWorkingPeak() bool {
	return servingReading(c) && c.RunRepeats > 0 && c.RunRepeats <= len(c.Repeats) &&
		len(c.PeaksWithoutFillingExperts) == len(c.Repeats) && len(c.RepeatSources) == len(c.Repeats) &&
		c.RepeatSources[0] == c.Source && c.PeaksWithoutFillingExperts[0] > 0
}

// workingPeak reads just the attempts with an independent peak excluding filling slots. Physical peaks
// supply neither its reference level nor its allowance. A target filed on this basis keeps it on replay.
func (c Cell) workingPeak() Cell {
	if c.workingReference != nil {
		return *c.workingReference
	}
	if !c.hasWorkingPeak() {
		return gap("no measured peak without filling expert slots")
	}
	working := c
	working.excludesFillingExperts = true
	working.Label += " excluding filling expert slots"
	working.Repeats, working.RepeatSources, working.RunRepeats = nil, nil, 0
	working.PeaksWithoutFillingExperts = nil
	for index, peak := range c.PeaksWithoutFillingExperts {
		if peak == 0 {
			continue
		}
		working.Repeats = append(working.Repeats, peak)
		working.RepeatSources = append(working.RepeatSources, c.RepeatSources[index])
		if index < c.RunRepeats {
			working.RunRepeats++
		}
	}
	return working.fromRun(newestOfRun)
}

// comparablePeaks keeps the physical comparison unless both attempts measured the working peak.
func comparablePeaks(column metric.Name, then, now Cell) (Cell, Cell) {
	if column == metric.PeakMemory && then.hasWorkingPeak() && now.hasWorkingPeak() {
		return then.workingPeak(), now.workingPeak()
	}
	return then, now
}

// Comparison is a cell of the record that does not hold against its reference:
// its verdict, regressed or Unknown, why, and the two cells compared (the
// reference's is empty where the record has no row to compare).
type Comparison struct {
	Verdict Verdict
	// Cause names the kind of problem, the same for every cell kept from holding the same way (unjudgeable), and
	// "regressed" for a decline: what a replay of a campaign's comparisons groups its cells by.
	Cause     string
	Why       string
	Then, Now Cell
}

// Compare reports each of the reference row's measured cells of column that the
// record's row does not hold; none when every one holds. A cell the reference
// did not measure holds, since the reference asks nothing of it: a newly
// measured metric, suite or row is never a decline. Each of the reference row's
// held-out qualities, the headline and every other, is compared on its own
// contract, read from whichever of the record's row's held-out qualities
// measured it, so neither a new headline nor a new order drops one.
func (pair Pair) Compare(column metric.Name) []Comparison {
	if pair.Before == nil {
		return nil
	}
	required := pair.Before.Measured(column)
	if pair.After == nil && len(required) != 0 {
		return []Comparison{{Verdict: Unknown, Cause: "no row", Why: "the record has no row for this model and task"}}
	}
	var comparisons []Comparison
	for _, then := range required {
		now, measured := pair.After.Cells[column], pair.After.Measured(column)
		if at := slices.IndexFunc(measured, func(other Cell) bool { return other.Contract.measures(then.Contract) }); at >= 0 {
			now = measured[at]
		}
		then, now = comparablePeaks(column, then, now)
		if verdict, why := holds(column, then, now); verdict != holding {
			cause, _ := unjudgeable(column, then, now)
			comparisons = append(comparisons, Comparison{Verdict: verdict, Cause: cmp.Or(cause, string(verdict)), Why: why, Then: then, Now: now})
		}
	}
	return comparisons
}

// ContractDifference says in words how two contracts differ, naming each part
// that does: the measure, where its value comes from, the suite and protocol it
// was scored on, the comparison authority, and the recipe it was measured under.
func ContractDifference(now, then Contract) string {
	_, said := contractDifferences(now, then)
	return "measured on another contract: " + strings.Join(said, "; ")
}

// contractDifferences are the parts in which two contracts differ, each by its name and said in words
// (ContractDifference).
func contractDifferences(now, then Contract) (names, said []string) {
	for _, part := range []struct{ name, now, then string }{
		{"the measure", now.Metric, then.Metric}, {"the origin", now.Origin, then.Origin},
		{"the suite", now.Suite, then.Suite}, {"the protocol", now.Protocol, then.Protocol},
		{"the comparison authority", now.Comparison.String(), then.Comparison.String()}, {"the recipe", now.Scope.String(), then.Scope.String()},
	} {
		if part.now != part.then {
			names, said = append(names, part.name), append(said, fmt.Sprintf("%s is %q, the reference's %q", part.name, part.now, part.then))
		}
	}
	return names, said
}

// holds reports how now holds the reference's measured cell then of a column,
// and why when it does not. It has regressed when now measured it on the same
// contract and direction and it got worse by more than the reference allows
// (Cell.allows); now's own readings count the step being judged and allow nothing. A
// failed share regresses when more attempts failed than the earlier share predicts
// for the attempts counted now, by more than one. It is Unknown where nothing judges
// now against then (unjudgeable).
func holds(column metric.Name, then, now Cell) (Verdict, string) {
	if prior, variation, ok := driverComparison(column, then, now); ok {
		if math.Abs(now.Value-prior) <= variation {
			return holding, ""
		}
		return EnvironmentChange, fmt.Sprintf("%.9g to %.9g %s on the same code %.12s, prior variation %.9g, driver %q to %q",
			prior, now.Value, now.Unit, then.CodeCommit, variation, then.Driver, now.Driver)
	}
	if _, why := unjudgeable(column, then, now); why != "" {
		return Unknown, why
	}
	allowed := then.allows(column, now.Value)
	declined := worse(cmp.Or(now.Direction, columnDirections[column]), now.Value, then.Value, allowed)
	if column == metric.Failures {
		declined = now.Value*float64(now.Attempts)-then.Value*float64(now.Attempts) > failureNoise
	}
	if declined {
		why := fmt.Sprintf("%.9g to %.9g (%+.9g, %+.1f%%, allowed %.9g; %s)", then.Value, now.Value, now.Value-then.Value, percent*(now.Value-then.Value)/then.Value,
			allowed, now.Label)
		if now.Contract.Scope != then.Contract.Scope {
			why += fmt.Sprintf("; measured under %s, the reference under %s", now.Contract.Scope, then.Contract.Scope)
		}
		// A changed runtime policy is compared with the one it replaced, and named, so the decline reads as the
		// policy's where it is.
		if now.Policy != then.Policy {
			why += fmt.Sprintf("; run under policy %s, the reference under %s", now.Policy, then.Policy)
		}
		return regressed, why
	}
	return holding, ""
}

// driverComparison requires a matched reading before attributing a move
// to the environment. Use only variation known before the new reading.
// Compare the published reading of that code, even when the rolling
// reference also contains a faster run from a different revision.
func driverComparison(column metric.Name, then, now Cell) (prior, variation float64, matched bool) {
	if then.Environment == now.Environment || !then.Environment.Valid() || !now.Environment.Valid() ||
		then.Driver == "" || now.Driver == "" || then.Driver == now.Driver ||
		!then.Served() || then.Contract != now.Contract || !then.Contract.Scope.Valid() ||
		then.Policy != now.Policy || then.CodeCommit == "" || then.CodeCommit != now.CodeCommit ||
		then.Contract.timesItsLoad() && then.Start == "" || then.unnamedMedian() || now.unnamedMedian() ||
		then.Unit != now.Unit || !then.Measured() || !now.Measured() || !slices.Contains(repeated, column) {
		return 0, 0, false
	}
	prior, variation = then.Value, then.allowed
	if n := then.RunRepeats; n > 0 && n <= len(then.Repeats) {
		prior, _, _ = readingOf(column)(then.Repeats[:n])
		if then.unjudged != "" && n > 1 {
			variation = ReadingAllowance(then.Repeats[:n])
			then.unjudged = ""
		}
	} else if then.levelSource.Valid() && then.levelSource != then.Source {
		return 0, 0, false
	}
	now.Environment = then.Environment
	cause, _ := unjudgeable(column, then, now)
	return prior, variation, cause == ""
}

// unjudgeable says why nothing judges now against the reference's measured cell then of a column, and the kind of
// cause, the same for every cell kept so; both empty where its value can be judged. It is the one rule a comparison
// (holds) and a restoration (History.Restored) share. Nothing judges now when it is not measured, measured only another
// contract, then has no contract, a serving cell's environment is not its reference's, as when only one of the two
// names any (two that both name none still compare), the two ran other requests, their loads started from other
// page-cache states, they improve in other directions, or the reference's earlier readings are too few to judge by.
func unjudgeable(column metric.Name, then, now Cell) (cause, why string) {
	switch {
	case !now.Measured():
		return "no current value", "no current value: " + now.Reason
	case then.Contract == (Contract{}):
		return "a reference without a contract", "the reference cell was published without a contract"
	case (then.Contract.Origin == originEvaluation || then.Contract.Origin == originBenchmark) && !then.Contract.Comparison.Valid():
		return "an unknown comparison authority", then.Contract.Origin + " comparison authority is unknown"
	case !now.Contract.measures(then.Contract):
		names, _ := contractDifferences(now.Contract, then.Contract)
		return "another contract: " + strings.Join(names, ", "), ContractDifference(now.Contract, then.Contract)
	case then.Contract.Origin == originServing && now.Environment != then.Environment:
		return "another environment", fmt.Sprintf("measured under environment %q, the reference under %q", now.Environment, then.Environment)
	case now.Preset != then.Preset:
		// A generated picture's or clip's timing or memory is of the request its attempts ran (Cell.Preset): one at
		// another request, or at one its reading did not record, is no reference for it. Un-0's 8 x 8 picture in 4
		// steps and SimpleDiffusion's 256 x 256 in 8 were filed at 3a7b3877d as declines from readings of 2026-10-31
		// that recorded no request (preset-reference).
		return "another request", fmt.Sprintf("measured at %s, the reference at %s", presetText(now.Preset), presetText(then.Preset))
	case now.Start != then.Start:
		// A load timed from its files dropped from the page cache is no reference for one timed from whatever the cell
		// before it left resident, nor the other way (Cell.Start).
		return "another load start", fmt.Sprintf("its load started from %s, the reference's from %s", startText(now.Start), startText(then.Start))
	case now.Direction != then.Direction:
		return "another direction", fmt.Sprintf("improves in direction %q, the reference in %q", now.Direction, then.Direction)
	case column == metric.Failures && (then.Attempts == 0 || now.Attempts == 0):
		return "no attempts counted", "the failed share was published without the attempts it counts"
	case then.unnamedMedian():
		return "a reference median of unnamed attempts", "the reference is a median of attempts its record does not name, so the store cannot judge them"
	case then.unjudged != "":
		return "too few readings", then.unjudged
	}
	return "", ""
}

// worse reports whether value is worse than reference in direction by more than
// allowed (Cell.allows). What is allowed is the reference's, measured before the value
// judged existed, so a value's own step never widens it. A value with no direction
// never is.
func worse(direction runrecord.Direction, value, reference, allowed float64) bool {
	advantage, directed := direction.Advantage(value, reference)
	return directed && -advantage > allowed
}

// allows is how far a reading of value in column may stand worse than the reference cell c and hold. A cell of a
// repeated column is allowed what its own readings say (Reference), so a peak memory whose readings repeat to the byte
// is allowed nothing, and a count of setup steps is allowed nothing, as its readings move by nothing. A held-out quality
// is allowed float32's spacing at the smaller of the two (logitStep): it is computed from float32 logits
// (inference.negativeLogProbability), so two readings closer than that differ by the order the logits were summed in,
// not by what the model answered. Of the 58 records published to 2026-12-11 one quality moved so:
// Carbon-500M's DNA perplexity read 910.3211336 and then 910.3211401, 7.2e-9 of it, with no case outcomes and no
// standard error to judge it by. The next least move is the same perplexity's to 910.3178864, 3.6e-6 of it and better,
// and every accuracy that moved moved by a case of its suite or more, which Supported judges by its cases.
// Nothing is allowed for how many digits the scorecard prints: that hid the 508 bytes Qwen2.5-0.5B's peak memory grew by
// after reading the same 5650920832 bytes nine times, and stood as the 500000 bytes a young peak was allowed.
func (c Cell) allows(column metric.Name, value float64) float64 {
	if column == metric.Quality {
		return logitStep(min(math.Abs(value), math.Abs(c.Value)))
	}
	return c.allowed
}

// logitStep is float32's spacing at value: the least move a held-out quality, computed from float32 logits, states.
func logitStep(value float64) float64 {
	single := float32(value)
	return float64(math.Nextafter32(single, float32(math.Inf(1))) - single)
}

// percent renders a change as users read it.
const percent = 100

// failureNoise is how many failures beyond the earlier share's prediction, at the
// attempts counted now, are chance: one more failed attempt is not a decline. It is
// decided by name, as no reading derives it: the 1312 failed shares of the 58 records
// published to 2026-12-11 hold 5 failed attempts, never two in one share, so it has
// decided no decline, and a failed share above zero files its own row (metric.Failing).
const failureNoise = 1

// taskGapKinds are the kinds of gap that name a task, each the middle of a gap's
// key.
var taskGapKinds = []metric.GapKind{metric.BelowBase, metric.Failing, metric.Uncompared, metric.Unmeasured, metric.Unscored}

// gapKeyPrefix begins every gap's key.
const gapKeyPrefix = "scorecard"

// gapKey names the gap of a kind on a task.
func gapKey(kind metric.GapKind, task recipe.Task) string {
	return gapKeyPrefix + "-" + string(kind) + "-" + string(task)
}

// regressionKeyPrefix begins the key of a decline, which names the one cell that
// declined, by a digest of its model, task, measure and full contract.
const regressionKeyPrefix = gapKeyPrefix + "-regressed-"

// regressionDigits is how many hex digits of the digest the key keeps.
const regressionDigits = 16

// regressionKey names the decline of a cell: the model, the task, the measure
// and the contract it was compared on, a serving cell's without the recipe its
// attempts ran under, so a cell that stays declined is found again under the
// same key whatever value it declined to and whichever recipe the model serves.
func regressionKey(row Row, column metric.Name, cell Cell) string {
	if cell.Contract.Origin == originServing {
		cell.Contract.Scope = artifact.ID{}
	}
	return recipeRegressionKey(row, column, cell)
}

// recipeRegressionKey is a decline's key with a serving cell's recipe in it, as
// the rows filed before regressionKey left the recipe out carry it: such a row
// is found again, and not filed twice, while its model serves that recipe.
func recipeRegressionKey(row Row, column metric.Name, cell Cell) string {
	sum := sha256.Sum256(fmt.Appendf(nil, "%s|%s|%s|%+v", row.Model, row.Task, column, cell.Contract))
	return regressionKeyPrefix + hex.EncodeToString(sum[:])[:regressionDigits]
}

// regressionKeys are the keys a decline of row's cell is found by: its own two
// (regressionKey, recipeRegressionKey), then the two of each model it took the
// place of (Row.Succeeds), whose open rows are the row's own.
func regressionKeys(row Row, column metric.Name, cell Cell) (own, inherited []string) {
	own = []string{regressionKey(row, column, cell), recipeRegressionKey(row, column, cell)}
	for _, model := range row.Succeeds {
		earlier := row
		earlier.Model = model
		inherited = append(inherited, regressionKey(earlier, column, cell), recipeRegressionKey(earlier, column, cell))
	}
	return own, inherited
}

// KnownGapKey reports whether key names a gap the scorecard can propose: a
// kind of gap on a task the catalog holds, or the decline of a cell. A key that
// matches neither is not a gap that is closed; nothing could ever open it.
func KnownGapKey(key string) bool {
	for _, prefix := range []string{regressionKeyPrefix, trainingKeyPrefix, workflowReferenceKeyPrefix} {
		if digest, found := strings.CutPrefix(key, prefix); found {
			raw, err := hex.DecodeString(digest)
			return err == nil && hex.EncodedLen(len(raw)) == regressionDigits
		}
	}
	return slices.ContainsFunc(taskGapKinds, func(kind metric.GapKind) bool {
		task, found := strings.CutPrefix(key, gapKey(kind, ""))
		return found && recipe.Task(task).Valid()
	})
}

// Target is a decline's restoration target as the loop files it: the value its cell is to be restored to, and the
// published record whose decline it was filed from, by its name and the SHA-256 of its bytes (Record.Digest), the
// filing whose reference's bar the value is. Only that filing sets a target that names it (History.Restored); a target
// filed before the loop named its filing names none.
type Target struct {
	Value          float64
	Record, Digest string
}

// filingJoin joins a target's record and digest in the word a decline's check names its filing by (Target.Filing).
const filingJoin = "@"

// Filing is the word a decline's check names the target's filing by: its record's name and digest, joined; empty where
// it names none (ParseTarget).
func (target Target) Filing() string {
	if target.Record == "" {
		return ""
	}
	return target.Record + filingJoin + target.Digest
}

// ParseTarget is the target of value whose filing the word filing names, as Target.Filing writes it, none where it is
// empty. A word that names a record without a digest, or a digest without a record, binds nothing and is refused.
func ParseTarget(value float64, filing string) (Target, error) {
	if filing == "" {
		return Target{Value: value}, nil
	}
	record, digest, joined := strings.Cut(filing, filingJoin)
	if !joined || record == "" || digest == "" {
		return Target{}, fmt.Errorf("%q names no filing: a decline's filing is the name of the record that filed it and the SHA-256 of its bytes, joined by %q", filing, filingJoin)
	}
	return Target{Value: value, Record: record, Digest: digest}, nil
}

// String says the target in words: its value and the filing it names.
func (target Target) String() string {
	if target.Record == "" {
		return fmt.Sprintf("%g", target.Value)
	}
	return fmt.Sprintf("%g filed by %s (sha256 %s)", target.Value, target.Record, target.Digest)
}

// Restored is nil when rows hold the cell of each decline in targets, a restoration target by the decline's key, back
// at its target, and joins one error for each that is open, saying why. A target is judged only against the reading it
// was set from, under that reading's measurement conditions (SQA-813: a warm load, a smaller request or another machine
// had closed a decline filed against a cold load, a larger request or this machine):
//   - the history says what set it (restorationSources): the reference a decline filed under the key, or under a key it
//     is an alias of, was judged against when its record was published, whose bar the target is; of a target that names
//     its filing, that record's decline alone, as the history judges its readings now; or, of one that names none, where
//     no decline sets it, a published reading of the key's cell whose value it is, as a plan sets a target to a reading
//     by hand
//   - a target whose filing is not published, is published with other bytes, or files no decline of it at its value
//     now is open, whatever later readings read: what it was filed against is not what the history holds
//   - a target nothing in the history sets is open: nothing says under what conditions it was read
//   - a cell two keys of targets name is open under each: one decline holds two targets
//   - the cell the key names in rows, by its own keys first and then by those of a model it took the place of
//     (cellsByKey), is judged against each reading that set the target by the rule a comparison judges by (unjudgeable),
//     and one measured on another contract or serving environment, at another request, with its load started from
//     another page-cache state, or improving in another direction is open, faster or not
//   - a target two different readings set is open: which conditions hold it is not known
//   - a target set by a timing that includes its load (Contract.timesItsLoad) from a start its attempts did not record is
//     open: the cell judged against it records none either, and two loads whose starts nobody recorded may have started
//     from any, however equal their values or near their dates. A timing that excludes its load has no start to miss.
//     The start of the reading and of the cell are each the one their attempts' own records state (recordedStart), read
//     once, the same for -gap, a campaign's close and its replay.
//   - and then by value: back when it is not worse than the target by more than a reading of its column states
//     (Cell.allows), the target holding already what the cell's readings allowed (Gap)
//
// An approved comparison can restore an unrecorded start or a filed load open by value alone. A target open by
// its value alone whose cell stands within the value an answered decision accepted in its place is held
// (WithReplacements, DecideReplacement): the history still says what it says of it (Restorations).
func (history History) Restored(rows []Row, targets map[string]Target) error {
	sources, unbound, err := history.restorationSources(targets)
	if err != nil {
		return err
	}
	findings, err := history.restorations(rows, targets, sources, unbound)
	if err != nil {
		return err
	}
	var open []error
	for _, finding := range history.unreplaced(findings) {
		open = append(open, errors.New(finding.Why))
	}
	return errors.Join(open...)
}

// Restoration is what the history says of one restoration target (History.Restorations): its key and target, the cell
// the key names, by its row's name and task, its column and its measure, the readings that set the target, and why the
// newest record does not hold the cell back at it, as a campaign's close says it (History.Restored), with the kind of
// cause, both empty where it does.
type Restoration struct {
	Key                string
	Target             Target
	Row, Task, Measure string
	Column             metric.Name
	Sources            []RestorationSource
	Open, Cause        string
	// value, direction and environment are the cell's reading, the way it improves and the environment it was read in,
	// where its value or that environment alone keeps it from its target (CampaignFinding), which an accepted value judges
	// (DecideReplacement).
	value       float64
	direction   runrecord.Direction
	environment artifact.ID
}

// Restorations are what the history says of each restoration target of targets, once each, in the order of their keys
// (Restoration): the cell the key names in the newest record that holds one, the readings that set its target
// (restorationSources), and why the newest record, or the rows the history judges live (Live), does not hold it back at
// its target (History.Restored). It reads the records and its attempts' own records alone and grants nothing.
func (history History) Restorations(targets map[string]Target) ([]Restoration, error) {
	rows := history.live
	if rows == nil {
		now, _ := history.Newest()
		rows = now.Rows
	}
	sources, unbound, err := history.restorationSources(targets)
	if err != nil {
		return nil, err
	}
	findings, err := history.restorations(rows, targets, sources, unbound)
	if err != nil {
		return nil, err
	}
	open := map[string]CampaignFinding{}
	for _, finding := range findings {
		open[finding.Key] = finding
	}
	named := map[string]keyedCell{}
	for _, record := range history.records {
		maps.Copy(named, cellsByKey(record.Rows, targets))
	}
	maps.Copy(named, cellsByKey(history.live, targets))
	inventory := make([]Restoration, 0, len(targets))
	for _, key := range slices.Sorted(maps.Keys(targets)) {
		keyed := named[key]
		inventory = append(inventory, Restoration{Key: key, Target: targets[key], Row: keyed.row.Name, Task: string(keyed.row.Task), Column: keyed.column,
			Measure: keyed.cell.Contract.Metric, Sources: sources[key], Open: open[key].Why, Cause: open[key].Cause, value: open[key].value, direction: open[key].direction, environment: open[key].environment})
	}
	return inventory, nil
}

// restorations are the findings of each decline of targets that rows do not hold back at its target (History.Restored),
// by key, judged against the readings that set each target (sources), or open for why the filing a target names does
// not set it (unbound): against the restoration, of the cell the key names in rows where one does, its start the one its
// attempts' records state (recordedStart), unknown where nothing judges it and regressed where it is not back. A target
// whose one reading's start nobody recorded is unverifiable (causeUnrecordedStart) whether its cell's start is recorded
// or not (unrecordedStartAlone), and so is one whose cell differs in its environment beside that alone
// (causeEnvironmentGone), the cell still open.
func (history History) restorations(rows []Row, targets map[string]Target, sources map[string][]RestorationSource, unbound map[string]string) ([]CampaignFinding, error) {
	cells := cellsByKey(rows, targets)
	byCell := map[string][]string{}
	for _, key := range slices.Sorted(maps.Keys(cells)) {
		own := regressionKey(cells[key].row, cells[key].column, cells[key].cell)
		byCell[own] = append(byCell[own], key)
	}
	var open []CampaignFinding
	for _, key := range slices.Sorted(maps.Keys(targets)) {
		target, set := targets[key].Value, sources[key]
		now, found := cells[key]
		if found {
			var err error
			if now.cell, _, err = history.recordedStart(now.cell, now.cell.runAttempts()); err != nil {
				return nil, err
			}
		}
		finding := CampaignFinding{Against: againstRestoration, Key: key, Row: now.row.Name, Task: string(now.row.Task), Column: now.column, Measure: now.cell.Contract.Metric, Verdict: Unknown,
			environment: now.cell.Environment}
		twice := byCell[regressionKey(now.row, now.column, now.cell)]
		if len(set) == 1 && set[0].cell.excludesFillingExperts {
			now.cell = now.cell.workingPeak()
		}
		unlike := slices.IndexFunc(set, func(source RestorationSource) bool {
			if prior, variation, ok := driverComparison(now.column, source.cell, now.cell); ok && math.Abs(now.cell.Value-prior) <= variation {
				return false // The original bound still applies below.
			}
			cause, _ := unjudgeable(now.column, source.cell, now.cell)
			return cause != ""
		})
		unrecorded := slices.IndexFunc(set, func(source RestorationSource) bool { return source.TimesItsLoad && source.Start == "" })
		direction := cmp.Or(now.cell.Direction, columnDirections[now.column])
		switch {
		case unbound[key] != "":
			finding.Cause, finding.Why = "a filing that does not set it", unbound[key]
		case !found:
			finding.Cause, finding.Why = "no cell carries the key", "no measured cell carries its key"
		case len(twice) > 1:
			finding.Cause, finding.Why = "a decline filed twice", fmt.Sprintf("%s name its one cell, so one decline holds two targets", strings.Join(twice, " and "))
		case len(set) == 0:
			finding.Cause, finding.Why = "a target nothing set", fmt.Sprintf("no decline the history filed and no reading it holds sets its target %g, so nothing says under what conditions the target was read", target)
		case unlike >= 0:
			cause, why := unjudgeable(now.column, set[unlike].cell, now.cell)
			finding.Cause, finding.Why = cause, fmt.Sprintf("its cell is not judged against %s, which set its target %g: %s", set[unlike].From, target, why)
			if unrecordedStartAlone(now.column, set, now.cell) {
				finding.Cause = causeUnrecordedStart
			}
			// Judged as though the cell had been read where the target was, the target judges it: the environment alone is gone.
			here := now.cell
			if len(set) == 1 {
				here.Environment = set[0].cell.Environment
			}
			if cause, _ := unjudgeable(now.column, set[unlike].cell, here); here.Environment != now.cell.Environment && (cause == "" || unrecordedStartAlone(now.column, set, here)) {
				// The filing already includes its allowance. A current serving
				// result can meet that absolute bound on its own. This says
				// nothing about what caused a change across environments.
				then := set[0].cell
				gain, directed := direction.Advantage(now.cell.Value, target)
				if cause == "" && targets[key].Record != "" && unrecorded < 0 && directed && gain >= 0 &&
					servingReading(now.cell) && !now.cell.Carried && !now.cell.unnamedMedian() && now.row.Stale == "" &&
					now.cell.CodeCommit != "" && now.cell.Driver != "" && now.cell.Environment.Valid() && then.Environment.Valid() &&
					now.cell.Contract == then.Contract && then.Contract.Scope.Valid() && now.cell.Policy == then.Policy && now.cell.Unit == then.Unit {
					continue
				}
				finding.Cause, finding.value, finding.direction = causeEnvironmentGone, now.cell.Value, direction
			}
		case len(set) > 1:
			froms := make([]string, len(set))
			for index, source := range set {
				froms[index] = source.From
			}
			finding.Cause, finding.Why = "an ambiguous target", fmt.Sprintf("%d different readings set its target %g, so which conditions hold it is not known: %s", len(set), target, strings.Join(froms, "; "))
		case unrecorded >= 0:
			finding.Cause, finding.Why = causeUnrecordedStart, fmt.Sprintf("%s, which set its target %g, timed its load from %s, and so does its cell: two loads whose starts nobody recorded may have started from any, so neither matches the other (%s)",
				set[unrecorded].From, target, startText(""), set[unrecorded].Recovery)
		case worse(direction, now.cell.Value, target, Cell{Value: target}.allows(now.column, now.cell.Value)):
			finding.Verdict, finding.Cause, finding.Why = regressed, string(regressed), fmt.Sprintf("its cell reads %.9g, not back at its restoration target %g", now.cell.Value, target)
			finding.value, finding.direction = now.cell.Value, direction
		default:
			continue
		}
		finding.Why = key + " is open: " + finding.Why
		open = append(open, finding)
	}
	return open, nil
}

// unrecordedStartAlone says whether the one reading that set a target timed its load (TimesItsLoad) from a start its
// attempts did not record, and differs from cell in that start alone: judged as though cell had started as it did, it
// judges cell (unjudgeable), environment, request, contract, direction, the attempts it names and its readings all
// holding. Its history cannot verify such a restoration (causeUnrecordedStart), and an approved matched control may
// stand in for it: a cell measured from dropped files, as every serving load is since e9845213e, against a target read
// before any start was recorded had read as another start, and barred all sixteen approved controls of cmd/recipe's
// keys (SQA-848). A recorded start judged against another, a target several readings set, and any other difference stay
// the history's to judge.
func unrecordedStartAlone(column metric.Name, set []RestorationSource, cell Cell) bool {
	if len(set) != 1 || !set[0].TimesItsLoad || set[0].Start != "" {
		return false
	}
	alike := cell
	alike.Start = set[0].cell.Start
	cause, _ := unjudgeable(column, set[0].cell, alike)
	return cause == ""
}

// RestorationSource is a reading that set a restoration target (restorationSources): where the history holds it, the
// value the target was read from, in its unit, and what the target adds to it, a reference's allowance where a decline
// set it and none where a plan set the target to the reading (ByHand), the page-cache state its load started from where
// its timing includes its load (Contract.timesItsLoad), as its attempts' own records state it (recordedStart), with how
// those records say it (Recovery), and the serving attempts its value and allowance were read from: each earlier
// reading's run's where earlier readings judged it, its own window's where they were too few (judged), and its own
// run's where a plan set the target to it.
type RestorationSource struct {
	From           string
	Value, Allowed float64
	Unit           string
	Start          runrecord.LoadStart
	Recovery       string
	TimesItsLoad   bool
	ByHand         bool
	Attempts       []artifact.ID
	LevelAttempt   artifact.ID
	cell           Cell
}

// Conditions says in words what the source was read under: its serving environment, runtime policy and recipe, the
// request it ran, and the page-cache state its load started from, or that its timing excludes its load.
func (source RestorationSource) Conditions() string {
	load := "a timing that excludes its load"
	if source.TimesItsLoad {
		load = "its load from " + startText(source.Start)
	}
	named := func(id artifact.ID) string {
		if !id.Valid() {
			return "none"
		}
		return id.String()
	}
	return fmt.Sprintf("environment %s, policy %s, recipe %s, %s, %s", named(source.cell.Environment), named(source.cell.Policy), named(source.cell.Contract.Scope),
		presetText(source.cell.Preset), load)
}

// restorationSource is the reading cell as a source of a restoration target, from where the history holds it, read
// from attempts, its start the one their own records state (recordedStart).
func (history History) restorationSource(cell Cell, from string, attempts []artifact.ID) (RestorationSource, error) {
	cell, recovery, err := history.recordedStart(cell, attempts)
	return RestorationSource{From: from, Value: cell.Value, Allowed: cell.allowed, Unit: cell.Unit, Start: cell.Start, Recovery: recovery, TimesItsLoad: cell.Contract.timesItsLoad(),
		Attempts: attempts, LevelAttempt: cell.levelSource, cell: cell}, err
}

// recordedStart is cell with the page-cache start its load started from as the serving records of attempts, those it
// was read from, state it (runrecord.LoadCache.Start), the one immutable evidence of a start, and how they say it. A
// timing that excludes its load has none to read, and a history that reads no store (History.attempt) takes the start
// the cell names. Otherwise the start stands only where the cell names attempts, each one's record is in the store whole
// (runrecord.ServingObservation.Lost names nothing), and all state one start, the one the cell names where it names
// one: a cell published before cells named their start takes it from them, and a missing or lost record, two starts,
// none, or another than the cell names leaves it unknown. No value, date or other attempt stands in for one. It reads
// the records and changes no published cell.
func (history History) recordedStart(cell Cell, attempts []artifact.ID) (Cell, string, error) {
	if !cell.Contract.timesItsLoad() {
		return cell, "a timing that excludes its load: no start to recover", nil
	}
	if history.attempt == nil {
		return cell, "the start its reading names, no store read", nil
	}
	stated, absent := map[runrecord.LoadStart]int{}, 0
	var lost []string
	for _, id := range attempts {
		observation, found, err := history.attempt(id)
		switch {
		case err != nil:
			return cell, "", err
		case !found:
			absent++
		case len(observation.Lost) != 0:
			lost = append(lost, lostBy(observation)...)
		default:
			stated[observation.LoadCache.Start()]++
		}
	}
	said := make([]string, 0, len(stated)+1)
	for _, start := range slices.Sorted(maps.Keys(stated)) {
		said = append(said, fmt.Sprintf("%d %s", stated[start], statedStart(start)))
	}
	if absent != 0 {
		said = append(said, fmt.Sprintf("%d no serving record in the store", absent))
	}
	named, recovered := cell.Start, slices.Collect(maps.Keys(stated))
	cell.Start = ""
	why := ""
	switch {
	case len(attempts) == 0:
		why = "it names no attempt"
	case absent != 0:
		why = "not every attempt it names has a serving record"
	case len(lost) != 0:
		why = "attempts it names lost part of their record: " + strings.Join(lost, "; ")
	case len(recovered) != 1 || recovered[0] == "":
		why = "they state no one start"
	case named != "" && named != recovered[0]:
		why = fmt.Sprintf("they state %s, its reading %s", statedStart(recovered[0]), statedStart(named))
	default:
		cell.Start = recovered[0]
		return cell, fmt.Sprintf("their own records state: %s; so their records recover its start: %s", strings.Join(said, ", "), cell.Start), nil
	}
	return cell, fmt.Sprintf("their own records state: %s; so their records do not recover its start: %s", cmp.Or(strings.Join(said, ", "), "nothing"), why), nil
}

// statedStart names a start an attempt's record states, none where it states no drop.
func statedStart(start runrecord.LoadStart) string {
	if start == "" {
		return "no load start"
	}
	return "a load from files " + string(start)
}

// withSource is sources with source after them, unless one of them is the same reading, read under the same conditions
// from the same attempts, wherever the history holds it: a reading carried from record to record sets its target once.
func withSource(sources []RestorationSource, source RestorationSource) []RestorationSource {
	if slices.ContainsFunc(sources, func(held RestorationSource) bool {
		return held.cell.excludesFillingExperts == source.cell.excludesFillingExperts && held.Value == source.Value && held.Allowed == source.Allowed && held.cell.Environment == source.cell.Environment && held.cell.Policy == source.cell.Policy &&
			held.cell.Contract == source.cell.Contract && held.cell.Preset == source.cell.Preset && held.Start == source.Start && held.cell.Direction == source.cell.Direction &&
			slices.Equal(held.Attempts, source.Attempts)
	}) {
		return sources
	}
	return append(sources, source)
}

// runAttempts are the serving attempts a published reading was read from: those of its run its value is read from
// (Cell.RunRepeats), or the one it names where it names no repeats.
func (c Cell) runAttempts() []artifact.ID {
	if c.RunRepeats > 0 {
		return slices.Clone(c.RepeatSources[:c.RunRepeats])
	}
	if c.Source.Valid() {
		return []artifact.ID{c.Source}
	}
	return nil
}

// restorationSources are the readings that set each target of targets, by key, each once, oldest first
// (History.Restored), each with the start its attempts' records state (restorationSource), and why the filing a target
// names does not set it, by key, where it does not. The history is read again as the loop filed it: each record's declines against the reference of the records through it (Reference), the
// first decline under the key, or under a key it is an alias of, with the target's value, in the record the target
// names where it names one, setting the target by its reference. The loop files a decline once and never rewrites its
// row, so a later record that finds the same decline at the same value sets nothing. Only the rows of the tasks whose
// rows carry a key are read, as a row is compared only with rows of its task (successor, predecessor). Where no decline sets a target that names no
// filing, each published reading of the cell the key names (cellsByKey) whose value is the target's sets it.
func (history History) restorationSources(targets map[string]Target) (map[string][]RestorationSource, map[string]string, error) {
	tasks := map[recipe.Task]bool{}
	readings := map[string][]RestorationSource{}
	for _, record := range history.records {
		for key, keyed := range cellsByKey(record.Rows, targets) {
			tasks[keyed.row.Task] = true
			if keyed.cell.Value == targets[key].Value && targets[key].Record == "" {
				byHand, err := history.restorationSource(keyed.cell, "the reading of "+record.Name+" it was set to", keyed.cell.runAttempts())
				if err != nil {
					return nil, nil, err
				}
				byHand.ByHand = true
				readings[key] = withSource(readings[key], byHand)
			}
		}
	}
	records := make([]Record, len(history.records))
	for at, record := range history.records {
		record.Rows = slices.DeleteFunc(slices.Clone(record.Rows), func(row Row) bool { return !tasks[row.Task] })
		records[at] = record
	}
	// A named filing needs its earlier measurements, not a replay
	// of every earlier verdict. Only unfiled targets search all records.
	filings := map[string]bool{}
	for _, target := range targets {
		filings[target.Record] = true
	}
	sources := map[string][]RestorationSource{}
	for at := 1; at < len(records); at++ {
		if !filings[""] && !filings[records[at].Name] {
			continue
		}
		for _, gap := range records[at].gaps(Reference(History{records: records[:at+1]})) {
			for _, key := range append([]string{gap.Key}, gap.Aliases...) {
				if target, held := targets[key]; held && len(sources[key]) == 0 && gap.filed != nil && gap.Target == target.Value && (target.Record == "" || target.Record == records[at].Name) {
					reference := gap.filed.Then
					source, err := history.restorationSource(reference, "the reference "+records[at].Name+" filed it against", reference.readFrom)
					if err != nil {
						return nil, nil, err
					}
					sources[key] = []RestorationSource{source}
				}
			}
		}
	}
	unbound := map[string]string{}
	for key, target := range targets {
		at := slices.IndexFunc(records, func(record Record) bool { return record.Name == target.Record })
		switch {
		case target.Record == "":
			if len(sources[key]) == 0 {
				sources[key] = readings[key]
			}
		case at < 0:
			unbound[key] = fmt.Sprintf("the record that filed it, %s, is not published", target.Record)
		case records[at].Digest != target.Digest:
			unbound[key] = fmt.Sprintf("the record that filed it, %s, is published as sha256 %s, not as the sha256 %s it was filed from", target.Record, records[at].Digest, target.Digest)
		case len(sources[key]) == 0:
			unbound[key] = fmt.Sprintf("the record that filed it, %s, files no decline of it at %g as the history judges its readings now", target.Record, target.Value)
		}
	}
	return sources, unbound, nil
}

// keyedCell is a measured cell a decline's key names, with its row and column.
type keyedCell struct {
	row    Row
	column metric.Name
	cell   Cell
}

// cellsByKey is the measured cell each key of keys names in rows: by its own keys first, then by those of a model it
// took the place of (regressionKeys). A key no cell carries is absent.
func cellsByKey(rows []Row, keys map[string]Target) map[string]keyedCell {
	own, inherited := map[string]keyedCell{}, map[string]keyedCell{}
	for _, row := range rows {
		for _, column := range metric.Columns {
			for _, cell := range row.Measured(column) {
				mine, earlier := regressionKeys(row, column, cell)
				for _, named := range []struct {
					keys  []string
					found map[string]keyedCell
				}{{mine, own}, {earlier, inherited}} {
					for _, key := range named.keys {
						if _, wanted := keys[key]; wanted {
							if _, seen := named.found[key]; !seen {
								named.found[key] = keyedCell{row, column, cell}
							}
						}
					}
				}
			}
		}
	}
	for key, keyed := range inherited {
		if _, found := own[key]; !found {
			own[key] = keyed
		}
	}
	return own
}

// Gap is the work one task's shortfall on one metric asks for, with every
// row that falls short and its reason or values. Key names the gap the same
// way in every record, so its row is proposed once and its verifier finds
// it again. A decline names one cell, and Target is the value that cell is
// to be restored to: the worst value that would have held its reference, which
// is the reference's value, worse by what the cell's readings allowed. It is
// kept by the row proposed the first time and never replaced by a later, worse
// one.
type Gap struct {
	Key, Title, Detail string
	// Aliases are the other keys an open row of the decline may carry (regressionKeys): its key with its recipe in
	// it, which rows filed before the key left the recipe out carry, and the keys of the models it took the place of.
	// The decline is such a row's, and is not filed again.
	Aliases []string
	// Kind is the kind of gap, which a campaign's plan takes or leaves to another (plan.Plan.TakesGap).
	Kind    metric.GapKind
	Target  float64
	Restore bool
	// Spent is the receipt of a training target's one approved attempt that ended without meeting it
	// (TrainingAttemptReading.Receipt): the target stays unmet, and no row asks for a run of it again.
	Spent string
	// filed is the comparison a decline was filed from, of its column: Target is the bar of its reference (Then), the
	// reading whose measurement conditions a restoration is held to (History.Restored).
	filed *filing
}

// filing is a decline's comparison and the column it compared.
type filing struct {
	column metric.Name
	Comparison
}

// quality is the comparison a decline of a held-out quality was filed from, which Supported judges by its cases; nil
// for every other gap.
func (gap Gap) quality() *Comparison {
	if gap.filed == nil || gap.filed.column != metric.Quality {
		return nil
	}
	return &gap.filed.Comparison
}

// Code is the commit of the code a decline's reference was read at and of the code of the reading that declined from it
// (Cell.CodeCommit), each none where its cell records none; both none for any other gap. A reference's level was read
// at the commit of the reading that set it (judged), which a later record that carries an older reading forward does
// not hold, so the cell's own commit stands only where no level was set.
func (gap Gap) Code() (reference, reading string) {
	if gap.filed == nil {
		return "", ""
	}
	return cmp.Or(gap.filed.Then.levelCommit, gap.filed.Then.CodeCommit), gap.filed.Now.CodeCommit
}

// bar is the worst value in direction that holds a reference's cell: its value,
// worse by what it allows.
func (c Cell) bar(direction runrecord.Direction) float64 {
	if direction == runrecord.DirectionMaximize {
		return c.Value - c.allowed
	}
	return c.Value + c.allowed
}

// Gaps lists the record's gaps against its reference, which may be nil: each
// cell no record measures, each failure-rate above zero, each cell that declined
// against its reference by more than the reference allows (one gap for each, by
// its model, task, measure and contract; a cell nothing compares, or that the
// record no longer has, is Unknown and reported by Moves, never filed), each
// held-out quality that is not applicable because its task's held-out
// evaluation is only proposed, and each trained model's held-out quality
// that fell below its base model's on the verdict that judged them. No list of
// exceptions turns a decline off: each environment is judged only against its own
// earlier readings, so a level a change once bought is the baseline its later
// readings hold, and a decline past what that baseline allows is filed, to be
// fixed or to wait on the owner's answer in the plan.
func (record Record) Gaps(reference *Record) []Gap {
	return slices.Concat(
		record.gaps(reference),
		record.trainingGaps(declaredTargets()),
		record.workflowReferenceGaps(declaredWorkflowReferences()),
	)
}

// Answer is a measured cell that answers a gap's key, with its row and column (Record.Answers).
type Answer struct {
	Row    Row
	Column metric.Name
	Cell   Cell
}

// ComparisonRequest identifies the serving request to measure. A workflow's
// key still identifies it before the new driver has a reference.
func (record Record) ComparisonRequest(key string) (model artifact.ID, task recipe.Task, userSize bool) {
	if WorkflowKey(key) {
		if row, name := record.workflowRequest(key); name != "" {
			return row.Model, row.Task, true
		}
	} else if named, ok := cellsByKey(record.Rows, map[string]Target{key: {}})[key]; ok && named.cell.Served() {
		return named.row.Model, named.row.Task, named.cell.AtUserSize()
	}
	return model, task, false
}

// Answers are the measured cells whose readings close the gap key names where the record does not show it open: the cell
// a decline's key names, the readings a workflow reference judges, and, of a task, each cell measured, its held-out
// quality or its failure rate, of the rows a run still measures. A gap no reading closes has none: a training target and a trained model's
// quality are judged by the verdict on the weights one run wrote, an evaluation still proposed and a path still
// uncompared by what is declared of them, and a decline no cell carries by nothing (SQA-939).
func (record Record) Answers(key string) []Answer {
	if keyed, found := cellsByKey(record.Rows, map[string]Target{key: {}})[key]; found {
		return []Answer{{keyed.row, keyed.column, keyed.cell}}
	}
	var answers []Answer
	for _, row := range record.Rows {
		if row.Stale != "" || row.Unchosen || row.MeasuredOnce {
			continue
		}
		for _, column := range metric.Columns {
			measures := key == gapKey(metric.Unmeasured, row.Task) && column != metric.SetupSteps ||
				key == gapKey(metric.Unscored, row.Task) && column == metric.Quality ||
				key == gapKey(metric.Failing, row.Task) && column == metric.Failures
			if cell := row.Cells[column]; measures && cell.Measured() {
				answers = append(answers, Answer{row, column, cell})
			}
		}
		alone := record
		alone.Rows = []Row{row}
		for _, ref := range declaredWorkflowReferences() {
			for cell := range alone.workflowReadings(ref) {
				if key == ref.key(cell.Contract.Metric) {
					answers = append(answers, Answer{row, warmColumn(cell), cell})
				}
			}
		}
	}
	return answers
}

// gaps is Gaps of the record's own cells, against reference.
func (record Record) gaps(reference *Record) []Gap {
	var before Record
	if reference != nil {
		before = *reference
	}
	grouped := map[string]*Gap{}
	var declines []Gap
	// One gap per kind and task: its metrics are lines of the one row, so
	// a task's missing measurements are one piece of work.
	add := func(kind metric.GapKind, row *Row, column metric.Name, line string) {
		key := gapKey(kind, row.Task)
		if grouped[key] == nil {
			grouped[key] = &Gap{Key: key, Title: gapTitle(kind, row.Task), Kind: kind}
		}
		grouped[key].Detail += "- " + row.Name + " " + string(column) + ": " + line + "\n"
	}
	for _, pair := range record.Pairs(before) {
		if pair.After == nil {
			continue
		}
		row := pair.After
		for _, column := range metric.Columns {
			for _, comparison := range pair.Compare(column) {
				if comparison.Verdict == regressed {
					direction := cmp.Or(comparison.Now.Direction, columnDirections[column])
					target := comparison.Then.bar(direction)
					own, inherited := regressionKeys(*row, column, comparison.Now)
					declines = append(declines, Gap{
						Key: own[0], Aliases: append(own[1:], inherited...),
						Kind: metric.Regressed, Restore: true, Target: target,
						Title:  fmt.Sprintf("Restore %s %s %s to %.9g %s", row.Name, row.Task, column, target, comparison.Then.Unit),
						Detail: fmt.Sprintf("- %s %s, %+v: %s\n", row.Name, column, comparison.Now.Contract, comparison.Why),
						filed:  &filing{column, comparison},
					})
				}
			}
			switch cell := row.Cells[column]; {
			case !cell.Measured() && !cell.NotApplicable:
				add(metric.Unmeasured, row, column, cell.Reason)
			case cell.Carried:
				// A carried reading stands in the record, and is still owed a reading of its own (Record.Carry), except a
				// reading of a model the run's list leaves out (Row.Unchosen), which stands until a run is given it:
				// Qwen3.5-9B's six carried readings were filed as unmeasured at 3a7b3877d while the run measured
				// Qwen3.5-4B, the model its list names for the path the two share (SQA-527).
				if !row.Unchosen {
					add(metric.Unmeasured, row, column, "not measured since the previous scorecard: its newest reading is of "+cell.ReadOn())
				}
			case column == metric.Quality && cell.NotApplicable && cell.Proposed:
				// Only a held-out evaluation still proposed is work to define; a quality
				// declared not applicable, with its reason, is no gap. A model the run's list leaves
				// out (Row.Unchosen) is owed no evaluation defined for it, as it is owed no carried
				// reading: gemma-4-12B-it's projection, beside its listed FP8 sibling, was filed at
				// 3a7b3877d (projection-uses).
				if !row.Unchosen {
					add(metric.Unscored, row, column, cell.Reason)
				}
			case column == metric.Failures && cell.Value > 0:
				add(metric.Failing, row, column, cell.Label)
			}
		}
		if cell := row.Cells[metric.Quality]; cell.Measured() && cell.Base != nil && worse(cell.Direction, cell.Value, *cell.Base, Cell{Value: *cell.Base}.allows(metric.Quality, cell.Value)) {
			add(metric.BelowBase, row, metric.Quality, cell.QualityText())
		}
		if row.PathUnchecked() {
			add(metric.Uncompared, row, metric.Quality, uncompared)
		}
	}
	gaps := declines
	for _, gap := range grouped {
		gaps = append(gaps, *gap)
	}
	slices.SortFunc(gaps, func(left, right Gap) int { return strings.Compare(left.Key, right.Key) })
	return gaps
}

// Supported keeps each gap except a decline of a held-out quality that what its two readings rest on does not support, read from the store at root, and returns a line for each decline it drops.
//   - both readings' reports name each case's outcome (evaluation.CaseOutcomes) => the decline stands <=> the exact paired test over the cases answered differently gives pairedTail or less, over every case the earlier reading answered (pairedByOutput)
//   - a case the earlier reading answered and the later left out => the decline stands, the case named
//   - no such outcomes and a standard error stated => the decline stands <=> it moved more than noiseDeviates times the two readings' errors taken as independent
//   - neither => the decline stands, judged by its value as Gaps judged it
//   - a decline that stands says in its Detail what judged it
//   - the store opens read-only and only when a held-out quality declined, because an open replays the whole store.
func Supported(ctx context.Context, root string, gaps []Gap) (kept []Gap, dropped []string) {
	if !slices.ContainsFunc(gaps, func(gap Gap) bool { return gap.quality() != nil }) {
		return gaps, nil
	}
	store, unopened := overgodb.OpenReadOnly(root)
	if unopened == nil {
		defer store.Close()
	}
	for _, gap := range gaps {
		if gap.quality() == nil {
			kept = append(kept, gap)
			continue
		}
		stands, why := judgeQuality(ctx, store, unopened, *gap.quality())
		if !stands {
			dropped = append(dropped, gap.Key+" ("+gap.Title+") is not filed because "+why)
			continue
		}
		gap.Detail += "- the decline stands because " + why + "\n"
		kept = append(kept, gap)
	}
	return kept, dropped
}

// pairedTail is the most chance a decline of a held-out quality may have and stand, by the exact paired test over the cases its two readings answered differently.
//   - pairedTail = the one-sided tail a normal reading leaves beyond noiseDeviates of its standard errors
//   - that tail because a share is then judged at the level its stated noise is
//   - pairedTail moves with noiseDeviates and is reconsidered with it
var pairedTail = half * math.Erfc(noiseDeviates/math.Sqrt2)

// comparedReadings is how many readings a comparison sets side by side: the reference and the one judged against it.
const comparedReadings = 2

// outputsOf names, by case name, what each case of the reading source is counted as: a suite that asks several
// questions of one picture or clip (evaluation.CaseMedia) is counted output by output, its questions read together, and
// outputs says so, since they are one piece of evidence each and a decline counted question by question stood on fewer
// pictures than its count said (the owner's review, 2026-11-09); any other suite's case is its own. A suite whose cases
// cannot be read says why, since counting its cases one by one could count a picture as several.
func outputsOf(ctx context.Context, store *overgodb.Store, source artifact.ID) (key func(name string) string, outputs bool, err error) {
	media, err := evaluation.CaseMedia(ctx, store, source)
	if err != nil {
		return nil, false, err
	}
	if len(slices.Compact(slices.Sorted(maps.Values(media)))) < len(media) {
		return func(name string) string { return cmp.Or(media[name], name) }, true, nil
	}
	return func(name string) string { return name }, false, nil
}

// pairedByOutput sets each case the earlier reading answered, the reference, beside the later reading's answer to it,
// and counts where the later answered fewer right, more, or as many, each output of a suite that asks several questions
// of one once (outputsOf, by the earlier reading's suite). A case the later reading left out is refused, named
// (evaluation.DeclaredCases), as a decline it may hide stands until a reading answers it; a case only the later reading
// answered stays outside the pair until a reading that answered it is the reference, and beyond counts them.
func pairedByOutput(key func(name string) string, outputs bool, before, after map[string]bool) (lost, gained, same, beyond uint64, err error) {
	declared, later := make(map[string]string, len(before)), maps.Clone(after)
	for name := range before {
		declared[name] = key(name)
	}
	maps.DeleteFunc(later, func(name string, _ bool) bool {
		_, answered := before[name]
		return !answered
	})
	cases, err := evaluation.DeclaredCases(declared, before, later)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	// right counts, by output, the cases each reading answered right, the earlier reading's first.
	right := map[string][comparedReadings]int{}
	for _, name := range cases {
		counts := right[declared[name]]
		for at, answered := range []bool{before[name], after[name]} {
			if answered {
				counts[at]++
			}
		}
		right[declared[name]] = counts
	}
	for _, counts := range right {
		switch {
		case counts[1] < counts[0]:
			lost++
		case counts[1] > counts[0]:
			gained++
		default:
			same++
		}
	}
	return lost, gained, same, uint64(len(after) - len(later)), nil
}

// judgeQuality says whether a decline of a held-out quality stands by what its two readings rest on, and why (Supported).
func judgeQuality(ctx context.Context, store *overgodb.Store, unopened error, declined Comparison) (bool, string) {
	then, now := declined.Then, declined.Now
	var unpaired string
	switch {
	case unopened != nil:
		unpaired = "the store cannot be opened (" + unopened.Error() + ")"
	case then.Contract.Metric != shareMetric && then.Contract.Metric != promptStrictMetric:
		unpaired = "a " + then.Contract.Metric + " is no share of cases answered right"
	default:
		before, beforeErr := evaluation.CaseOutcomes(ctx, store, then.Source)
		after, afterErr := evaluation.CaseOutcomes(ctx, store, now.Source)
		if err := errors.Join(beforeErr, afterErr); err != nil {
			unpaired = "the store names no outcome of a case both readings answered (" + err.Error() + ")"
			break
		}
		key, outputs, err := outputsOf(ctx, store, then.Source)
		if err != nil {
			return true, "what each case of the earlier reading asks about cannot be read, and a decline it may hide stands until it can be (" + err.Error() + ")"
		}
		lost, gained, same, beyond, err := pairedByOutput(key, outputs, before, after)
		if err != nil {
			return true, "the later reading left out a case the earlier answered, and a decline it may hide stands until a reading answers it (" + err.Error() + ")"
		}
		tail := tensorstats.ExactPairedBinary(lost, gained, same).Tail
		said := fmt.Sprintf("%d of the %d cases both readings answered went from right to wrong and %d from wrong to right, and so many go wrong with chance %.3g where either way is as likely, against the %.3g a decline stands at",
			lost, lost+gained+same, gained, tail, pairedTail)
		if outputs {
			said = fmt.Sprintf("%d of the %d outputs both readings answered questions of had fewer of their questions answered right and %d more, and so many go fewer with chance %.3g where either way is as likely, against the %.3g a decline stands at",
				lost, lost+gained+same, gained, tail, pairedTail)
		}
		if beyond > 0 {
			said += fmt.Sprintf("; the later reading answered %d more, outside the pair until a reading of them is the reference", beyond)
		}
		return tail <= pairedTail, said
	}
	if noise := math.Hypot(then.Noise, now.Noise); noise > 0 {
		move := math.Abs(now.Value - then.Value)
		return move > noiseDeviates*noise, fmt.Sprintf("%s, so its move of %.3g is judged against %d times %.3g, the two readings' standard errors taken as independent", unpaired, move, noiseDeviates, noise)
	}
	return true, unpaired + ", and no standard error is stated, so it is judged by its value"
}

// gapTitle names the work a gap asks for.
func gapTitle(kind metric.GapKind, task recipe.Task) string {
	switch kind {
	case metric.BelowBase:
		return fmt.Sprintf("Make %s beat its base model on held-out quality", task)
	case metric.Failing:
		return fmt.Sprintf("Fix the %s attempts that failed", task)
	case metric.Uncompared:
		return fmt.Sprintf("Compare the path a %s request takes with a reference output for each model it is scored on", task)
	case metric.Unscored:
		return fmt.Sprintf("Define the held-out evaluation that measures %s quality", task)
	default:
		return fmt.Sprintf("Measure %s's unmeasured cells", task)
	}
}

// presetText names the request a reading ran, or that it recorded none.
func presetText(preset media.Preset) string {
	if preset == (media.Preset{}) {
		return "a request it did not record"
	}
	return preset.String()
}

// startText says in words the page-cache state a load started from (Cell.Start).
func startText(start runrecord.LoadStart) string {
	if start == "" {
		return "a state its attempts did not record"
	}
	return "its files " + string(start)
}
