package scorecard

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/evaluation"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/scorecard/metric"
)

// unreadSpeed stands in the speed table where a row's warm speed was not read.
const unreadSpeed = "—"

// digitGroup is how many digits a thousands separator groups.
const digitGroup = 3

// speedOtherColumns are the speed table's columns beside its prompt lengths': the model's and tg's.
const speedOtherColumns = 2

// SpeedTable is the README's table of the record's warm speed, in the record's order, one line for each inference row
// any warm speed was read for: its prompt processing (pp) at about each of evaluation.PromptLengths, the tokens it read
// uncached over the time to its first token (Cell.Rate), with how many it read (Cell.Tokens), since a reading counts
// at a length within 25% of it (SQA-336), and that time; and its token generation (tg), output tokens over decode time
// on a request again on the loaded model. A reading older than the record before carries its date (Record.Carry). A
// cell is read only on its warm contract, so a record measured before speed was read warm, or before its readings kept
// their token counts, gives no figure, and the first request after a load gives none.
func (record Record) SpeedTable() string {
	var table strings.Builder
	table.WriteString("| Model |")
	for _, length := range evaluation.PromptLengths {
		fmt.Fprintf(&table, " pp, about %s tokens |", thousands(length))
	}
	table.WriteString(" tg |\n|" + strings.Repeat(" --- |", len(evaluation.PromptLengths)+speedOtherColumns) + "\n")
	for _, row := range record.Rows {
		if row.Task != recipe.TaskInference || row.Stale != "" {
			continue
		}
		var cells []string
		read := false
		for _, length := range evaluation.PromptLengths {
			at := slices.IndexFunc(row.Lengths, func(cell Cell) bool {
				return cell.Prompt == length && cell.Contract.Metric == lengthFirstMetric(length) && cell.Value > 0 && cell.Rate > 0
			})
			if at < 0 {
				cells = append(cells, unreadSpeed)
				continue
			}
			cell := row.Lengths[at]
			seconds := time.Duration(cell.Value * float64(time.Millisecond)).Seconds()
			text := fmt.Sprintf("%s tok/s (%.2f s)", thousands(int(math.Round(cell.Rate))), seconds)
			if cell.Tokens > 0 {
				text = fmt.Sprintf("%s tok/s, %s tokens in %.2f s", thousands(int(math.Round(cell.Rate))), thousands(int(math.Round(cell.Tokens))), seconds)
			}
			cells = append(cells, text)
			read = true
		}
		if rate := row.Cells[metric.Throughput]; rate.Contract.Metric == warmRateMetric && rate.Value > 0 {
			cells = append(cells, thousands(int(math.Round(rate.Value)))+" tok/s")
			read = true
		} else {
			cells = append(cells, unreadSpeed)
		}
		if read {
			fmt.Fprintf(&table, "| %s | %s |\n", row.Name, strings.Join(cells, " | "))
		}
	}
	return table.String()
}

// GenerationTable is the README's table of the record's generated pictures and clips, after its speed table: one line
// for each image or video row with a measured time at the size a person asks for that names the preset it ran, a row
// with none left out: that time with its preset, since it is the time a person gets, then where the newest attempt at that size
// went (Row.Stages), with that attempt's own time, since its parts are one attempt's and the time is the median of
// several (SenseNova's 130.7 s median beside parts of 10.9 s and 120.0 s, of an attempt of 132.3 s, SQA-512). The
// time is the level the cell's newest attempts hold (Cell.newestLevel), and says how many they are and what their
// loads started from, where the scorecard's own is the median of its newest run's attempts alone (medianOfRun): a run
// takes one attempt where no limit is near, and a first attempt after other work reads its weights slowly (Krea's
// 292.9 s beside 63.8 s and 63.5 s), which the scorecard judges as its run's reading and a reader takes for the
// model's speed. A record measured before its attempts kept their presets gives no table.
func (record Record) GenerationTable() string {
	var lines strings.Builder
	for _, row := range record.Rows {
		if row.Task != recipe.TaskImageGen && row.Task != recipe.TaskVideoGen || row.Stale != "" {
			continue
		}
		at := slices.IndexFunc(row.Warm, func(cell Cell) bool {
			return cell.Contract.Metric == userSizeTimeMetric && cell.Measured() && cell.Preset.Ran()
		})
		if at < 0 {
			continue
		}
		cell := row.Warm[at]
		level, attempts := cell.newestLevel()
		sized := fmt.Sprintf("%.1f s", time.Duration(level*float64(time.Millisecond)).Seconds())
		if attempts > 1 {
			sized += fmt.Sprintf(", median of %d attempts", attempts)
		}
		if cell.Start != "" {
			sized += " from " + string(cell.Start) + " files"
		}
		fmt.Fprintf(&lines, "| %s | %s (%s) | %s |\n", row.Name, sized, cell.Preset, stagesText(row.Stages))
	}
	if lines.Len() == 0 {
		return ""
	}
	return "\n| Model | time at the size a person asks for | where its newest attempt at a person's size went, after that attempt's own time |\n| --- | --- | --- |\n" + lines.String()
}

// newestLevel is a timing as the README reads it and how many attempts it is of: the median of the cell's newest
// levelReadings attempts, which one attempt far from the others does not move, or its Value, of no counted attempt,
// where the cell carries none.
func (c Cell) newestLevel() (value float64, attempts int) {
	if attempts = min(levelReadings, len(c.Repeats)); attempts == 0 {
		return c.Value, 0
	}
	return median(slices.Clone(c.Repeats[:attempts])), attempts
}

// stageShare is the share of a request's wall, one part in stageShare, a part takes at least to be named where its
// time went.
const stageShare = 20

// stagesText is where an attempt's wall went: the attempt's own time, its parts' sum, then its parts of a stageShare-th
// of it or more, in the order they ended.
func stagesText(stages []processmeasure.Part) string {
	var wall time.Duration
	for _, part := range stages {
		wall += part.Wall
	}
	var named []string
	for _, part := range stages {
		if wall > 0 && part.Wall*stageShare >= wall {
			named = append(named, fmt.Sprintf("%s %.1f s", part.Name, part.Wall.Seconds()))
		}
	}
	if len(named) == 0 {
		return unreadSpeed
	}
	return fmt.Sprintf("%.1f s: %s", wall.Seconds(), strings.Join(named, ", "))
}

// thousands writes a count with a comma between each group of three digits.
func thousands(count int) string {
	digits := strconv.Itoa(count)
	var grouped strings.Builder
	for index, digit := range digits {
		if index != 0 && (len(digits)-index)%digitGroup == 0 {
			grouped.WriteByte(',')
		}
		grouped.WriteRune(digit)
	}
	return grouped.String()
}
