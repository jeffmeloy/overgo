package scorecard

import (
	"strings"
	"testing"
	"time"

	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// TestTheStagesAreTheNewestAttemptsWithItsOwnTotal holds the generation table's parts to the attempt they are of: a row's
// time at a person's size is the median of its newest attempts and its parts are the newest attempt's, so SenseNova's
// 130.7 s stood beside parts of 10.9 s and 120.0 s, which pass it (SQA-512). The parts are said after their attempt's
// own time, their sum.
func TestTheStagesAreTheNewestAttemptsWithItsOwnTotal(t *testing.T) {
	t.Parallel()
	sized := media.Preset{Width: 2048, Height: 2048, Steps: 50, Sampler: "flow Euler"}
	row := Row{Name: "SenseNova", Task: recipe.TaskImageGen,
		Warm: []Cell{{Value: 130_670, Preset: sized, Contract: Contract{Metric: userSizeTimeMetric}}},
		Stages: []processmeasure.Part{
			{Name: "model session leased", Wall: 10_900 * time.Millisecond, Times: 1},
			{Name: "model.routed-image-integrate", Wall: 120_000 * time.Millisecond, Times: 1},
			{Name: "(no part names)", Wall: 1_400 * time.Millisecond, Times: 1},
		}}
	table := (Record{Rows: []Row{row}}).GenerationTable()
	want := "| SenseNova | 130.7 s (2048 x 2048, 50 steps, flow Euler) | 132.3 s: model session leased 10.9 s, model.routed-image-integrate 120.0 s |"
	if !strings.Contains(table, want) || !strings.Contains(table, "where its newest attempt at a person's size went") {
		t.Fatalf("the generation table reads\n%s\nwant the parts after their attempt's own time:\n%s", table, want)
	}
}

// TestAPersonsTimeIsTheMedianOfItsNewestAttempts holds the README's time at a person's size to the level its newest
// attempts hold: in scorecard-20261221T162730Z each picture's and clip's cell read the one attempt of its run, Krea's
// 292.9 s beside 63.8 s and 63.5 s for the two before it and LiveEdit's 93.7 s beside 16.4 s and 16.5 s, every one from
// dropped files, and the README would have printed them as the models' speed. The time is the median of the three
// newest attempts and says so and what their loads started from, a cell of one attempt says its start alone and one
// that names no start says neither, the summary's fastest clip is read the same way, and a row with no time at a
// person's size, or whose newest attempt there lost its reading (it had printed 0.0 s), is left out.
func TestAPersonsTimeIsTheMedianOfItsNewestAttempts(t *testing.T) {
	t.Parallel()
	picture := media.Preset{Width: 2048, Height: 2048, Steps: 8, Sampler: "flow Euler"}
	clip := media.Preset{Width: 832, Height: 480, Frames: 33, Steps: 4, Sampler: "chunk-causal flow"}
	held := map[metric.Name]Cell{metric.PeakMemory: {Value: 1}, metric.FirstOutput: {Value: 7_100, Preset: clip}}
	sized := func(preset media.Preset, start runrecord.LoadStart, repeats ...float64) []Cell {
		return []Cell{{Value: repeats[0], Preset: preset, Start: start, Repeats: repeats, RunRepeats: 1, Contract: Contract{Metric: userSizeTimeMetric}}}
	}
	record := Record{Rows: []Row{
		{Name: "Krea", Task: recipe.TaskImageGen, Warm: sized(picture, runrecord.LoadStartDropped, 292_900, 63_800, 63_500, 63_600, 62_500, 65_100)},
		{Name: "LiveEdit", Task: recipe.TaskVideoGen, Cells: held, Warm: sized(clip, runrecord.LoadStartDropped, 93_700, 16_400, 16_500)},
		{Name: "Self-Forcing", Task: recipe.TaskVideoGen, Cells: held, Warm: sized(clip, "", 25_500)},
		{Name: "SimpleDiffusion", Task: recipe.TaskImageGen, Warm: sized(picture, runrecord.LoadStartResident, 900)},
		{Name: "Lost", Task: recipe.TaskImageGen, Warm: []Cell{{Reason: "unknown", Preset: picture, Contract: Contract{Metric: userSizeTimeMetric}}}},
		{Name: "Wan", Task: recipe.TaskVideoGen, Cells: held},
	}}
	want := "\n| Model | time at the size a person asks for | where its newest attempt at a person's size went, after that attempt's own time |\n| --- | --- | --- |\n" +
		"| Krea | 63.8 s, median of 3 attempts from dropped files (2048 x 2048, 8 steps, flow Euler) | — |\n" +
		"| LiveEdit | 16.5 s, median of 3 attempts from dropped files (832 x 480, 33 frames, 4 steps, chunk-causal flow) | — |\n" +
		"| Self-Forcing | 25.5 s (832 x 480, 33 frames, 4 steps, chunk-causal flow) | — |\n" +
		"| SimpleDiffusion | 0.9 s from partly resident files (2048 x 2048, 8 steps, flow Euler) | — |\n"
	if table := record.GenerationTable(); table != want {
		t.Fatalf("the generation table reads\n%s\nwant each time the median of its newest attempts, saying how many and what they started from:\n%s", table, want)
	}
	if summary, fastest := record.HighlightsSummary(), "- **Fastest user-size video clip:** 16.5 s (`LiveEdit`).\n"; !strings.Contains(summary, fastest) {
		t.Fatalf("the summary reads\n%s\nwant the fastest clip read as the table reads it:\n%s", summary, fastest)
	}
}
