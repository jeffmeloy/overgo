// Package scorecard is the user-facing measure of improvement: for every
// activated model and task, what a user feels -- time to first output,
// throughput, held-out answer quality, failures, load time, peak device
// memory and setup steps -- read from the store's records. A cell no record
// measures carries the reason, so a gap is visible rather than blank.
package scorecard

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/tensorstats"
)

// catalogLimit bounds the activation listing; a truncated catalog is
// refused rather than read as every model.
const catalogLimit = 4096

// Cell is one measured value with its unit, what it measures and the record
// it came from, or the reason no record measures it. NotApplicable marks a
// metric the task's output cannot have, or a held-out quality whose
// evaluation is only proposed: its reason says why, and no measurement is
// missing. Direction says which way a held-out quality improves; Contract
// says what the value is, typed, for comparison. Base is a trained model's
// base model value on the same contract, from the held-out verdict that
// judged the two; nil where no verdict judged the value against a base.
type Cell struct {
	Value float64  `json:"value,omitzero"`
	Base  *float64 `json:"base,omitempty"`
	// AgainstBase is a trained model's base's reading of the same cell, shown beside it and judged by no gap: the owner
	// chooses what runs and what training starts from.
	AgainstBase *float64    `json:"against_base,omitempty"`
	Unit        string      `json:"unit,omitzero"`
	Label       string      `json:"label,omitzero"`
	Source      artifact.ID `json:"source,omitzero"`
	CodeCommit  string      `json:"code_commit,omitzero"`
	Environment artifact.ID `json:"environment,omitzero"`
	// Driver is the GPU driver's report of itself as the reading was taken, as its environment names it
	// (nameDrivers), none where it names none: a workflow reference judges a reading of its own driver alone.
	Driver string `json:"driver,omitzero"`
	// Policy is the runtime policy a serving cell's attempts ran under, none for a record from before it or a cell of
	// another origin. A reading under one policy is compared with its predecessor under another, its verdict naming
	// both, and the earlier readings that set a reference's allowance are its own policy's.
	Policy artifact.ID `json:"policy,omitzero"`
	// Start is the page-cache state the loads a timing includes started from (runrecord.LoadCache.Start): its load
	// phase's, or a whole output's, which includes its load. A reading is compared only with readings whose loads started
	// from the same state, and none is one: a record from before attempts recorded it, or a cell of any other timing.
	Start         runrecord.LoadStart `json:"start,omitzero"`
	Reason        string              `json:"reason,omitzero"`
	NotApplicable bool                `json:"not_applicable,omitzero"`
	// Proposed marks a held-out quality that is not applicable only because its
	// task's held-out evaluation is proposed and not yet defined: the one case that
	// is work to do, and the one the cycle files a row for.
	Proposed  bool                `json:"proposed,omitzero"`
	Direction runrecord.Direction `json:"direction,omitzero"`
	Contract  Contract            `json:"contract,omitzero"`
	// Attempts is the denominator of a failed share: the attempts it counts, so
	// two shares compare as counts and not as rates over unlike samples.
	Attempts int `json:"attempts,omitzero"`
	// Spread is how far the attempts of its run a serving timing is the median of stand from it:
	// their median distance from that median, as a share of it, which one attempt far from the others
	// does not widen. It is stated beside the reading and judges nothing: what a later record's cell
	// is allowed is its reference's, from the cell's earlier readings (Reference). Zero where one
	// attempt measured it.
	Spread float64 `json:"spread,omitzero"`
	// Repeats are what a serving timing's or peak memory's newest attempts read under its environment, runtime policy
	// and preset, newest first, referenceWindow at most: its own repeats of the work, those its newest run took, which
	// the timing is the median of, and the earlier runs' before them, since a repeat of the same work under the same
	// environment, policy and preset says how far an attempt moves whatever code it ran. A cell whose records hold fewer
	// readings than judge it is judged by them, where they are fewestReadings or more (Reference), so a cell a run
	// measured that often is judged from that run on. None for every other cell.
	Repeats []float64 `json:"repeats,omitempty"`
	// PeaksWithoutFillingExperts parallels Repeats for a filling residency. Zero marks an attempt that only
	// measured physical bytes. Value and Repeats always publish the physical high water.
	PeaksWithoutFillingExperts []float64 `json:"peaks_without_filling_experts,omitempty"`
	// RepeatSources are the attempts Repeats read, one for each and in the same order, so a history judges every
	// attempt a serving reading stands on and not only the one it names (judgedHistory): the store may set any of them
	// aside after the record is published. None in a record published before cells named them (unnamedMedian), and for
	// every cell without Repeats.
	RepeatSources []artifact.ID `json:"repeat_sources,omitempty"`
	// RunRepeats is how many of the leading Repeats its newest run took, those Value is read from (runReading): a
	// timing is their median, a peak memory the newest of them. Zero where RepeatSources are none.
	RunRepeats int `json:"run_repeats,omitzero"`
	// Cases is how many cases a held-out quality rests on: a suite's cases, a
	// held-out verdict's records, a transcription report's utterances. Zero
	// where no record counts them.
	Cases uint64 `json:"cases,omitzero"`
	// Supported says a trained model's held-out verdict shows a gain its cases support, and Objective what it judged it on.
	Supported bool        `json:"supported,omitzero"`
	Objective artifact.ID `json:"objective,omitzero"`
	// Noise is the standard error supplied or estimated from the measurement's records.
	// Share estimates use a binomial model, whose independence is not established by case counts.
	// Verdict means use record scores and pooled word-error rates use utterance observations.
	// Zero means no estimate or an estimated error of zero.
	// Supported uses Noise where per-case outcomes are absent.
	Noise float64 `json:"noise,omitzero"`
	// Constant is what an answer that reads no input scores on a held-out
	// quality's measure, where the measure has one: chance for a choice among a
	// case's alternatives, the commonest label or class for label accuracy. Nil
	// where it has none, as a judged generation has: there another model answers
	// about what this one drew.
	Constant *float64 `json:"constant,omitempty"`
	// Soft is a share of choices' soft share beside it (evaluation.SoftMetric): how sure the judge was of the right
	// answers, which falls where a share at its ceiling cannot. Nil where the suite scores none.
	Soft *float64 `json:"soft,omitempty"`
	// Motion is how a suite of clips' clips move beside its judged share (evaluation.ClipMotion), which no question
	// about their content sees. Nil where the suite measured none.
	Motion *Motion `json:"motion,omitempty"`
	// Characters is the share of the characters a suite of drawn text's pictures were asked to hold that its reader
	// read back (evaluation.CharacterMetric), beside the judge's choice. Nil where no reader read the suite.
	Characters *float64 `json:"characters,omitempty"`
	// Version is the reading a cell of one compared version of a suite of versions stands on (versionCell), as a
	// judge's calibration reads a degradation of its outputs: how many outputs the version scored lower than the
	// suite's reference, higher and the same. Nil for every other cell.
	Version *evaluation.VersionReading `json:"version,omitempty"`
	// Agreement is what a cell of a judge's agreement with the judge the calibration suites name stands on, rank by
	// rank on the same outputs (agreementCell). Nil for every other cell.
	Agreement *JudgeAgreement `json:"agreement,omitempty"`
	// Compared names the test that compares the path a request takes with a
	// reference output, for a held-out quality that path produced, and
	// Uncompared says why no such comparison is made where one was decided
	// against. A reading with neither has met no reference: a fault in its
	// path would read as its score.
	Compared   string `json:"compared,omitzero"`
	Uncompared string `json:"uncompared,omitzero"`
	// OutsideUse says what a held-out quality measures where that is not what
	// its model is for by the model's own documentation. Empty where the
	// reading is of the model's use, or no use is recorded for it.
	OutsideUse string `json:"outside_use,omitzero"`
	// Measure names what a held-out quality from an evaluation was scored on: a
	// catalogued suite by its name, a set the evaluation circuit scored by the
	// source its builder gave it and its cases, which a set built again shares.
	Measure string `json:"measure,omitzero"`
	// Unread is how many of the answers a held-out quality rests on named no
	// option the evaluation could read, where the answers were generated: each
	// is counted wrong, so a reading with many says as much of how answers are
	// read as of what the model knows.
	Unread uint64 `json:"unread,omitzero"`
	// UnreadCauses sorts the Unread answers by why each named no option, so a reading says how many of its losses the
	// request made and how many the model did.
	UnreadCauses evaluation.UnreadCauses `json:"unread_causes,omitzero"`
	// Developed is how many of the cases a held-out quality rests on are development evidence of its dataset, asked by
	// an exploratory protocol or to choose the protocol it was read under, so the reading is not held out on them.
	Developed uint64 `json:"developed,omitzero"`
	// Prompt is the length, in tokens, of the fresh prompts a first output
	// read at a longer prompt was timed at (Row.Lengths); zero for every other
	// cell.
	Prompt int `json:"prompt,omitzero"`
	// Rate, of a time to prefill at a longer prompt, is the prompt tokens read uncached per second, the median of the
	// attempts the time is read from, and Tokens the median of how many they read so; zero where their records hold
	// no token counts. A prompt's length is a bucket within 25% of it, so Tokens says what a reading read.
	Rate   float64 `json:"rate,omitzero"`
	Tokens float64 `json:"tokens,omitzero"`
	// Newest is when the newest attempt a serving timing or memory cell reads
	// started, in nanoseconds since the epoch: a cell whose newest attempt
	// started before the previous record was published was not measured since
	// it, and is Carried (Record.Carry). Zero for every other cell.
	Newest int64 `json:"newest_unix_ns,omitzero"`
	// Carried says a serving cell's reading is its newest, read before the previous record was published and not
	// since: the record keeps it, dated by Newest, where it once published a gap, so a record published between two
	// full measurement runs holds every cell's newest reading and says which are older than the record before it. The
	// README prints the reading undated, as every reading it prints is the newest (TestTheReadmeReportsNoColdSpeed).
	Carried bool `json:"carried,omitzero"`
	// Preset is what the attempts a generated picture's or clip's timing or memory reads ran: its size, steps, guidance,
	// sampler and shift. None for every other cell.
	Preset media.Preset `json:"preset,omitzero"`
	// allowed, unjudged and readFrom are a reference's alone (Reference) and are never
	// published: how far, in the cell's unit, a later reading may stand worse
	// than the reference's value, why nothing is judged against it, said
	// where its earlier readings are too few to say what the cell holds, and the
	// attempts its value and allowance were read from (judged).
	allowed  float64
	unjudged string
	readFrom []artifact.ID
	// levelSource is the median observation of the first winning reference window, and levelCommit the commit of the
	// code it was read at (Cell.CodeCommit).
	levelSource artifact.ID
	levelCommit string
	// workingReference holds the separately judged level and allowance when both readings exclude filling slots.
	workingReference       *Cell
	excludesFillingExperts bool
}

// Motion is a suite's clips' similarity of each frame's image embedding to the next: the mean over its clips of each
// clip's mean and of each clip's lowest, the share of the clips with a source clip whose lowest falls below their
// source's, and the share of them stiller than their source, where the suite had sources.
type Motion struct {
	Mean              float64  `json:"mean"`
	Lowest            float64  `json:"lowest"`
	BelowSource       *float64 `json:"below_source,omitempty"`
	StillerThanSource *float64 `json:"stiller_than_source,omitempty"`
}

// readMetric is the value of the metric named that a reading's metrics carry, nil where they carry none.
func readMetric(metrics map[string]float64, name string) *float64 {
	if value, carried := metrics[name]; carried {
		return &value
	}
	return nil
}

// readMotion is the motion a reading's metrics carry, nil where they carry none.
func readMotion(metrics map[string]float64) *Motion {
	mean, measured := metrics[evaluation.FrameSimilarityMetric]
	if !measured {
		return nil
	}
	motion := &Motion{Mean: mean, Lowest: metrics[evaluation.LowestFrameSimilarityMetric]}
	if below, sourced := metrics[evaluation.BelowSourceMetric]; sourced {
		motion.BelowSource = &below
	}
	motion.StillerThanSource = readMetric(metrics, evaluation.StillerThanSourceMetric)
	return motion
}

// QualityText renders a held-out quality as a user reads it: its value, its
// base model's beside it when a verdict judged it against one, the noise of
// the value and the cases it rests on where a record gives them, how many of
// its answers named no option where some did not, what a constant answer
// scores where the measure has one, in words when the value is no better than
// it, that it is not a measure of what the model is for where that is
// recorded, and what it measures.
func (c Cell) QualityText() string {
	text := fmt.Sprintf("%.4g", c.Value)
	if order := tifaOrder(c.Measure); order != "" {
		text = "TIFA (" + order + " choices) " + text
	}
	if c.Noise > 0 {
		text += fmt.Sprintf(" ±%.2g", c.Noise)
	}
	if c.Base != nil {
		text += fmt.Sprintf(" vs base %.4g", *c.Base)
	}
	if c.Soft != nil {
		text += fmt.Sprintf(", soft %.4g", *c.Soft)
	}
	if c.Motion != nil {
		text += fmt.Sprintf(", frame to frame %.4g, lowest %.4g", c.Motion.Mean, c.Motion.Lowest)
		if c.Motion.BelowSource != nil {
			text += fmt.Sprintf(", %.3g of clips below their source's lowest", *c.Motion.BelowSource)
		}
		if c.Motion.StillerThanSource != nil {
			text += fmt.Sprintf(", %.3g of clips stiller than their source", *c.Motion.StillerThanSource)
		}
	}
	if c.Characters != nil {
		text += fmt.Sprintf(", %.4g of the asked characters read back", *c.Characters)
	}
	if c.Version != nil {
		text += fmt.Sprintf(", %s scored lower at %d outputs, higher at %d and the same at %d", c.Version.Version, c.Version.Lower, c.Version.Higher, c.Version.Same)
	}
	if c.Agreement != nil {
		text += fmt.Sprintf(", Kendall's tau-b of its scores of the outputs against %s's", c.Agreement.Judge)
	}
	if c.Cases > 0 {
		text += fmt.Sprintf(" on %d cases", c.Cases)
		if c.Contract.Metric == shareMetric {
			switch c.Value {
			case 1:
				text += ", every one right, at the observed ceiling; generalization is unknown"
			case 0:
				text += ", none right; generalization is unknown"
			}
		}
	}
	if c.Unread > 0 {
		text += fmt.Sprintf(", %d of them answered with no option named and counted wrong", c.Unread)
		if causes := c.UnreadCauses.String(); causes != "" {
			text += " (" + causes + ")"
		}
	}
	if c.Developed > 0 {
		text += fmt.Sprintf(", %d of them development evidence, asked in choosing how the model is asked", c.Developed)
	}
	text += c.constantText()
	if c.OutsideUse != "" {
		text += ", not a measure of what the model is for"
	}
	return text + " (" + c.Label + ")"
}

// constantText compares the reading to an answer that ignores the input.
func (c Cell) constantText() string {
	if standing, has := c.againstConstant(); has {
		switch standing {
		case noBetter:
			return fmt.Sprintf(", no better than the %.4g a constant answer scores", *c.Constant)
		case withinNoise:
			return fmt.Sprintf(", within its noise of the %.4g a constant answer scores", *c.Constant)
		default:
			return fmt.Sprintf(", a constant answer scores %.4g", *c.Constant)
		}
	}
	return ""
}

// shareMetric is the metric a suite reports as the share of its cases a model
// answered right, whose standard error follows from the share and the cases.
const shareMetric = "accuracy"

// promptStrictMetric is IFEval's share of prompts every instruction of which
// held strictly: a share of cases answered right that states no standard
// error, whose prompts two readings pair as a share's cases do.
const promptStrictMetric = "prompt-strict"

// shareError is the standard error of a share of cases answered right.
func shareError(share float64, cases uint64) float64 {
	if cases == 0 || share < 0 || share > 1 {
		return 0
	}
	return math.Sqrt(share * (1 - share) / float64(cases))
}

// noiseDeviates is how many of its own standard errors a reading must stand
// above what a constant answer scores before it is read as better than one,
// and how far a held-out quality must move before its decline stands (Supported).
const noiseDeviates = 2

// Contract is what a measured value is, so two cells compare only when both
// measure the same thing: the metric, the kind of record it comes from, and
// for a held-out quality the suite and the protocol it was scored under: the
// prompting, with a transcription report's normalization, or a held-out
// verdict's target plan. Comparison binds evaluation acceptance and environment
// or a benchmark's measured execution contract;
// a display label alone cannot establish those authorities.
// A serving aggregate's scope is the recipe whose attempts it counts. A cell
// published before contracts has none, and compares with nothing.
type Contract struct {
	Metric     string      `json:"metric"`
	Origin     string      `json:"origin"`
	Suite      string      `json:"suite,omitzero"`
	Protocol   string      `json:"protocol,omitzero"`
	Comparison artifact.ID `json:"comparison,omitzero"`
	Scope      artifact.ID `json:"scope,omitzero"`
}

// measures reports whether two contracts measure the same thing: equal, or two serving aggregates whose attempts
// differ only by the recipe they ran under, since a model's change of recipe is what its serving cells judge (Flash-Next's
// first output rose 54% when e0a7e5113 activated a new recipe, and nothing compared it).
func (c Contract) measures(other Contract) bool {
	if c.Origin == originServing && other.Origin == originServing {
		c.Scope, other.Scope = artifact.ID{}, artifact.ID{}
	}
	return c == other
}

// timesItsLoad says a timing measured on the contract includes its model's load, so it is of the page-cache state the
// load started from (Cell.Start): a load's own time, served or benchmarked, and a whole output's, at the request a cell
// times and at the size a person asks for. Every other timing starts after the load, so its cell has no start to record
// and none missing.
func (c Contract) timesItsLoad() bool {
	return slices.Contains([]string{loadPhaseMetric, benchmarkLoadMetric, wholeOutputMetric, userSizeTimeMetric}, c.Metric)
}

// The kinds of record a cell's value comes from.
const (
	originBenchmark  = "benchmark"
	originServing    = "serving"
	originEvaluation = "evaluation"
	originLifecycle  = "lifecycle"
)

// wholeOutputTasks return their output whole, an image, a clip or a
// prediction, rather than as a stream of tokens: their time to first output
// is their rate.
var wholeOutputTasks = []recipe.Task{
	recipe.TaskImageGen, recipe.TaskVideoGen, recipe.TaskSpeech, recipe.TaskAudioGeneration, recipe.TaskForecast,
	recipe.TaskTabular, recipe.TaskImageEmbedding, recipe.TaskReconstruction, recipe.TaskActivityDetection, recipe.TaskTranscription,
}

// Measured reports whether a record measures the cell.
func (c Cell) Measured() bool { return c.Reason == "" }

// ReadOn is the day a serving cell's newest attempt started, as a carried reading's gap dates it (Record.Carry).
func (c Cell) ReadOn() string { return time.Unix(0, c.Newest).UTC().Format(time.DateOnly) }

// sameMeasure says two models' readings are of one measure: the same metric and origin, on the same suite under the same
// protocol, whatever recipe each ran under.
func sameMeasure(left, right Contract) bool {
	return left.Metric == right.Metric && left.Origin == right.Origin && left.Suite == right.Suite && left.Protocol == right.Protocol
}

// sameFiles says two recorded locations are the same model's files: one path, or a weights file and its directory.
func sameFiles(left, right string) bool {
	if left == "" || right == "" {
		return false
	}
	normalize := func(raw string) string { return strings.TrimSuffix(artifact.NormalizeSlashes(raw), "/") }
	parent := func(p string) string {
		if index := strings.LastIndexByte(p, '/'); index > 0 {
			return p[:index]
		}
		return p
	}
	left, right = normalize(left), normalize(right)
	return strings.EqualFold(left, right) || strings.EqualFold(parent(left), right) || strings.EqualFold(left, parent(right))
}

// baseOf is the base a trained model's training recorded it was trained from, or none for a model no training made.
func baseOf(ctx context.Context, store *overgodb.Store, model artifact.ID) (artifact.ID, error) {
	parents, err := store.Parents(ctx, model)
	if err != nil {
		return artifact.ID{}, err
	}
	for _, edge := range parents {
		if edge.Relation == artifact.RelationTrainedFrom {
			return edge.Parent, nil
		}
	}
	return artifact.ID{}, nil
}

// againstBase sets beside each trained model's measured cell its base's reading of the same cell, where the scorecard
// holds the base's row for the task: the row of the base itself, or of the model its files serve, since a training reads a
// base's weights file and its directory serves another identity of the same files. The reading is shown, and no gap judges it.
func againstBase(rows []Row, locations map[artifact.ID]string) {
	for index := range rows {
		row := &rows[index]
		if !row.TrainedFrom.Valid() {
			continue
		}
		at := slices.IndexFunc(rows, func(base Row) bool { return base.Model == row.TrainedFrom && base.Task == row.Task })
		if at < 0 {
			at = slices.IndexFunc(rows, func(base Row) bool {
				return base.Task == row.Task && base.Model != row.Model && sameFiles(locations[base.Model], locations[row.TrainedFrom])
			})
		}
		if at < 0 {
			continue
		}
		row.Base = rows[at].Name
		for column, cell := range row.Cells {
			if !cell.Measured() || cell.NotApplicable {
				continue
			}
			// The base's reading on the same measure: its headline, or for quality another suite or protocol it was read on.
			readings := []Cell{rows[at].Cells[column]}
			if column == metric.Quality {
				readings = append(readings, rows[at].Heldout...)
			}
			for _, base := range readings {
				if base.Measured() && !base.NotApplicable && sameMeasure(base.Contract, cell.Contract) {
					reading := base.Value
					cell.AgainstBase = &reading
					row.Cells[column] = cell
					break
				}
			}
		}
	}
}

// Row is one activated model and task. Architecture is the architecture the
// recipe's profile dependency declares; a recipe that resolves no
// architecture profile, a media or specialized one, leaves it empty.
// Heldout holds the recipe's current held-out qualities besides the
// headline one, each on its own contract: the headline is what a user reads,
// and a baseline compares every one, whichever is the headline since.
// Lengths holds a chat model's first output and peak device memory at each
// longer prompt it was timed at (evaluation.PromptLengths), each on its own
// contract, shortest first, beside the headline's at its verified request. Warm holds the
// throughput and first output of a request timed again on the model it had
// loaded and served, beside the headline's of its first request after load.
// Succeeds names the models the row's model took the place of (successions):
// a re-conversion, or a model served from its own files in place of a
// conversion, is a new identity, and the rows of those models are its earlier
// readings and their open declines its own.
type Row struct {
	Model artifact.ID `json:"model,omitzero"`
	Name  string      `json:"name"`
	// TrainedFrom is the base a trained model was trained from, as its training recorded it, and Base the name of the base's
	// row, where the scorecard holds one: a trained model is read against its base, never in its place.
	TrainedFrom  artifact.ID          `json:"trained_from,omitzero"`
	Base         string               `json:"base,omitzero"`
	Task         recipe.Task          `json:"task"`
	Recipe       artifact.ID          `json:"recipe,omitzero"`
	Architecture string               `json:"architecture,omitzero"`
	Cells        map[metric.Name]Cell `json:"cells"`
	Heldout      []Cell               `json:"heldout,omitempty"`
	Lengths      []Cell               `json:"lengths,omitempty"`
	Warm         []Cell               `json:"warm,omitempty"`
	// HostPeaks reports the recipe process separately at the verified request
	// and, where measured, at user size. These readings never file gaps.
	HostPeaks []Cell `json:"host_peaks,omitempty"`
	// Stages are where the newest attempt at the size a person asks for spent its wall: each part its path names and
	// what none names, which sum to it. None for a row whose attempts were timed at no person's size.
	Stages   []processmeasure.Part `json:"stages,omitempty"`
	Succeeds []artifact.ID         `json:"succeeds,omitempty"`
	// MeasuredOnce is a trained model whose one measurement finished: no run measures it again, so its readings stand.
	MeasuredOnce bool `json:"measured_once,omitempty"`
	// Unchosen is a model the full run's list of models it measures again leaves out (cmd/validate's
	// docs/verification/measured_models.json): a run measures it only for its first reading, so its carried readings stand,
	// dated, until a run is given it, and are owed none (carried-unselected, SQA-527).
	Unchosen bool `json:"unchosen,omitempty"`
	// Stale says why the activation behind the row cannot be trusted, or why it is not measured.
	Stale string `json:"stale,omitzero"`
	// Attempt is how the one approved attempt at a declared training target of the row's model stands, on a training
	// row whose target has one (ReadTrainingAttempt): an attempt spent keeps its target unmet (trainingGaps).
	Attempt *TrainingAttemptReading `json:"training_attempt,omitempty"`
}

// The measures of an inference row's first output and throughput: a request read again on a loaded model, its prompt
// through the cache the first reading left, and its decode's rate. A row's speed is read warm, never the first request
// after its load.
const (
	warmFirstMetric = "time to prefill, a request again on a loaded model"
	warmRateMetric  = "output tokens over decode time, a request again on a loaded model"
)

// rateTokens is the fewest output tokens a warm reading's decode rate is read from: fewer time the decode's start,
// and readings that ended at their first token read eight to thirteen thousand tok/s on models that generate a few
// hundred.
const rateTokens = 16

// The measures of a video model's request at the size a person asks for, which Row.Warm holds beside the warm request's.
const (
	userSizeTimeMetric   = "time to the whole output, at the size a person asks for"
	userSizeMemoryMetric = "peak device memory, at the size a person asks for"
)

// The measures of a load's time, served and benchmarked, and of a whole output's at the request a cell times, which with
// the whole output's at the size a person asks for are the timings that include their load (Contract.timesItsLoad).
const (
	loadPhaseMetric     = "load phase"
	benchmarkLoadMetric = "load"
	wholeOutputMetric   = "time to the whole output"
)

// AtUserSize says the cell reads the request of the size a person asks for.
func (c Cell) AtUserSize() bool {
	return c.Contract.Metric == userSizeTimeMetric || c.Contract.Metric == userSizeMemoryMetric || c.Contract.Metric == userSizeHostPeak
}

// Served says the cell was read from serving attempts, not from a benchmark's or an evaluation's record.
func (c Cell) Served() bool { return c.Contract.Origin == originServing }

// warmColumn is the column a warm cell measures, by its measure.
func warmColumn(cell Cell) metric.Name {
	switch cell.Contract.Metric {
	case warmRateMetric, familyRateMetric:
		return metric.Throughput
	case userSizeMemoryMetric:
		return metric.PeakMemory
	}
	return metric.FirstOutput
}

// Measured lists the row's measured cells of a column: its one cell, then
// the others it holds of the column, each on its own contract: of first
// output and peak device memory, each longer prompt's, of held-out quality,
// every other held-out quality, and of first output and throughput, the warm
// request's. A baseline row's are what it holds a later record to, and a
// later row's are where each is found again.
func (row Row) Measured(column metric.Name) []Cell {
	cells := append([]Cell{row.Cells[column]}, row.LengthCells(column)...)
	if column == metric.Quality {
		cells = append(cells, row.Heldout...)
	}
	for _, cell := range row.Warm {
		if warmColumn(cell) == column {
			cells = append(cells, cell)
		}
	}
	return slices.DeleteFunc(cells, func(cell Cell) bool { return !cell.Measured() })
}

// LengthColumns are the columns Row.Lengths reads at each longer prompt.
var LengthColumns = []metric.Name{metric.FirstOutput, metric.PeakMemory}

// LengthCells are the row's readings of a column at its longer prompts, shortest first.
func (row Row) LengthCells(column metric.Name) []Cell {
	return slices.DeleteFunc(slices.Clone(row.Lengths), func(cell Cell) bool { return lengthColumn(cell) != column })
}

// lengthColumn is the column a cell of Row.Lengths measures, by its measure.
func lengthColumn(cell Cell) metric.Name {
	if cell.Contract.Metric == lengthPeakMetric(cell.Prompt) {
		return metric.PeakMemory
	}
	return metric.FirstOutput
}

// freshPrompt names a longer prompt a row is read at, and lengthPeakMetric the measure of its peak device memory there.
func freshPrompt(length int) string {
	return fmt.Sprintf("a fresh prompt of %d tokens, its size read once before on the loaded model", length)
}

func lengthPeakMetric(length int) string { return "peak device memory, " + freshPrompt(length) }

// lengthFirstMetric is the measure of a row's first output at a longer prompt, its prompt processing there.
func lengthFirstMetric(length int) string { return "time to prefill, " + freshPrompt(length) }

// Build reads the scorecard from the store as this machine measured it (runrecord.ThisMachine), a record of no commit
// yet naming that machine: one row for every activation the capability catalog lists, across every task, each cell
// read from the readings taken here alone. The record names its machine, so what compares its readings with what a
// machine measured (Record.Gaps against a workflow reference) reads them as this machine's.
func Build(ctx context.Context, store *overgodb.Store) (Record, error) {
	// The registered weights this pass hashes persist, so the next build answers from stat checks, as
	// the capability census does, instead of reading every model's bytes again: about 21 of the
	// 26 seconds of a build on the real store, 2026-10-05.
	entries, truncated, err := discovery.CapabilityCatalog(ctx, store, catalogLimit, nil)
	if err != nil {
		return Record{}, err
	}
	return build(ctx, store, entries, truncated)
}

// BuildOver is Build over a memo the caller keeps: a request reads the scorecard and writes nothing to the store.
func BuildOver(ctx context.Context, store *overgodb.Store, memo *discovery.Memo) (Record, error) {
	entries, truncated, err := discovery.CapabilityCatalog(ctx, store, catalogLimit, memo)
	if err != nil {
		return Record{}, err
	}
	return build(ctx, store, entries, truncated)
}

func build(ctx context.Context, store *overgodb.Store, entries []discovery.CatalogEntry, truncated bool) (Record, error) {
	if truncated {
		return Record{}, fmt.Errorf("scorecard: the activation listing was truncated at %d", catalogLimit)
	}
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return Record{}, err
	}
	rows, err := machineRows(ctx, store, entries, machine)
	if err != nil {
		return Record{Machine: machine, Rows: rows}, err
	}
	if err := errors.Join(readAttempts(ctx, store, rows, declaredTargets(), processcontrol.Running), nameDrivers(ctx, store, rows)); err != nil {
		return Record{}, err
	}
	return Record{Machine: machine, Rows: rows}, nil
}

// machineRows are the scorecard's rows of entries, each cell read from the readings machine took alone (environmentsOf).
func machineRows(ctx context.Context, store *overgodb.Store, entries []discovery.CatalogEntry, machine runrecord.Machine) ([]Row, error) {
	environments, err := environmentsOf(ctx, store, machine)
	if err != nil {
		return nil, err
	}
	suites, descriptors, err := evaluation.DerivedSuiteCatalog(ctx, store, evaluation.ListingAuthorities())
	if err != nil {
		return nil, err
	}
	if err := nameEvaluatedSets(ctx, store, suites, descriptors); err != nil {
		return nil, err
	}
	// A record the evidence index could not read would leave its cells to an older one, or to none, unsaid.
	index := evaluation.LatestEvidence(ctx, store, suites, 0, environments.holds)
	if len(index.Unread) != 0 {
		return nil, fmt.Errorf("scorecard: the evidence index could not read: %s", strings.Join(index.Unread, "; "))
	}
	for _, readings := range index.EvaluationsByRecipe {
		for i, reading := range readings {
			if tifaOrder(descriptors[reading.Suite].Source) != "" {
				control, err := pictureControl(ctx, store, reading.Record)
				if err != nil {
					return nil, fmt.Errorf("scorecard: TIFA control for %s: %w", reading.Record, err)
				}
				readings[i].Constant = &control
			}
		}
	}
	heldout, err := heldoutRecords(ctx, store, entries, environments)
	if err != nil {
		return nil, err
	}
	serving, err := servingByRecipe(ctx, store, environments)
	if err != nil {
		return nil, err
	}
	names, err := verifiedNames(ctx, store)
	if err != nil {
		return nil, err
	}
	sources, err := modelartifact.ConfigSources(ctx, store)
	if err != nil {
		return nil, err
	}
	// A model takes another's place task by task (successions).
	listed := map[recipe.Task][]artifact.ID{}
	for _, entry := range entries {
		for _, capability := range entry.Capabilities {
			listed[capability.Task] = append(listed[capability.Task], entry.Model)
		}
	}
	succeeded := successions(sources, listed)
	var rows []Row
	for _, entry := range entries {
		name := names[entry.Model]
		if name == "" && entry.Location != "" {
			name = discovery.LocationName(entry.Location)
		}
		name = cmp.Or(name, entry.Model.String())
		benchmark, benchmarked := index.BenchmarksByLocation[entry.Location]
		var trainedFrom artifact.ID
		if entry.Trained {
			if trainedFrom, err = baseOf(ctx, store, entry.Model); err != nil {
				return nil, err
			}
		}
		for _, capability := range entry.Capabilities {
			architecture, err := declaredArchitecture(ctx, store, capability.Recipe)
			if err != nil {
				return nil, err
			}
			row := Row{Stale: capability.Stale, MeasuredOnce: entry.Measured, TrainedFrom: trainedFrom, Model: entry.Model, Name: name, Task: capability.Task, Recipe: capability.Recipe, Architecture: architecture, Cells: map[metric.Name]Cell{}, Succeeds: succeeded[capability.Task][entry.Model]}
			// A benchmark claim measures the weights' inference, so it
			// speaks for the inference activation only.
			measured := benchmarked && capability.Task == recipe.TaskInference
			observed := serving[capability.Recipe]
			row.Cells[metric.FirstOutput] = firstOutputCell(capability.Task, benchmark, measured, observed)
			row.Lengths = lengthCells(capability.Task, observed)
			row.Warm, row.Stages = userSizeCells(observed), userSizeStages(observed)
			row.Warm = append(row.Warm, familyCells(observed)...)
			row.Cells[metric.Throughput] = throughputCell(capability.Task, benchmark, measured, observed)
			row.Cells[metric.Quality], row.Heldout = qualityCell(capability.Task, earned(index.EvaluationsByRecipe[capability.Recipe], entry.State), descriptors)
			if record, found := heldout[capability.Recipe]; found {
				if circuit := row.Cells[metric.Quality]; circuit.Measured() {
					row.Heldout = append(row.Heldout, circuit)
				}
				row.Cells[metric.Quality] = record.cell(capability.Task)
			}
			if quality := row.Cells[metric.Quality]; quality.Proposed && (capability.Task == recipe.TaskImageGen || capability.Task == recipe.TaskVideoGen) {
				definition, err := recipe.RequireDefinition(ctx, store, capability.Recipe)
				if err != nil {
					return nil, err
				}
				row.Cells[metric.Quality] = unmeasuredGeneration(quality, definition)
			}
			row.Cells[metric.Failures] = failureCell(observed)
			row.Cells[metric.Load] = loadCell(benchmark, measured, observed)
			row.Cells[metric.PeakMemory] = peakMemoryCell(benchmark, measured, observed)
			row.HostPeaks = hostPeaks(observed)
			row.Cells[metric.SetupSteps] = setupCell(ctx, store, entry.Model, capability.Task)
			stateNotApplicable(&row)
			rows = append(rows, row)
		}
	}
	slices.SortFunc(rows, func(left, right Row) int {
		return cmp.Or(strings.Compare(left.Name, right.Name), strings.Compare(string(left.Task), string(right.Task)))
	})
	locations := make(map[artifact.ID]string, len(entries))
	for _, entry := range entries {
		locations[entry.Model] = entry.Location
	}
	// The uses choose which of a row's readings is read first, and the path
	// comparison is stated on that one.
	uses, err := ModelUses()
	if err != nil {
		return nil, err
	}
	markUses(rows, uses)
	againstBase(rows, locations)
	if err := judgeAgreements(ctx, store, rows, locations); err != nil {
		return nil, err
	}
	return rows, comparePaths(rows)
}

// successions names, for each task and each model listed for it, the models
// it took the place of for that task (Row.Succeeds): each model no longer
// listed for the task built from the checkpoint the listed model was, by their
// recorded architecture files' digests (modelartifact.SourcesKey) and source
// weight files' (modelartifact.WeightsKey): a trained checkpoint keeps its
// base's config files and would otherwise take its base's place. It is task
// by task since a conversion retired for inference can stay listed for
// training, whose row is still its own. A checkpoint two models listed for a
// task were built from names no successor for it, since then which one took
// the place is not recorded, and recorded sources without an architecture
// file or without weights name no model. Never a name: sources are what a
// conversion and a registration record of the files they read.
func successions(sources map[artifact.ID][]modelartifact.ConfigSource, listed map[recipe.Task][]artifact.ID) map[recipe.Task]map[artifact.ID][]artifact.ID {
	read := func(model artifact.ID) string {
		files, weights := modelartifact.SourcesKey(sources[model]), modelartifact.WeightsKey(sources[model])
		if files == "" || weights == "" {
			return ""
		}
		return files + " " + weights
	}
	byTask := map[recipe.Task]map[artifact.ID][]artifact.ID{}
	for task, models := range listed {
		heirs := map[string][]artifact.ID{}
		for _, model := range models {
			if files := read(model); files != "" && !slices.Contains(heirs[files], model) {
				heirs[files] = append(heirs[files], model)
			}
		}
		succeeded := map[artifact.ID][]artifact.ID{}
		for model := range sources {
			if heir := heirs[read(model)]; len(heir) == 1 && !slices.Contains(models, model) {
				succeeded[heir[0]] = append(succeeded[heir[0]], model)
			}
		}
		for _, predecessors := range succeeded {
			slices.SortFunc(predecessors, func(left, right artifact.ID) int { return strings.Compare(left.String(), right.String()) })
		}
		byTask[task] = succeeded
	}
	return byTask
}

// uncaptionedGeneration is why an image or video model that takes no words has no held-out
// quality a vision-language model's answers could measure: the held-out evaluations ask about what
// a caption said to draw or an instruction said to change, and a class index over a few pixels, or
// no condition at all, says nothing to ask about.
const uncaptionedGeneration = "this model takes no caption or instruction (its input is a class, or nothing), so the held-out evaluations of the generators and editors, a vision-language model's answers about what a caption said to draw or an instruction said to change, cannot be asked of it"

// editorProposal is the held-out evaluation proposed for a model that changes a video it is
// given: a caption alone does not drive it, so the generators' evaluation is not its own.
const editorProposal = "no held-out evaluation for this editor yet; proposed: held-out VidGen clips (on disk) changed by instruction, a local vision-language model asked whether each edited clip shows what it showed with the change made"

// unmeasuredGeneration is what an image or video recipe's held-out quality reads while no
// evaluation has measured it. A generator, which draws from a caption alone, keeps the proposal
// of its task. An editor, which changes a video by an instruction, is proposed the edit
// evaluation. A model conditioned on a class, on an image or on nothing has no words to be asked
// about: its quality is not applicable, and no row is filed for it.
func unmeasuredGeneration(proposed Cell, definition recipe.Definition) Cell {
	switch {
	case acceptsCaption(definition):
		return proposed
	case editsVideo(definition):
		proposal := inapplicable(editorProposal)
		proposal.Proposed = true
		return proposal
	default:
		return inapplicable(uncaptionedGeneration)
	}
}

// takes reports whether a definition has an input of the given kind.
func takes(definition recipe.Definition, kind recipe.DataKind) bool {
	return slices.ContainsFunc(definition.Inputs, func(input recipe.Input) bool { return input.Data == kind })
}

// acceptsCaption reports whether a definition has an input of prompt conditioning and no video to
// edit: a generator draws from a caption alone.
func acceptsCaption(definition recipe.Definition) bool {
	return takes(definition, recipe.DataPromptConditioning) && !takes(definition, recipe.DataVideo)
}

// editsVideo reports whether a definition takes both words and a video: an editor changes the
// video it is given as the words say.
func editsVideo(definition recipe.Definition) bool {
	return takes(definition, recipe.DataPromptConditioning) && takes(definition, recipe.DataVideo)
}

// projectionInRequest is why a projection cell no attempt measured is not applicable.
const projectionInRequest = "a projector runs inside the model's multimodal request, whose timing, memory and failures are measured on the model's inference and vqa rows"

// draftInRequest is why a speculation cell no attempt measured is not applicable.
const draftInRequest = "a draft runs inside its model's inference request, which verifies every token it drafts, so the model's inference row measures its timing, memory, failures and quality"

// vqaStreamsWeights is why a vqa row's load time, when no attempt measured one, is not applicable.
const vqaStreamsWeights = "vqa reads each layer's weights during its first pass, so its load is part of its first output and no separate load phase exists"

// stateNotApplicable states, on a row, each cell no attempt measured that is not a measurement
// missing: a projector runs inside the model's multimodal request, whose first output, throughput,
// load, memory and failures the model's own rows measure, a draft inside its model's inference
// request, whose row measures its quality too, and the vqa pipeline reads its weights
// layer by layer during its first pass, so it has no load phase of its own. A cell an attempt
// measured stays.
func stateNotApplicable(row *Row) {
	reasons := map[recipe.Task]map[metric.Name]string{
		recipe.TaskProjection: {
			metric.FirstOutput: projectionInRequest, metric.Throughput: projectionInRequest, metric.Failures: projectionInRequest,
			metric.Load: projectionInRequest, metric.PeakMemory: projectionInRequest,
		},
		recipe.TaskSpeculation: {
			metric.FirstOutput: draftInRequest, metric.Throughput: draftInRequest, metric.Quality: draftInRequest, metric.Failures: draftInRequest,
			metric.Load: draftInRequest, metric.PeakMemory: draftInRequest,
		},
		recipe.TaskVQA: {metric.Load: vqaStreamsWeights},
	}
	for column, reason := range reasons[row.Task] {
		if cell := row.Cells[column]; !cell.Measured() && !cell.NotApplicable {
			row.Cells[column] = inapplicable(reason)
		}
	}
}

// declaredArchitecture is the architecture the recipe's profile dependency
// declares. A recipe with no profile dependency, or whose profile is a
// media or specialized contract rather than an architecture profile,
// declares none.
func declaredArchitecture(ctx context.Context, store *overgodb.Store, id artifact.ID) (string, error) {
	definition, err := recipe.RequireDefinition(ctx, store, id)
	if err != nil {
		return "", err
	}
	profileID, ok := definition.PrimaryDependency(recipe.DependencyProfile)
	if !ok {
		return "", nil
	}
	content, found, err := artifact.ReadContent(ctx, store, profileID)
	if err != nil || !found {
		return "", cmp.Or(err, fmt.Errorf("scorecard: recipe %s names an absent profile %s", id, profileID))
	}
	if content.Descriptor.MediaType != modelrecipe.ProfileMediaType || content.Descriptor.Schema != modelrecipe.ProfileSchema {
		return "", nil
	}
	profile, err := modelrecipe.ParseProfileDocument(content.Data)
	if err != nil {
		return "", fmt.Errorf("scorecard: recipe %s's architecture profile %s: %w", id, profileID, err)
	}
	return profile.Architecture, nil
}

// verifiedNames maps each model to the name the verification records give
// it, by the same rule the verification matrix uses.
func verifiedNames(ctx context.Context, store *overgodb.Store) (map[artifact.ID]string, error) {
	var records []runrecord.ModelVerification
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ModelVerificationMediaType, Schema: runrecord.ModelVerificationSchema,
		}},
		// The matrix is order-independent; any one order reads them all.
		Order: overgodb.DocumentOldestFirst,
	}, runrecord.ParseModelVerification, func(_ overgodb.DocumentView, record runrecord.ModelVerification) error {
		records = append(records, record)
		return nil
	})
	names := map[artifact.ID]string{}
	for _, row := range runrecord.VerificationMatrix(records) {
		names[row.Model] = row.Name
	}
	return names, err
}

// servingSummary reads the serving attempts recorded under one recipe as a
// user meets the recipe now. Its attempts, failures and cancellations count
// back to the recipe's newest success, which succeeded says it has. Its
// memory is that of one attempt, measured: the newest success that timed
// its model's load, which loaded says it found, else the newest success.
// deviceSampled says that attempt sampled its device memory at its finish,
// so a peak of zero is what it measured. Its timings are read from window.
type servingSummary struct {
	failureTally
	loaded, deviceSampled    bool
	peakDeviceBytes          uint64
	latest, measured, recipe artifact.ID
	// codeCommit is the git commit the measured serving attempt ran at
	// (runrecord.ServingObservation.CodeCommit), recorded on each serving cell.
	codeCommit string
	// environment is where the measured attempt ran, or the latest while none has succeeded: a serving value
	// is read under it, and a baseline measured under another, or naming none, is Unknown, not a change.
	environment artifact.ID
	// policy is the runtime policy the measured attempt ran under (runrecord.ServingObservation.Policy), which an
	// attempt that joins its window ran under too: a sampling policy changes without its recipe, and a median of two
	// policies' attempts is neither's (on 2026-11-09 two older attempts at 100 tokens a second under one policy outvoted
	// the newest at 1 under another, the owner's review).
	policy artifact.ID
	// start is the page-cache state the measured attempt's load started from (runrecord.LoadCache.Start), which an attempt
	// that joins its window started from too: a load from dropped files is no repeat of one from whatever an earlier
	// cell left resident.
	start runrecord.LoadStart
	// preset is what the measured attempt ran, which an attempt that joins its window ran too, and stages where its
	// wall went.
	preset media.Preset
	stages []processmeasure.Part
	// window is the measured attempt and, after it, the next older ones that timed their load under its
	// environment and policy and from its page-cache start, referenceWindow at most: an attempt under another is no repeat of it. A timing is read
	// from those its run took (run), and every one of them is the cell's own repeats (Cell.Repeats).
	window []servingSample
	// lengths reads, by each of evaluation.PromptLengths, the successes whose prompt was of about that
	// length: the newest, under whose environment its window is, and the next older ones under it.
	lengths map[int]*servingSummary
	// userSize reads, the same way, the successes at the size a person asks for.
	userSize *servingSummary
	// warm reads, the same way, the successes timed again on the model they had loaded and served.
	warm     *servingSummary
	mix      artifact.ID
	families map[string]*familyWindow
}

// failureTally is what a recipe's attempts, read newest first, say of how it fails (tally). It is the recipe's, not the
// measured attempt's, so a summary a newer measurement replaces carries it over whole: on 2026-11-09 the replacement
// copied the counts field by field and dropped the newest success's commit, so eight failures under the commit of the
// one success that followed them read as fixed, 0 failed of 1 attempt where 8 of 9 failed (the owner's review).
type failureTally struct {
	attempts, failures, cancelled int
	succeeded                     bool
	// fix is the newest success, which clears each failure older than it that it ran other code than
	// (runrecord.ServingObservation.Clears).
	fix runrecord.ServingObservation
	// lostCounted names what each attempt the share counts lost of its record (lostBy), an attempt whose record failed
	// among them: a share counted over them is unknown, since a failure lost with its record reads low.
	lostCounted []string
}

// failureWindow is how many of a recipe's newest attempts its failure rate reads: the readings a cell is judged over
// (referenceWindow), since a measurement run makes about one attempt of a recipe.
const failureWindow = referenceWindow

// tally counts one attempt, read newest first, into the failed share of the newest failureWindow attempts, and reports
// whether it completed. A failure older than the newest success leaves the count unless that success ran the same code, so
// a fix closes its row with its first success while a recipe failing on and off under one commit reads as failing. A
// record that names no commit says nothing of its code, and its failures leave at the newest success. A cancelled attempt
// is neither success nor failure.
func (summary *failureTally) tally(observation runrecord.ServingObservation) bool {
	full := summary.attempts >= failureWindow
	if !full {
		summary.lostCounted = append(summary.lostCounted, lostBy(observation)...)
	}
	switch observation.Outcome {
	case runrecord.OutcomeSucceeded:
		if !summary.succeeded {
			summary.succeeded, summary.fix = true, observation
		}
		if !full {
			summary.attempts++
		}
	case runrecord.OutcomeFailed:
		if fixed := summary.succeeded && summary.fix.Clears(observation); !fixed && !full {
			summary.failures++
			summary.attempts++
		}
	default:
		if !full {
			summary.cancelled++
		}
		return false
	}
	return true
}

// lengthSpan is the share of a prompt length, one over it, that a prompt may be shorter or longer
// and still read at that length: a quarter.
const lengthSpan = 4

// longPrompt reports whether a chat model's attempt read a longer prompt than its verified request
// does, and the length it read at, if any: a prompt within a quarter of a length either side is that
// length's. A prompt more than a quarter short of the shortest length is the request a row's own
// cells read; a longer one between two lengths is timed by neither.
func longPrompt(task recipe.Task, tokens uint64) (length int, long bool) {
	if task != recipe.TaskInference {
		return 0, false
	}
	for _, length := range evaluation.PromptLengths {
		if quarter := uint64(length / lengthSpan); tokens+quarter >= uint64(length) && tokens <= uint64(length)+quarter {
			return length, true
		}
	}
	return 0, tokens+uint64(evaluation.PromptLengths[0]/lengthSpan) >= uint64(evaluation.PromptLengths[0])
}

// The timings a serving attempt is read for, and how many they are.
const (
	timingFirstOutput = iota
	timingWholeOutput
	timingLoad
	timingDecodeRate
	timingCount
)

// servingSample is one measured attempt, when it started and what each of its timings took, the times in
// milliseconds, and the most device memory it held, in bytes.
type servingSample struct {
	attempt artifact.ID
	started int64
	// commit is the code the attempt ran (runrecord.ServingObservation.CodeCommit): the attempts of one run ran one.
	commit            string
	took              [timingCount]float64
	peak, workingPeak float64
	hostBytes         uint64
	hostMethod        string
	hostRequest       artifact.ID
	// rate, of a reading at a longer prompt, is the prompt tokens it read uncached per second of its prefill, and tokens
	// how many it read so.
	rate, tokens float64
	// lost names what the attempt lost of its record (lostBy): such a sample holds no reading (join).
	lost []string
}

// runAttempts asks for the shortest outlier-resistant median where one
// reading would file a decline, or come within the observed noise of one: the
// same code read Flash Next's 16384 token prompt at 4835, 4872 and 4932 ms in
// one hour, 97 ms apart under an allowance of 43. An initial reading under a
// new environment establishes an anchor, not a noise estimate.
func (summary *servingSummary) runAttempts() int {
	commit := summary.window[0].commit
	if summary.reachesLimit(commit) || summary.warm.reachesLimit(commit) {
		return levelReadings
	}
	for _, prompt := range summary.lengths {
		if prompt.reachesLimit(commit) {
			return levelReadings
		}
	}
	return 1
}

// reachesLimit compares the first complete reading of this run with earlier
// compatible attempts alone. Freeze both sides through the median and on
// resume. A later good or bad reading cannot change the stopping rule.
func (summary *servingSummary) reachesLimit(commit string) bool {
	if summary == nil || len(summary.window) == 0 || summary.window[0].commit != commit {
		return false
	}
	run := summary.run()
	first := len(run) - 1
	for first >= 0 && len(run[first].lost) > 0 {
		first--
	}
	if first < 0 || len(summary.window)-len(run) < fewestReadings {
		return false
	}
	// Leave room for the whole median in the bounded window. Only an older
	// attempt matching this load start, environment, preset and policy joins it.
	older := summary.window[len(run):]
	older = older[:min(len(older), referenceWindow-levelReadings)]
	for timing, value := range run[first].took {
		if value <= 0 {
			continue
		}
		var previous []float64
		for _, sample := range slices.Backward(older) {
			if v := sample.took[timing]; v > 0 {
				previous = append(previous, v)
			}
		}
		if len(previous) < fewestReadings {
			continue
		}
		direction := runrecord.DirectionMinimize
		if timing == timingDecodeRate {
			direction = runrecord.DirectionMaximize
		}
		level, _, margin := bestLevel(previous, direction, true)
		loss, _ := direction.Advantage(level, value)
		if loss > 0 && loss >= margin-margin/noiseMultiple {
			return true
		}
	}
	return false
}

// sampleOf is an attempt's sample before its timings are read: which attempt, when it started, the code it ran, and
// what it lost of its record (lostBy), the one place an attempt's completeness is judged for every window it joins.
func sampleOf(observation runrecord.ServingObservation) servingSample {
	sample := servingSample{attempt: observation.ID, started: observation.StartedUnixNS, commit: observation.CodeCommit, lost: lostBy(observation)}
	sample.peak = float64(observedPeak(observation))
	sample.hostBytes = observation.Resources.PeakHostBytes
	sample.hostMethod = observation.Resources.HostPeakMethod
	sample.hostRequest = observation.Resources.HostPeakRequest
	// The final ledger must cover the whole attempt. Never infer a peak by subtracting a live snapshot.
	for _, stage := range observation.Hardware {
		if stage.Stage == runrecord.ServingHardwareFinish && float64(stage.DevicePeakBytes) == sample.peak {
			sample.workingPeak = float64(stage.DevicePeakWithoutFillingExperts)
		}
	}
	return sample
}

// join adds sample to the summary's window, the one way a sample joins one. A sample of an attempt that lost any part of
// its record joins holding no timing, peak or rate, so neither a time a lost sample shortened nor a whole request's in
// place of a lost prefill is read as a reading, and a cell whose newest sample it is reads unknown (lostCell); it
// counts as no reading (readings), so a run that took it owes another. An older one leaves the cell to the readings
// beside it, no reading of its own among them: a window one lost attempt kept unknown for referenceWindow attempts had
// a measurement run take as many more of it.
func (summary *servingSummary) join(sample servingSample) {
	if len(sample.lost) != 0 {
		sample = servingSample{attempt: sample.attempt, started: sample.started, commit: sample.commit, lost: sample.lost}
	}
	summary.window = append(summary.window, sample)
}

// readings counts complete attempts that can judge the newest one. A filling peak needs its own readings
// even if earlier attempts have already supplied enough timings.
func readings(samples []servingSample) int {
	read := 0
	for _, sample := range samples {
		if len(sample.lost) == 0 && (samples[0].workingPeak == 0 || sample.workingPeak > 0) {
			read++
		}
	}
	return read
}

// newestLost names what the newest sample of the summary's window lost of its record, none where it lost nothing or the
// window is empty: its cells read unknown (lostCell), and its cells are not judged (OwnAttempts).
func (summary *servingSummary) newestLost() []string {
	if summary == nil || len(summary.window) == 0 {
		return nil
	}
	return summary.window[0].lost
}

// half is the quantile that is a median, and the share of a normal reading's two tails on one side.
const half = 0.5

// median sorts values and returns the middle one, or the point midway between the middle two.
func median(values []float64) float64 {
	slices.Sort(values)
	return tensorstats.Quantile(values, half)
}

// run are the attempts of the window its newest one's run took, which a timing is the median of: the newest ones that
// ran its code (servingSample.commit), so a reading is of the code it names (Cell.CodeCommit) and of no other, and a
// step in a timing between two runs shows in the later one. A run measures a timed cell runAttempts times, after its
// other cells (cmd/validate measureYoung). A run at the code of the one before it continues it, the same code measured
// again, and attempts from before attempts named their code read as one run.
func (summary *servingSummary) run() []servingSample {
	ran := summary.window[0].commit
	if end := slices.IndexFunc(summary.window, func(sample servingSample) bool { return sample.commit != ran }); end >= 0 {
		return summary.window[:end]
	}
	return summary.window
}

// runReading reads a serving cell from what the attempts its run took read, newest first: its value, which of them it
// names (Cell.Source) and how far they stand from it (Cell.Spread).
type runReading func(run []float64) (value float64, named int, spread float64)

// medianOfRun is a timing's reading: the median of its run's attempts, and as its spread their median distance from it
// over it, so one attempt far from the others, taken beside other work, neither stands as the cell nor widens what a
// later reading is allowed. It names the attempt whose value the median is. The median of two lies midway and is
// neither's: it then names the newer, the measured attempt, which the memory cell reads.
func medianOfRun(run []float64) (value float64, named int, spread float64) {
	middle := median(slices.Clone(run))
	return middle, max(slices.Index(run, middle), 0), medianDistance(run, middle) / middle
}

func medianDistance(run []float64, middle float64) float64 {
	distances := make([]float64, len(run))
	for index, taken := range run {
		distances[index] = math.Abs(taken - middle)
	}
	return median(distances)
}

// newestOfRun is a peak memory's reading: what its run's newest attempt held, the bytes the work allocated, which
// repeats to the byte and has no median to take.
func newestOfRun(run []float64) (value float64, named int, spread float64) { return run[0], 0, 0 }

// readingOf is how a serving cell of column is read from its run (runReading): a peak memory is its newest attempt's,
// every timing the median of its run's.
func readingOf(column metric.Name) runReading {
	if column == metric.PeakMemory || column == metric.PeakHostMemory {
		return newestOfRun
	}
	return medianOfRun
}

// fromRun is the cell read by read from its run's repeats, the leading RunRepeats of Repeats: its Value, Source and
// Spread. It is the one home of a serving cell's reading from its attempts: Build reads each so (timed, peakCell),
// and a history reads it so again from the attempts the store has not set aside since (judgedHistory), so a reopened
// history and a live Build agree on what survives. A cell none of whose run's attempts survives is a gap that says so.
func (c Cell) fromRun(read runReading) Cell {
	if c.RunRepeats == 0 {
		return gap("set aside since it was published: a gate's result or a record of a contended reading depends on every attempt of its run it was read from")
	}
	value, named, spread := read(c.Repeats[:c.RunRepeats])
	c.Value, c.Source, c.Spread = value, c.RepeatSources[named], spread
	return c
}

// readRun is a cell of the summary whose value read takes from what each attempt of its window gave by value
// (fromRun), which carries every attempt of the window as its repeats, earlier runs' among them, and names each.
func (summary *servingSummary) readRun(value func(servingSample) (reading, workingPeak float64), read runReading, unit, metric, label string) Cell {
	cell := summary.cell(artifact.ID{}, 0, unit, metric, label)
	cell.Newest = summary.window[0].started
	run := len(summary.run())
	for index, sample := range summary.window {
		reading, working := value(sample)
		if !(reading > 0) {
			continue
		}
		if working > 0 && cell.PeaksWithoutFillingExperts == nil {
			cell.PeaksWithoutFillingExperts = make([]float64, len(cell.Repeats), len(summary.window))
		}
		if cell.PeaksWithoutFillingExperts != nil {
			cell.PeaksWithoutFillingExperts = append(cell.PeaksWithoutFillingExperts, working)
		}
		cell.Repeats = append(cell.Repeats, reading)
		cell.RepeatSources = append(cell.RepeatSources, sample.attempt)
		if index < run {
			cell.RunRepeats++
		}
	}
	return cell.fromRun(read)
}

// timed is the cell of one timing, read from the attempts its run took (run) as medianOfRun reads them. It reports
// false where the measured attempt did not take the timing.
func (summary *servingSummary) timed(timing int, unit, metric, label string) (Cell, bool) {
	if cell, lost := summary.lostCell(unit, metric, label); lost {
		return cell, true
	}
	// An older attempt's value never stands in for one the measured attempt did not take.
	if summary == nil || len(summary.window) == 0 || summary.window[0].took[timing] <= 0 {
		return Cell{}, false
	}
	cell := summary.readRun(func(sample servingSample) (float64, float64) { return sample.took[timing], 0 }, medianOfRun, unit, metric, label)
	// A load's time, and a whole output's, which includes its load, is of the page-cache state the load started from.
	if cell.Contract.timesItsLoad() {
		cell.Start = summary.start
	}
	return cell, true
}

// peakCell is the cell of the device memory the window's newest attempt held, which it read as peak (newestOfRun),
// with what each attempt of the window held as its repeats.
func (summary *servingSummary) peakCell(metric, label string) Cell {
	if cell, lost := summary.lostCell("bytes", metric, label); lost {
		return cell
	}
	return summary.readRun(func(sample servingSample) (float64, float64) {
		return sample.peak, sample.workingPeak
	}, newestOfRun, "bytes", metric, label)
}

// lostBy names what an attempt lost of its record (runrecord.ServingObservation.Lost), each with the attempt.
func lostBy(observation runrecord.ServingObservation) []string {
	lost := make([]string, len(observation.Lost))
	for index, what := range observation.Lost {
		lost[index] = fmt.Sprintf("attempt %s lost %s", observation.ID, what)
	}
	return lost
}

// lostCell is the cell of metric a summary reads where the newest attempt of its window lost a part of its record:
// unknown, saying what it lost, and read from no attempt, so neither a low a lost sample left nor an older or a
// benchmark's value stands as the cell, and no reader takes its source for one that read it. It reports false where
// that attempt lost nothing.
func (summary *servingSummary) lostCell(unit, metric, label string) (Cell, bool) {
	lost := summary.newestLost()
	if len(lost) == 0 {
		return Cell{}, false
	}
	cell := summary.cell(artifact.ID{}, 0, unit, metric, label)
	cell.Reason = "unknown, since its newest attempt lost part of its record: " + strings.Join(lost, "; ")
	return cell, true
}

// promptPrefill returns the elapsed time of the first timed prefill.
func promptPrefill(observation runrecord.ServingObservation) uint64 {
	for _, sample := range observation.Hardware {
		if sample.Stage == runrecord.ServingHardwarePrefill && sample.ElapsedNS != 0 {
			return sample.ElapsedNS
		}
	}
	return 0
}

// readLength adds a success at a longer prompt to its length's window: the newest opens it under its
// environment, and the next older ones under that environment join it, referenceWindow at most. A length
// is read from its prompt alone, so a success that timed no prefill is no first output and is passed, unless it lost
// part of its record, a prefill sample perhaps, which joins as no reading (join). Its memory is the newest's peak.
func (summary *servingSummary) readLength(length int, observation runrecord.ServingObservation) {
	prefill := promptPrefill(observation)
	if prefill == 0 && len(observation.Lost) == 0 {
		return
	}
	if summary.lengths == nil {
		summary.lengths = map[int]*servingSummary{}
	}
	read := summary.lengths[length]
	if read == nil {
		read = &servingSummary{measured: observation.ID, recipe: observation.Recipe, codeCommit: observation.CodeCommit, environment: observation.Environment, policy: observation.Policy, start: observation.LoadCache.Start(), peakDeviceBytes: observedPeak(observation)}
		summary.lengths[length] = read
	}
	if len(read.window) >= referenceWindow || !read.repeatedBy(observation) {
		return
	}
	sample := sampleOf(observation)
	if prefill > 0 {
		sample.took[timingFirstOutput] = milliseconds(prefill)
		// The work a prefill did is the tokens it read and no cache answered, not its prompt's length bucket (SQA-336).
		if uncached := observation.Usage.InputTokens - min(observation.Usage.CachedTokens, observation.Usage.InputTokens); uncached > 0 {
			sample.rate = float64(uncached) / time.Duration(prefill).Seconds()
			sample.tokens = float64(uncached)
		}
	}
	read.join(sample)
}

// readWarm adds a success timed again on its loaded model to the warm window: the newest opens it under its
// environment, and the next older ones under that environment join it, referenceWindow at most. Its first output is
// its prompt's read through the cache, and its rate its decode's.
func (summary *servingSummary) readWarm(observation runrecord.ServingObservation) {
	if summary.warm == nil {
		summary.warm = &servingSummary{measured: observation.ID, recipe: observation.Recipe, codeCommit: observation.CodeCommit, environment: observation.Environment, policy: observation.Policy, start: observation.LoadCache.Start()}
	}
	read := summary.warm
	if len(read.window) >= referenceWindow || !read.repeatedBy(observation) {
		return
	}
	sample := sampleOf(observation)
	for _, hardware := range observation.Hardware {
		if hardware.Stage == runrecord.ServingHardwarePrefill {
			sample.took[timingFirstOutput] = milliseconds(hardware.ElapsedNS)
		}
	}
	sample.took[timingDecodeRate] = warmRate(observation)
	read.join(sample)
}

// warmRate reads decoded tokens per second under the scorecard's minimum length.
func warmRate(observation runrecord.ServingObservation) float64 {
	var rate float64
	for _, phase := range observation.Phases {
		if phase.Phase == runrecord.PhaseDecode && phase.DurationNS != 0 && observation.Usage.OutputTokens >= rateTokens {
			rate = float64(observation.Usage.OutputTokens) / time.Duration(phase.DurationNS).Seconds()
		}
	}
	return rate
}

// warmTimed is a timing of the warm request, read as timed reads the measured attempt's, where its attempts took it.
func (summary *servingSummary) warmTimed(timing int, unit, metric string) (Cell, bool) {
	if summary == nil {
		return Cell{}, false
	}
	return summary.warm.timed(timing, unit, metric, "serving "+metric+", the median of its run's attempts")
}

// readUserSize adds a success at the size a person asks for to its window, as readWarm does. Its whole request is its
// time, and the newest's peak its memory.
func (summary *servingSummary) readUserSize(observation runrecord.ServingObservation) {
	if summary.userSize == nil {
		summary.userSize = &servingSummary{
			measured: observation.ID, recipe: observation.Recipe, codeCommit: observation.CodeCommit, environment: observation.Environment, policy: observation.Policy,
			start: observation.LoadCache.Start(), peakDeviceBytes: observedPeak(observation), preset: observation.Preset, stages: observation.Stages,
		}
	}
	read := summary.userSize
	if len(read.window) >= referenceWindow || !read.repeatedBy(observation) || observation.Preset != read.preset {
		return
	}
	sample := sampleOf(observation)
	sample.took[timingWholeOutput] = milliseconds(observation.MeasuredNS)
	read.join(sample)
}

// userSizeStages are where the newest attempt at the size a person asks for spent its wall, where one was timed.
func userSizeStages(observed *servingSummary) []processmeasure.Part {
	if observed == nil || observed.userSize == nil {
		return nil
	}
	return observed.userSize.stages
}

// userSizeCells are a row's time and peak memory at the size a person asks for, where its attempts read them.
func userSizeCells(observed *servingSummary) []Cell {
	if observed == nil {
		return nil
	}
	read := observed.userSize
	cell, measured := read.timed(timingWholeOutput, "ms", userSizeTimeMetric, "serving "+userSizeTimeMetric+", the median of its run's attempts")
	if !measured {
		return nil
	}
	cells := []Cell{cell}
	if read.peakDeviceBytes != 0 || len(read.newestLost()) != 0 {
		cells = append(cells, read.peakCell(userSizeMemoryMetric, "serving "+userSizeMemoryMetric+", the newest attempt"))
	}
	return cells
}

// lengthCells are a row's first outputs and peak device memory at the longer prompts its attempts read, shortest first.
func lengthCells(task recipe.Task, observed *servingSummary) []Cell {
	if task != recipe.TaskInference || observed == nil {
		return nil
	}
	var cells []Cell
	for _, length := range evaluation.PromptLengths {
		at, read := freshPrompt(length), observed.lengths[length]
		if cell, measured := read.timed(timingFirstOutput, "ms", lengthFirstMetric(length), "serving time to prefill "+at+", the median of its run's attempts"); measured {
			var rates, tokens []float64
			for _, sample := range read.run() {
				if sample.rate > 0 {
					rates, tokens = append(rates, sample.rate), append(tokens, sample.tokens)
				}
			}
			if len(rates) > 0 && cell.Measured() {
				cell.Rate, cell.Tokens = median(rates), median(tokens)
			}
			cell.Prompt = length
			cells = append(cells, cell)
			if read.peakDeviceBytes != 0 || len(read.newestLost()) != 0 {
				memory := read.peakCell(lengthPeakMetric(length), "serving peak device memory at "+at+", the newest attempt")
				memory.Prompt = length
				cells = append(cells, memory)
			}
		}
	}
	return cells
}

// observedPeak is the most device memory an attempt held: its resources' peak or its samples' highest.
func observedPeak(observation runrecord.ServingObservation) uint64 {
	peak := observation.Resources.PeakDeviceBytes
	for _, sample := range observation.Hardware {
		peak = max(peak, sample.DevicePeakBytes)
	}
	return peak
}

// devicePeakRead is the device memory an attempt peaked at (observedPeak), and whether that is a reading: a peak above
// zero, or a zero its device was sampled for at its finish, a run held on the host (peakMemoryCell reads the same). A
// zero no sample backs is no reading: the device went unsampled.
func devicePeakRead(observation runrecord.ServingObservation) (uint64, bool) {
	peak := observedPeak(observation)
	return peak, peak != 0 || slices.ContainsFunc(observation.Hardware, func(sample runrecord.ServingHardwareSample) bool {
		return sample.Stage == runrecord.ServingHardwareFinish
	})
}

// repeatedBy says an older attempt is a repeat of the one that opened the summary's window, so it joins the median:
// it ran under the same environment and the same runtime policy, and its load started from the same page-cache state.
func (summary *servingSummary) repeatedBy(observation runrecord.ServingObservation) bool {
	return observation.Environment == summary.environment && observation.Policy == summary.policy && observation.LoadCache.Start() == summary.start
}

// cell is a value read from source, an attempt of the summary's window or
// its latest, as label says.
func (summary *servingSummary) cell(source artifact.ID, value float64, unit, metric, label string) Cell {
	return Cell{Value: value, Unit: unit, Label: label, Source: source, CodeCommit: summary.codeCommit, Environment: summary.environment, Policy: summary.policy, Preset: summary.preset,
		Contract: Contract{Metric: metric, Origin: originServing, Scope: summary.recipe}}
}

// servingByRecipe reads every serving observation, newest first, into one
// summary per recipe, so a row counts its own activation's attempts and a
// fix shipped as a new recipe starts clean. The failure rate is the failed
// share of the recipe's newest attempts (tally). The memory cell reads one attempt, the
// newest success that timed its load: the cycle measures each recipe that
// way, from a fresh load on the request its verification ran, and a request
// served from a resident session does not stand in for it. A timing cell
// reads the median of the attempts its run took (run): that attempt and the
// next older ones that timed their load under its environment and ran its
// code, so a step in a timing
// between two runs shows in the later one. The next older ones under its
// environment, referenceWindow in all, earlier runs' among them, are the
// cell's repeats (Cell.Repeats), which judge it while its records are too few
// to. A cancelled attempt
// counts as neither success nor failure and contributes no samples: the
// server records both a user's cancel and its own deadline that way. An
// observation a gate result depends on is a validation run's measurement,
// deliberate interrupts included, not an attempt a user made, and is left
// out: E4B's media resource proof published 324 deliberate failures under
// its projection recipe. An attempt that was measured beside other work,
// which the record of a contended reading depends on, is left out the same
// way, so its recipe's cells keep what the earlier attempts gave them. An
// attempt made while nothing stood behind its model is left out too
// (unverifiedAside), so a recipe activated since does not read it as its own.
// An attempt that lost part of its record (runrecord.ServingObservation.Lost)
// is counted and routed as any other, cold, warm, at a longer prompt or at a
// person's size, and joins its window holding no reading (join): a cell whose
// newest attempt it is, and a failure share that counts it, read unknown
// (lostCell, failureCell), never a low, a whole request in place of a lost
// prefill, an older attempt's value or a benchmark's.
func servingByRecipe(ctx context.Context, store *overgodb.Store, environments onMachine) (map[artifact.ID]*servingSummary, error) {
	summaries := map[artifact.ID]*servingSummary{}
	proofs := map[artifact.ID]artifact.ID{}
	claims, err := readOpenClaims(ctx, store)
	if err != nil {
		return nil, err
	}
	_, err = overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}},
		Order: overgodb.DocumentNewestFirst,
	}, runrecord.ParseServingObservation, func(view overgodb.DocumentView, observation runrecord.ServingObservation) error {
		if !environments[observation.Environment] {
			return nil
		}
		if aside, err := recordedAside(ctx, store, view.Content.Descriptor.ID); err != nil || aside {
			return err
		}
		if claims.hold(observation, view.Sequence) {
			return nil
		}
		if aside, err := unverifiedAside(ctx, store, observation, proofs); err != nil || aside {
			return err
		}
		summary := summaries[observation.Recipe]
		if summary == nil {
			summary = &servingSummary{latest: observation.ID, recipe: observation.Recipe, codeCommit: observation.CodeCommit, environment: observation.Environment}
			summaries[observation.Recipe] = summary
		}
		if !summary.tally(observation) {
			return nil
		}
		if observation.FamilyRequest != nil {
			summary.readFamily(observation)
			return nil
		}
		// An attempt at the size a person asks for counts as an attempt, and is timed as that size's alone.
		if observation.UserSize {
			if observation.Outcome == runrecord.OutcomeSucceeded {
				summary.readUserSize(observation)
			}
			return nil
		}
		// An attempt that read a longer prompt counts as an attempt, and is timed as its length's alone: the
		// tokens it read, not those a prompt cache answered, set its length. Only a reading timed again on the
		// loaded model, its size read once before, is timed: the first reading of a size is a cold one.
		if length, long := longPrompt(observation.Task, observation.Usage.InputTokens-min(observation.Usage.CachedTokens, observation.Usage.InputTokens)); long {
			if length != 0 && observation.SessionReused && observation.Outcome == runrecord.OutcomeSucceeded {
				summary.readLength(length, observation)
			}
			return nil
		}
		// Any other attempt timed again on the model it had loaded and served counts as an attempt, and is timed
		// as the warm request's alone.
		if observation.SessionReused {
			if observation.Outcome == runrecord.OutcomeSucceeded {
				summary.readWarm(observation)
			}
			return nil
		}
		// Past the attempt that timed its load, an older success is read only for the timings the
		// medians are of, and for nothing once the window is full.
		if observation.Outcome != runrecord.OutcomeSucceeded || summary.loaded && len(summary.window) >= referenceWindow {
			return nil
		}
		measured := servingSummary{measured: observation.ID, codeCommit: observation.CodeCommit, environment: observation.Environment, policy: observation.Policy, start: observation.LoadCache.Start(), preset: observation.Preset, lengths: summary.lengths, warm: summary.warm, userSize: summary.userSize}
		timings := sampleOf(observation)
		for _, sample := range observation.Hardware {
			if sample.Stage == runrecord.ServingHardwarePrefill {
				timings.took[timingFirstOutput] = milliseconds(sample.ElapsedNS)
			}
			measured.deviceSampled = measured.deviceSampled || sample.Stage == runrecord.ServingHardwareFinish
		}
		// A capability that returns its output whole, an image or a
		// clip, first outputs when it finishes.
		if timings.took[timingFirstOutput] == 0 {
			timings.took[timingWholeOutput] = milliseconds(observation.MeasuredNS)
		}
		measured.peakDeviceBytes = observedPeak(observation)
		for _, phase := range observation.Phases {
			switch {
			case phase.Phase == runrecord.PhaseLoad && phase.DurationNS != 0:
				timings.took[timingLoad], measured.loaded = milliseconds(phase.DurationNS), true
			case phase.Phase == runrecord.PhaseDecode && phase.DurationNS != 0:
				// The decode phase alone, as the benchmark's decode rate is.
				timings.took[timingDecodeRate] = float64(observation.Usage.OutputTokens) / time.Duration(phase.DurationNS).Seconds()
			}
		}
		// The newest success stands until an older one that timed its load is found: that one is the
		// measurement and opens the window, and the older ones past it only join it. Where the newest timed no load, the
		// older ones that timed none join it the same way, until one that timed its load is found: a recipe whose
		// requests time no load apart, as RxBrain's picture questions do, had kept the newest alone, so its run held one
		// attempt however many it took, its cells were never judged, and a run measured it again without end (SQA-777).
		if summary.loaded || summary.measured.Valid() && !measured.loaded {
			// An attempt of another preset is no repeat of the measured one, as one under another environment is not.
			if summary.loaded == measured.loaded && len(summary.window) < referenceWindow && summary.repeatedBy(observation) && observation.Preset == summary.preset {
				summary.join(timings)
			}
			return nil
		}
		measured.failureTally, measured.latest, measured.recipe = summary.failureTally, summary.latest, summary.recipe
		measured.mix, measured.families = summary.mix, summary.families
		measured.join(timings)
		*summary = measured
		return nil
	})
	return summaries, err
}

// Own separates what a run must acquire from whether the window can
// judge subsequent comparisons. A complete measurement may be unjudged.
type Own struct {
	Newest       artifact.ID
	Run          string
	Start        runrecord.LoadStart // Only attempts with this page-cache start join the window.
	Held         int
	RunNeeds     int
	Readings     int
	ReadingsNeed int
	// Lost names what the newest attempt lost of its record (lostBy), which leaves its cells unknown: an attempt that lost
	// any part reads nothing, so Held and Readings count none such, and cells whose newest attempt lost one are not judged.
	Lost string
}

// OwnAttempts counts compatible observations once per pass. RunNeeds is
// the timing acquisition goal. ReadingsNeed is the minimum for estimating
// noise from attempts, never a reason by itself to repeat an acquisition.
func OwnAttempts(ctx context.Context, store *overgodb.Store) (func(recipe artifact.ID, userSize bool) Own, error) {
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return nil, err
	}
	environments, err := environmentsOf(ctx, store, machine)
	if err != nil {
		return nil, err
	}
	summaries, err := servingByRecipe(ctx, store, environments)
	if err != nil {
		return nil, err
	}
	return func(recipe artifact.ID, userSize bool) Own {
		summary := summaries[recipe]
		if summary != nil && userSize {
			summary = summary.userSize
		}
		if summary == nil || len(summary.window) == 0 {
			return Own{}
		}
		return Own{
			Newest: summary.window[0].attempt, Run: summary.window[0].commit, Start: summary.start,
			Held: readings(summary.run()), RunNeeds: summary.runAttempts(),
			Readings: readings(summary.window), ReadingsNeed: fewestReadings, Lost: strings.Join(summary.newestLost(), "; "),
		}
	}, nil
}

// unverifiedAside reports an attempt made while nothing stood behind its model, which a recipe activated since must not
// read as its own. The verification that activated the recipe stays: its attempts ran before they could be anything else,
// and they are what its cells read. proofs remembers the run that verified each recipe read so far.
func unverifiedAside(ctx context.Context, store *overgodb.Store, observation runrecord.ServingObservation, proofs map[artifact.ID]artifact.ID) (bool, error) {
	if observation.Verification != string(modelrecipe.StateNotVerified) && observation.Verification != string(modelrecipe.StateBroken) {
		return false, nil
	}
	proof, read := proofs[observation.Recipe]
	if !read {
		activation, _, err := modelrecipe.ReadModelState(ctx, store, observation.Model, observation.Task)
		if err != nil {
			return false, err
		}
		if activation.Definition.ID == observation.Recipe {
			proof = activation.Verified.Run.ID
		}
		proofs[observation.Recipe] = proof
	}
	return !observation.Run.Valid() || observation.Run != proof, nil
}

func gap(reason string) Cell { return Cell{Reason: reason} }

// benchmarkCell is a value the benchmark record measured.
func benchmarkCell(value float64, unit, metric string, summary evaluation.BenchmarkSummary) Cell {
	return Cell{Value: value, Unit: unit, Label: originBenchmark + " " + metric, Source: summary.Record,
		CodeCommit: summary.CodeCommit, Environment: summary.Environment, Contract: Contract{Metric: metric, Origin: originBenchmark, Comparison: summary.Comparison}}
}

func inapplicable(reason string) Cell { return Cell{Reason: reason, NotApplicable: true} }

func milliseconds(nanoseconds uint64) float64 {
	return float64(nanoseconds) / float64(time.Millisecond)
}

func firstOutputCell(task recipe.Task, benchmark evaluation.BenchmarkSummary, benchmarked bool, observed *servingSummary) Cell {
	if task == recipe.TaskTraining {
		// A training session's prefill sample marks its first step, not an
		// answer a user waits for.
		return inapplicable("a training session has no first output")
	}
	// An inference row's speed is the warm request's wherever its measurement took one, a request to a model already
	// loaded and served, and not the first request after its load. A row whose model takes no warm request keeps its
	// first request's on that reading's own contract, which no report of warm speed reads.
	if task == recipe.TaskInference {
		if cell, measured := observed.warmTimed(timingFirstOutput, "ms", warmFirstMetric); measured {
			return cell
		}
	}
	if cell, measured := observed.timed(timingFirstOutput, "ms", "time to prefill", "serving time to prefill, the median of its run's attempts"); measured {
		return cell
	}
	if benchmarked && benchmark.FirstTokenMS != 0 {
		return benchmarkCell(benchmark.FirstTokenMS, "ms", "time to first token, median", benchmark)
	}
	if cell, measured := observed.timed(timingWholeOutput, "ms", wholeOutputMetric, "serving "+wholeOutputMetric+", the median of its run's attempts"); measured {
		// A generated picture's or clip's time says what it is a time of only with the preset it ran.
		if (task == recipe.TaskImageGen || task == recipe.TaskVideoGen) && !cell.Preset.Ran() {
			return gap("its measured attempt recorded no preset, the size and steps it ran, so it is measured again")
		}
		return cell
	}
	return gap("no benchmark time to first token and no serving prefill sample")
}

func throughputCell(task recipe.Task, benchmark evaluation.BenchmarkSummary, benchmarked bool, observed *servingSummary) Cell {
	if task == recipe.TaskTraining {
		// A training session learns; it decodes no output tokens, so a decode rate is not its rate.
		return inapplicable("a training session does not decode output tokens")
	}
	// As firstOutputCell: the warm request's decode rate wherever the measurement took one.
	if task == recipe.TaskInference {
		if cell, measured := observed.warmTimed(timingDecodeRate, "tok/s", warmRateMetric); measured {
			return cell
		}
	}
	if cell, measured := observed.timed(timingDecodeRate, "tok/s", "output tokens over decode time", "serving output tokens over decode time, the median of its run's attempts"); measured {
		return cell
	}
	if benchmarked && benchmark.DecodeTokensPerSecond != 0 {
		return benchmarkCell(benchmark.DecodeTokensPerSecond, "tok/s", "decode rate, median", benchmark)
	}
	if slices.Contains(wholeOutputTasks, task) {
		return inapplicable(fmt.Sprintf("%s returns its output whole, so its rate is its first-output time", task))
	}
	return gap("no benchmark decode rate and no served decode phase with output tokens")
}

// nameEvaluatedSets adds to suites, by identity, each set the evaluation
// circuit scored a recipe on outside the derived catalog. Its evidence binds
// the evaluation to a plan over the set and its split, so a held-out set of
// another task, such as E4B projection's image, video and audio caption
// matching, is read like a derived suite; a gate's or smoke run's wall time
// has no such evidence. It adds to descriptors, under the set's identity, the
// name of the measure the set's plan was run for and the cases it holds, where
// the store holds a case profile that gives them: a set's identity is that of
// its cases, so only that name tells a measure built again from another
// measure. Such a descriptor has a kind only where the set's cases count one
// unit, as a speech round trip's texts do, so that the set is ranked by them.
func nameEvaluatedSets(ctx context.Context, store *overgodb.Store, suites map[artifact.ID]string, descriptors map[string]evaluation.SuiteDescriptor) error {
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: evaluation.EvaluationEvidenceMediaType, Schema: evaluation.EvaluationEvidenceSchema,
		}},
		// Naming is order-independent; any one order reads them all.
		Order: overgodb.DocumentOldestFirst,
	}, evaluation.ParseEvaluationEvidence, func(_ overgodb.DocumentView, evidence evaluation.EvaluationEvidence) error {
		if _, named := suites[evidence.Dataset]; named {
			return nil
		}
		name := evidence.Dataset.String()
		suites[evidence.Dataset] = name
		set, ok, err := evaluation.EvaluatedMeasure(ctx, store, evidence.Plan)
		if err != nil {
			return fmt.Errorf("scorecard: the set evaluation evidence %s was run over: %w", evidence.Plan, err)
		}
		if ok && descriptors != nil {
			descriptors[name] = evaluatedDescriptor(set)
		}
		return nil
	})
	return err
}

// evaluatedDescriptor is the descriptor an evaluated set is read by.
func evaluatedDescriptor(set evaluation.EvaluatedSet) evaluation.SuiteDescriptor {
	return evaluation.SuiteDescriptor{Kind: set.Kind, Source: set.Measure, Cases: set.Cases, Chance: set.Chance}
}

// tifaOrder identifies the choice order independently of the set of pictures.
func tifaOrder(measure string) string {
	source, _, _ := strings.Cut(measure, " ")
	switch source {
	case evaluation.TIFASource:
		return "original"
	case "tifa-v1.0/permuted-questions":
		return "reordered"
	}
	return ""
}

// pictureControl scores the most frequent correct letter on this reading's own questions.
func pictureControl(ctx context.Context, reader artifact.Reader, source artifact.ID) (float64, error) {
	plan, err := evaluation.ReadingPlan(ctx, reader, source)
	if err != nil {
		return 0, err
	}
	profile, err := evaluation.RequireContent(ctx, reader, plan.Bindings().CaseProfile)
	if err != nil {
		return 0, err
	}
	var suite evaluation.GeneratedAnswerSuite
	if err := json.Unmarshal(profile.Data, &suite); err != nil {
		return 0, err
	}
	if len(suite.Cases) == 0 {
		return 0, errors.New("empty picture question set")
	}
	counts, best := map[string]int{}, 0
	for _, question := range suite.Cases {
		if len(question.Answers) != 1 || !slices.Contains(question.Choices, question.Answers[0]) {
			return 0, fmt.Errorf("%s has no unique answer among its choices", question.Name)
		}
		key := question.Answers[0]
		counts[key]++
		best = max(best, counts[key])
	}
	return float64(best) / float64(len(suite.Cases)), nil
}

// verdictTasks are the served tasks whose held-out quality a held-out
// verdict's base model measures: a table-prediction or forecast objective
// scores the served head's own predictions. An inference recipe runs the
// derived suites instead.
var verdictTasks = []recipe.Task{recipe.TaskTabular, recipe.TaskForecast}

// heldoutRecord is the held-out record that scores a recipe's own output
// and, for a trained model's, the same verdict's value of the same metric
// for its base model: one contract, so the two compare.
type heldoutRecord struct {
	summary evaluation.EvalSummary
	base    *float64
	// unreadable says why the newest verdict or transcription report of the
	// recipe could not be reconstructed: its quality is then a gap with that
	// reason, not an older record's value in its place.
	unreadable string
}

// cell is the record's held-out quality, beside its base model's value.
func (record heldoutRecord) cell(task recipe.Task) Cell {
	if record.unreadable != "" {
		return gap(record.unreadable)
	}
	cell, _ := qualityCell(task, []evaluation.EvalSummary{record.summary}, nil)
	cell.Base, cell.Supported, cell.Objective = record.base, record.summary.Supported, record.summary.Objective
	return cell
}

// heldoutRecords reads, by recipe, the held-out records that score a
// recipe's own output: the newest transcription report of each recipe, and
// each held-out verdict, newest first, as the trained model's value, beside
// its base model's, for the training recipe its session ran and the base
// model's value for each tabular or forecast recipe whose model holds the
// weights the session trained. A model holds them when its manifest names a
// weights component of the same bytes: the session names a head's weights
// file, the row the model directory around it. Where one exists it is the
// recipe's held-out quality, and each set the evaluation circuit scored the
// recipe on stays among its other held-out qualities, so a baseline measured
// on one still compares.
func heldoutRecords(ctx context.Context, store *overgodb.Store, entries []discovery.CatalogEntry, environments onMachine) (map[artifact.ID]heldoutRecord, error) {
	// A report that cannot be reconstructed leaves its recipe's quality a gap that says why, and the
	// other recipes' measured.
	unreadable := map[artifact.ID]string{}
	reports, err := evaluation.TranscriptionQualities(ctx, store, environments.holds, func(recipeID artifact.ID, reason error) {
		unreadable[recipeID] = reason.Error()
	})
	if err != nil {
		return nil, err
	}
	records := make(map[artifact.ID]heldoutRecord, len(reports)+len(unreadable))
	for recipeID, report := range reports {
		records[recipeID] = heldoutRecord{summary: report}
	}
	for recipeID, reason := range unreadable {
		records[recipeID] = heldoutRecord{unreadable: "its transcription report cannot be reconstructed: " + reason}
	}
	served := map[string][]artifact.ID{}
	for _, entry := range entries {
		for _, capability := range entry.Capabilities {
			if !slices.Contains(verdictTasks, capability.Task) {
				continue
			}
			// Current training binds the complete model manifest. Legacy
			// sessions bound one raw weights file, matched below by its bytes.
			served[entry.Model.DigestHex()] = append(served[entry.Model.DigestHex()], capability.Recipe)
			manifest, _, err := store.Manifest(ctx, entry.Model)
			if err != nil {
				return nil, err
			}
			for _, component := range manifest.Components {
				if component.Role == artifact.ComponentWeights {
					served[component.Artifact.DigestHex()] = append(served[component.Artifact.DigestHex()], capability.Recipe)
				}
			}
		}
	}
	// A verdict whose observation cannot be read names no recipe, so it claims none; and every verdict
	// older than it, read after it, may then not be its recipe's newest, so those recipes read a gap that
	// names it and not the older verdict's value in its place.
	var unattributed string
	read := func(recipeID artifact.ID, record heldoutRecord) {
		if _, found := records[recipeID]; found {
			return
		}
		if unattributed != "" {
			record = heldoutRecord{unreadable: unattributed}
		}
		records[recipeID] = record
	}
	err = evaluation.VisitHeldoutVerdicts(ctx, store, func(observation artifact.ID, base, trained evaluation.EvalSummary) error {
		session, err := runrecord.RequireServingObservation(ctx, store, observation)
		if err != nil {
			return err
		}
		// A verdict is the session's, measured where its observation was.
		if !environments[session.Environment] {
			return nil
		}
		base.Environment, trained.Environment = session.Environment, session.Environment
		_, value, _ := evaluation.HeadlineMetric(base.Metrics)
		read(session.Recipe, heldoutRecord{summary: trained, base: &value})
		for _, recipeID := range served[session.Model.DigestHex()] {
			read(recipeID, heldoutRecord{summary: base})
		}
		return nil
	}, func(verdict, observation artifact.ID, reason error) {
		// The verdict claims its recipe like a readable one, newest first, and its gap names the verdict.
		session, err := runrecord.RequireServingObservation(ctx, store, observation)
		if err != nil {
			if unattributed == "" {
				unattributed = fmt.Sprintf("a newer held-out verdict %s cannot be attributed to a recipe (it cannot be reconstructed: %v; its observation %s cannot be read: %v), so an older verdict is not known to be this recipe's newest", verdict, reason, observation, err)
			}
			return
		}
		if !environments[session.Environment] {
			return
		}
		read(session.Recipe, heldoutRecord{unreadable: "its held-out verdict " + verdict.String() + " cannot be reconstructed: " + reason.Error()})
	})
	return records, err
}

// trainingProvesRoute is why a training recipe no held-out verdict covers has no held-out quality:
// only a train -objective session over a registered objective holds data out and publishes a
// verdict, and the other routes' sessions prove the route, a bounded run whose evidence is that
// its loss descends. The owner decided (2026-10-06, training-proof-route-quality) that such a
// recipe reads not applicable with this reason, and no row is filed for it.
const trainingProvesRoute = "a training recipe is scored by a held-out verdict, which only a train -objective session over a registered objective publishes; this recipe's session proves its route, a bounded run whose evidence is that its loss descends, and holds out no data"

// heldoutProposals names, for each task no held-out evaluation measures yet,
// the held-out set and metric proposed to measure it. Such a row's quality
// is not applicable rather than missing: it files no decline, and the
// loop proposes defining the evaluation. A task's entry goes when its
// held-out evaluation lands; inference has none, since every inference
// recipe runs the derived suites.
var heldoutProposals = map[recipe.Task]string{
	recipe.TaskGeneration:      "WikiText-2 test (Salesforce/wikitext wikitext-2-raw-v1, 0.7 MB) perplexity, as a sequence-scoring suite",
	recipe.TaskProjection:      "the image, video, multi-image and mixed caption-matching sets the store already scores a projection on",
	recipe.TaskVQA:             "the image caption-matching set the store already scores a projection on, then A-OKVQA validation (HuggingFaceM4/A-OKVQA, 60 MB) multiple-choice accuracy",
	recipe.TaskImageGen:        "TIFA v1.0 (github.com/Yushi-Hu/tifa, 10 MB) question answering over each image by a local vision-language model",
	recipe.TaskVideoGen:        "held-out VidGen-1M captions (on disk), each clip matched to its caption by a local vision-language model",
	recipe.TaskTranscription:   "LibriSpeech test-clean (on disk) word error rate, as evaluate's transcription report",
	recipe.TaskSpeech:          "LibriSpeech test-clean texts (on disk), synthesized then transcribed by a local speech recognizer: round-trip word error rate",
	recipe.TaskAudioGeneration: "held-out original lyrics transcribed by independent recognizers, with instrumental controls and separate listening checks for unintended vocals and distortion",
	recipe.TaskSeq2Seq:         "BFCL v3 simple (gorilla-llm/Berkeley-Function-Calling-Leaderboard, 0.3 MB) exact match of the parsed call",
	recipe.TaskTabular:         "a table-prediction objective over BeyondArena credit-g (TabArena/BeyondArena, 0.2 MB), its held-out rows classed by evaluate's table-prediction suite",
	recipe.TaskForecast:        "a forecast objective over ETTh1 (github.com/zhouhaoyi/ETDataset, 2.6 MB), its held-out windows judged by train -route seriesforecast",
	recipe.TaskImageEmbedding:  "Imagenette 160 px (fast.ai imagenette2-160, 100 MB) k-nearest-neighbour accuracy from the model's own embeddings",
	recipe.TaskReconstruction:  "held-out VidGen-1M frames and clips (on disk) through the autoencoder and back: the mean squared error, in eight-bit levels, of what comes out against what went in",
}

// earned is the readings a row may hold of a model in the state given. A reading taken while nothing verified the model, a
// candidate's before it activated, is no reading of the verified model, and neither is one whose state the store could
// not say as it ran (runrecord.StateUnread). A model nothing has verified keeps its own, and the row says what it is.
func earned(summaries []evaluation.EvalSummary, state modelrecipe.ModelState) []evaluation.EvalSummary {
	unverified := func(reading string) bool {
		return reading == string(modelrecipe.StateNotVerified) || reading == string(modelrecipe.StateBroken) || reading == runrecord.StateUnread
	}
	if unverified(string(state.Verification)) {
		return summaries
	}
	return slices.DeleteFunc(slices.Clone(summaries), func(summary evaluation.EvalSummary) bool { return unverified(summary.Verification) })
}

// headlineProtocols are the protocol whose reading heads a measure read under several, ahead of the order qualityCell
// reads them in, the others shown beside it: MMLU-Pro is headed by lm-eval's leaderboard_mmlu_pro reading, raw
// completion after the validation split's five demonstrations, and its chat-template reading stands beside it (the
// owner, 2026-11-10). A likelihood reading of it without the demonstrations is labelled apart and heads nothing.
var headlineProtocols = sync.OnceValue(func() map[string]string {
	return map[string]string{"store/mmlu-pro": evaluation.PromptingRawCompletion.Label()}
})

// qualityCell is the headline metric of the recipe's newest evaluation of
// its largest held-out suite: the most cases say the most about held-out
// answers, and the index selects the newest run per bound contract. A set no
// descriptor counts holds no cases, so of two equal suites the one named
// first, then the protocol named first, is read, the same in every record. A
// measure built again, as an edit evaluation is each time its model draws the
// clips again, is another set its descriptor's source names as the same
// measure: it stands where its first build's set stood among the recipe's
// suites, and of its builds the one evaluated last is read, under whatever
// protocol it was, as a set counted again another way is. Of one set read
// under one protocol only its newest environment's evaluations are read
// (current). One set's execution alternatives keep the order of their contracts, whichever ran
// last. It also returns the recipe's other held-out qualities, one per suite
// and protocol, an earlier build's among them, and one per compared version
// of a suite of versions, which heads nothing (versionCell). A recipe no suite measures
// reads not applicable when its task has a held-out evaluation proposed, else
// a gap.
func qualityCell(task recipe.Task, summaries []evaluation.EvalSummary, descriptors map[string]evaluation.SuiteDescriptor) (Cell, []Cell) {
	type heldout struct {
		cases uint64
		// first is the set of the measure's first build, and built where the
		// set's newest evaluation arrived among the summaries.
		first string
		built int
		cell  Cell
	}
	// The summaries arrive newest first: the last set of a measure is its
	// first build's, and a set's first summary its newest evaluation.
	summaries = current(summaries)
	measure := func(set string) string { return cmp.Or(descriptors[set].Source, set) }
	first, built := map[string]string{}, map[string]int{}
	for arrived, summary := range summaries {
		first[measure(summary.Suite)] = summary.Suite
		if _, seen := built[summary.Suite]; !seen {
			built[summary.Suite] = arrived
		}
	}
	var measured []heldout
	// A suite of versions is a reading of the model that answered it, each compared version a cell of its own beside
	// the row's other readings, and its share of every version's cases together heads nothing (versionCell).
	var versions []Cell
	read := 0
	for _, summary := range summaries {
		if readings := evaluation.VersionReadings(summary.Metrics); len(readings) > 0 {
			for _, reading := range readings {
				versions = append(versions, versionCell(summary, reading, measure(summary.Suite)))
			}
			continue
		}
		read++
		// LatestEvidence owns deduplication by the bound contract; display
		// labels cannot discard independently sufficient alternatives here.
		if name, value, ok := evaluation.HeadlineMetric(summary.Metrics); ok {
			label, commit := readingLabel(name, summary)
			// A reading rests on the cases its record's reader counted, else on
			// its set's. Only a suite with a kind is ranked by them: one the
			// derived catalog compiled, or an evaluated set whose cases count
			// one unit, as a speech round trip's texts do. Another evaluated
			// set's cases are frames at one size or clips at another, and say
			// nothing of which measure says more.
			descriptor := descriptors[summary.Suite]
			cases, noise, ranked, constant := cmp.Or(summary.Cases, descriptor.Cases), summary.Noise, descriptor.Cases, summary.Constant
			if name == shareMetric {
				noise = shareError(value, cases)
				// A share of choices answered right has chance as its constant answer.
				if constant == nil && descriptor.Chance > 0 {
					constant = &descriptor.Chance
				}
			}
			if descriptor.Kind == "" {
				ranked = 0
			}
			var soft *float64
			if value, scored := summary.Metrics[evaluation.SoftMetric]; scored && name == shareMetric {
				soft = &value
			}
			measured = append(measured, heldout{cases: ranked, first: first[measure(summary.Suite)], built: built[summary.Suite], cell: Cell{
				Value: value, Label: label, Source: summary.Record, Direction: summary.Directions[name],
				CodeCommit: commit, Environment: summary.Environment, Cases: cases, Noise: noise, Constant: constant, Soft: soft, Motion: readMotion(summary.Metrics), Characters: readMetric(summary.Metrics, evaluation.CharacterMetric),
				Measure: measure(summary.Suite), Unread: summary.Unread, UnreadCauses: summary.UnreadCauses, Developed: summary.Developed,
				Contract: Contract{Metric: name, Origin: originEvaluation, Suite: summary.Suite, Protocol: summary.Prompting, Comparison: summary.Comparison},
			}})
		}
	}
	switch {
	case len(measured) != 0:
	case read != 0:
		return gap("the latest evaluation reports no metric"), versions
	case task == recipe.TaskTraining:
		return inapplicable(trainingProvesRoute), versions
	case heldoutProposals[task] != "":
		proposal := inapplicable(fmt.Sprintf("no held-out evaluation for %s yet; proposed: %s", task, heldoutProposals[task]))
		proposal.Proposed = true
		return proposal, versions
	default:
		return gap("no held-out evaluation of this recipe"), versions
	}
	// A measure read under several protocols is headed by its headline protocol's reading, the others beside it; a
	// reading that is not its benchmark's figure heads nothing (evaluation.HeadsItsMeasure).
	headed := func(reading heldout) int {
		switch protocol, named := headlineProtocols()[reading.cell.Measure]; {
		case !evaluation.HeadsItsMeasure(reading.cell.Contract.Protocol):
			return 2
		case named && protocol != reading.cell.Contract.Protocol:
			return 1
		}
		return 0
	}
	slices.SortFunc(measured, func(left, right heldout) int {
		// A measure's builds are ordered before a build's protocols: a build
		// evaluated later is read first whatever its protocol is called, and
		// only one set's own alternatives fall to the order of their names.
		return cmp.Or(cmp.Compare(headed(left), headed(right)), cmp.Compare(right.cases, left.cases), strings.Compare(left.first, right.first),
			cmp.Compare(left.built, right.built), strings.Compare(left.cell.Contract.Protocol, right.cell.Contract.Protocol),
			artifact.CompareID(left.cell.Contract.Comparison, right.cell.Contract.Comparison), artifact.CompareID(left.cell.Source, right.cell.Source))
	})
	// A model with no reading that may head shows the missing cell, each reading beside it under its own label: a lone
	// MMLU-Pro reading asked without the demonstrations had headed the cell as the benchmark's figure (SQA-370).
	if headed(measured[0]) == 2 {
		beside := make([]Cell, 0, len(measured)+len(versions))
		for _, reading := range measured {
			beside = append(beside, reading.cell)
		}
		return gap(fmt.Sprintf("no reading of %s under its benchmark's protocol; the readings beside it are not its figure", measured[0].cell.Measure)), append(beside, versions...)
	}
	others := make([]Cell, 0, len(measured)-1+len(versions))
	for _, other := range measured[1:] {
		others = append(others, other.cell)
	}
	return measured[0].cell, append(others, versions...)
}

// current is summaries, which arrive newest first (evaluation.LatestEvidence), without the superseded: of one suite read
// under one protocol, only the environment of its newest evaluation is read, and an earlier environment's evaluation of
// it, taken before the machine's libraries changed, neither heads nor stands beside it (SQA-783). The newest
// environment's own execution alternatives all stay. A superseded reading never reaches the ranking, so no order of
// comparison identities can choose it.
func current(summaries []evaluation.EvalSummary) []evaluation.EvalSummary {
	type reading struct{ suite, protocol string }
	newest := map[reading]artifact.ID{}
	return slices.DeleteFunc(slices.Clone(summaries), func(summary evaluation.EvalSummary) bool {
		key := reading{summary.Suite, summary.Prompting}
		environment, read := newest[key]
		if !read {
			newest[key] = summary.Environment
		}
		return read && environment != summary.Environment
	})
}

// readingLabel names a held-out reading of the metric name from summary, and the commit it stands on: a carried
// result stands on the run that scored it, which the carrying run only replayed a sample of.
func readingLabel(name string, summary evaluation.EvalSummary) (label, commit string) {
	label, commit = fmt.Sprintf("%s, %s (%s)", name, summary.Suite, summary.Prompting), summary.CodeCommit
	if summary.Carried.Valid() {
		label, commit = label+", carried", summary.ScoredCommit
	}
	return label, commit
}

// versionCell is a held-out cell of the model that answered a suite of versions (evaluation.OutputVersions): one
// compared version's reading against the suite's reference, as a judge's calibration reads a degradation of its outputs.
// Its value is the share of the outputs the version scored lower, which a judge that sees more of the degradation reads
// higher, its cases those outputs, its noise the share's standard error, and the reading itself beside it. A later
// reading lower than the cell's own earlier ones is a decline (Reference, Supported), and a degradation the judge comes
// to see reads as a gain, which fails nothing.
func versionCell(summary evaluation.EvalSummary, reading evaluation.VersionReading, measure string) Cell {
	outputs := reading.Lower + reading.Higher + reading.Same
	var value float64
	if outputs > 0 {
		value = float64(reading.Lower) / float64(outputs)
	}
	label, commit := readingLabel(reading.Metric, summary)
	return Cell{
		Value: value, Label: label, Source: summary.Record, Direction: runrecord.DirectionMaximize, CodeCommit: commit, Environment: summary.Environment,
		Cases: outputs, Noise: shareError(value, outputs), Measure: measure, Version: &reading,
		Contract: Contract{Metric: reading.Metric, Origin: originEvaluation, Suite: summary.Suite, Protocol: summary.Prompting, Comparison: summary.Comparison},
	}
}

func failureCell(observed *servingSummary) Cell {
	if observed == nil || observed.attempts == 0 {
		return gap("no completed serving attempts recorded")
	}
	if len(observed.lostCounted) != 0 {
		cell := observed.cell(observed.latest, 0, "", "failed share of attempts", fmt.Sprintf("of the newest %d attempts", observed.attempts))
		cell.Reason = "unknown, since attempts it counts lost readings of their record: " + strings.Join(observed.lostCounted, "; ")
		return cell
	}
	since := fmt.Sprintf("of the newest %d attempts", observed.attempts)
	if !observed.succeeded {
		since += ", and none succeeded"
	}
	cell := observed.cell(observed.latest, float64(observed.failures)/float64(observed.attempts), "", "failed share of attempts",
		fmt.Sprintf("%d failed and %d cancelled %s", observed.failures, observed.cancelled, since))
	cell.Attempts = observed.attempts
	return cell
}

func loadCell(benchmark evaluation.BenchmarkSummary, benchmarked bool, observed *servingSummary) Cell {
	if cell, measured := observed.timed(timingLoad, "ms", loadPhaseMetric, loadPhaseMetric+", the median of its run's attempts"); measured {
		return cell
	}
	if benchmarked && benchmark.LoadMS != 0 {
		return benchmarkCell(benchmark.LoadMS, "ms", benchmarkLoadMetric, benchmark)
	}
	return gap("no benchmark load time and no recorded load phase")
}

func peakMemoryCell(benchmark evaluation.BenchmarkSummary, benchmarked bool, observed *servingSummary) Cell {
	if cell, lost := observed.lostCell("bytes", "peak device memory", "serving peak device memory, the newest measured attempt"); lost {
		return cell
	}
	if observed != nil && observed.peakDeviceBytes != 0 {
		return observed.peakCell("peak device memory", "serving peak device memory, the newest measured attempt")
	}
	if observed != nil && observed.deviceSampled {
		// Sampled at an attempt's finish and never above zero: the model
		// holds no device memory, which is a measurement and no gap.
		return observed.cell(observed.measured, 0, "bytes", "peak device memory", "0 bytes: runs on the host")
	}
	if benchmarked && benchmark.PeakDeviceBytes != 0 {
		return benchmarkCell(float64(benchmark.PeakDeviceBytes), "bytes", "peak device memory", benchmark)
	}
	return gap("no benchmark or serving peak device memory")
}

// setupCell counts the lifecycle transitions from registration up to the
// recipe's first activation: each is a step someone ran. Re-verifications
// and rollbacks after that are maintenance, not setup.
func setupCell(ctx context.Context, store *overgodb.Store, model artifact.ID, task recipe.Task) Cell {
	activation, found, err := modelrecipe.ActiveRecord(ctx, store, model, task)
	if err != nil {
		return gap(err.Error())
	}
	if !found {
		return gap("the activation is not recorded")
	}
	chain := []recipe.LifecycleEvent{activation.Event}
	seen := map[artifact.ID]bool{activation.Event.ID: true}
	for previous := activation.Event.PreviousEvent; previous != nil; {
		if seen[*previous] {
			return gap("the lifecycle chain repeats an event")
		}
		seen[*previous] = true
		event, found, err := recipe.ReadLifecycleEvent(ctx, store, *previous)
		if err != nil {
			return gap(err.Error())
		}
		if !found {
			return gap("the lifecycle chain names an absent event")
		}
		chain = append(chain, event)
		previous = event.PreviousEvent
	}
	slices.Reverse(chain)
	steps := slices.IndexFunc(chain, func(event recipe.LifecycleEvent) bool { return event.To == recipe.StatusActive }) + 1
	if steps == 0 {
		return gap("the lifecycle chain never reaches active")
	}
	return Cell{Value: float64(steps), Label: "lifecycle transitions to first activation", Source: activation.Event.ID,
		Contract: Contract{Metric: "transitions to first activation", Origin: originLifecycle}}
}
