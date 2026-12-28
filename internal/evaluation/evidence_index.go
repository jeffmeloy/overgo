package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
)

// BenchmarkSummary is the latest committed benchmark claim for one
// weights file: tier, wall, peak, and the headline rates, time to first
// token and load time lifted from the claim's evidence document. Producer
// facts are independent: absent or inconsistent facts stay unknown, and
// neither the claim's publication nor these facts prove source currency.
type BenchmarkSummary struct {
	Tier                  string  `json:"tier"`
	PromptTokensPerSecond float64 `json:"prompt_tokens_per_second_p50,omitzero"`
	DecodeTokensPerSecond float64 `json:"decode_tokens_per_second_p50,omitzero"`
	FirstTokenMS          float64 `json:"ttft_ms_p50,omitzero"`
	LoadMS                float64 `json:"load_ms,omitzero"`
	WallNS                uint64  `json:"wall_ns,omitzero"`
	PeakDeviceBytes       uint64  `json:"peak_device_bytes,omitzero"`
	// DeviceAfterLoadBytes, DeviceTotalBytes and RealizedResidency are the
	// device the benchmark loaded onto, as its evidence document records.
	DeviceAfterLoadBytes uint64      `json:"device_after_load_bytes,omitzero"`
	DeviceTotalBytes     uint64      `json:"device_total_bytes,omitzero"`
	RealizedResidency    string      `json:"realized_residency,omitzero"`
	Record               artifact.ID `json:"record,omitzero"`
	CodeCommit           string      `json:"code_commit,omitzero"`
	Environment          artifact.ID `json:"environment,omitzero"`
	// Comparison binds a known full same-producer benchmark contract; it does
	// not establish source currency or cross-revision performance equivalence.
	Comparison artifact.ID `json:"comparison,omitzero"`
	// Unknown names each fact of the claim the store could not read, and why: its evidence's headline, its
	// comparison. Each such fact stays at its zero, which reads as unknown and never as measured.
	Unknown []string `json:"unknown,omitzero"`
}

// headlineMetrics orders the metric that stands for an evaluation: an
// accuracy when the suite scores one, else the suite's own aggregate.
var headlineMetrics = []string{"accuracy", "prompt-strict", "perplexity", "mean"}

// HeadlineMetric names the metric that stands for an evaluation and its
// value: the first of the ordered headline names the metrics carry, else
// the alphabetically first. ok is false when there are no metrics.
func HeadlineMetric(metrics map[string]float64) (name string, value float64, ok bool) {
	for _, name := range headlineMetrics {
		if value, found := metrics[name]; found {
			return name, value, true
		}
	}
	names := slices.Sorted(maps.Keys(metrics))
	if len(names) == 0 {
		return "", 0, false
	}
	return names[0], metrics[names[0]], true
}

// EvalSummary is one suite's latest committed evaluation for a recipe
// under one acceptance/environment contract. Prompting is only a display label;
// Comparison binds full acceptance: executable plans include environment;
// reconstructed target reports bind exact targets/inputs without asserting
// known execution. Neither identity certifies current source.
type EvalSummary struct {
	Suite     string             `json:"suite"`
	Prompting string             `json:"prompting"`
	Record    artifact.ID        `json:"record,omitzero"`
	Metrics   map[string]float64 `json:"metrics"`
	// Cases is how many cases the metrics rest on, where the record's reader
	// counts them: a held-out verdict's records, a transcription report's
	// utterances. Zero where a suite's descriptor is what counts them.
	Cases uint64 `json:"cases,omitzero"`
	// Units counts independent content families only where the reading bound them.
	Units uint64 `json:"units,omitzero"`
	// Supported says a held-out verdict's gain is one its cases support, and Objective is the objective it judged; both are
	// the trained model's, and zero for everything else.
	Supported bool        `json:"supported,omitzero"`
	Objective artifact.ID `json:"objective,omitzero"`
	// Verification is what the store recorded of the model as the reading ended, where the record says.
	Verification string `json:"verification,omitzero"`
	// Noise is the standard error of the headline metric where the record
	// keeps what it follows from: for a held-out verdict, that of the mean
	// of its records' scores. Zero where it does not.
	Noise float64 `json:"noise,omitzero"`
	// Constant is what an answer that reads no input scores on the headline
	// metric, where the record's reader can tell: for a held-out verdict judged
	// on label accuracy, always answering the commonest label or class. Nil
	// where the metric has no such answer or a suite's descriptor gives it.
	Constant *float64 `json:"constant,omitempty"`
	// Unread is how many of the answers generated under the chat-template
	// protocol named no option the evaluation could read. Each is counted
	// wrong: a model that begins to reason, or says the answer is not among
	// the options, is scored as one that chose badly. Zero where every answer
	// named one, and where answers were scored and not generated.
	Unread uint64 `json:"unread,omitzero"`
	// UnreadCauses sorts the Unread answers by why each named no option (unreadCause): the token budget ended, a
	// thought stayed open, the model declined, or it repeated itself.
	UnreadCauses UnreadCauses `json:"unread_causes,omitzero"`
	// Developed is how many of a generated reading's cases are development evidence of its dataset (developedCases):
	// asked by an exploratory protocol, or to choose the protocol, so the reading is not held out on them.
	Developed   uint64      `json:"developed,omitzero"`
	Comparison  artifact.ID `json:"comparison,omitzero"`
	Environment artifact.ID `json:"environment,omitzero"`
	CodeCommit  string      `json:"code_commit,omitzero"`
	// Directions says which way each metric improves: the scorecard judges
	// a held-out regression by it.
	Directions map[string]runrecord.Direction `json:"-"`
	// ExecutionKnown says the succeeded run, plan and typed environment agree.
	// It does not establish source currency or full measurement comparability.
	ExecutionKnown bool `json:"execution_known"`
	// Reproducible: the run's environment is one the store can reproduce;
	// false for a hosted model scored through the relay.
	Reproducible bool `json:"reproducible"`
	// Carried names the ReplayReceipt of a record that carried an earlier
	// result forward; zero when its run scored every case.
	Carried artifact.ID `json:"carried,omitzero"`
	// ScoredCommit is the code commit of the run that scored the cases the
	// metrics stand on: CodeCommit for a run that scored them all, and for a
	// carried result the commit of the run its chain of carries began at,
	// which CodeCommit, the carrying run's, is not. Empty when a link of the
	// chain cannot be read, which Unknown then says.
	ScoredCommit string `json:"scored_commit,omitzero"`
	// Unknown names each fact of the record the store could not read, and why: its execution, the commit that scored
	// a carried result, its unread or developed answers, how its protocol counted. Each such fact stays at its zero,
	// which reads as unknown and never as measured.
	Unknown []string `json:"unknown,omitzero"`
}

// unknownPrompting renders an absent or inconsistent execution authority. It
// is never an execution policy accepted by a plan.
const unknownPrompting = "unknown"

// evidenceStore is what an index of evaluations reads: a store's records, newest first, and what each names.
type evidenceStore interface {
	artifact.Reader
	overgodb.DocumentReader
}

// evaluationScan is one pass over a store's evaluation records, here naming the environments whose readings it keeps
// (nil keeps every one). Every plan of a suite names the same case profile and scorer, each content-addressed, so a
// scan reads each once and holds what it said: a scorecard gap read spent 44 of its 49 seconds reading and parsing six
// profiles up to five times for each of 2,770 records, 2,120 of them another machine's (SQA-922).
type evaluationScan struct {
	store evidenceStore
	here  func(environment artifact.ID) bool
	held  map[artifact.ID]*authorityFacts
}

func newEvaluationScan(store evidenceStore, here func(environment artifact.ID) bool) *evaluationScan {
	return &evaluationScan{store: store, here: here, held: map[artifact.ID]*authorityFacts{}}
}

// authorityFacts is what a scan holds of one case profile or scorer: why the store holds no such content of its
// contract, which leaves the rest unread, or what a record's execution asks of it, each with why it cannot be told.
type authorityFacts struct {
	stored error
	// Of a case profile: whether a case names structured media (namesMedia), the normalization a speech round trip's
	// texts were written by (namedCounting), and MMLU-Pro's demonstrations, where it is that task's (profileSource).
	media       bool
	mediaErr    error
	counting    []string
	countingErr error
	source      string
	prefix      string
	mmluPro     bool
	mmluProErr  error
	// Of a scorer: whether it names no method (scoredGlued).
	glued    bool
	gluedErr error
}

// authority reads the case profile or scorer id once a scan, as its contract's.
func (scan *evaluationScan) authority(ctx context.Context, id artifact.ID, contract artifact.DocumentContract) *authorityFacts {
	if facts, read := scan.held[id]; read {
		return facts
	}
	facts := &authorityFacts{}
	scan.held[id] = facts
	content, err := storedAuthority(ctx, scan.store, id, contract)
	switch {
	case err != nil:
		facts.stored = err
	case contract == caseProfileContract:
		facts.media, facts.mediaErr = namesMedia(content.Data)
		facts.counting, facts.countingErr = namedCounting(content)
		facts.source, facts.prefix, facts.mmluPro, facts.mmluProErr = profileSource(content)
	default:
		facts.glued, facts.gluedErr = scoredGlued(content)
	}
	return facts
}

// execution reads a record's execution facts through their existing typed owners.
// Unknown authority retains the measurement and any identified replay receipt,
// without inventing a protocol or a reproducible environment, and names each
// fact it could not read and why (EvalSummary.Unknown). generated is the run of a
// generated reading, whose answers the index reads once it keeps the record
// (readAnswers). A record an environment the scan does not keep took is answered
// by its run alone: its environment, with its plan unopened.
func (scan *evaluationScan) execution(ctx context.Context, record runrecord.Evaluation) (summary EvalSummary, generated *runrecord.Run) {
	summary = EvalSummary{Record: record.ID, Prompting: unknownPrompting}
	// unknown names a fact the record's reading could not read, and why, and answers the summary as it stands.
	unknown := func(fact string, err error) (EvalSummary, *runrecord.Run) {
		summary.Unknown = append(summary.Unknown, fact+": "+err.Error())
		return summary, nil
	}
	bound, err := runrecord.RequireRun(ctx, scan.store, record.Run)
	if err != nil {
		return unknown("its execution", err)
	}
	// The environment the run recorded is where it was measured, its execution known or not: a reader that holds one
	// machine's readings alone tells by it whose this is.
	summary.Environment = bound.Environment
	if scan.here != nil && !scan.here(bound.Environment) {
		return summary, nil
	}
	// A receipt that cannot be read stays named: the result is carried, by a run its chain cannot name (ScoredCommit
	// empty), and no execution of it is known.
	receipt, carried, err := carriedReceipt(ctx, scan.store, bound)
	summary.Carried = receipt
	if err != nil {
		return unknown("its execution", err)
	}
	if carried.Valid() {
		if summary.ScoredCommit, err = scoredCommit(ctx, scan.store, carried); err != nil {
			unknown("the commit that scored its carried result", err)
		}
	}
	if bound.Outcome != runrecord.OutcomeSucceeded || bound.Recipe != record.Recipe || len(bound.Inputs) != 1 {
		return summary, nil
	}
	plan, err := loadEvidencePlan(ctx, scan.store, bound.Inputs[0], func(id artifact.ID, contract artifact.DocumentContract) error {
		return scan.authority(ctx, id, contract).stored
	})
	if err != nil {
		return unknown("its execution", err)
	}
	if plan.body.RuntimeRecipe != record.Recipe || plan.body.Dataset != record.Dataset ||
		plan.body.CodeCommit != bound.CodeCommit || plan.body.Environment != bound.Environment {
		return summary, nil
	}
	policy, err := ReadExecutionPolicy(ctx, scan.store, plan.Execution())
	if err != nil {
		return unknown("its execution", err)
	}
	environment, err := runrecord.RequireEnvironment(ctx, scan.store, bound.Environment)
	if err != nil {
		return unknown("its execution", err)
	}
	comparison, err := plan.comparisonIdentity()
	if err != nil {
		return unknown("its execution", err)
	}
	profile := scan.authority(ctx, plan.body.CaseProfile, caseProfileContract)
	if plan.body.Media == nil {
		if profile.mediaErr != nil {
			return unknown("its execution", profile.mediaErr)
		}
		if profile.media {
			return summary, nil
		}
	}
	summary.Suite, summary.Comparison, summary.CodeCommit = profile.source, comparison, bound.CodeCommit
	summary.Prompting, summary.Reproducible, summary.ExecutionKnown = policy.Prompting.Label(), environment.Reproducible(), true
	if profile.countingErr != nil {
		unknown("how its protocol counted", profile.countingErr)
	}
	if len(profile.counting) != 0 {
		summary.Prompting = strings.Join(append([]string{summary.Prompting}, profile.counting...), protocolSeparator)
	}
	if policy.Prompting == PromptingRawCompletion {
		err := profile.mmluProErr
		if err == nil && profile.mmluPro {
			scorer := scan.authority(ctx, plan.body.Scorer, scorerProfileContract)
			if err = scorer.gluedErr; scorer.glued {
				summary.Prompting += protocolSeparator + gluedLetters
			} else if err == nil && profile.prefix == "" {
				summary.Prompting += protocolSeparator + withoutDemonstrations
			}
		}
		if err != nil {
			unknown("how its protocol asked", err)
		}
	}
	if policy.Prompting == PromptingChatTemplate || policy.Prompting == PromptingReasoning {
		return summary, &bound
	}
	return summary, nil
}

// readAnswers counts, from the report of the run that scored a generated reading's cases (scoredReport), the answers
// that named no option, by why (sortUnread), and the cases that are development evidence of its dataset
// (developedCases).
func (summary *EvalSummary) readAnswers(ctx context.Context, store artifact.Reader, bound runrecord.Run, source artifact.ID) error {
	_, report, err := scoredReport(ctx, store, bound)
	if err != nil {
		return err
	}
	answers, err := reportAnswers(report.Data)
	if err != nil {
		return err
	}
	developed, err := developedCases(ctx, store, source, answers)
	if err != nil {
		return err
	}
	summary.UnreadCauses = sortUnread(answers)
	summary.Unread, summary.Developed = summary.UnreadCauses.Total(), developed
	return nil
}

// RequireContent reads the content of id, which a record names and so the store must hold.
func RequireContent(ctx context.Context, reader artifact.Reader, id artifact.ID) (artifact.Content, error) {
	content, found, err := artifact.ReadContent(ctx, reader, id)
	if err != nil {
		return artifact.Content{}, err
	}
	if !found {
		return artifact.Content{}, fmt.Errorf("evaluation: %s is named and absent", id)
	}
	return content, nil
}

// developedCases counts the answered cases that are development evidence of source: held by a part of it published as
// development before they were asked, by an exploratory protocol or to choose a protocol (exposeDevelopment). Zero
// where none is; a part that cannot be read is an error, since a count without it could read low.
func developedCases(ctx context.Context, reader artifact.Reader, source artifact.ID, answers []reportAnswer) (uint64, error) {
	edges, err := reader.Children(ctx, source)
	if err != nil {
		return 0, err
	}
	developed := map[string]bool{}
	for _, edge := range edges {
		if edge.Relation != artifact.RelationDerivedFrom || edge.Child.Kind() != artifact.KindDatasetShard {
			continue
		}
		part, found, err := dataset.LoadMembership(ctx, reader, edge.Child)
		if err != nil {
			return 0, err
		}
		if found && part.Partition == developmentPartition {
			for _, record := range part.Records {
				developed[record.ID] = true
			}
		}
	}
	var count uint64
	for _, answer := range answers {
		if developed[answer.Name] {
			count++
		}
	}
	return count, nil
}

// scoredReport reads the report of the run that scored a run's cases, and that run.
//   - run that carried an earlier result forward => followed to the run that scored it
//   - err <=> a link of that chain or the report cannot be read, or the scoring run has no one output
func scoredReport(ctx context.Context, store artifact.Reader, bound runrecord.Run) (scoring runrecord.Run, report artifact.Content, err error) {
	for {
		_, earlier, err := carriedReceipt(ctx, store, bound)
		if err != nil {
			return runrecord.Run{}, artifact.Content{}, err
		}
		if !earlier.Valid() {
			break
		}
		record, err := runrecord.RequireEvaluation(ctx, store, earlier)
		if err != nil {
			return runrecord.Run{}, artifact.Content{}, err
		}
		if bound, err = runrecord.RequireRun(ctx, store, record.Run); err != nil {
			return runrecord.Run{}, artifact.Content{}, err
		}
	}
	if len(bound.Outputs) != 1 {
		return runrecord.Run{}, artifact.Content{}, fmt.Errorf("evaluation: the run %s that scored the cases has %d outputs, not its one report", bound.ID, len(bound.Outputs))
	}
	content, err := RequireContent(ctx, store, bound.Outputs[0])
	if err != nil {
		return runrecord.Run{}, artifact.Content{}, err
	}
	return bound, content, nil
}

// choiceReportSchemas name the reports each of whose cases selects a candidate against its answer.
var choiceReportSchemas = []string{multipleChoiceReportContract.Schema, groupedChoiceReportContract.Schema, mmluProReportSchema}

// acceptedReportSchemas name the reports each of whose cases says whether its answer was accepted.
var acceptedReportSchemas = []string{
	generatedAnswerReportContract.Schema, functionCallReportContract.Schema, descriptionMatchingReportContract.Schema, structuredGeneratedReportContract.Schema,
	tablePredictionReportContract.Schema, toolReportContract.Schema,
}

func readUnits(ctx context.Context, store artifact.Reader, record runrecord.Evaluation) (dataset.Membership, error) {
	units, found, err := dataset.LoadMembership(ctx, store, record.Units)
	if err != nil || !found || units.Source != record.Dataset || len(units.Records) == 0 {
		return dataset.Membership{}, errors.Join(err, errors.New("evaluation: missing or mismatched evidence membership"))
	}
	return units, nil
}

// CaseMedia reads the independent unit each case asks about. Where a record
// binds no units, read the dataset of the plan the scoring run's report names:
// the case's group where the suite gave one (GeneratedAnswerCase.Group), else
// the picture or clip its prompt names (ParseMediaPrompt), else the case itself. The several questions a suite asks of
// one picture are one piece of evidence of how well it was drawn, so a comparison of two readings counts outputs.
//   - err <=> the record, its run, the report, its plan or the plan's dataset cannot be read, or the dataset names no case.
func CaseMedia(ctx context.Context, store *overgodb.Store, record artifact.ID) (media map[string]string, err error) {
	evaluation, err := runrecord.RequireEvaluation(ctx, store, record)
	if err != nil {
		return nil, err
	}
	bound, err := runrecord.RequireRun(ctx, store, evaluation.Run)
	if err != nil {
		return nil, err
	}
	_, report, err := scoredReport(ctx, store, bound)
	if err != nil {
		return nil, err
	}
	var named struct {
		Plan    artifact.ID `json:"plan"`
		Dataset artifact.ID `json:"dataset"`
	}
	if err := json.Unmarshal(report.Data, &named); err != nil {
		return nil, fmt.Errorf("evaluation: the report of %s: %w", record, err)
	}
	if !named.Plan.Valid() {
		return nil, fmt.Errorf("evaluation: the report of %s names no plan", record)
	}
	content, err := RequireContent(ctx, store, named.Plan)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(content.Data, &named); err != nil {
		return nil, fmt.Errorf("evaluation: the plan %s: %w", named.Plan, err)
	}
	if !named.Dataset.Valid() {
		return nil, fmt.Errorf("evaluation: the plan %s names no dataset", named.Plan)
	}
	if content, err = RequireContent(ctx, store, named.Dataset); err != nil {
		return nil, err
	}
	type item struct {
		Name   string `json:"name"`
		Prompt string `json:"prompt"`
		Group  string `json:"group"`
		Clip   string `json:"clip"`
	}
	var cases []item
	// Reconstruction, tabular and normalized speech datasets keep the
	// shared cut, context or normalization alongside the cases.
	if len(content.Data) > 0 && content.Data[0] == '{' {
		var wrapped struct {
			Cases []item `json:"cases"`
		}
		err = json.Unmarshal(content.Data, &wrapped)
		cases = wrapped.Cases
	} else {
		err = json.Unmarshal(content.Data, &cases)
	}
	if err != nil {
		return nil, fmt.Errorf("evaluation: the dataset %s: %w", named.Dataset, err)
	}
	if len(cases) == 0 {
		return nil, fmt.Errorf("evaluation: the dataset %s names no case", named.Dataset)
	}
	media = make(map[string]string, len(cases))
	if evaluation.Units.Valid() {
		units, err := readUnits(ctx, store, evaluation)
		if err != nil || units.Source != named.Dataset || len(units.Records) != len(cases) {
			return nil, errors.Join(err, errors.New("evaluation: missing or mismatched evidence membership"))
		}
		for _, r := range units.Records {
			media[r.ID] = r.Group
		}
		for _, c := range cases {
			if media[c.Name] == "" {
				return nil, fmt.Errorf("evaluation: case %q has no evidence unit", c.Name)
			}
		}
		return media, nil
	}
	for _, testCase := range cases {
		_, name, _, framed := ParseMediaPrompt(testCase.Prompt)
		switch {
		case testCase.Group != "":
			media[testCase.Name] = testCase.Group
		case testCase.Clip != "":
			media[testCase.Name] = testCase.Clip
		case framed:
			media[testCase.Name] = name
		default:
			media[testCase.Name] = testCase.Name
		}
	}
	return media, nil
}

// evaluatedRun is the run an evaluation record names.
func evaluatedRun(ctx context.Context, store artifact.Reader, record artifact.ID) (runrecord.Run, error) {
	evaluated, err := runrecord.RequireEvaluation(ctx, store, record)
	if err != nil {
		return runrecord.Run{}, err
	}
	return runrecord.RequireRun(ctx, store, evaluated.Run)
}

// DeclaredCases are, in order, the cases a reading declares, media naming what each asks about, once every arm answers
// each of them and no other, an answer being whatever an arm keeps of a case (CaseOutcomes, CaseScores): the one place a
// reading's cases meet its arms' answers. A preset's reading declares its suite's cases (CaseMedia; AdmitPreset,
// ReadPairwise, ReadingRoomOf), a decline of a held-out quality its earlier reading's, and two judges' agreement the
// named judge's suite's (scorecard). A case an arm left unanswered would be read as though it was never asked, as 0 and then 1 of 2
// cases answered alike in both arms admitted a preset (preset-evidence/do), so a reading that declares no case, an
// answer to a case it does not declare and a declared case an arm left unanswered are each refused, the case named.
func DeclaredCases[Answer any](media map[string]string, arms ...map[string]Answer) ([]string, error) {
	if len(media) == 0 {
		return nil, errors.New("evaluation: the reading declares no case, so it has no evidence")
	}
	cases := slices.Sorted(maps.Keys(media))
	for _, answered := range arms {
		for _, name := range slices.Sorted(maps.Keys(answered)) {
			if _, declared := media[name]; !declared {
				return nil, fmt.Errorf("evaluation: case %s asks about no medium the suite names, so its evidence has no unit", name)
			}
		}
		for _, name := range cases {
			if _, held := answered[name]; !held {
				return nil, fmt.Errorf("evaluation: an arm left case %s unanswered, which the reading declares; a reading reads every case it declares", name)
			}
		}
	}
	return cases, nil
}

// CaseOutcomes reads whether each case an evaluation record's share rests on was answered right, by case name, from the report of the run that scored the cases (scoredAnswers).
func CaseOutcomes(ctx context.Context, store *overgodb.Store, record artifact.ID) (outcomes map[string]bool, err error) {
	answers, err := scoredAnswers(ctx, store, record)
	if err != nil {
		return nil, err
	}
	outcomes = make(map[string]bool, len(answers))
	for name, answer := range answers {
		outcomes[name] = answer.right
	}
	return outcomes, nil
}

// CaseScores reads how well each case an evaluation record's share rests on was answered, by case name, from the report
// of the run that scored the cases (scoredAnswers): the probability the answer gave the right choice where the report
// keeps one, as a judge's answer to a question of choices does, else 1 for a case answered right and 0 for one answered
// wrong. Two answerers' scores of the same cases rank them as each sees them, a probability more finely than a right.
func CaseScores(ctx context.Context, store *overgodb.Store, record artifact.ID) (scores map[string]float64, err error) {
	answers, err := scoredAnswers(ctx, store, record)
	if err != nil {
		return nil, err
	}
	scores = make(map[string]float64, len(answers))
	for name, answer := range answers {
		switch {
		case answer.probability != nil:
			scores[name] = *answer.probability
		case answer.right:
			scores[name] = 1
		default:
			scores[name] = 0
		}
	}
	return scores, nil
}

// scoredAnswer is one case's answer as the report that scored it keeps it: whether it was right, and the probability it
// gave the right choice where the report keeps one.
type scoredAnswer struct {
	right       bool
	probability *float64
}

// scoredAnswers reads each case an evaluation record's share rests on, by case name, from the report of the run that scored the cases.
//   - run that carried an earlier result forward => followed to the run that scored it (scoredReport)
//   - choice report => right <=> the selected candidate is the answer, a tie counted by the tie break of the scoring plan's scorer (choiceCorrect)
//   - report that accepts or refuses each answer => right <=> accepted, with the probability of the right choice a generated answer of choices keeps
//   - instruction-rules report => right <=> every instruction of the prompt held strictly, the case prompt-strict counts
//   - err <=> the record, a run, the report or a tie's scorer cannot be read, or the report is of another kind or names no case.
func scoredAnswers(ctx context.Context, store *overgodb.Store, record artifact.ID) (scored map[string]scoredAnswer, err error) {
	bound, err := evaluatedRun(ctx, store, record)
	if err != nil {
		return nil, err
	}
	return scoredRunAnswers(ctx, store, record, bound, artifact.ID{})
}

// A cross-model reading additionally requires the report to name the
// scoring run's own plan and the dataset both models were asked.
func scoredRunAnswers(ctx context.Context, store *overgodb.Store, record artifact.ID, bound runrecord.Run, dataset artifact.ID) (map[string]scoredAnswer, error) {
	scoring, report, err := scoredReport(ctx, store, bound)
	if err != nil {
		return nil, err
	}
	choice := slices.Contains(choiceReportSchemas, report.Descriptor.Schema)
	instructions := report.Descriptor.Schema == instructionRulesReportContract.Schema
	if !choice && !instructions && !slices.Contains(acceptedReportSchemas, report.Descriptor.Schema) {
		return nil, fmt.Errorf("evaluation: the report of %s is a %s, which says of no case whether it was answered right", record, report.Descriptor.Schema)
	}
	type answered struct {
		choiceObservation
		Accepted    bool     `json:"accepted"`
		Strict      []bool   `json:"strict"`
		Probability *float64 `json:"probability"`
	}
	var answers struct {
		Plan         artifact.ID `json:"plan"`
		Dataset      artifact.ID `json:"dataset"`
		Observations []answered  `json:"observations"`
	}
	if err := json.Unmarshal(report.Data, &answers); err != nil {
		return nil, fmt.Errorf("evaluation: the report of %s: %w", record, err)
	}
	if dataset.Valid() && (answers.Dataset != dataset || len(scoring.Inputs) != 1 || answers.Plan != scoring.Inputs[0]) {
		return nil, fmt.Errorf("evaluation: the report of %s names another plan or dataset", record)
	}
	if len(answers.Observations) == 0 {
		return nil, fmt.Errorf("evaluation: the report of %s names no case", record)
	}
	var tieBreak string
	if choice && slices.ContainsFunc(answers.Observations, func(answer answered) bool { return answer.Tied }) {
		if tieBreak, err = scoredTieBreak(ctx, store, scoring); err != nil {
			return nil, err
		}
	}
	scored := make(map[string]scoredAnswer, len(answers.Observations))
	for _, answer := range answers.Observations {
		if _, duplicate := scored[answer.Name]; dataset.Valid() && duplicate {
			return nil, fmt.Errorf("evaluation: the report of %s repeats case %q", record, answer.Name)
		}
		switch {
		case choice:
			scored[answer.Name] = scoredAnswer{right: choiceCorrect(answer.choiceObservation, tieBreak)}
		case instructions:
			scored[answer.Name] = scoredAnswer{right: allTrue(answer.Strict)}
		default:
			scored[answer.Name] = scoredAnswer{right: answer.Accepted, probability: answer.Probability}
		}
	}
	return scored, nil
}

// scoredTieBreak reads the tie break the scorer of a run's plan names, which says whether a tie that selected the answer is right.
func scoredTieBreak(ctx context.Context, store *overgodb.Store, scoring runrecord.Run) (string, error) {
	if len(scoring.Inputs) != 1 {
		return "", fmt.Errorf("evaluation: the run %s that scored the cases binds %d inputs, not its one plan", scoring.ID, len(scoring.Inputs))
	}
	plan, err := LoadEvidencePlan(ctx, store, scoring.Inputs[0])
	if err != nil {
		return "", err
	}
	scorer, err := RequireContent(ctx, store, plan.body.Scorer)
	if err != nil {
		return "", err
	}
	var named struct {
		TieBreak string `json:"tie_break"`
	}
	if err := json.Unmarshal(scorer.Data, &named); err != nil {
		return "", fmt.Errorf("evaluation: the scorer %s: %w", plan.body.Scorer, err)
	}
	return named.TieBreak, nil
}

// carriedReceipt names the replay receipt a run reports and the record that
// receipt carried forward; both are zero for a run that scored its own cases.
// err is why a run reports a receipt it cannot read, which is no run that
// scored its own: the receipt it reports is still named.
func carriedReceipt(ctx context.Context, store artifact.Reader, bound runrecord.Run) (receipt, carried artifact.ID, err error) {
	if len(bound.Outputs) != 1 {
		return artifact.ID{}, artifact.ID{}, nil
	}
	descriptor, found, err := store.Artifact(ctx, bound.Outputs[0])
	if err != nil {
		return artifact.ID{}, artifact.ID{}, err
	}
	if !found || descriptor.Schema != replayReceiptContract.Schema {
		return artifact.ID{}, artifact.ID{}, nil
	}
	named, err := RequireReplayReceipt(ctx, store, descriptor.ID)
	if err != nil {
		return descriptor.ID, artifact.ID{}, err
	}
	if !named.Carried.Valid() {
		return artifact.ID{}, artifact.ID{}, nil
	}
	return descriptor.ID, named.Carried, nil
}

// scoredCommit is the code commit of the run that scored the cases a carried
// record's result stands on: its chain of carries followed to the first record
// whose run carried nothing, or why a link cannot be read, a run that reports a
// receipt it cannot read being one. Each record's identity holds the one it
// carried, so a chain cannot loop.
func scoredCommit(ctx context.Context, store artifact.Reader, carried artifact.ID) (string, error) {
	for carried.Valid() {
		bound, err := evaluatedRun(ctx, store, carried)
		if err != nil {
			return "", err
		}
		_, earlier, err := carriedReceipt(ctx, store, bound)
		if err != nil {
			return "", err
		}
		if !earlier.Valid() {
			return bound.CodeCommit, nil
		}
		carried = earlier
	}
	return "", nil
}

// EvidenceIndex joins the store's committed evidence back onto models:
// benchmark and long-form claims keyed by the registered weights location
// (the claim identifies the weights digest, catalogs identify manifests,
// and the on-disk file is the identity both register), evaluations keyed
// by recipe. Every consumer -- the workbench catalog, the training
// bracket -- reads the same committed records.
type EvidenceIndex struct {
	BenchmarksByLocation map[string]BenchmarkSummary
	GuardsByLocation     map[string]GuardSummary
	EvaluationsByRecipe  map[artifact.ID][]EvalSummary
	// Unread names each record the index could not read, and why, so a reader that leaves one out says so: a
	// verification whose model's locations or a guard whose evidence did not read, and a listing the store refused.
	Unread []string
}

// GuardSummary is a model's latest long-form record, lifted tolerantly from
// its result document: whether it passed its floors, and the commit and
// inference surface it measured, which a later code change can expire.
type GuardSummary struct {
	Record  artifact.ID `json:"-"`
	Commit  string      `json:"commit"`
	Surface string      `json:"surface"`
	Verdict struct {
		Passed bool `json:"passed"`
	} `json:"verdict"`
	// Rungs are the prompt lengths the run climbed, each with the device
	// peak since the model opened, on the device total it ran on.
	Rungs []struct {
		Measure struct {
			PromptTokens int `json:"prompt_tokens"`
			Memory       struct {
				PeakBytes uint64 `json:"peakBytes"`
			} `json:"memory"`
		} `json:"measure"`
	} `json:"rungs"`
	Device deviceMemory `json:"device"`
}

// claimEvidence reads a claim's first evidence document: none for a claim that names none, and why where the one it
// names cannot be read.
func claimEvidence(ctx context.Context, store *overgodb.Store, claim runrecord.CapabilityClaim) ([]byte, error) {
	if len(claim.Evidence) == 0 {
		return nil, nil
	}
	content, err := RequireContent(ctx, store, claim.Evidence[0])
	if err != nil {
		return nil, err
	}
	return content.Data, nil
}

// benchmarkEvidenceHeadline tolerantly lifts the headline metric out of
// a committed benchmark evidence document (the benchmark CLI's result
// JSON); an absent or differently shaped document leaves the claim's
// own fields standing.
type benchmarkEvidenceHeadline struct {
	CodeCommit    string                `json:"code_commit"`
	EnvironmentID artifact.ID           `json:"environment_id"`
	Environment   runrecord.Environment `json:"environment"`
	LoadMS        float64               `json:"load_ms"`
	Summary       struct {
		PromptTokensPerSecondP50 float64 `json:"prompt_tokens_per_second_p50"`
		DecodeTokensPerSecondP50 float64 `json:"decode_tokens_per_second_p50"`
		FirstTokenMSP50          float64 `json:"ttft_ms_p50"`
	} `json:"summary"`
	DeviceAfterLoadBytes uint64       `json:"device_after_load_bytes"`
	RealizedResidency    string       `json:"realized_residency"`
	Device               deviceMemory `json:"device"`
}

// deviceMemory is the device total a run measured on.
type deviceMemory struct {
	TotalMemoryBytes uint64 `json:"totalMemoryBytes"`
}

// benchmarkEvidenceContract decodes execution facts independently of the
// headline. Unknown or malformed optional facts cannot erase measured values.
type benchmarkEvidenceContract struct {
	CachePrompt          bool                     `json:"cache_prompt"`
	BatchSequences       int                      `json:"batch_sequences"`
	Speculative          bool                     `json:"speculative"`
	ContextShift         bool                     `json:"context_shift"`
	Temperature          float64                  `json:"temperature"`
	TopK                 int                      `json:"top_k"`
	DeviceTopK           bool                     `json:"device_top_k"`
	ModelID              artifact.ID              `json:"model_id"`
	RecipeID             artifact.ID              `json:"recipe_id"`
	TokenizerContainer   artifact.ID              `json:"tokenizer_container"`
	ModuleDigest         string                   `json:"module_digest"`
	OptionsDigest        string                   `json:"options_digest"`
	AdapterIDs           []artifact.ID            `json:"adapter_ids"`
	TokensPerSequence    int                      `json:"tokens_per_sequence"`
	RequestedRuns        int                      `json:"requested_runs"`
	RequestedWarmup      int                      `json:"requested_warmup"`
	PromptSuite          []string                 `json:"prompt_suite"`
	WorkloadDigest       string                   `json:"workload_digest"`
	Residency            recipe.ResidencyPolicy   `json:"residency"`
	RealizedResidency    recipe.RealizedResidency `json:"realized_residency"`
	SamplingProtocol     string                   `json:"sampling_protocol"`
	SamplerOrder         json.RawMessage          `json:"sampler_order"`
	EndOfSequenceIgnored *bool                    `json:"end_of_sequence_ignored"`
}

// benchmarkComparison is the comparison identity a benchmark's evidence binds (benchmarkrecord.BenchmarkIdentity): none
// where the evidence states too little to bind one or states other bytes than it digests, and why where it does not
// decode.
func benchmarkComparison(data []byte, model artifact.ID, summary BenchmarkSummary) (artifact.ID, error) {
	var headline benchmarkEvidenceContract
	if err := json.Unmarshal(data, &headline); err != nil {
		return artifact.ID{}, fmt.Errorf("its evidence's execution facts: %w", err)
	}
	if headline.ModelID != model || summary.CodeCommit == "" || !summary.Environment.Valid() ||
		!headline.Residency.Valid() || headline.SamplingProtocol == "" || headline.EndOfSequenceIgnored == nil || len(headline.SamplerOrder) == 0 {
		return artifact.ID{}, nil
	}
	var order []sampling.SamplerStage
	if err := json.Unmarshal(headline.SamplerOrder, &order); err != nil {
		return artifact.ID{}, fmt.Errorf("its evidence's sampler order: %w", err)
	}
	if len(order) == 0 {
		order = nil
	}
	configuration := benchmarkrecord.BenchmarkConfiguration{Tokens: headline.TokensPerSequence, Runs: headline.RequestedRuns,
		Warmup: headline.RequestedWarmup, CachePrompt: headline.CachePrompt, BatchSequences: headline.BatchSequences,
		Speculative: headline.Speculative, ContextShift: headline.ContextShift, Temperature: headline.Temperature,
		TopK: headline.TopK, DeviceTopK: headline.DeviceTopK, Adapters: headline.AdapterIDs}
	options, err := configuration.Digest()
	if err != nil {
		return artifact.ID{}, fmt.Errorf("its configuration's digest: %w", err)
	}
	if options != headline.OptionsDigest {
		return artifact.ID{}, nil
	}
	workload, err := artifact.JSONID(artifact.KindEvidence, headline.PromptSuite)
	if err != nil {
		return artifact.ID{}, fmt.Errorf("its workload's digest: %w", err)
	}
	if workload.DigestHex() != headline.WorkloadDigest {
		return artifact.ID{}, nil
	}
	prompts := make([]string, len(headline.PromptSuite))
	for index, prompt := range headline.PromptSuite {
		if prompt == "" {
			return artifact.ID{}, nil
		}
		id, err := artifact.IdentifyBytes(artifact.KindEvidence, []byte(prompt))
		if err != nil {
			return artifact.ID{}, fmt.Errorf("its prompt %d's digest: %w", index, err)
		}
		prompts[index] = id.DigestHex()
	}
	protocol, err := artifact.JSONID(artifact.KindProfile, struct {
		Residency        recipe.ResidencyPolicy  `json:"residency"`
		Sampling         string                  `json:"sampling"`
		Order            []sampling.SamplerStage `json:"order"`
		ContinueAfterEOG bool                    `json:"continue_after_eog"`
	}{headline.Residency, headline.SamplingProtocol, order, *headline.EndOfSequenceIgnored})
	if err != nil {
		return artifact.ID{}, fmt.Errorf("its protocol's identity: %w", err)
	}
	identity := benchmarkrecord.BenchmarkIdentity{Model: model, Recipe: headline.RecipeID,
		TokenizerContainer: headline.TokenizerContainer, Environment: summary.Environment,
		CodeCommit: summary.CodeCommit, ModuleDigest: headline.ModuleDigest, WorkloadDigest: headline.WorkloadDigest,
		PromptDigests: prompts, RealizedResidency: headline.RealizedResidency}
	comparison, err := identity.Comparison(configuration, protocol)
	if err != nil {
		return artifact.ID{}, fmt.Errorf("its comparison identity: %w", err)
	}
	return comparison, nil
}

// LatestEvidence scans newest-first and keeps the first summary per
// key, so each entry reports its latest committed evidence. suiteNames
// maps evaluation dataset identities to display names; evaluations
// against unnamed datasets are skipped.
func LatestEvidence(
	ctx context.Context,
	store *overgodb.Store,
	suiteNames map[artifact.ID]string,
	limit int,
	here func(environment artifact.ID) bool,
) EvidenceIndex {
	index := EvidenceIndex{
		BenchmarksByLocation: map[string]BenchmarkSummary{},
		GuardsByLocation:     map[string]GuardSummary{},
		EvaluationsByRecipe:  map[artifact.ID][]EvalSummary{},
	}
	if store == nil {
		return index
	}
	// unread names a record the index leaves out, and why.
	unread := func(format string, arguments ...any) {
		index.Unread = append(index.Unread, fmt.Sprintf(format, arguments...))
	}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ModelVerificationMediaType, Schema: runrecord.ModelVerificationSchema,
		}},
		Order: overgodb.DocumentNewestFirst, MaxResults: limit,
	}, runrecord.ParseModelVerification, func(_ overgodb.DocumentView, record runrecord.ModelVerification) error {
		locations, err := modelLocations(ctx, store, record.Model)
		if err != nil {
			unread("verification %s: its model's locations: %v", record.ID, err)
			return nil
		}
		if len(locations) == 0 {
			return nil
		}
		// keep indexes a record's first claim of a kind under each weights
		// file the model registers, or, for a model served from its own files
		// and so registering none, under its directory, unless a newer record
		// holds the location.
		served := artifact.LocationFile
		if !slices.ContainsFunc(locations, func(location artifact.Location) bool { return location.Kind == artifact.LocationFile }) {
			served = artifact.LocationDirectory
		}
		keep := func(add func(string)) {
			for _, location := range locations {
				if location.Kind == served {
					add(location.Value)
				}
			}
		}
		benchmarked, guarded := false, false
		for _, claim := range record.Claims {
			switch {
			case claim.Capability == "benchmark" && !benchmarked:
				benchmarked = true
				summary := BenchmarkSummary{
					Tier: string(claim.Tier), WallNS: claim.WallNS, PeakDeviceBytes: claim.PeakDeviceBytes,
					Record: record.ID,
				}
				document, err := claimEvidence(ctx, store, claim)
				if err != nil {
					summary.Unknown = append(summary.Unknown, "its evidence: "+err.Error())
				}
				var headline benchmarkEvidenceHeadline
				var headlineErr error
				if len(document) != 0 {
					headlineErr = json.Unmarshal(document, &headline)
				}
				if headlineErr != nil {
					summary.Unknown = append(summary.Unknown, "its evidence's headline: "+headlineErr.Error())
				}
				if len(document) != 0 && headlineErr == nil {
					summary.PromptTokensPerSecond = headline.Summary.PromptTokensPerSecondP50
					summary.DecodeTokensPerSecond = headline.Summary.DecodeTokensPerSecondP50
					summary.DeviceAfterLoadBytes, summary.DeviceTotalBytes = headline.DeviceAfterLoadBytes, headline.Device.TotalMemoryBytes
					summary.RealizedResidency = headline.RealizedResidency
					summary.FirstTokenMS, summary.LoadMS = headline.Summary.FirstTokenMSP50, headline.LoadMS
					if headline.CodeCommit == claim.Commit {
						summary.CodeCommit = headline.CodeCommit
					}
					headline.Environment.ID = headline.EnvironmentID
					if err := headline.Environment.ValidateIdentity(); err != nil {
						summary.Unknown = append(summary.Unknown, "its environment: "+err.Error())
					} else {
						summary.Environment = headline.EnvironmentID
					}
					if summary.Comparison, err = benchmarkComparison(document, record.Model, summary); err != nil {
						summary.Unknown = append(summary.Unknown, "its comparison: "+err.Error())
					}
				}
				// A reading whose environment here leaves out is passed before the newest is kept, so another machine's
				// newer claim cannot hide this machine's (SQA-708).
				if here != nil && !here(summary.Environment) {
					break
				}
				keep(func(location string) {
					if _, seen := index.BenchmarksByLocation[location]; !seen {
						index.BenchmarksByLocation[location] = summary
					}
				})
			case claim.Capability == "long-form" && !guarded:
				guarded = true
				summary := GuardSummary{Record: record.ID}
				// A record whose evidence cannot be read states no guard, passed or failed, and the index says so.
				document, err := claimEvidence(ctx, store, claim)
				if err == nil {
					err = json.Unmarshal(document, &summary)
				}
				if err != nil {
					unread("verification %s: its long-form evidence: %v", record.ID, err)
					break
				}
				keep(func(location string) {
					if _, seen := index.GuardsByLocation[location]; !seen {
						index.GuardsByLocation[location] = summary
					}
				})
			}
		}
		return nil
	})
	if err != nil {
		unread("the model verifications: %v", err)
	}
	if index.EvaluationsByRecipe, err = indexEvaluations(ctx, store, suiteNames, limit, here); err != nil {
		unread("the evaluations: %v", err)
	}
	return index
}

func visitEvaluations(ctx context.Context, store evidenceStore, limit int, visit func(runrecord.Evaluation) error) error {
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvaluation, MediaType: runrecord.EvaluationMediaType, Schema: runrecord.EvaluationSchema,
		}},
		Order: overgodb.DocumentNewestFirst, MaxResults: limit,
	}, runrecord.ParseEvaluation, func(_ overgodb.DocumentView, record runrecord.Evaluation) error {
		// A record whose every metric is neutral accounts for something other than how well the model answers, as what
		// changes of its activations did (ResponseAttributionKind), and is no reading of it.
		if !slices.ContainsFunc(record.Metrics, func(metric runrecord.Metric) bool { return metric.Direction != runrecord.DirectionNeutral }) {
			return nil
		}
		return visit(record)
	})
	return err
}

// indexEvaluations is, by recipe, the newest evaluation of each comparison the suites named were read under, of the
// readings here keeps (LatestEvidence), and what was read before a read of the records failed.
func indexEvaluations(
	ctx context.Context,
	store evidenceStore,
	suiteNames map[artifact.ID]string,
	limit int,
	here func(environment artifact.ID) bool,
) (map[artifact.ID][]EvalSummary, error) {
	byRecipe := map[artifact.ID][]EvalSummary{}
	scan := newEvaluationScan(store, here)
	seenSuite := map[artifact.ID]map[artifact.ID]bool{}
	err := visitEvaluations(ctx, store, limit, func(record runrecord.Evaluation) error {
		suite, named := suiteNames[record.Dataset]
		if !named {
			return nil
		}
		summary, generated := scan.execution(ctx, record)
		if here != nil && !here(summary.Environment) {
			return nil
		}
		if seenSuite[record.Recipe] == nil {
			seenSuite[record.Recipe] = map[artifact.ID]bool{}
		}
		key := summary.Comparison
		if !summary.ExecutionKnown || !key.Valid() {
			// Unknowns cannot prove equivalence to another record.
			key = record.ID
		}
		if seenSuite[record.Recipe][key] {
			return nil
		}
		seenSuite[record.Recipe][key] = true
		// The report of the run that scored the cases says which generated answers named no option and which cases were
		// asked; a report that cannot be read counts none, saying so (Unknown), and stands in no reading's way. Only a
		// record the index keeps is asked: a superseded one's answers are read by no one.
		if generated != nil {
			if err := summary.readAnswers(ctx, store, *generated, record.Dataset); err != nil {
				summary.Unknown = append(summary.Unknown, "its unread and developed answers: "+err.Error())
			}
		}
		if record.Units.Valid() {
			if units, err := readUnits(ctx, store, record); err != nil {
				summary.Unknown = append(summary.Unknown, err.Error())
			} else {
				summary.Units = independentUnits(units)
				if units.Partition == dataset.SliceViewDevelopment {
					summary.Developed = uint64(len(units.Records))
				}
			}
		}
		metrics := make(map[string]float64, len(record.Metrics))
		directions := make(map[string]runrecord.Direction, len(record.Metrics))
		for _, metric := range record.Metrics {
			metrics[metric.Name], directions[metric.Name] = metric.Value, metric.Direction
		}
		summary.Suite, summary.Metrics, summary.Directions, summary.Verification = suite, metrics, directions, record.Verification
		byRecipe[record.Recipe] = append(byRecipe[record.Recipe], summary)
		return nil
	})
	return byRecipe, err
}

// modelLocations is where a model's weights are registered: on the model
// itself, or, for a model whose manifest has parts and no file of its own,
// on its parts, as a split GGUF registers each shard and the catalog serves
// it from the first (discovery's presence).
func modelLocations(ctx context.Context, store *overgodb.Store, model artifact.ID) ([]artifact.Location, error) {
	locations, err := store.Locations(ctx, model)
	if err != nil || slices.ContainsFunc(locations, func(location artifact.Location) bool { return location.Kind == artifact.LocationFile }) {
		return locations, err
	}
	manifest, found, err := store.Manifest(ctx, model)
	if err != nil || !found {
		return locations, err
	}
	for _, component := range manifest.Components {
		parts, err := store.Locations(ctx, component.Artifact)
		if err != nil {
			return nil, err
		}
		locations = append(locations, parts...)
	}
	return locations, nil
}

// ListingAuthorities admit suite compilation for descriptor reads
// alone -- listing what would run, or naming a suite's dataset.
// Running a suite binds the real model, recipe, and environment.
func ListingAuthorities() ExactAuthorities {
	id := func(kind artifact.Kind, name string) artifact.ID {
		value, err := artifact.JSONID(kind, name)
		if err != nil {
			panic(err)
		}
		return value
	}
	environment, err := runrecord.NewEnvironment(runrecord.Environment{
		Host: "evaluation-listing", OS: "listing", Arch: "listing",
		Device: "listing", Backend: "listing", Driver: "listing",
	})
	if err != nil {
		panic(err)
	}
	return ExactAuthorities{
		ModelDefinition: id(artifact.KindModelDefinition, "evaluation/listing"),
		RuntimeRecipe:   id(artifact.KindRecipe, "evaluation/listing"),
		CodeCommit:      "0123456789abcdef0123456789abcdef01234567",
		Environment:     environment,
		Execution:       ExecutionPolicy{Lifecycle: LifecycleResident},
	}
}

// DerivedSuiteCatalog compiles the store's benchmark catalog once, without
// binding a model, and returns its suites' source names keyed by dataset
// identity and their descriptors keyed by source name: a report reads which
// records ran which suite, and each suite's kind and case count. A store that holds no benchmark catalog
// (ErrNoBenchmarkCatalog) derives none, and one whose catalog cannot be compiled is an error.
func DerivedSuiteCatalog(ctx context.Context, store *overgodb.Store, authorities ExactAuthorities) (map[artifact.ID]string, map[string]SuiteDescriptor, error) {
	names, descriptors := map[artifact.ID]string{}, map[string]SuiteDescriptor{}
	suites, _, err := DeriveStoreSuites(ctx, store, authorities)
	if errors.Is(err, ErrNoBenchmarkCatalog) {
		return names, descriptors, nil
	}
	if err != nil {
		return nil, nil, err
	}
	for _, suite := range suites {
		descriptor := suite.Descriptor()
		descriptors[descriptor.Source] = descriptor
		if descriptor.Dataset.Valid() {
			names[descriptor.Dataset] = descriptor.Source
		}
	}
	return names, descriptors, nil
}
