package evaluation

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/runrecord"
	"overgo/internal/tokenizer"
)

const (
	// ResponseAttributionKind names the suite whose cases say which activations of a text model its answer rests on.
	ResponseAttributionKind         = "response-attribution"
	responseAttributionMediaType    = "application/vnd.overgo.response-attribution-dataset+json"
	responseAttributionSchema       = "overgo/response-attribution-dataset/v1"
	responseAttributionSplitMedia   = "application/vnd.overgo.response-attribution-split+json"
	responseAttributionSplitSchema  = "overgo/response-attribution-split/v1"
	responseAttributionReportMedia  = "application/vnd.overgo.response-attribution-report+json"
	responseAttributionReportSchema = "overgo/response-attribution-report/v1"
)

// The token scopes an activation change is tested at.
const (
	// AttributionAtFact is the tokens at which a case's prompt and its edited prompt differ.
	AttributionAtFact = "fact"
	// AttributionAtAnswer is the token the answer's last token is read from.
	AttributionAtAnswer = "answer"
)

// What a tested activation change did to the answers.
const (
	// AttributionHelped is a change that brought the right answer back beyond chance and cost no protected case.
	AttributionHelped = "helped"
	// AttributionHarmed is a change that lost right answers beyond chance, the cases' or their protected controls'.
	AttributionHarmed = "harmed"
	// AttributionUnresolved is a change neither is shown of.
	AttributionUnresolved = "unresolved"
)

var (
	responseAttributionDatasetContract = artifact.DocumentContract{
		Kind: artifact.KindDataset, MediaType: responseAttributionMediaType, Schema: responseAttributionSchema,
	}
	responseAttributionSplitContract = artifact.DocumentContract{
		Kind: artifact.KindDatasetShard, MediaType: responseAttributionSplitMedia, Schema: responseAttributionSplitSchema,
	}
	responseAttributionReportContract = artifact.DocumentContract{
		Kind: artifact.KindEvaluation, MediaType: responseAttributionReportMedia, Schema: responseAttributionReportSchema,
	}
)

// layerProber is what a text model offers a suite that changes its activations: the tokens it reads a prompt and its
// answers as, and the logits after a sequence one layer's input of which was changed, in a copy, for that run alone.
type layerProber interface {
	ContinuationTokens(prompt string, candidates []string, parseSpecial bool) ([]tokenizer.TokenID, [][]tokenizer.TokenID, error)
	ProbeLayerLogits(ctx context.Context, ids []tokenizer.TokenID, layer, last int, edit func([]float32) error) ([]float32, error)
}

// ResponseAttributionCase asks one question of three prompts that differ in one fact each. Prompt holds the fact the
// question asks for, whose answer is Answer; Edited changes that fact alone, so its answer is EditedAnswer; Control
// changes another fact alone and keeps the answer. Group is the family the case is of.
type ResponseAttributionCase struct {
	Name         string `json:"name"`
	Group        string `json:"group"`
	Prompt       string `json:"prompt"`
	Answer       string `json:"answer"`
	Edited       string `json:"edited"`
	EditedAnswer string `json:"edited_answer"`
	Control      string `json:"control"`
}

// ResponseAttributionSuite is a set of cases and the layers whose input is changed.
type ResponseAttributionSuite struct {
	Kind   string                    `json:"kind"`
	Schema string                    `json:"schema"`
	Source string                    `json:"source"`
	Layers []int                     `json:"layers"`
	Cases  []ResponseAttributionCase `json:"cases"`
}

type responseAttributionPlan struct {
	identity artifact.ID
	dataset  artifact.ID
	split    artifact.ID
	suite    ResponseAttributionSuite
}

// attributedCase is how far a case's right answer led the edited one, as the difference of their logits, before a change
// and after it: in the edited prompt, whose answer is wrong until the change brings the fact back, and in the protected
// prompt, whose answer is right until the change disturbs it.
type attributedCase struct {
	Name            string  `json:"name"`
	Before          float32 `json:"before"`
	After           float32 `json:"after"`
	ProtectedBefore float32 `json:"protected_before"`
	ProtectedAfter  float32 `json:"protected_after"`
}

// AttributedChange is what one tested change, the input of a layer at a token scope, did over the cases: the answers it
// made right (Wins) and wrong (Losses), the protected answers it made wrong, and the grouped tails of a gain and of a
// protected gain, each family's cases flipped together. Each change is read alone: no tail is corrected for how many
// changes were tested.
type AttributedChange struct {
	Layer           int              `json:"layer"`
	Scope           string           `json:"scope"`
	Outcome         string           `json:"outcome"`
	Wins            uint64           `json:"wins"`
	Losses          uint64           `json:"losses"`
	ProtectedLosses uint64           `json:"protected_losses"`
	Families        int              `json:"families"`
	Tail            float64          `json:"tail"`
	Cases           []attributedCase `json:"cases"`
}

// ResponseAttributionReport is the account of every change tested.
type ResponseAttributionReport struct {
	ID      artifact.ID        `json:"-"`
	Version uint16             `json:"version"`
	Plan    artifact.ID        `json:"plan"`
	Dataset artifact.ID        `json:"dataset"`
	Changes []AttributedChange `json:"changes"`
}

// compileResponseAttribution validates and identifies the suite.
func compileResponseAttribution(suite ResponseAttributionSuite) (responseAttributionPlan, error) {
	if suite.Kind != ResponseAttributionKind || strings.TrimSpace(suite.Schema) == "" || strings.TrimSpace(suite.Source) == "" ||
		len(suite.Cases) == 0 || len(suite.Layers) == 0 || suite.Layers[0] <= 0 || !slices.IsSorted(suite.Layers) || len(slices.Compact(slices.Clone(suite.Layers))) != len(suite.Layers) {
		return responseAttributionPlan{}, errors.New("evaluation: invalid response-attribution suite: it names its source, its cases and each layer after the first once, in order")
	}
	names := make(map[string]struct{}, len(suite.Cases))
	for _, testCase := range suite.Cases {
		for _, text := range []string{testCase.Name, testCase.Group, testCase.Prompt, testCase.Answer, testCase.Edited, testCase.EditedAnswer, testCase.Control} {
			if strings.TrimSpace(text) == "" {
				return responseAttributionPlan{}, fmt.Errorf("evaluation: response-attribution case %q leaves a prompt, an answer or its family out", testCase.Name)
			}
		}
		if testCase.Answer == testCase.EditedAnswer || testCase.Prompt == testCase.Edited || testCase.Prompt == testCase.Control {
			return responseAttributionPlan{}, fmt.Errorf("evaluation: response-attribution case %q changes nothing between two of its prompts", testCase.Name)
		}
		if _, duplicate := names[testCase.Name]; duplicate {
			return responseAttributionPlan{}, fmt.Errorf("evaluation: response-attribution case %q is asked twice", testCase.Name)
		}
		names[testCase.Name] = struct{}{}
	}
	identity, dataset, split, err := suiteIdentities(suite, suite.Cases)
	if err != nil {
		return responseAttributionPlan{}, err
	}
	return responseAttributionPlan{identity: identity, dataset: dataset, split: split, suite: suite}, nil
}

func bindResponseAttribution(compiled responseAttributionPlan, authorities ExactAuthorities) (Plan, error) {
	return bindKindPlan(compiled.dataset, compiled.split, compiled.identity, compiled.suite, ResponseAttributionKind, authorities)
}

// matchedPrefixes is a case as the model reads it: its three prompts, each with the answer up to its last token, as
// sequences of one length, the tokens at which the edited prompt differs, and the last tokens of the right and the
// edited answer, which the same prefix leads to.
type matchedPrefixes struct {
	prompt, edited, control []tokenizer.TokenID
	fact                    []int
	right, wrong            tokenizer.TokenID
}

// matchPrefixes reads testCase's prompts as the model does, each shaped first, and refuses a case whose activations
// cannot be set beside each other token for token: prompts of other lengths, answers that part before their last token,
// an edit or a control that changes no token, and a control that changes a token the edit changes.
func matchPrefixes(prober layerProber, testCase ResponseAttributionCase, shape func(string) (string, error), parseSpecial bool) (matchedPrefixes, error) {
	var matched matchedPrefixes
	refuse := func(why string) (matchedPrefixes, error) {
		return matchedPrefixes{}, fmt.Errorf("evaluation: response-attribution case %q %s", testCase.Name, why)
	}
	differing := func(left, right []tokenizer.TokenID) (at []int) {
		for index := range left {
			if left[index] != right[index] {
				at = append(at, index)
			}
		}
		return at
	}
	sequences := make([][]tokenizer.TokenID, 0, 3)
	for _, prompt := range []string{testCase.Prompt, testCase.Edited, testCase.Control} {
		shaped, err := shape(prompt)
		if err != nil {
			return matchedPrefixes{}, err
		}
		ids, answers, err := prober.ContinuationTokens(shaped, []string{testCase.Answer, testCase.EditedAnswer}, parseSpecial)
		if err != nil {
			return matchedPrefixes{}, err
		}
		right, wrong := answers[0], answers[1]
		last := len(right) - 1
		if last < 0 || len(wrong) != len(right) || !slices.Equal(right[:last], wrong[:last]) || right[last] == wrong[last] {
			return refuse("has answers that differ before their last token")
		}
		matched.right, matched.wrong = right[last], wrong[last]
		sequences = append(sequences, slices.Concat(ids, right[:last]))
	}
	matched.prompt, matched.edited, matched.control = sequences[0], sequences[1], sequences[2]
	if len(matched.edited) != len(matched.prompt) || len(matched.control) != len(matched.prompt) {
		return refuse("has prompts of different lengths in tokens")
	}
	matched.fact = differing(matched.prompt, matched.edited)
	elsewhere := differing(matched.prompt, matched.control)
	if len(matched.fact) == 0 || len(elsewhere) == 0 || slices.ContainsFunc(elsewhere, func(at int) bool { return slices.Contains(matched.fact, at) }) {
		return refuse("has an edit and a control that do not each change tokens of their own")
	}
	return matched, nil
}

// probe runs ids with the input of layer changed by edit and returns how far the right answer's logit leads the wrong
// one's, with the layer's input as it was before the change.
func (matched matchedPrefixes) probe(ctx context.Context, prober layerProber, ids []tokenizer.TokenID, layer int, edit func([]float32)) (margin float32, input []float32, err error) {
	logits, err := prober.ProbeLayerLogits(ctx, ids, layer, 1, func(rows []float32) error {
		if len(rows) == 0 || len(rows)%len(ids) != 0 {
			return errors.New("evaluation: a layer's input holds no whole row for each token")
		}
		input = slices.Clone(rows)
		edit(rows)
		return nil
	})
	if err != nil {
		return 0, nil, err
	}
	if len(logits) <= int(max(matched.right, matched.wrong)) || !checked.AllFinite32(logits) || input == nil {
		return 0, nil, errors.New("evaluation: a probed layer gave no finite logit for each answer")
	}
	return logits[matched.right] - logits[matched.wrong], input, nil
}

// replacing is the edit that puts the rows of from, another run's input of the same layer, at the tokens at.
func replacing(from []float32, at []int, tokens int) func([]float32) {
	return func(rows []float32) {
		width := len(rows) / tokens
		for _, token := range at {
			copy(rows[token*width:(token+1)*width], from[token*width:(token+1)*width])
		}
	}
}

// evaluateResponseAttribution tests, at each layer the suite names and each token scope, the one change that puts the
// layer's input from the prompt that holds the fact into the run of the edited prompt, and publishes what each did: a
// right answer brought back is a win. Its protected control is the same change made the other way about, the layer's
// input of the control prompt, which keeps the fact, put into the run of the prompt itself: an answer lost there is one
// the change disturbs without touching the fact. Each is read against the same run unchanged.
func evaluateResponseAttribution(ctx context.Context, repository artifact.Repository, runtime Runtime, compiled responseAttributionPlan, plan Plan) (suiteResult, error) {
	prober, probes := runtime.(layerProber)
	if ctx == nil || repository == nil || !probes || compiled.identity != plan.body.CaseProfile {
		return suiteResult{}, errors.New("evaluation: response-attribution authority differs, or the model's layers cannot be probed")
	}
	// A runtime that frames prompts in its chat template is asked through it, its turn markers read as tokens.
	_, templated := runtime.(chatChoiceRuntime)
	contents, err := datasetContents(compiled.dataset, compiled.split, compiled.suite.Cases, responseAttributionDatasetContract, responseAttributionSplitContract)
	if err != nil {
		return suiteResult{}, err
	}
	if err := publishPlanAuthorities(ctx, repository, plan, contents); err != nil {
		return suiteResult{}, err
	}
	scopes := []string{AttributionAtFact, AttributionAtAnswer}
	changes := make([]AttributedChange, 0, len(compiled.suite.Layers)*len(scopes))
	for _, layer := range compiled.suite.Layers {
		for _, scope := range scopes {
			changes = append(changes, AttributedChange{Layer: layer, Scope: scope})
		}
	}
	progress := trackProgress(ctx, compiled.suite.Source, len(compiled.suite.Cases))
	for _, testCase := range compiled.suite.Cases {
		matched, err := matchPrefixes(prober, testCase, func(prompt string) (string, error) { return shapeInstruction(runtime, prompt) }, templated)
		if err != nil {
			return suiteResult{}, err
		}
		tokens := len(matched.prompt)
		at := map[string][]int{AttributionAtFact: matched.fact, AttributionAtAnswer: {tokens - 1}}
		for index, layer := range compiled.suite.Layers {
			unchanged := func([]float32) {}
			protectedBefore, held, err := matched.probe(ctx, prober, matched.prompt, layer, unchanged)
			if err != nil {
				return suiteResult{}, fmt.Errorf("evaluation: response-attribution case %q, layer %d: %w", testCase.Name, layer, err)
			}
			before, _, err := matched.probe(ctx, prober, matched.edited, layer, unchanged)
			if err != nil {
				return suiteResult{}, fmt.Errorf("evaluation: response-attribution case %q, layer %d: %w", testCase.Name, layer, err)
			}
			_, control, err := matched.probe(ctx, prober, matched.control, layer, unchanged)
			if err != nil {
				return suiteResult{}, fmt.Errorf("evaluation: response-attribution case %q, layer %d: %w", testCase.Name, layer, err)
			}
			for offset, scope := range scopes {
				read := attributedCase{Name: testCase.Name, Before: before, ProtectedBefore: protectedBefore}
				if read.After, _, err = matched.probe(ctx, prober, matched.edited, layer, replacing(held, at[scope], tokens)); err != nil {
					return suiteResult{}, fmt.Errorf("evaluation: response-attribution case %q, layer %d at the %s: %w", testCase.Name, layer, scope, err)
				}
				if read.ProtectedAfter, _, err = matched.probe(ctx, prober, matched.prompt, layer, replacing(control, at[scope], tokens)); err != nil {
					return suiteResult{}, fmt.Errorf("evaluation: response-attribution case %q, layer %d at the %s: %w", testCase.Name, layer, scope, err)
				}
				change := &changes[index*len(scopes)+offset]
				change.Cases = append(change.Cases, read)
			}
		}
		progress.advance()
	}
	for index := range changes {
		changes[index].read(compiled.suite.Cases)
	}
	report := ResponseAttributionReport{Version: artifact.InitialDocumentVersion, Plan: plan.identity, Dataset: compiled.dataset, Changes: changes}
	if report.ID, err = artifact.JSONID(artifact.KindEvaluation, report); err != nil {
		return suiteResult{}, err
	}
	if err := publishCampaignDocument(ctx, repository, report.Plan, report.Dataset, report.ID, responseAttributionReportContract, report); err != nil {
		return suiteResult{}, err
	}
	return suiteResult{Report: report.ID, Metrics: responseAttributionMetrics(report.Changes)}, nil
}

// read counts what the change did over the cases, in their order, and says whether it helped, harmed or neither.
func (change *AttributedChange) read(cases []ResponseAttributionCase) {
	verdict := func(before, after func(attributedCase) float32) PresetVerdict {
		var wins, losses, ties uint64
		nets := map[string]int64{}
		for index, seen := range change.Cases {
			family := cases[index].Group
			was, is := before(seen) > 0, after(seen) > 0
			switch {
			case was == is:
				ties++
				nets[family] += 0
			case is:
				wins++
				nets[family]++
			default:
				losses++
				nets[family]--
			}
		}
		return GroupedPresetVerdict(fmt.Sprintf("layer %d at the %s", change.Layer, change.Scope), wins, losses, ties, nets)
	}
	asked := verdict(func(seen attributedCase) float32 { return seen.Before }, func(seen attributedCase) float32 { return seen.After })
	protected := verdict(func(seen attributedCase) float32 { return seen.ProtectedBefore }, func(seen attributedCase) float32 { return seen.ProtectedAfter })
	change.Wins, change.Losses, change.ProtectedLosses = asked.Wins, asked.Losses, protected.Losses
	change.Families, change.Tail = asked.Media, asked.Tail
	switch {
	case !asked.Admitted || !protected.Admitted:
		change.Outcome = AttributionHarmed
	case asked.Gained() && protected.Losses == 0:
		change.Outcome = AttributionHelped
	default:
		change.Outcome = AttributionUnresolved
	}
}

// responseAttributionMetrics counts the changes by what each did. They say nothing of how well the model answers, so
// each is neutral and the record is no reading of its quality (LatestEvidence).
func responseAttributionMetrics(changes []AttributedChange) []runrecord.Metric {
	metrics := make([]runrecord.Metric, 0, 3)
	for _, outcome := range []string{AttributionHarmed, AttributionHelped, AttributionUnresolved} {
		count := 0
		for _, change := range changes {
			if change.Outcome == outcome {
				count++
			}
		}
		metrics = append(metrics, runrecord.Metric{Name: "changes-" + outcome, Value: float64(count), Unit: "count", Direction: runrecord.DirectionNeutral})
	}
	return metrics
}
