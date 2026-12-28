package evaluation

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
)

const (
	GeneratedAnswerKind         = "generated-answer"
	TransformTrimSpace          = "trim-space"
	transformLowercase          = "lowercase"
	generatedAnswerMediaType    = "application/vnd.overgo.generated-answer-dataset+json"
	generatedAnswerSchema       = "overgo/generated-answer-dataset/v1"
	generatedAnswerSplitMedia   = "application/vnd.overgo.generated-answer-split+json"
	generatedAnswerSplitSchema  = "overgo/generated-answer-split/v1"
	generatedAnswerReportMedia  = "application/vnd.overgo.generated-answer-report+json"
	generatedAnswerReportSchema = "overgo/generated-answer-report/v1"
)

var (
	generatedAnswerDatasetContract = artifact.DocumentContract{
		Kind: artifact.KindDataset, MediaType: generatedAnswerMediaType, Schema: generatedAnswerSchema,
	}
	generatedAnswerSplitContract = artifact.DocumentContract{
		Kind: artifact.KindDatasetShard, MediaType: generatedAnswerSplitMedia, Schema: generatedAnswerSplitSchema,
	}
	generatedAnswerReportContract = artifact.DocumentContract{
		Kind: artifact.KindEvaluation, MediaType: generatedAnswerReportMedia, Schema: generatedAnswerReportSchema,
	}
)

type GeneratedAnswerCase struct {
	Name      string   `json:"name"`
	Prompt    string   `json:"prompt"`
	MaxTokens int      `json:"max_tokens"`
	Answers   []string `json:"answers"`
	// Choices are what a case is a choice among, one of them its answer, where it is one: the judge's probability of
	// each is read from its first generated token (recordChoice). A suite's cases are all choices or none.
	Choices []string `json:"choices,omitempty"`
	// Group names what a case asks about, the caption its picture was drawn from, whose cases a soft share takes the
	// geometric mean of (softShare); a case with none is a group of its own.
	Group string `json:"group,omitzero"`
}

type GeneratedAnswerSuite struct {
	Kind   string `json:"kind"`
	Schema string `json:"schema"`
	Source string `json:"source"`
	// Judge is a descriptive label in an unbound media suite.
	// Campaign.CompileSuite replaces it with the admitted judge authority.
	Judge      string                `json:"judge,omitzero"`
	Transforms []string              `json:"transforms"`
	Cases      []GeneratedAnswerCase `json:"cases"`
	// Motion is how a suite of clips' clips move (ClipMotion), recorded beside the judged share; nil for pictures and
	// for a suite measured before frames were.
	Motion *ClipMotion `json:"motion,omitempty"`
	// Readings are what an OCR reader read off a suite of drawn text's pictures (PictureReadings), recorded beside
	// the judged share; nil for a suite no reader read.
	Readings *PictureReadings `json:"readings,omitempty"`
	// Versions declares a suite that asks about each output in several versions (OutputVersions), each compared
	// version's reading recorded beside the judged share; nil for a suite of one version.
	Versions *OutputVersions `json:"versions,omitempty"`
	// Research binds the offline documents and recording identities to the questions.
	Research ResearchIndex `json:"research,omitempty"`
}

type generatedAnswerPlan = kindPlan[GeneratedAnswerSuite]

// GeneratedAnswerObservation records one response, its score and its token counts.
type GeneratedAnswerObservation struct {
	Name      string      `json:"name"`
	Raw       string      `json:"raw"`
	Scored    string      `json:"scored"`
	Accepted  bool        `json:"accepted"`
	Prompt    int         `json:"prompt_tokens"`
	Generated int         `json:"generated_tokens"`
	Producer  artifact.ID `json:"producer,omitzero"`
	// Probability is the judge's probability of a choice's right answer among its choices.
	Probability *float64 `json:"probability,omitempty"`
}

// GeneratedAnswerReport binds the ordered responses and aggregate scores to their plan.
type GeneratedAnswerReport struct {
	ID           artifact.ID                  `json:"-"`
	Version      uint16                       `json:"version"`
	Plan         artifact.ID                  `json:"plan"`
	Dataset      artifact.ID                  `json:"dataset"`
	Observations []GeneratedAnswerObservation `json:"observations"`
	Accuracy     float64                      `json:"accuracy"`
	// Soft is a suite of choices' soft share (SoftMetric), beside its accuracy.
	Soft float64 `json:"soft,omitzero"`
}

func CompileGeneratedAnswer(suite GeneratedAnswerSuite) (generatedAnswerPlan, error) {
	if suite.Kind != GeneratedAnswerKind || strings.TrimSpace(suite.Schema) == "" ||
		strings.TrimSpace(suite.Source) == "" || len(suite.Cases) == 0 {
		return generatedAnswerPlan{}, errors.New("evaluation: invalid generated-answer suite")
	}
	suite.Transforms = slices.Clone(suite.Transforms)
	seenTransforms := make(map[string]struct{}, len(suite.Transforms))
	for _, transform := range suite.Transforms {
		if transform != TransformTrimSpace && transform != transformLowercase {
			return generatedAnswerPlan{}, errors.New("evaluation: unknown answer transform")
		}
		if _, duplicate := seenTransforms[transform]; duplicate {
			return generatedAnswerPlan{}, errors.New("evaluation: duplicate answer transform")
		}
		seenTransforms[transform] = struct{}{}
	}
	suite.Cases = slices.Clone(suite.Cases)
	names := make(map[string]struct{}, len(suite.Cases))
	for index := range suite.Cases {
		testCase := &suite.Cases[index]
		testCase.Answers = slices.Clone(testCase.Answers)
		if strings.TrimSpace(testCase.Name) == "" || testCase.Prompt == "" ||
			testCase.MaxTokens <= 0 || len(testCase.Answers) == 0 {
			return generatedAnswerPlan{}, errors.New("evaluation: invalid generated-answer case")
		}
		if _, duplicate := names[testCase.Name]; duplicate {
			return generatedAnswerPlan{}, errors.New("evaluation: duplicate generated-answer case")
		}
		names[testCase.Name] = struct{}{}
		if slices.Contains(testCase.Answers, "") {
			return generatedAnswerPlan{}, errors.New("evaluation: empty generated answer")
		}
		if (len(testCase.Choices) > 0) != suite.choices() || suite.choices() && rightChoice(*testCase, suite.Transforms) < 0 {
			return generatedAnswerPlan{}, fmt.Errorf("evaluation: case %q is not one choice among its choices as every case of the suite is", testCase.Name)
		}
	}
	if suite.Research != nil {
		eligible, err := suite.Research.Questions(suite.Cases)
		if err != nil {
			return generatedAnswerPlan{}, err
		}
		if len(eligible.Cases) != len(suite.Cases) {
			return generatedAnswerPlan{}, errors.New("evaluation: research answers exposed in a document or prompt")
		}
		suite.Research = cloneResearchIndex()(suite.Research)
	}
	if suite.Motion != nil {
		if err := suite.Motion.validate(suite.Cases); err != nil {
			return generatedAnswerPlan{}, err
		}
	}
	if suite.Readings != nil {
		if err := suite.Readings.validate(suite.Cases); err != nil {
			return generatedAnswerPlan{}, err
		}
	}
	if suite.Versions != nil {
		if err := suite.Versions.validate(suite.Cases); err != nil {
			return generatedAnswerPlan{}, err
		}
	}
	return identifyKind(suite, suite.Cases)
}

// BindGeneratedAnswer binds a compiled suite and its answer transforms to one execution.
func BindGeneratedAnswer(compiled generatedAnswerPlan, authorities ExactAuthorities) (Plan, error) {
	scorer := struct {
		Version    uint16   `json:"version"`
		Kind       string   `json:"kind"`
		Transforms []string `json:"transforms"`
	}{Version: artifact.InitialDocumentVersion, Kind: GeneratedAnswerKind, Transforms: compiled.suite.Transforms}
	return bindPlan(compiled.dataset, compiled.split, compiled.identity, compiled.suite, scorer, authorities)
}

func publishGeneratedPlan(ctx context.Context, repository artifact.Repository, plan Plan, cases []GeneratedAnswerCase) error {
	contents, err := datasetContents(plan.body.Dataset, plan.body.Split, cases, generatedAnswerDatasetContract, generatedAnswerSplitContract)
	if err != nil {
		return err
	}
	return publishPlanAuthorities(ctx, repository, plan, contents)
}

func evaluateGeneratedAnswer(
	ctx context.Context,
	repository artifact.Repository,
	generator modelapi.Generator,
	compiled generatedAnswerPlan,
	plan Plan,
) (GeneratedAnswerReport, error) {
	if ctx == nil || repository == nil || generator == nil || compiled.identity != plan.body.CaseProfile {
		return GeneratedAnswerReport{}, errors.New("evaluation: generated-answer authority differs")
	}
	judge, judged := generator.(interface{ Judge() string })
	if judged != (compiled.suite.Judge != "") || judged && judge.Judge() != compiled.suite.Judge {
		return GeneratedAnswerReport{}, fmt.Errorf("evaluation: the suite is judged by %q, and this session's runtime does not answer as that judge", compiled.suite.Judge)
	}
	// A judge's answers are kept by what it is, and so are those of a model that answers about fixed media as itself
	// (Answerer), as the judge answers its own calibration (JudgeCalibrations).
	var answerer string
	if judged {
		answerer = judge.Judge()
	} else if itself, named := generator.(Answerer); named {
		answerer = itself.Answerer()
	}
	if err := publishGeneratedPlan(ctx, repository, plan, compiled.suite.Cases); err != nil {
		return GeneratedAnswerReport{}, err
	}
	report := GeneratedAnswerReport{
		Version: artifact.InitialDocumentVersion, Plan: plan.identity, Dataset: compiled.dataset,
		Observations: make([]GeneratedAnswerObservation, len(compiled.suite.Cases)),
	}
	var producers []artifact.ID
	correct := 0
	progress := trackProgress(ctx, compiled.suite.Source, len(compiled.suite.Cases))
	var probabilities []float64
	replayed := 0
	for index, testCase := range compiled.suite.Cases {
		right := rightChoice(testCase, compiled.suite.Transforms)
		ask := func() (keptAnswer, error) {
			if compiled.suite.choices() {
				result, chance, err := recordChoice(ctx, generator, testCase, right)
				return keptAnswer{result.Text, result.PromptTokens, result.GeneratedTokens, &chance}, err
			}
			result, err := recordInstruction(ctx, generator, testCase.Name, testCase.Prompt, testCase.MaxTokens)
			return keptAnswer{result.Text, result.PromptTokens, result.GeneratedTokens, nil}, err
		}
		var kept keptAnswer
		var answeredBefore bool
		var err error
		if answerer != "" {
			kept, answeredBefore, err = replayJudged(ctx, repository, plan, answerer, testCase, right, ask)
		} else {
			kept, err = ask()
		}
		if err != nil {
			return GeneratedAnswerReport{}, err
		}
		if answeredBefore {
			replayed++
		}
		result := ExactResult{Name: testCase.Name, PromptTokens: kept.PromptTokens, GeneratedTokens: kept.GeneratedTokens, Text: kept.Text, Producer: producingRun(generator)}
		probability := kept.Probability
		if probability != nil {
			probabilities = append(probabilities, *probability)
		}
		scored, accepted := testCase.Score(result.Text, compiled.suite.Transforms)
		if accepted {
			correct++
		}
		report.Observations[index] = GeneratedAnswerObservation{
			Name: testCase.Name, Raw: result.Text, Scored: scored, Accepted: accepted,
			Prompt: result.PromptTokens, Generated: result.GeneratedTokens,
			Producer: result.Producer, Probability: probability,
		}
		if producer := report.Observations[index].Producer; producer.Valid() {
			producers = append(producers, producer)
		}
		progress.hit(accepted)
	}
	if replayed > 0 {
		progress.sample(fmt.Sprintf("%d of %d cases were answered before by this judge, of this media, and were not put to it again", replayed, len(compiled.suite.Cases)))
	}
	report.Accuracy = float64(correct) / float64(len(report.Observations))
	if compiled.suite.choices() {
		report.Soft = softShare(compiled.suite.Cases, probabilities)
	}
	if math.IsNaN(report.Accuracy) || math.IsInf(report.Accuracy, 0) {
		return GeneratedAnswerReport{}, errors.New("evaluation: generated-answer accuracy is not finite")
	}
	id, err := publishReport(ctx, repository, report.Plan, report.Dataset, generatedAnswerReportContract, report, producers...)
	if err != nil {
		return GeneratedAnswerReport{}, err
	}
	report.ID = id
	return report, nil
}

// Score matches a final answer under the same transforms whether it came
// from a single generation or the last turn of a tool session.
func (q GeneratedAnswerCase) Score(raw string, transforms []string) (string, bool) {
	scored := NormalizeAnswer(raw, transforms)
	return scored, slices.ContainsFunc(q.Answers, func(answer string) bool {
		return scored == NormalizeAnswer(answer, transforms)
	})
}

// NormalizeAnswer applies the ordered normalization operations both
// answer scorers share; the wire names are identical across suites.
func NormalizeAnswer[T ~string](value string, operations []T) string {
	for _, operation := range operations {
		switch string(operation) {
		case TransformTrimSpace:
			value = strings.TrimSpace(value)
		case transformLowercase:
			value = strings.ToLower(value)
		}
	}
	return value
}
