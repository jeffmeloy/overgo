package evaluation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

const (
	evaluationEvidenceMedia  = "application/vnd.overgo.evaluation-evidence+json"
	evaluationEvidenceSchema = "overgo/evaluation-evidence/v1"
)

const (
	EvaluationEvidenceMediaType = evaluationEvidenceMedia
	EvaluationEvidenceSchema    = evaluationEvidenceSchema
)

type EvaluationEvidence struct {
	ID              artifact.ID   `json:"-"`
	Version         uint16        `json:"version"`
	Plan            artifact.ID   `json:"plan"`
	Acceptance      artifact.ID   `json:"acceptance"`
	Evaluator       artifact.ID   `json:"evaluator"`
	Report          artifact.ID   `json:"report"`
	Run             artifact.ID   `json:"run"`
	Evaluation      artifact.ID   `json:"evaluation"`
	ModelDefinition artifact.ID   `json:"model_definition"`
	Recipe          artifact.ID   `json:"recipe"`
	Dataset         artifact.ID   `json:"dataset"`
	Split           artifact.ID   `json:"split"`
	Shards          []artifact.ID `json:"shards,omitempty"`
	Environment     artifact.ID   `json:"environment"`
	CodeCommit      string        `json:"code_commit"`
	// Phases are the run's and Metrics the evaluation record's. A document
	// names both records and holds neither's measurements, and
	// RequireEvaluationEvidence returns it with theirs. One written before
	// that holds a copy of each, which its reader holds to the records.
	Phases  []runrecord.PhaseMetric `json:"phases,omitempty"`
	Metrics []runrecord.Metric      `json:"metrics,omitempty"`
	// ResourceObservation names the exact raw-chunk summary published in the
	// same semantic batch as an isolated run. Resources preserves measured
	// zero versus missing dimensions without forcing high-volume samples into
	// this evidence document.
	ResourceObservation artifact.ID                `json:"resource_observation,omitzero"`
	Resources           *runrecord.ResourceFitness `json:"resources,omitempty"`
	// Causal explains why the evaluation ran.
	Causal *runrecord.CausalContext `json:"causal,omitempty"`
}

var evaluationEvidenceCodec = sync.OnceValue(func() artifact.DocumentCodec[EvaluationEvidence] {
	return artifact.JSONDocumentCodec(
		"evaluation evidence", artifact.KindEvidence, evaluationEvidenceMedia, evaluationEvidenceSchema,
		canonicalizeEvaluationEvidence, func(value EvaluationEvidence) artifact.ID { return value.ID },
		func(value *EvaluationEvidence, id artifact.ID) { value.ID = id },
	)
})

// ParseEvaluationEvidence decodes canonical evaluation evidence.
func ParseEvaluationEvidence(content []byte) (EvaluationEvidence, error) {
	return evaluationEvidenceCodec().Parse(content)
}

// RequireEvaluationEvidence loads one canonical evidence document and proves
// that every typed plan, run, metric, report, and shard authority it cites is
// still the exact immutable authority recorded by the document.
func RequireEvaluationEvidence(
	ctx context.Context,
	reader artifact.Reader,
	id artifact.ID,
) (EvaluationEvidence, error) {
	var phases []runrecord.PhaseMetric
	var metrics []runrecord.Metric
	evidence, err := evaluationEvidenceCodec().RequireVerified(ctx, reader, id, func(ctx context.Context, reader artifact.Reader, value EvaluationEvidence) error {
		var err error
		phases, metrics, err = verifyEvaluationEvidence(ctx, reader, value)
		return err
	})
	evidence.Phases, evidence.Metrics = phases, metrics
	return evidence, err
}

// Content returns the native OvergoDB evidence document.
func (value EvaluationEvidence) Content() (artifact.Content, error) {
	return evaluationEvidenceCodec().Content(value)
}

// Lineage returns every immutable authority required to admit the evidence.
func (value EvaluationEvidence) Lineage() []artifact.Lineage {
	parents := []artifact.ID{
		value.Plan, value.Acceptance, value.Evaluator, value.Report, value.Run, value.Evaluation,
		value.ModelDefinition, value.Recipe, value.Dataset, value.Split, value.Environment,
	}
	parents = append(parents, value.Shards...)
	if value.ResourceObservation.Valid() {
		parents = append(parents, value.ResourceObservation)
		parents = append(parents, value.Resources.Authorities()...)
	}
	return artifact.DependencyLineage(value.ID, UniqueArtifactIDs(parents)...)
}

// verifyEvaluationEvidence holds a stored evidence document to the records it
// names, and returns the phases of its run and the metrics of its evaluation
// record, which are the document's. A document that holds a copy of either,
// as one written before it stopped copying them does, must hold the record's.
func verifyEvaluationEvidence(ctx context.Context, reader artifact.Reader, value EvaluationEvidence) ([]runrecord.PhaseMetric, []runrecord.Metric, error) {
	if ctx == nil || reader == nil || evaluationEvidenceCodec().ValidateIdentity(value) != nil {
		return nil, nil, errors.New("evaluation: invalid stored evidence")
	}
	plan, err := LoadEvidencePlan(ctx, reader, value.Plan)
	if err != nil || plan.body.ModelDefinition != value.ModelDefinition || plan.body.RuntimeRecipe != value.Recipe ||
		plan.body.Dataset != value.Dataset || plan.body.Split != value.Split || plan.body.Environment != value.Environment ||
		plan.body.CodeCommit != value.CodeCommit {
		return nil, nil, errors.Join(err, errors.New("evaluation: stored plan differs from evidence"))
	}
	policy, found, err := acceptancePolicyCodec().Read(ctx, reader, value.Acceptance)
	if err != nil || !found {
		return nil, nil, errors.Join(err, errors.New("evaluation: stored acceptance policy is absent"))
	}
	evaluator, found, err := evaluatorCodec().Read(ctx, reader, value.Evaluator)
	if err != nil || !found || evaluator.Plan != value.Plan || evaluator.Acceptance != value.Acceptance ||
		!slices.Equal(evaluator.Metrics, policy.Metrics) {
		return nil, nil, errors.Join(err, errors.New("evaluation: stored evaluator differs"))
	}
	var run runrecord.Run
	if value.Resources != nil {
		run, err = runrecord.RequireExactModelRun(ctx, reader, value.Run, value.Resources.Scope.Model)
	} else {
		run, err = runrecord.RequireRun(ctx, reader, value.Run)
	}
	if err != nil {
		return nil, nil, err
	}
	record, err := runrecord.RequireEvaluation(ctx, reader, value.Evaluation)
	if err != nil {
		return nil, nil, err
	}
	if run.Outcome != runrecord.OutcomeSucceeded || run.Recipe != value.Recipe || run.Environment != value.Environment ||
		run.CodeCommit != value.CodeCommit || !slices.Contains(run.Inputs, value.Plan) || !slices.Contains(run.Outputs, value.Report) ||
		record.Recipe != value.Recipe || record.Run != value.Run || record.Dataset != value.Dataset || !policy.admits(record.Metrics) ||
		len(value.Phases) != 0 && !slices.Equal(run.Phases, value.Phases) || len(value.Metrics) != 0 && !slices.Equal(record.Metrics, value.Metrics) {
		return nil, nil, errors.New("evaluation: stored run or metrics differ from evidence")
	}
	if value.ResourceObservation.Valid() {
		observation, err := runrecord.RequireObservationChunkSummary(ctx, reader, value.ResourceObservation)
		if err != nil || !reflect.DeepEqual(observation.Aggregate, *value.Resources) {
			return nil, nil, errors.Join(err, errors.New("evaluation: stored resource observation differs from evidence"))
		}
		if err := validateIsolatedResources(ctx, reader, plan, run, *value.Resources); err != nil {
			return nil, nil, err
		}
	}
	reportContent, found, err := artifact.ReadContent(ctx, reader, value.Report)
	if err != nil || !found {
		return nil, nil, errors.Join(err, errors.New("evaluation: stored report is absent"))
	}
	if err := reportContent.Validate(); err != nil {
		return nil, nil, err
	}
	shards, err := evaluationReportShards(ctx, reader, value.Report, value.Split)
	if err != nil || !slices.Equal(shards, value.Shards) {
		return nil, nil, errors.Join(err, errors.New("evaluation: stored shard lineage differs from evidence"))
	}
	return run.Phases, record.Metrics, nil
}

func newEvaluationEvidence(
	ctx context.Context,
	repository artifact.Reader,
	plan Plan,
	acceptance AcceptancePolicy,
	evaluator Evaluator,
	report artifact.ID,
	run runrecord.Run,
	record runrecord.Evaluation,
	observation *runrecord.ObservationChunkSummary,
	causal ...runrecord.CausalContext,
) (EvaluationEvidence, error) {
	if len(causal) > 1 || ctx == nil || repository == nil || report.Kind() != artifact.KindEvaluation ||
		acceptancePolicyCodec().ValidateIdentity(acceptance) != nil || evaluatorCodec().ValidateIdentity(evaluator) != nil ||
		evaluator.Plan != plan.identity || evaluator.Acceptance != acceptance.ID || !acceptance.admits(record.Metrics) ||
		run.ValidateIdentity() != nil || record.ValidateIdentity() != nil || run.Outcome != runrecord.OutcomeSucceeded ||
		run.Recipe != plan.body.RuntimeRecipe || run.Environment != plan.body.Environment || run.CodeCommit != plan.body.CodeCommit ||
		!slices.Contains(run.Inputs, plan.identity) || !slices.Contains(run.Outputs, report) ||
		record.Recipe != run.Recipe || record.Run != run.ID || record.Dataset != plan.body.Dataset {
		return EvaluationEvidence{}, errors.New("evaluation: evidence authorities differ")
	}
	content, found, err := artifact.ReadContent(ctx, repository, report)
	if err != nil || !found {
		return EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: report content is absent"))
	}
	if err := content.Validate(); err != nil {
		return EvaluationEvidence{}, err
	}
	shards, err := evaluationReportShards(ctx, repository, report, plan.body.Split)
	if err != nil {
		return EvaluationEvidence{}, err
	}
	var causalBinding *runrecord.CausalContext
	if len(causal) == 1 {
		causalBinding = &causal[0]
	}
	value := EvaluationEvidence{
		Version: artifact.InitialDocumentVersion, Plan: plan.identity, Acceptance: acceptance.ID, Evaluator: evaluator.ID,
		Report: report, Run: run.ID, Evaluation: record.ID,
		ModelDefinition: plan.body.ModelDefinition, Recipe: plan.body.RuntimeRecipe,
		Dataset: plan.body.Dataset, Split: plan.body.Split, Shards: shards,
		Environment: plan.body.Environment, CodeCommit: plan.body.CodeCommit,
		Causal: causalBinding,
	}
	if observation != nil {
		if err := observation.ValidateIdentity(); err != nil || observation.Aggregate.Scope.Attempt != run.ID {
			return EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: resource observation differs from run"))
		}
		resources := observation.Aggregate
		value.ResourceObservation = observation.ID
		value.Resources = &resources
		if err := validateIsolatedResources(ctx, repository, plan, run, resources); err != nil {
			return EvaluationEvidence{}, err
		}
	}
	evidence, err := evaluationEvidenceCodec().New(value)
	if err != nil {
		return EvaluationEvidence{}, err
	}
	return evidence, nil
}

func appendEvaluationEvidence(
	batch *artifact.Batch,
	acceptance AcceptancePolicy,
	evaluator Evaluator,
	evidence EvaluationEvidence,
) error {
	if batch == nil {
		return errors.New("evaluation: evidence batch is absent")
	}
	policyContent, err := acceptance.Content()
	if err != nil {
		return err
	}
	evaluatorContent, err := evaluator.Content()
	if err != nil {
		return err
	}
	evidenceContent, err := evidence.Content()
	if err != nil {
		return err
	}
	batch.Contents = append(batch.Contents, policyContent, evaluatorContent, evidenceContent)
	batch.Lineage = append(batch.Lineage, evidence.Lineage()...)
	if err := runrecord.BindCausality(batch, evidence.ID, evidence.Causal); err != nil {
		return err
	}
	return batch.Validate()
}

func validateIsolatedResources(
	ctx context.Context,
	reader artifact.Reader,
	plan Plan,
	run runrecord.Run,
	resources runrecord.ResourceFitness,
) error {
	policy, err := ReadExecutionPolicy(ctx, reader, plan.body.Execution)
	if err != nil || policy.Lifecycle != LifecycleIsolated {
		return errors.Join(err, errors.New("evaluation: resource evidence is not process isolated"))
	}
	wall, wallObserved := resources.Measure(runrecord.ResourceWallNS)
	if err := resources.Validate(); err != nil || resources.Scope.Surface != runrecord.SurfaceEvaluation ||
		resources.Scope.Model.Kind() != artifact.KindModel || resources.Scope.Hardware != run.Environment ||
		resources.Scope.Workload != plan.identity || resources.Scope.Attempt != run.ID ||
		!wallObserved || wall != run.MeasuredNS {
		return errors.Join(err, errors.New("evaluation: isolated resource authorities differ"))
	}
	return nil
}

func evaluationReportShards(
	ctx context.Context,
	repository artifact.Reader,
	report, split artifact.ID,
) ([]artifact.ID, error) {
	queue, seen := []artifact.ID{report}, map[artifact.ID]struct{}{report: {}}
	shards := make([]artifact.ID, 0)
	for len(queue) != 0 {
		current := queue[0]
		queue = queue[1:]
		parents, err := repository.Parents(ctx, current)
		if err != nil {
			return nil, err
		}
		for _, edge := range parents {
			parent := edge.Parent
			if parent.Kind() == artifact.KindDatasetShard && parent != split {
				shards = append(shards, parent)
			}
			if parent.Kind() == artifact.KindEvaluation {
				if _, exists := seen[parent]; !exists {
					seen[parent] = struct{}{}
					queue = append(queue, parent)
				}
			}
		}
	}
	return UniqueArtifactIDs(shards), nil
}

// RecordsEnvironment names the worker's private handoff of benchmark evaluation IDs.
const RecordsEnvironment = "OVERGO_EVALUATION_OUTPUT"

// ReadingPlan resolves the execution plan behind a scorecard reading.
// A held-out training verdict compares two retained reports and has no media
// plan. A legacy benchmark can have a run whose first input is not a plan.
func ReadingPlan(ctx context.Context, reader artifact.Reader, source artifact.ID) (Plan, error) {
	d, ok, err := reader.Artifact(ctx, source)
	if err != nil || !ok {
		return Plan{}, errors.Join(err, fmt.Errorf("evaluation: reading %s is unavailable", source))
	}
	switch d.Schema {
	case heldoutVerdictSchema:
		return Plan{}, nil
	case transcriptionReportSchema:
		report, err := RequireTranscriptionReport(ctx, reader, source)
		if err != nil {
			return Plan{}, err
		}
		return LoadEvidencePlan(ctx, reader, report.Plan)
	case runrecord.EvaluationSchema:
		evaluated, err := runrecord.RequireEvaluation(ctx, reader, source)
		if err != nil {
			return Plan{}, err
		}
		run, err := runrecord.RequireRun(ctx, reader, evaluated.Run)
		if err != nil || len(run.Inputs) == 0 {
			return Plan{}, err
		}
		first, found, err := reader.Artifact(ctx, run.Inputs[0])
		if err != nil || !found {
			return Plan{}, errors.Join(err, fmt.Errorf("evaluation: input %s of %s is unavailable", run.Inputs[0], source))
		}
		if first.Schema != EvaluationPlanSchema {
			return Plan{}, nil
		}
		return LoadEvidencePlan(ctx, reader, first.ID)
	default:
		return Plan{}, fmt.Errorf("evaluation: unknown reading %s of schema %q", source, d.Schema)
	}
}

// LoadEvidencePlan verifies a recorded plan and the authorities it names.
func LoadEvidencePlan(ctx context.Context, reader artifact.Reader, id artifact.ID) (Plan, error) {
	return loadEvidencePlan(ctx, reader, id, func(id artifact.ID, contract artifact.DocumentContract) error {
		_, err := storedAuthority(ctx, reader, id, contract)
		return err
	})
}

// loadEvidencePlan is LoadEvidencePlan, with stored saying why the plan's case profile or its scorer is not content of
// its contract the store holds: one read asks the store, and a scan of many plans holds what each of the authorities
// they share said (evaluationScan).
func loadEvidencePlan(ctx context.Context, reader artifact.Reader, id artifact.ID, stored func(artifact.ID, artifact.DocumentContract) error) (Plan, error) {
	body, err := artifact.RequireJSON[planBody](ctx, reader, evaluationPlanContract, id)
	if err != nil {
		return Plan{}, err
	}
	plan := Plan{identity: id, body: body}
	if err := plan.ValidateIdentity(); err != nil {
		return Plan{}, errors.Join(err, errors.New("evaluation: stored plan identity differs"))
	}
	if err := validateStoredPlanAuthorities(ctx, reader, plan, stored); err != nil {
		return Plan{}, err
	}
	return plan, nil
}

// storedAuthority reads the content of a plan's case profile or scorer as its contract's.
func storedAuthority(ctx context.Context, reader artifact.Reader, id artifact.ID, contract artifact.DocumentContract) (artifact.Content, error) {
	content, found, err := artifact.ReadContent(ctx, reader, id)
	if err != nil || !found {
		return artifact.Content{}, errors.Join(err, fmt.Errorf("evaluation: plan authority content %s is absent", id))
	}
	return content, contract.ValidateContent(content, id)
}

func validateStoredPlanAuthorities(ctx context.Context, reader artifact.Reader, plan Plan, stored func(artifact.ID, artifact.DocumentContract) error) error {
	for _, id := range []artifact.ID{
		plan.body.ModelDefinition, plan.body.RuntimeRecipe, plan.body.Dataset, plan.body.Split,
		plan.body.CaseProfile, plan.body.Scorer, plan.body.Execution, plan.body.Environment,
	} {
		if _, found, err := reader.Artifact(ctx, id); err != nil || !found {
			return errors.Join(err, fmt.Errorf("evaluation: plan authority %s is absent", id))
		}
	}
	if err := stored(plan.body.CaseProfile, caseProfileContract); err != nil {
		return err
	}
	if err := stored(plan.body.Scorer, scorerProfileContract); err != nil {
		return err
	}
	if _, err := ReadExecutionPolicy(ctx, reader, plan.body.Execution); err != nil {
		return errors.Join(err, errors.New("evaluation: execution authority is invalid"))
	}
	parents, err := reader.Parents(ctx, plan.identity)
	if err != nil {
		return err
	}
	for _, want := range plan.Lineage() {
		found := slices.Contains(parents, want)
		if !found {
			return fmt.Errorf("evaluation: plan lineage omits authority %s", want.Parent)
		}
	}
	return nil
}

func canonicalizeEvaluationEvidence(value *EvaluationEvidence) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Plan.Kind() != artifact.KindProfile ||
		value.Acceptance.Kind() != artifact.KindProfile || value.Evaluator.Kind() != artifact.KindEvidence ||
		value.Report.Kind() != artifact.KindEvaluation ||
		value.Run.Kind() != artifact.KindRun || value.Evaluation.Kind() != artifact.KindEvaluation ||
		value.ModelDefinition.Kind() != artifact.KindModelDefinition || value.Recipe.Kind() != artifact.KindRecipe ||
		value.Dataset.Kind() != artifact.KindDataset || value.Split.Kind() != artifact.KindDatasetShard ||
		value.Environment.Kind() != artifact.KindEvidence || !validCommit(value.CodeCommit) ||
		(len(value.Phases) == 0) != (len(value.Metrics) == 0) {
		return errors.New("evaluation: invalid evidence bundle")
	}
	if value.ResourceObservation.Valid() != (value.Resources != nil) ||
		value.ResourceObservation.Valid() && value.ResourceObservation.Kind() != artifact.KindEvidence {
		return errors.New("evaluation: incomplete resource evidence")
	}
	if value.Resources != nil {
		resources, err := runrecord.NewResourceFitness(*value.Resources)
		if err != nil {
			return errors.Join(errors.New("evaluation: invalid resource evidence"), err)
		}
		value.Resources = &resources
	}
	value.Shards = UniqueArtifactIDs(value.Shards)
	for _, shard := range value.Shards {
		if shard.Kind() != artifact.KindDatasetShard || shard == value.Split {
			return errors.New("evaluation: invalid evidence shard")
		}
	}
	for _, phase := range value.Phases {
		if phase.Phase == "" || phase.DurationNS == 0 {
			return errors.New("evaluation: invalid evidence phase")
		}
	}
	for _, metric := range value.Metrics {
		if metric.Name == "" || !checked.Finite64(metric.Value) || !metric.Direction.Valid() {
			return errors.New("evaluation: invalid evidence metric")
		}
	}
	if value.Causal != nil {
		if err := value.Causal.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// validMetricDirection says the direction judges: a verdict, a scorer or a gap compares two readings by it, which a
// neutral diagnostic does not (runrecord.Direction.Valid admits that too, for what a record keeps).
func validMetricDirection(value runrecord.Direction) bool {
	return value == runrecord.DirectionMinimize || value == runrecord.DirectionMaximize
}

// UniqueArtifactIDs returns a sorted copy without duplicate identities.
func UniqueArtifactIDs(values []artifact.ID) []artifact.ID {
	result := slices.Clone(values)
	// Preserve the lexical order of published IDs across different artifact kinds.
	slices.SortFunc(result, func(a, b artifact.ID) int { return cmp.Compare(a.String(), b.String()) })
	result = slices.Compact(result)
	return result
}

// VerifyTextResult rebinds an exact text suite and checks every scored observation.
func VerifyTextResult(ctx context.Context, store *overgodb.Store, suite any, authority ExactAuthorities, result runrecord.Evaluation, evidence EvaluationEvidence, measure string) error {
	var expected Plan
	switch s := suite.(type) {
	case ProbabilityMassSuite:
		compiled, err := compileProbabilityMass(s)
		if err != nil {
			return err
		}
		expected, err = bindProbabilityMass(compiled, authority)
		if err != nil {
			return err
		}
		held, err := artifact.RequireJSON[probabilityMassReport](ctx, store, probabilityMassReportContract, evidence.Report)
		if err != nil || held.Plan != evidence.Plan || held.Dataset != evidence.Dataset || len(held.Observations) != len(s.Cases) {
			return errors.Join(err, errors.New("evaluation: missing continuation readings"))
		}
		var mean float64
		for i, row := range held.Observations {
			if row.Name != s.Cases[i].Name || len(row.Values) != len(s.Cases[i].Candidates) || !(row.Mass >= 0 && row.Mass <= 1) {
				return errors.New("evaluation: changed continuation observations")
			}
			mean += row.Mass
		}
		if mean/float64(len(s.Cases)) != held.Mean || len(result.Metrics) != 1 || result.Metrics[0].Value != held.Mean {
			return errors.New("evaluation: inconsistent continuation reading")
		}
	case GeneratedAnswerSuite:
		compiled, err := CompileGeneratedAnswer(s)
		if err != nil {
			return err
		}
		expected, err = BindGeneratedAnswer(compiled, authority)
		if err != nil {
			return err
		}
		answers, err := CaseOutcomes(ctx, store, evidence.Evaluation)
		if err != nil || len(answers) != len(s.Cases) {
			return errors.Join(err, errors.New("evaluation: missing greedy answers"))
		}
		correct := 0
		for _, c := range s.Cases {
			ok, found := answers[c.Name]
			if !found {
				return errors.New("evaluation: changed greedy cases")
			}
			if ok {
				correct++
			}
		}
		if len(result.Metrics) != 1 || result.Metrics[0].Value != float64(correct)/float64(len(answers)) {
			return errors.New("evaluation: inconsistent greedy reading")
		}
	default:
		return errors.New("evaluation: unknown text consumer")
	}
	if expected.Identity() != evidence.Plan {
		return fmt.Errorf("evaluation: %s plan differs from released cases or protocol", measure)
	}

	return nil
}
