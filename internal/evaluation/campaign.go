package evaluation

import (
	"context"
	"errors"
	"log"
	"reflect"

	"overgo/internal/artifact"
	"overgo/internal/inferencesurface"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	runrecord "overgo/internal/runrecord"
)

// headReader binds a read to the store's current head (overgodb.Store).
type headReader interface {
	ReadAtHead() *overgodb.HeadRead
}

type Campaign struct {
	repository  artifact.Repository
	heads       headReader
	runtime     Runtime
	identity    modelrecipe.ProgramIdentity
	environment runrecord.Environment
	commit      string
	lifecycle   lifecycle
	prompting   prompting
	// answered names the code the campaign's answers are kept under (AnsweredBy).
	answered string
}

// AnsweredBy keeps the answers of every plan the campaign compiles under the
// identity of the code that gives them, where the cases are answered by a
// model of type Model and the build counted an identity for that type's
// package: a later commit that leaves the identity where it was puts no case
// to the model again, and one that moves it puts every case. A build that
// counted none, or a campaign whose environment the store cannot reproduce,
// as a hosted model's is, keeps its answers under its commit as before.
func AnsweredBy[Model any](campaign *Campaign) *Campaign {
	return campaign.answeredBy(reflect.TypeFor[Model]().PkgPath(), inferencesurface.Evaluation)
}

// answeredBy is AnsweredBy for a model of the package pkg, with what the
// build counted read through counted; a test stands a build's count in.
func (campaign *Campaign) answeredBy(pkg string, counted func(string) (string, bool)) *Campaign {
	if identity, held := counted(pkg); held && campaign != nil && campaign.environment.Reproducible() {
		campaign.answered = "identity/" + identity
	}
	return campaign
}

// WithPrompting binds the prompt-shaping protocol every plan this
// campaign compiles will carry; the campaign's runtime must shape
// prompts the same way, since the record describes what ran.
func (campaign *Campaign) WithPrompting(prompting prompting) *Campaign {
	if campaign != nil {
		campaign.prompting = prompting
	}
	return campaign
}

type CampaignResult struct {
	Run        artifact.ID               `json:"run"`
	Evaluation artifact.ID               `json:"evaluation"`
	Report     artifact.ID               `json:"report"`
	Evidence   artifact.ID               `json:"evidence"`
	Metrics    []runrecord.Metric        `json:"metrics"`
	Resources  runrecord.ResourceFitness `json:"resources"`
	// Unread sorts the reading's answers that named no option by why each named none; zero where every answer named
	// one or none was generated.
	Unread UnreadCauses `json:"unread,omitzero"`
}

func NewCampaign(
	repository artifact.Repository,
	runtime Runtime,
	identity modelrecipe.ProgramIdentity,
	environment runrecord.Environment,
	commit string,
) (*Campaign, error) {
	return newCampaign(repository, runtime, identity, environment, commit, LifecycleResident)
}

// NewIsolatedCampaign creates a campaign whose exact execution authority says
// that one containing worker process owns this candidate and no other. The
// caller remains responsible for launching that worker through processcontrol.
func NewIsolatedCampaign(
	repository artifact.Repository,
	runtime Runtime,
	identity modelrecipe.ProgramIdentity,
	environment runrecord.Environment,
	commit string,
) (*Campaign, error) {
	return newCampaign(repository, runtime, identity, environment, commit, LifecycleIsolated)
}

func newCampaign(
	repository artifact.Repository,
	runtime Runtime,
	identity modelrecipe.ProgramIdentity,
	environment runrecord.Environment,
	commit string,
	lifecycle lifecycle,
) (*Campaign, error) {
	if repository == nil {
		return nil, errors.New("evaluation: campaign dependencies are absent")
	}
	heads, ok := repository.(headReader)
	if !ok {
		return nil, errors.New("evaluation: repository lacks reads bound to one head")
	}
	if identity.Model.Kind() != artifact.KindModel || identity.Definition.Kind() != artifact.KindModelDefinition ||
		identity.Recipe.Kind() != artifact.KindRecipe ||
		environment.ID.Kind() != artifact.KindEvidence || !validCommit(commit) ||
		lifecycle != LifecycleResident && lifecycle != LifecycleIsolated {
		return nil, errors.New("evaluation: invalid campaign authorities")
	}
	return &Campaign{
		repository: repository, heads: heads, runtime: runtime, identity: identity,
		environment: environment, commit: commit, lifecycle: lifecycle,
	}, nil
}

func (campaign *Campaign) Authorities() ExactAuthorities {
	if campaign == nil {
		return ExactAuthorities{}
	}
	execution := ExecutionPolicy{Lifecycle: campaign.lifecycle, Prompting: campaign.prompting}
	if campaign.prompting == PromptingReasoning {
		execution.Reasoning = exploratoryReasoning()
	}
	return ExactAuthorities{
		ModelDefinition: campaign.identity.Definition, RuntimeRecipe: campaign.identity.Recipe,
		CodeCommit: campaign.commit, Environment: campaign.environment,
		Execution: execution, AnswerScope: campaign.answered,
	}
}

// On is the campaign with its cases put to runtime: a served model's campaign is compiled with none, and each run puts
// its cases to the model the run was admitted to.
func (campaign *Campaign) On(runtime Runtime) *Campaign {
	bound := *campaign
	bound.runtime = runtime
	return &bound
}

// Evaluate puts to the campaign's model each case of suite the store holds no
// answer to, scores every case's answer and publishes the run at the
// campaign's commit. Its attempt includes its environment's publication. A
// campaign with no runtime (On) puts no case and publishes nothing.
func (campaign *Campaign) Evaluate(ctx context.Context, suite CompiledSuite) (CampaignResult, error) {
	if campaign == nil || ctx == nil || campaign.runtime == nil {
		return CampaignResult{}, errors.New("evaluation: campaign or its runtime is absent")
	}
	stopwatch := processmeasure.NewStopwatch()
	if ctx.Err() != nil {
		measured, err := stopwatch.Elapsed()
		if err != nil {
			return CampaignResult{}, errors.Join(ctx.Err(), err)
		}
		return campaign.finishEvaluation(ctx, suite, suiteResult{}, ctx.Err(), measured)
	}
	if suite.plan.body.Media == nil {
		for _, content := range suite.plan.authorities {
			if content.Descriptor.ID != suite.plan.body.CaseProfile {
				continue
			}
			named, err := namesMedia(content.Data)
			if err != nil || named {
				return CampaignResult{}, errors.Join(err, errors.New("evaluation: media inputs must be resolved before execution"))
			}
		}
	}
	state := campaign.executionState(ctx)
	result, evaluateErr := executeSuite(ctx, campaign.repository, campaign.runtime, suite)
	measured, err := stopwatch.Elapsed()
	if err != nil {
		return CampaignResult{}, errors.Join(evaluateErr, err)
	}
	result.state = state
	return campaign.finishEvaluation(ctx, suite, result, evaluateErr, measured)
}

// executionState is the state of the campaign's recipe as its run executes, read once there and carried to its
// publication: an activation of the recipe after the run is no verification of it, and a state the store could not
// say is published as runrecord.StateUnread, which earns no verified row (SQA-283). Read at publication with its error
// dropped, an empty state took the accepted path, and a run executed not verified published verified. The run says
// why the state is unread.
func (campaign *Campaign) executionState(ctx context.Context) string {
	state, err := modelrecipe.ReadRecipeState(ctx, campaign.repository, campaign.identity.Model, campaign.identity.Recipe)
	if err != nil {
		log.Printf("evaluation: recipe %s's state is unread as its run executes, so its reading earns no verified row: %v", campaign.identity.Recipe, err)
		return runrecord.StateUnread
	}
	return string(state.Verification)
}

// finishEvaluation owns successful and terminal publication.
func (campaign *Campaign) finishEvaluation(ctx context.Context, suite CompiledSuite, result suiteResult, evaluateErr error, measured uint64) (CampaignResult, error) {
	if measured == 0 {
		return CampaignResult{}, errors.Join(evaluateErr, errors.New("evaluation: wall measurement is not positive"))
	}
	if evaluateErr != nil {
		terminalCtx := ctx
		outcome, failure := runrecord.OutcomeFailed, "evaluation"
		if errors.Is(evaluateErr, context.Canceled) || errors.Is(evaluateErr, context.DeadlineExceeded) || ctx.Err() != nil {
			terminalCtx = context.WithoutCancel(ctx)
			outcome, failure = runrecord.OutcomeCancelled, ""
		}
		if err := campaign.PublishPlan(terminalCtx, suite); err != nil {
			return CampaignResult{}, errors.Join(evaluateErr, err)
		}
		run, resources, publishErr := campaign.publishTerminal(terminalCtx, suite.plan, outcome, failure, measured)
		return CampaignResult{Run: run.ID, Resources: resources}, errors.Join(evaluateErr, publishErr)
	}
	return campaign.publishSuccess(ctx, suite, result, measured)
}

// PublishPlan retains a plan before a terminal run references it.
// A completed execution already published its authority batch with its dataset.
func (campaign *Campaign) PublishPlan(ctx context.Context, suite CompiledSuite) error {
	if _, found, err := campaign.repository.Artifact(ctx, suite.plan.Identity()); err != nil || found {
		return err
	}
	// Before the first answer even the split may be absent. Its cases
	// must use the compiled media references, not the original locators.
	if suite.descriptor.Kind == GeneratedAnswerKind {
		for _, content := range suite.plan.authorities {
			if content.Descriptor.ID == suite.plan.body.CaseProfile {
				bound, err := artifact.DecodeJSON[GeneratedAnswerSuite](caseProfileContract, content, suite.plan.body.CaseProfile)
				if err != nil {
					return err
				}
				return publishGeneratedPlan(ctx, campaign.repository, suite.plan, bound.Cases)
			}
		}
		return errors.New("evaluation: missing generated answer profile")
	}
	return publishPlanAuthorities(ctx, campaign.repository, suite.plan, nil)
}

func (campaign *Campaign) publishSuccess(
	ctx context.Context,
	suite CompiledSuite,
	result suiteResult,
	measured uint64,
) (CampaignResult, error) {
	plan := suite.plan
	retained := CampaignResult{Report: result.Report, Metrics: result.Metrics}
	report, err := RequireContent(ctx, campaign.repository, result.Report)
	if err != nil {
		return CampaignResult{}, err
	}
	if retained.Unread, err = unreadCauses(report.Data); err != nil {
		return CampaignResult{}, err
	}
	run, err := runrecord.NewBoundRun(
		campaign.identity.Recipe, runrecord.OutcomeSucceeded,
		[]artifact.ID{plan.Identity()}, []artifact.ID{result.Report}, "", campaign.commit,
		campaign.environment.ID, measured,
		[]runrecord.PhaseMetric{{Phase: runrecord.PhaseValidate, DurationNS: measured}},
	)
	if err != nil {
		return retained, err
	}
	resources, err := campaign.resourceFitness(plan.Identity(), run)
	if err != nil {
		return retained, err
	}
	record, err := runrecord.NewEvaluation(campaign.identity.Recipe, run.ID, plan.Dataset(), result.Metrics)
	if err != nil {
		return retained, err
	}
	if record, err = record.UnderState(result.state); err != nil {
		return retained, err
	}
	batch, observation, err := campaign.preparePublication(ctx, run, &record, resources)
	if err != nil {
		return retained, err
	}
	var isolated *runrecord.ObservationChunkSummary
	if campaign.lifecycle == LifecycleIsolated {
		isolated = &observation
	}
	evidence, err := newEvaluationEvidence(
		ctx, campaign.repository, plan, suite.acceptance, suite.evaluator,
		result.Report, run, record, isolated,
	)
	if err != nil {
		return retained, err
	}
	if err := appendEvaluationEvidence(&batch, suite.acceptance, suite.evaluator, evidence); err != nil {
		return retained, err
	}
	if _, err := artifact.CommitBatch(ctx, campaign.repository, batch); err != nil {
		return retained, err
	}
	return CampaignResult{
		Run: run.ID, Evaluation: record.ID, Report: result.Report, Evidence: evidence.ID, Metrics: result.Metrics,
		Resources: resources,
	}, nil
}

func (campaign *Campaign) publishTerminal(
	ctx context.Context,
	plan Plan,
	outcome runrecord.Outcome,
	failure string,
	measured uint64,
) (runrecord.Run, runrecord.ResourceFitness, error) {
	run, err := runrecord.NewBoundRun(
		campaign.identity.Recipe, outcome,
		[]artifact.ID{plan.Identity()}, nil, failure, campaign.commit,
		campaign.environment.ID, measured,
		[]runrecord.PhaseMetric{{Phase: runrecord.PhaseValidate, DurationNS: measured}},
	)
	if err != nil {
		return runrecord.Run{}, runrecord.ResourceFitness{}, err
	}
	resources, err := campaign.resourceFitness(plan.Identity(), run)
	if err != nil {
		return run, runrecord.ResourceFitness{}, err
	}
	batch, _, err := campaign.preparePublication(ctx, run, nil, resources)
	if err != nil {
		return run, resources, err
	}
	if _, err := artifact.CommitBatch(ctx, campaign.repository, batch); err != nil {
		return run, resources, err
	}
	return run, resources, nil
}

func (campaign *Campaign) preparePublication(
	ctx context.Context,
	run runrecord.Run,
	record *runrecord.Evaluation,
	resources runrecord.ResourceFitness,
) (artifact.Batch, runrecord.ObservationChunkSummary, error) {
	environmentContent, err := campaign.environment.Content()
	if err != nil {
		return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
	}
	runContent, err := run.Content()
	if err != nil {
		return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
	}
	contents := []artifact.Content{environmentContent, runContent}
	lineage := run.ModelLineage(campaign.identity.Model)
	var aliases []artifact.AliasBinding
	if record != nil {
		recordContent, err := record.Content()
		if err != nil {
			return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
		}
		contents = append(contents, recordContent)
		lineage = append(lineage, record.Lineage()...)
		lineage = append(lineage, artifact.Lineage{
			Child: record.ID, Parent: campaign.identity.Model, Relation: artifact.RelationDependsOn,
		})
		aliases = []artifact.AliasBinding{{Name: runrecord.EvaluationRunAlias(run.ID), Target: record.ID}}
	}
	batch, err := artifact.NewDocumentBatch("evaluation/run/"+run.ID.String(), contents, lineage, aliases)
	if err != nil {
		return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
	}
	chunk, err := runrecord.NewInitialObservationChunk(
		resources, runrecord.ObservationSampleExecution, run.MeasuredNS,
	)
	if err != nil {
		return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
	}
	observation, err := runrecord.BindObservationChunk(ctx, campaign.repository, &batch, chunk)
	if err != nil {
		return artifact.Batch{}, runrecord.ObservationChunkSummary{}, err
	}
	return batch, observation, nil
}

// Repository returns the store used by this campaign.
func (campaign *Campaign) Repository() artifact.Repository { return campaign.repository }

// Model returns the model bound to the campaign.
func (campaign *Campaign) Model() artifact.ID { return campaign.identity.Model }

// JudgeMedia answers resolved media questions without filing a serving evaluation.
func (campaign *Campaign) JudgeMedia(ctx context.Context, suite CompiledSuite) (artifact.ID, error) {
	b := suite.plan.body
	if campaign.runtime == nil || b.Media == nil || suite.descriptor.Kind != GeneratedAnswerKind || b.ModelDefinition != campaign.identity.Definition || b.RuntimeRecipe != campaign.identity.Recipe || b.Environment != campaign.environment.ID || b.CodeCommit != campaign.commit {
		return artifact.ID{}, errors.New("evaluation: unbound media judgment")
	}
	result, err := executeSuite(ctx, campaign.repository, campaign.runtime, suite)
	return result.Report, err
}
