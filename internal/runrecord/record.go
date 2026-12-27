package runrecord

import (
	"cmp"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/strictjson"
	"overgo/internal/textcheck"
)

const (
	RunMediaType        = "application/vnd.overgo.run+json"
	LegacyRunSchema     = "overgo/run/v1"
	RunSchema           = "overgo/run/v2"
	EvaluationMediaType = "application/vnd.overgo.evaluation+json"
	EvaluationSchema    = "overgo/evaluation/v1"
	// evaluationRunAliasRoot scopes one metric record per run.
	evaluationRunAliasRoot = "evaluation/run/"
)

var (
	runContract = artifact.DocumentContract{
		Kind: artifact.KindRun, MediaType: RunMediaType, Schema: RunSchema,
	}
	legacyRunContract = artifact.DocumentContract{
		Kind: artifact.KindRun, MediaType: RunMediaType, Schema: LegacyRunSchema,
	}
	evaluationContract = artifact.DocumentContract{
		Kind: artifact.KindEvaluation, MediaType: EvaluationMediaType, Schema: EvaluationSchema,
	}
)

var evaluationCodec = sync.OnceValue(func() artifact.DocumentCodec[Evaluation] {
	return artifact.DocumentCodec[Evaluation]{
		Name: "run record evaluation", Contract: evaluationContract,
		Decode: func(data []byte, value *Evaluation) error {
			var body evaluationBody
			if err := strictjson.DecodeBytes(data, &body); err != nil {
				return err
			}
			*value = Evaluation{
				Version: body.Version, Recipe: body.Recipe, Run: body.Run,
				Dataset: body.Dataset, Metrics: body.Metrics, Verification: body.Verification, Units: body.Units,
			}
			return nil
		},
		Encode: evaluationContent, Canonicalize: canonicalizeEvaluation,
		Clone:       artifact.DeepCopy[Evaluation](),
		Identity:    func(value Evaluation) artifact.ID { return value.ID },
		SetIdentity: func(value *Evaluation, id artifact.ID) { value.ID = id },
	}
})

var runCodec = sync.OnceValue(func() artifact.DocumentCodec[Run] {
	return artifact.DocumentCodec[Run]{
		Name: "run record", ContractFor: func(value Run) artifact.DocumentContract {
			return runContractForVersion(value.Version)
		},
		Decode: func(data []byte, value *Run) error {
			var body runBody
			if err := strictjson.DecodeBytes(data, &body); err != nil {
				return err
			}
			*value = Run{
				Version: body.Version, Recipe: body.Recipe, Outcome: body.Outcome,
				Inputs: body.Inputs, Outputs: body.Outputs, Failure: body.Failure,
				CodeCommit: body.CodeCommit, MeasuredNS: body.MeasuredNS, Phases: body.Phases,
			}
			if body.Request != nil {
				value.Request = *body.Request
			}
			if body.Environment != nil {
				value.Environment = *body.Environment
			}
			return nil
		},
		Encode: runContent, Canonicalize: canonicalizeRun, Clone: artifact.DeepCopy[Run](),
		Identity:    func(value Run) artifact.ID { return value.ID },
		SetIdentity: func(value *Run, id artifact.ID) { value.ID = id },
	}
})

// Outcome is the one canonical execution-outcome vocabulary: every
// subsystem expresses how an execution ENDED with these ten members
// and never redefines them. Execution completion stays distinct from
// improvement success -- a succeeded run may still lose its
// improvement comparison.
type Outcome string

const (
	// OutcomeSucceeded reports an execution that completed its contract.
	OutcomeSucceeded Outcome = "succeeded"
	// OutcomeFailed reports an execution that ran and missed its contract.
	OutcomeFailed Outcome = "failed"
	// OutcomeCancelled reports an authority stopping the execution before a verdict.
	OutcomeCancelled Outcome = "cancelled"
	// outcomeCheckpoint reports a gate that published one checkpoint's
	// evidence and stopped before its commit; the step stays open.
	outcomeCheckpoint Outcome = "checkpoint"
	// outcomeRefused reports admission declining to run the execution at all.
	outcomeRefused Outcome = "refused"
	// outcomeSkipped reports scheduling passing over the execution without a verdict.
	outcomeSkipped Outcome = "skipped"
	// outcomeInapplicable reports an execution that ran and authoritatively found no work.
	outcomeInapplicable Outcome = "inapplicable"
	// outcomeSuperseded reports a newer execution replacing this one before it finished.
	outcomeSuperseded Outcome = "superseded"
	// OutcomeInconclusive reports an execution that ended without enough evidence for a verdict.
	OutcomeInconclusive Outcome = "inconclusive"
	// outcomeLost reports admitted work that disappeared without a terminal record.
	outcomeLost Outcome = "lost"
	// OutcomeRecovered reports previously lost work repaired to a terminal state.
	OutcomeRecovered Outcome = "recovered"
)

type Direction string

const (
	DirectionNeutral  Direction = "neutral"
	DirectionMinimize Direction = "minimize"
	DirectionMaximize Direction = "maximize"
)

// Valid says the direction is one a metric is recorded with: better lower or higher, or neutral for a diagnostic that
// judges nothing. One check for every record that keeps a metric (evaluation envelopes, advisories, evaluation's
// acceptance contracts and evidence); a verdict between two readings asks a direction that is not neutral.
func (d Direction) Valid() bool {
	return d == DirectionNeutral || d == DirectionMinimize || d == DirectionMaximize
}

// Advantage returns signed candidate improvement.
func (d Direction) Advantage(candidate, baseline float64) (float64, bool) {
	switch d {
	case DirectionMinimize:
		return baseline - candidate, true
	case DirectionMaximize:
		return candidate - baseline, true
	default:
		var none float64
		return none, false
	}
}

type Run struct {
	Version uint16
	ID      artifact.ID
	Recipe  artifact.ID
	Outcome Outcome
	Inputs  []artifact.ID
	// Request explicitly names the input artifact holding the run's request
	// document, distinct from cited sources such as prompt enhancements (SQA-572).
	Request     artifact.ID
	Outputs     []artifact.ID
	Failure     string
	CodeCommit  string
	Environment artifact.ID
	MeasuredNS  uint64
	Phases      []PhaseMetric
}

type Phase string

const (
	// PhaseLoad is a model's load as its process takes it: weights the page cache lacks are read from disk inside it,
	// so a first load pays the disk's read and nothing reads them ahead of its clock (SQA-789).
	PhaseLoad            Phase = "load"
	phasePromptRender    Phase = "prompt_render"
	PhaseTokenize        Phase = "tokenize"
	PhaseMediaDecode     Phase = "media_decode"
	phaseVision          Phase = "vision"
	PhasePrefill         Phase = "prefill"
	PhaseDecode          Phase = "decode"
	phaseSample          Phase = "sample"
	PhaseForwardBackward Phase = "forward_backward"
	phaseOptimizer       Phase = "optimizer"
	phaseRefresh         Phase = "refresh"
	phaseHostToDevice    Phase = "host_to_device"
	phaseDeviceToHost    Phase = "device_to_host"
	PhasePostprocess     Phase = "postprocess"
	// PhasePrepare is the media recipe node phase for session and
	// conditioning preparation.
	PhasePrepare Phase = "prepare"
	// PhaseIntegrate is the media recipe node phase for the iterative
	// latent integration loop.
	PhaseIntegrate Phase = "integrate"
	// PhaseGenerate is the media recipe node phase for sequence
	// generation.
	PhaseGenerate Phase = "generate"
	PhaseValidate Phase = "validate"
	PhaseBuild    Phase = "build"
	PhaseTest     Phase = "test"
	phaseVet      Phase = "vet"
	phasePackage  Phase = "package"
)

type PhaseMetric struct {
	Phase      Phase  `json:"phase"`
	DurationNS uint64 `json:"duration_ns"`
}

type Metric struct {
	Name      string    `json:"name"`
	Value     float64   `json:"value"`
	Unit      string    `json:"unit,omitzero"`
	Direction Direction `json:"direction"`
}

type Evaluation struct {
	Version uint16
	ID      artifact.ID
	Recipe  artifact.ID
	Run     artifact.ID
	Dataset artifact.ID
	Metrics []Metric
	// Verification is what the store recorded of the model as the reading ended. A record from before this field holds none.
	Verification string
	// Units names the case-to-content membership of a derived suite, absent on older readings.
	Units artifact.ID
}

type runBody struct {
	Version     uint16        `json:"version"`
	Recipe      artifact.ID   `json:"recipe"`
	Outcome     Outcome       `json:"outcome"`
	Inputs      []artifact.ID `json:"inputs,omitempty"`
	Request     *artifact.ID  `json:"request,omitempty"`
	Outputs     []artifact.ID `json:"outputs,omitempty"`
	Failure     string        `json:"failure,omitzero"`
	CodeCommit  string        `json:"code_commit,omitzero"`
	Environment *artifact.ID  `json:"environment,omitempty"`
	MeasuredNS  uint64        `json:"measured_ns,omitzero"`
	Phases      []PhaseMetric `json:"phases,omitempty"`
}

type evaluationBody struct {
	Version uint16      `json:"version"`
	Recipe  artifact.ID `json:"recipe"`
	Run     artifact.ID `json:"run"`
	Dataset artifact.ID `json:"dataset"`
	Metrics []Metric    `json:"metrics"`
	// Verification is left out when empty, so a record from before it keeps its identity.
	Verification string      `json:"verification,omitzero"`
	Units        artifact.ID `json:"units,omitzero"`
}

// PromptEnhancementSchema is the stored schema of a prompt enhancement record
// cited as a source beside a generation run's request (SQA-572).
const PromptEnhancementSchema = "overgo/prompt-enhancement/v1"

// NewRunWithRequest constructs a run record that explicitly names its request
// artifact (which must also appear in inputs for dependency lineage) (SQA-572).
func NewRunWithRequest(
	recipeID artifact.ID,
	outcome Outcome,
	inputs []artifact.ID,
	request artifact.ID,
	outputs []artifact.ID,
	failure string,
) (Run, error) {
	return runCodec().NewInitial(Run{
		Recipe: recipeID, Outcome: outcome,
		Inputs: slices.Clone(inputs), Request: request, Outputs: slices.Clone(outputs), Failure: failure,
	})
}

// ResolveRunRequest reads run's request document: when run.Request is set it
// reads that artifact directly; for legacy runs recorded before Run.Request
// existed it falls back to the first JSON input whose stored schema is not
// PromptEnhancementSchema. Both the workbench (/runs) and sample exporter share
// this single reader (SQA-572).
func ResolveRunRequest(ctx context.Context, reader artifact.Reader, run Run) (artifact.Content, bool, error) {
	if run.Request.Valid() {
		return artifact.ReadContent(ctx, reader, run.Request)
	}
	for _, input := range run.Inputs {
		content, found, err := artifact.ReadContent(ctx, reader, input)
		if err != nil {
			return artifact.Content{}, false, err
		}
		if !found || content.Descriptor.Schema == PromptEnhancementSchema || !strings.Contains(content.Descriptor.MediaType, "json") {
			continue
		}
		return content, true, nil
	}
	return artifact.Content{}, false, nil
}

func NewRun(
	recipeID artifact.ID,
	outcome Outcome,
	inputs, outputs []artifact.ID,
	failure string,
) (Run, error) {
	return runCodec().NewInitial(Run{
		Recipe: recipeID, Outcome: outcome,
		Inputs: slices.Clone(inputs), Outputs: slices.Clone(outputs), Failure: failure,
	})
}

func NewBoundRun(
	recipeID artifact.ID,
	outcome Outcome,
	inputs, outputs []artifact.ID,
	failure, codeCommit string,
	environment artifact.ID,
	measuredNS uint64,
	phases []PhaseMetric,
) (Run, error) {
	return runCodec().New(Run{
		Version: artifact.SecondDocumentVersion, Recipe: recipeID, Outcome: outcome,
		Inputs: slices.Clone(inputs), Outputs: slices.Clone(outputs), Failure: failure,
		CodeCommit: codeCommit, Environment: environment, MeasuredNS: measuredNS,
		Phases: slices.Clone(phases),
	})
}

func ParseRun(content []byte) (Run, error) {
	return runCodec().Parse(content)
}

func RequireRun(ctx context.Context, reader artifact.Reader, id artifact.ID) (Run, error) {
	return runCodec().Require(ctx, reader, id)
}

// RequireExactRun loads a run with exactly the dependency parents and
// produced-by outputs derived from its immutable record. Other children may
// legitimately depend on the run and do not alter its execution authority.
func RequireExactRun(ctx context.Context, reader artifact.Reader, id artifact.ID) (Run, error) {
	return requireExactRun(ctx, reader, id, Run.Lineage)
}

// RequireExactModelRun checks the additional model dependency published
// by an evaluation campaign against its isolated resource observation.
func RequireExactModelRun(ctx context.Context, reader artifact.Reader, id, model artifact.ID) (Run, error) {
	if model.Kind() != artifact.KindModel {
		return Run{}, errors.New("run record: missing campaign model")
	}
	return requireExactRun(ctx, reader, id, func(run Run) []artifact.Lineage { return run.ModelLineage(model) })
}

func requireExactRun(ctx context.Context, reader artifact.Reader, id artifact.ID, lineage func(Run) []artifact.Lineage) (Run, error) {
	run, err := runCodec().Require(ctx, reader, id)
	if err != nil {
		return Run{}, err
	}
	expectedParents := slices.DeleteFunc(lineage(run), func(edge artifact.Lineage) bool {
		return edge.Child != run.ID || edge.Relation != artifact.RelationDependsOn
	})
	parents, err := reader.Parents(ctx, run.ID)
	if err != nil {
		return Run{}, err
	}
	if !sameRunLineage(parents, expectedParents) {
		return Run{}, errors.New("run record: stored run dependency lineage differs")
	}
	children, err := reader.Children(ctx, run.ID)
	if err != nil {
		return Run{}, err
	}
	produced := slices.DeleteFunc(children, func(edge artifact.Lineage) bool {
		return edge.Parent != run.ID || edge.Relation != artifact.RelationProducedBy
	})
	expectedProduced := slices.DeleteFunc(run.Lineage(), func(edge artifact.Lineage) bool {
		return edge.Parent != run.ID || edge.Relation != artifact.RelationProducedBy
	})
	if !sameRunLineage(produced, expectedProduced) {
		return Run{}, errors.New("run record: stored run output lineage differs")
	}
	return run, nil
}

func sameRunLineage(left, right []artifact.Lineage) bool {
	return slices.Equal(canonicalLineage(left), canonicalLineage(right))
}

func canonicalLineage(values []artifact.Lineage) []artifact.Lineage {
	values = slices.Clone(values)
	slices.SortFunc(values, func(left, right artifact.Lineage) int {
		return cmp.Or(
			artifact.CompareID(left.Child, right.Child), artifact.CompareID(left.Parent, right.Parent),
			cmp.Compare(left.Relation, right.Relation),
		)
	})
	return values
}

func (r Run) ValidateIdentity() error {
	return runCodec().ValidateIdentity(r)
}

func (r Run) Content() (artifact.Content, error) {
	return runCodec().Content(r)
}

func (r Run) Lineage() []artifact.Lineage {
	edges := []artifact.Lineage{{
		Child: r.ID, Parent: r.Recipe, Relation: artifact.RelationDependsOn,
	}}
	if r.Version == artifact.SecondDocumentVersion {
		edges = append(edges, artifact.Lineage{
			Child: r.ID, Parent: r.Environment, Relation: artifact.RelationDependsOn,
		})
	}
	for _, input := range r.Inputs {
		edges = append(edges, artifact.Lineage{
			Child: r.ID, Parent: input, Relation: artifact.RelationDependsOn,
		})
	}
	for _, output := range r.Outputs {
		edges = append(edges, artifact.Lineage{
			Child: output, Parent: r.ID, Relation: artifact.RelationProducedBy,
		})
	}
	return edges
}

// ModelLineage includes the model measured by the campaign alongside
// the dependencies and products of the run itself.
func (r Run) ModelLineage(model artifact.ID) []artifact.Lineage {
	return append(r.Lineage(), artifact.Lineage{Child: r.ID, Parent: model, Relation: artifact.RelationDependsOn})
}

func (r Run) Batch(key string) (artifact.Batch, error) {
	return runCodec().Batch(key, r, r.Lineage(), nil)
}

func NewEvaluation(
	recipeID, runID, datasetID artifact.ID,
	metrics []Metric,
) (Evaluation, error) {
	evaluation := Evaluation{
		Version: artifact.InitialDocumentVersion, Recipe: recipeID, Run: runID, Dataset: datasetID,
		Metrics: slices.Clone(metrics),
	}
	return evaluationCodec().New(evaluation)
}

// StateUnread is the state of a reading whose recipe's state the store could not say as its run executed: it earns no
// verified row, where an empty state was taken as a reading from before states were kept (execution-state/do).
const StateUnread = "state unread"

// UnderState is the evaluation as a reading under the state the store recorded of its model.
func (e Evaluation) UnderState(state string) (Evaluation, error) {
	e.Verification = state
	return evaluationCodec().New(e)
}

func ParseEvaluation(content []byte) (Evaluation, error) {
	return evaluationCodec().Parse(content)
}

func RequireEvaluation(ctx context.Context, reader artifact.Reader, id artifact.ID) (Evaluation, error) {
	return evaluationCodec().Require(ctx, reader, id)
}

func (e Evaluation) ValidateIdentity() error {
	return evaluationCodec().ValidateIdentity(e)
}

func (e Evaluation) Content() (artifact.Content, error) {
	return evaluationCodec().Content(e)
}

func (e Evaluation) Lineage() []artifact.Lineage {
	edges := []artifact.Lineage{
		{Child: e.ID, Parent: e.Recipe, Relation: artifact.RelationDependsOn},
		{Child: e.ID, Parent: e.Run, Relation: artifact.RelationDependsOn},
		{Child: e.ID, Parent: e.Dataset, Relation: artifact.RelationDependsOn},
	}
	if e.Units.Valid() {
		edges = append(edges, artifact.Lineage{Child: e.ID, Parent: e.Units, Relation: artifact.RelationDependsOn})
	}
	return edges
}

// EvaluationRunAlias identifies a run's metric record.
func EvaluationRunAlias(run artifact.ID) string { return evaluationRunAliasRoot + run.String() }

func canonicalizeRun(run *Run) error {
	if run == nil || run.Version != artifact.InitialDocumentVersion && run.Version != artifact.SecondDocumentVersion || run.Recipe.Kind() != artifact.KindRecipe {
		return errors.New("run record: invalid run envelope")
	}
	if run.Version == artifact.InitialDocumentVersion {
		if run.CodeCommit != "" || run.Environment.Valid() || run.MeasuredNS != 0 || len(run.Phases) != 0 {
			return errors.New("run record: legacy run carries bound facts")
		}
	} else if !validCodeCommit(run.CodeCommit) || run.Environment.Kind() != artifact.KindEvidence ||
		run.MeasuredNS == 0 || run.MeasuredNS > math.MaxInt64 {
		return errors.New("run record: invalid bound run facts")
	}
	if run.Outcome != OutcomeSucceeded && run.Outcome != OutcomeFailed && run.Outcome != OutcomeCancelled && run.Outcome != outcomeCheckpoint {
		return errors.New("run record: invalid outcome")
	}
	if (run.Outcome == OutcomeSucceeded || run.Outcome == outcomeCheckpoint) && (len(run.Outputs) == 0 || run.Failure != "") {
		return errors.New("run record: invalid successful outcome")
	}
	if run.Outcome == OutcomeFailed && !validLabel(run.Failure) {
		return errors.New("run record: failed outcome requires failure code")
	}
	if run.Outcome == OutcomeCancelled && run.Failure != "" {
		return errors.New("run record: cancelled outcome has failure code")
	}
	if err := canonicalIDs(run.Inputs); err != nil {
		return fmt.Errorf("run record: inputs: %w", err)
	}
	if run.Request.Valid() && !slices.Contains(run.Inputs, run.Request) {
		return errors.New("run record: request artifact must appear in inputs")
	}
	if err := canonicalIDs(run.Outputs); err != nil {
		return fmt.Errorf("run record: outputs: %w", err)
	}
	if err := canonicalizePhases(&run.Phases); err != nil {
		return err
	}
	return nil
}

func canonicalizePhases(phases *[]PhaseMetric) error {
	sort.Slice(*phases, func(i, j int) bool { return (*phases)[i].Phase < (*phases)[j].Phase })
	var total uint64
	for index, metric := range *phases {
		if !validPhase(metric.Phase) || metric.DurationNS == 0 || metric.DurationNS > math.MaxInt64 ||
			index > 0 && (*phases)[index-1].Phase == metric.Phase || total > math.MaxInt64-metric.DurationNS {
			return errors.New("run record: invalid phase metric")
		}
		total += metric.DurationNS
	}
	return nil
}

func validPhase(phase Phase) bool {
	switch phase {
	case PhaseLoad, phasePromptRender, PhaseTokenize, PhaseMediaDecode, phaseVision,
		PhasePrefill, PhaseDecode, phaseSample, PhaseForwardBackward, phaseOptimizer,
		phaseRefresh, phaseHostToDevice, phaseDeviceToHost, PhasePostprocess,
		PhasePrepare, PhaseIntegrate, PhaseGenerate:
		return true
	case PhaseValidate, PhaseBuild, PhaseTest, phaseVet, phasePackage:
		return true
	default:
		return false
	}
}

func validCodeCommit(value string) bool {
	return validLowerHexDigest(value, sha1.Size, sha256.Size)
}

func validLowerHexDigest(value string, sizes ...int) bool {
	decoded, err := hex.DecodeString(value)
	return err == nil && value == strings.ToLower(value) && slices.Contains(sizes, len(decoded))
}

func canonicalizeEvaluation(evaluation *Evaluation) error {
	if evaluation == nil || evaluation.Version != artifact.InitialDocumentVersion ||
		evaluation.Recipe.Kind() != artifact.KindRecipe || evaluation.Run.Kind() != artifact.KindRun ||
		evaluation.Dataset.Kind() != artifact.KindDataset || len(evaluation.Metrics) == 0 ||
		evaluation.Units != (artifact.ID{}) && evaluation.Units.Kind() != artifact.KindDatasetShard {
		return errors.New("run record: invalid evaluation envelope")
	}
	for _, metric := range evaluation.Metrics {
		if !validLabel(metric.Name) || !validUnit(metric.Unit) ||
			!checked.Finite64(metric.Value) ||
			!metric.Direction.Valid() {
			return errors.New("run record: invalid metric")
		}
	}
	sort.Slice(evaluation.Metrics, func(i, j int) bool {
		return evaluation.Metrics[i].Name < evaluation.Metrics[j].Name
	})
	if len(slices.CompactFunc(evaluation.Metrics, func(left, right Metric) bool {
		return left.Name == right.Name
	})) != len(evaluation.Metrics) {
		return errors.New("run record: duplicate metric")
	}
	return nil
}

func validLabel(value string) bool {
	return textcheck.LowerIdentifier(value, len(value))
}

func validUnit(value string) bool {
	return value == "" || textcheck.Bounded(value, len(value), "\r\n")
}

func validText(value string) bool {
	return textcheck.Bounded(value, len(value), "\x00\r\n")
}

func canonicalIDs(ids []artifact.ID) error {
	for _, id := range ids {
		if !id.Valid() {
			return errors.New("invalid artifact identity")
		}
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i].String() < ids[j].String() })
	if len(slices.Compact(ids)) != len(ids) {
		return errors.New("duplicate artifact identity")
	}
	return nil
}

func runContent(run Run) ([]byte, error) {
	var environment *artifact.ID
	if run.Version == artifact.SecondDocumentVersion {
		environment = artifact.IDPointer(run.Environment)
	}
	var request *artifact.ID
	if run.Request.Valid() {
		request = artifact.IDPointer(run.Request)
	}
	content, err := json.Marshal(runBody{
		Version: run.Version, Recipe: run.Recipe, Outcome: run.Outcome,
		Inputs: run.Inputs, Request: request, Outputs: run.Outputs, Failure: run.Failure,
		CodeCommit: run.CodeCommit, Environment: environment,
		MeasuredNS: run.MeasuredNS, Phases: run.Phases,
	})
	if err != nil {
		return nil, fmt.Errorf("run record: encode run: %w", err)
	}
	return content, nil
}

func evaluationContent(evaluation Evaluation) ([]byte, error) {
	content, err := json.Marshal(evaluationBody{
		Version: evaluation.Version, Recipe: evaluation.Recipe, Run: evaluation.Run,
		Dataset: evaluation.Dataset, Metrics: evaluation.Metrics, Verification: evaluation.Verification, Units: evaluation.Units,
	})
	if err != nil {
		return nil, fmt.Errorf("run record: encode evaluation: %w", err)
	}
	return content, nil
}

func runContractForVersion(version uint16) artifact.DocumentContract {
	if version == artifact.InitialDocumentVersion {
		return legacyRunContract
	}
	return runContract
}
