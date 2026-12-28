package runrecord

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
)

const (
	ServingObservationMediaType = "application/vnd.overgo.serving-observation+json"
	ServingObservationSchema    = "overgo/serving-observation/v1"
	// ServingAttemptAliasRoot scopes current serving attempts.
	ServingAttemptAliasRoot = "serving/attempt/"
)

var servingObservationCodec = sync.OnceValue(func() artifact.DocumentCodec[ServingObservation] {
	return artifact.JSONDocumentCodec(
		"serving observation", artifact.KindEvidence, ServingObservationMediaType, ServingObservationSchema,
		canonicalizeServingObservation,
		func(value ServingObservation) artifact.ID { return value.ID },
		func(value *ServingObservation, id artifact.ID) { value.ID = id },
	)
})

type ServingHardwareStage string

const (
	ServingHardwareStart   ServingHardwareStage = "start"
	ServingHardwarePrefill ServingHardwareStage = "prefill"
	ServingHardwareFinish  ServingHardwareStage = "finish"
)

// ServingHardwareSample defines lifecycle-bound device allocation state.
type ServingHardwareSample struct {
	Stage                           ServingHardwareStage `json:"stage"`
	ElapsedNS                       uint64               `json:"elapsed_ns"`
	DeviceCurrentBytes              uint64               `json:"device_current_bytes"`
	DevicePeakBytes                 uint64               `json:"device_peak_bytes"`
	DeviceAllocations               uint64               `json:"device_allocations"`
	DeviceExpertBytes               uint64               `json:"device_expert_bytes,omitzero"`
	DevicePeakWithoutFillingExperts uint64               `json:"device_peak_without_filling_experts,omitzero"`
}

// SampleServingMemory records a stage's physical ledger and the independent peak excluding slots sized from free memory.
func SampleServingMemory(stage ServingHardwareStage, elapsed uint64, stats devicestats.MemoryStats) ServingHardwareSample {
	return ServingHardwareSample{
		Stage: stage, ElapsedNS: elapsed, DeviceCurrentBytes: stats.CurrentBytes, DevicePeakBytes: stats.PeakBytes,
		DeviceAllocations: stats.Allocations, DeviceExpertBytes: stats.ExpertBytes,
		DevicePeakWithoutFillingExperts: stats.PeakWithoutFillingExperts,
	}
}

// ServingUsage defines payload-free request accounting. CachedTokens is how
// many of the input tokens a prompt cache answered, which no prefill read.
type ServingUsage struct {
	InputTokens  uint64 `json:"input_tokens,omitzero"`
	CachedTokens uint64 `json:"cached_tokens,omitzero"`
	OutputTokens uint64 `json:"output_tokens,omitzero"`
	InputBytes   uint64 `json:"input_bytes,omitzero"`
	OutputBytes  uint64 `json:"output_bytes,omitzero"`
}

// ServingResources defines observed memory and transfer facts.
type ServingResources struct {
	// A legacy peak without its accounting or request has no comparison.
	PeakHostBytes   uint64      `json:"peak_host_bytes,omitzero"`
	HostPeakMethod  string      `json:"host_peak_method,omitzero"`
	HostPeakRequest artifact.ID `json:"host_peak_request,omitzero"`

	PeakDeviceBytes   uint64 `json:"peak_device_bytes,omitzero"`
	HostToDeviceBytes uint64 `json:"host_to_device_bytes,omitzero"`
	DeviceToHostBytes uint64 `json:"device_to_host_bytes,omitzero"`
}

// FamilyRequest identifies a repeated, rendered benchmark request without
// storing the prompt or answer. Mix binds the full ordered set. A different
// template is a different request even when it emits the same bytes.
type FamilyRequest struct {
	Family      string      `json:"family"`
	Case        artifact.ID `json:"case"`
	Template    artifact.ID `json:"template"`
	Prompt      artifact.ID `json:"prompt"`
	Tokens      artifact.ID `json:"tokens"`
	InputTokens int         `json:"input_tokens"`
	MaxTokens   int         `json:"max_tokens"`
	Protocol    string      `json:"protocol"`
	Temperature float32     `json:"temperature"`
	TopK        int         `json:"top_k"`
	Seed        int64       `json:"seed"`
	Mix         artifact.ID `json:"mix,omitzero"`
}

// ServingObservation defines one recipe-bound serving attempt.
type ServingObservation struct {
	LoopCount         uint32                   `json:"loop_count,omitzero"`
	LoopCache         string                   `json:"loop_cache,omitzero"`
	Version           uint16                   `json:"version"`
	Model             artifact.ID              `json:"model"`
	Recipe            artifact.ID              `json:"recipe"`
	Environment       artifact.ID              `json:"environment"`
	Operation         artifact.ID              `json:"operation,omitzero"`
	Run               artifact.ID              `json:"run,omitzero"`
	Previous          artifact.ID              `json:"previous,omitzero"`
	Compatibility     artifact.ID              `json:"compatibility,omitzero"`
	Attempt           uint32                   `json:"attempt,omitzero"`
	Task              recipe.Task              `json:"task"`
	RealizedResidency recipe.RealizedResidency `json:"realized_residency,omitzero"`
	// Verification is what the store recorded of the model as the attempt ended, so a recipe activated later does not
	// verify an attempt made before it. A record from before this field holds none.
	Verification  string  `json:"verification,omitzero"`
	Outcome       Outcome `json:"outcome"`
	StartedUnixNS int64   `json:"started_unix_ns"`
	MeasuredNS    uint64  `json:"measured_ns"`
	// SessionReused says the attempt was timed again on a model it had loaded and served: the warm request's second
	// reading, or a longer prompt read after one unmeasured prompt of its size.
	SessionReused bool                    `json:"session_reused,omitzero"`
	FamilyRequest *FamilyRequest          `json:"family_request,omitempty"`
	FirstTokenNS  uint64                  `json:"first_token_ns,omitzero"`
	Usage         ServingUsage            `json:"usage"`
	Resources     ServingResources        `json:"resources"`
	Phases        []PhaseMetric           `json:"phases,omitempty"`
	Hardware      []ServingHardwareSample `json:"hardware,omitempty"`
	Failure       string                  `json:"failure,omitzero"`
	// Lost names, each in words, what the attempt's record lost: a hardware sample the device gave no reading of, an
	// attempt that lost one holding no sample and no peak, so no reader takes a peak lower than the one it held; its
	// serving policy where it could not be bound; and an attempt its server measured before it whose record was lost.
	// A record from before this field, and an attempt that lost nothing, holds none.
	Lost []string `json:"lost,omitempty"`
	// UserSize marks an attempt at the size a person asks for, beside the small request a model's cells time.
	UserSize bool `json:"user_size,omitzero"`
	// Preset is what a generated picture or clip ran: its size, steps, guidance, sampler and shift. A record from before
	// this field, and an attempt that generates no picture or clip, holds none.
	Preset media.Preset `json:"preset,omitzero"`
	// Encoding is the program that wrote a clip's bytes, the FFmpeg executable's identity and its arguments. A record
	// from before this field, a GIF overgo writes itself, and an answer read back from the store hold none.
	Encoding media.Encoding `json:"encoding,omitzero"`
	// Stages are where a measured request's wall went: each part its path names (processmeasure.Stage), and what none
	// names as one more, so they sum to it. A record from before this field, and an attempt no ledger timed, holds none.
	Stages []processmeasure.Part `json:"stages,omitempty"`
	// CodeCommit is the commit the attempt ran (RunningCommit). A record from before this field holds none.
	CodeCommit string `json:"code_commit,omitzero"`
	// Policy is the runtime policy the attempt ran under, the model's declared sampling overlaid on the catalog's, which the
	// recipe's identity does not carry and a later declaration can change. A record from before this field holds none.
	Policy artifact.ID `json:"policy,omitzero"`
	// LoadCache is the page-cache state the attempt's load started from, which its measuring process set. A record from
	// before this field, and an attempt whose process dropped nothing, holds none.
	LoadCache LoadCache `json:"load_cache,omitzero"`
	// Causal explains why the serving execution occurred.
	Causal *CausalContext `json:"causal,omitempty"`
	ID     artifact.ID    `json:"-"`
}

// LoadCache is the page-cache state a measured load started from: the bytes of the files the load reads, which the
// measuring process dropped from the page cache before the load's clock, and how many of those bytes were resident
// after the drop, as a dirty page or another process's mapping keeps them. EncodedBytes is how many of the files' bytes
// their filesystem stores encoded (processmeasure.StoredEncoded): a load from a dropped start reads those many times
// slower than plain ones once memory is short, so a slow load's record says whether its files were such.
type LoadCache struct {
	FileBytes     uint64 `json:"file_bytes"`
	ResidentBytes uint64 `json:"resident_bytes"`
	EncodedBytes  uint64 `json:"encoded_bytes,omitempty"`
}

// LoadStart names the state a load started from (LoadCache.Start): a load's timing is compared only with timings of
// loads that started from the same one. None is the state of a load whose attempt records none, as the work before it
// left the cache.
type LoadStart string

const (
	// LoadStartDropped is a load that started with none of its files' bytes resident.
	LoadStartDropped LoadStart = "dropped"
	// LoadStartResident is a load some of whose files' bytes stayed resident through the drop: no load from dropped files.
	LoadStartResident LoadStart = "partly resident"
)

// Start is the state the load started from: none where the attempt recorded no drop.
func (cache LoadCache) Start() LoadStart {
	switch {
	case cache == LoadCache{}:
		return ""
	case cache.ResidentBytes == 0:
		return LoadStartDropped
	}
	return LoadStartResident
}

func ParseServingObservation(content []byte) (ServingObservation, error) {
	return servingObservationCodec().Parse(content)
}

// Clears says value, its recipe's newest success, ends failure, an older failure of the recipe, in the recipe's
// failure rate: it ran other code than failure did, or one of them names no commit and so says nothing of its code. A
// recipe failing on and off under one commit is not cleared by its successes. The scorecard's failure tally and the
// findings ledger's proposed closures read this one rule.
func (value ServingObservation) Clears(failure ServingObservation) bool {
	return value.CodeCommit == "" || value.CodeCommit != failure.CodeCommit
}

// RequireServingObservation returns a validated repository record.
func RequireServingObservation(ctx context.Context, reader artifact.Reader, id artifact.ID) (ServingObservation, error) {
	return servingObservationCodec().Require(ctx, reader, id)
}

// ReadServingObservation reads the serving observation id names, and whether the store holds it.
func ReadServingObservation(ctx context.Context, reader artifact.Reader, id artifact.ID) (ServingObservation, bool, error) {
	return servingObservationCodec().Read(ctx, reader, id)
}

// RequireServingAttemptObservation loads one serving fact and proves that its
// operation and attempt ordinal select that exact immutable fact. Callers that
// only need to inspect historical content may continue to use
// RequireServingObservation.
func RequireServingAttemptObservation(
	ctx context.Context,
	reader artifact.Reader,
	id artifact.ID,
) (ServingObservation, error) {
	observation, err := RequireServingObservation(ctx, reader, id)
	if err != nil {
		return ServingObservation{}, err
	}
	if !observation.Operation.Valid() {
		return ServingObservation{}, errors.New("run record: serving observation has no operation binding")
	}
	current, found, err := artifact.ResolveAlias(ctx, reader, observation.AttemptAlias())
	if err != nil {
		return ServingObservation{}, err
	}
	if !found || current != observation.ID {
		return ServingObservation{}, errors.New("run record: serving observation differs from the operation attempt authority")
	}
	return observation, nil
}

func (value ServingObservation) Content() (artifact.Content, error) {
	return servingObservationCodec().Content(value)
}

func (value ServingObservation) Lineage() []artifact.Lineage {
	parents := []artifact.ID{value.Model, value.Recipe, value.Environment}
	if value.FamilyRequest != nil {
		parents = append(parents, value.FamilyRequest.Case)
	}
	for _, parent := range []artifact.ID{value.Previous, value.Compatibility} {
		if parent.Valid() {
			parents = append(parents, parent)
		}
	}
	if value.Run.Valid() {
		parents = append(parents, value.Run)
	}
	return artifact.DependencyLineage(value.ID, parents...)
}

// AttemptAlias is the one name under ServingAttemptAliasRoot that binds the
// observation as a serving attempt: its operation's attempt, or its own
// identity where no operation binds it. Batch binds it once and nothing
// moves or removes it; an observation committed without it is evidence of
// another record (a gate's proof), not serving activity.
func (value ServingObservation) AttemptAlias() string {
	if value.Operation.Valid() {
		return indexedAlias(ServingAttemptAliasRoot, value.Operation, value.Attempt)
	}
	return ServingAttemptAliasRoot + value.ID.String()
}

func (value ServingObservation) Batch(key string) (artifact.Batch, error) {
	batch, err := servingObservationCodec().Batch(key, value, value.Lineage(), []artifact.AliasBinding{{Name: value.AttemptAlias(), Target: value.ID}})
	if err != nil {
		return artifact.Batch{}, err
	}
	if err := BindCausality(&batch, value.ID, value.Causal); err != nil {
		return artifact.Batch{}, err
	}
	return batch, nil
}

// NewServingObservation validates and identifies one immutable serving fact
// without committing it, allowing callers to publish a larger atomic graph.
func NewServingObservation(value ServingObservation) (ServingObservation, error) {
	return servingObservationCodec().NewInitial(value)
}

// PublishServingObservation identifies and commits one serving fact.
func PublishServingObservation(ctx context.Context, repository artifact.Repository, value ServingObservation) (ServingObservation, error) {
	if ctx == nil || repository == nil {
		return ServingObservation{}, errors.New("run record: serving observation repository is absent")
	}
	identified, err := NewServingObservation(value)
	if err != nil {
		return ServingObservation{}, err
	}
	if err := validateServingAttempt(ctx, repository, identified); err != nil {
		return ServingObservation{}, err
	}
	batch, err := identified.Batch("serving/observation/" + identified.ID.String())
	if err != nil {
		return ServingObservation{}, err
	}
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil {
		return ServingObservation{}, err
	}
	return identified, nil
}

func validateServingAttempt(ctx context.Context, reader artifact.Reader, value ServingObservation) error {
	if !value.Previous.Valid() {
		return nil
	}
	previous, err := RequireServingObservation(ctx, reader, value.Previous)
	if err != nil {
		return err
	}
	previousAttempt := value.Attempt
	previousAttempt--
	previousID, found, err := artifact.ResolveAlias(ctx, reader, indexedAlias(ServingAttemptAliasRoot, value.Operation, previousAttempt))
	if err != nil || !found || previousID != value.Previous {
		return errors.Join(errors.New("run record: previous serving attempt differs"), err)
	}
	nextAttempt := previous.Attempt
	nextAttempt++
	if previous.Outcome != OutcomeFailed || value.Attempt != nextAttempt ||
		value.Operation != previous.Operation || value.Task != previous.Task ||
		value.Environment != previous.Environment {
		return errors.New("run record: serving attempt chain differs")
	}
	return nil
}

func canonicalizeServingObservation(value *ServingObservation) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Model.Kind() != artifact.KindModel ||
		value.Recipe.Kind() != artifact.KindRecipe || value.Environment.Kind() != artifact.KindEvidence ||
		!value.Task.Valid() || value.RealizedResidency != "" && !value.RealizedResidency.Valid() ||
		value.StartedUnixNS <= 0 || value.MeasuredNS > math.MaxInt64 {
		return errors.New("run record: invalid serving observation authority")
	}
	if value.LoopCount != 0 || value.LoopCache != "" {
		if value.Task != recipe.TaskInference || value.LoopCount == 0 || value.LoopCache != "per_loop" && value.LoopCache != "last_loop" {
			return errors.New("run record: invalid inference loop schedule")
		}
	}
	if value.Policy.Valid() && value.Policy.Kind() != artifact.KindProfile {
		return errors.New("run record: invalid serving policy")
	}
	if r := value.FamilyRequest; r != nil {
		if value.Task != recipe.TaskInference || value.UserSize || value.LoadCache != (LoadCache{}) || !validLabel(r.Family) || r.Case.Kind() != artifact.KindDatasetShard ||
			r.Template.Kind() != artifact.KindProfile || r.Prompt.Kind() != artifact.KindEvidence || r.Tokens.Kind() != artifact.KindEvidence ||
			r.Mix.Kind() != artifact.KindProfile || r.Protocol == "" || r.InputTokens < 1 || r.MaxTokens < 2 ||
			value.Outcome == OutcomeSucceeded && (!value.SessionReused || value.FirstTokenNS == 0 || value.FirstTokenNS >= value.MeasuredNS ||
				value.Usage.InputTokens != uint64(r.InputTokens) || value.Usage.OutputTokens != uint64(r.MaxTokens) || value.Usage.CachedTokens > value.Usage.InputTokens) {
			return errors.New("run record: invalid family request or incomplete warm reading")
		}
	}
	if value.Operation.Valid() && (value.Operation.Kind() != artifact.KindEvidence || value.Operation == value.Environment) {
		return errors.New("run record: invalid serving operation")
	}
	if value.Previous.Valid() && (value.Previous.Kind() != artifact.KindEvidence || !value.Operation.Valid() ||
		value.Previous == value.Operation || value.Previous == value.Environment || value.Attempt == 0) ||
		!value.Previous.Valid() && value.Attempt != 0 {
		return errors.New("run record: invalid serving attempt")
	}
	if value.Compatibility.Valid() && (value.Compatibility.Kind() != artifact.KindEvidence ||
		value.Compatibility == value.Operation || value.Compatibility == value.Environment || value.Compatibility == value.Previous) {
		return errors.New("run record: invalid serving compatibility")
	}
	if value.Run.Valid() && value.Run.Kind() != artifact.KindRun {
		return errors.New("run record: invalid serving run")
	}
	switch value.Outcome {
	case OutcomeSucceeded:
		if value.Failure != "" {
			return errors.New("run record: successful serving observation has failure")
		}
	case OutcomeFailed:
		if !validLabel(value.Failure) {
			return errors.New("run record: failed serving observation needs failure code")
		}
	case OutcomeCancelled:
		if value.Failure != "" {
			return errors.New("run record: cancelled serving observation has failure")
		}
	default:
		return errors.New("run record: invalid serving outcome")
	}
	if err := errors.Join(canonicalizePhases(&value.Phases), validCausal(value.Causal)); err != nil {
		return err
	}
	if slices.ContainsFunc(value.Lost, func(lost string) bool { return strings.TrimSpace(lost) == "" }) {
		return errors.New("run record: a serving observation names a loss in no words")
	}
	var elapsed uint64
	var previousStage ServingHardwareStage
	for index, sample := range value.Hardware {
		if !servingHardwareStageFollows(previousStage, sample.Stage) ||
			sample.DeviceCurrentBytes > sample.DevicePeakBytes || sample.ElapsedNS > value.MeasuredNS ||
			sample.DeviceExpertBytes > sample.DeviceCurrentBytes || sample.DevicePeakWithoutFillingExperts > sample.DevicePeakBytes ||
			sample.DevicePeakWithoutFillingExperts != 0 && sample.DevicePeakWithoutFillingExperts < sample.DeviceCurrentBytes-sample.DeviceExpertBytes ||
			index > 0 && sample.ElapsedNS < elapsed {
			return errors.New("run record: invalid serving hardware sample")
		}
		previousStage, elapsed = sample.Stage, sample.ElapsedNS
	}
	return nil
}

func servingHardwareStageFollows(previous, next ServingHardwareStage) bool {
	switch previous {
	case "":
		return next == ServingHardwareStart || next == ServingHardwarePrefill || next == ServingHardwareFinish
	case ServingHardwareStart:
		return next == ServingHardwarePrefill || next == ServingHardwareFinish
	case ServingHardwarePrefill:
		return next == ServingHardwareFinish
	default:
		return false
	}
}
