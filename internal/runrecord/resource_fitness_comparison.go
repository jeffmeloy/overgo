package runrecord

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sort"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

const (
	// MaximumAttemptPopulation bounds one deterministic in-memory population
	// of attempt records or per-attempt evidence reads.
	MaximumAttemptPopulation = 4096

	// resourceFitnessComparisonMediaType identifies an immutable multi-lane
	// resource comparison.
	resourceFitnessComparisonMediaType = "application/vnd.overgo.resource-fitness-comparison+json"
	// resourceFitnessComparisonSchema identifies the comparison wire contract.
	resourceFitnessComparisonSchema = "overgo/resource-fitness-comparison/v1"

	// ResourceLaneAgent is the canonical agent-work lane token.
	ResourceLaneAgent = "agent"
	// ResourceLaneEvaluation is the canonical evaluation-work lane token.
	ResourceLaneEvaluation = "evaluation"
	// ResourceLaneTool is the canonical tool-work lane token.
	ResourceLaneTool = "tool"
)

// ResourceFitnessLane binds one comparable subsystem lane to exact baseline
// and candidate observation streams. RequiredMetrics is the minimum metric
// contract; both streams must additionally expose the same complete sample
// protocol and metric keysets, and every observed metric is compared.
//
// Repeats are further measurements of the baseline under the identical
// protocol. Together with the baseline they define the lane's NoiseEnvelope:
// per metric, the spread (max minus min) the same work showed across the
// repeated runs -- measured, never a knob, as in the descendant-improvement
// contract. A candidate regresses a metric only beyond the baseline plus that
// envelope, and improves it strictly only beyond the baseline minus it. With
// no repeats the envelope is zero and any increase is a regression. The
// envelope is a small-sample order-statistic band: a min-max band from n
// identical runs contains a further identical run with
// probability (n-1)/(n+1), so the number of repeats, not a constant, sets
// how often an unchanged workload is refused.
type ResourceFitnessLane struct {
	Name                string              `json:"name"`
	RequiredMetrics     []ResourceMetric    `json:"required_metrics,omitempty"`
	RequireInteractions bool                `json:"require_interactions,omitzero"`
	Baseline            ObservationStream   `json:"baseline"`
	Repeats             []ObservationStream `json:"repeats,omitempty"`
	Candidate           ObservationStream   `json:"candidate"`
	NoiseEnvelope       []ResourceMeasure   `json:"noise_envelope,omitempty"`
	StrictMetrics       []ResourceMeasure   `json:"strict_metrics,omitempty"`
	StrictInteractions  *InteractionWork    `json:"strict_interactions,omitempty"`
}

// ResourceFitnessComparison is an immutable no-regression proof over every
// declared workload/surface lane. Construction refuses missing observations,
// incomparable metric keysets, or any candidate resource/interaction increase.
// StrictImprovement reports whether at least one compared dimension decreased
// where the lane observes what that gain could have been bought with
// (tradedResources).
type ResourceFitnessComparison struct {
	Version           uint16                `json:"version"`
	Lanes             []ResourceFitnessLane `json:"lanes"`
	StrictImprovement bool                  `json:"strict_improvement"`
	ID                artifact.ID           `json:"-"`
}

var resourceFitnessComparisonCodec = sync.OnceValue(func() artifact.DocumentCodec[ResourceFitnessComparison] {
	return artifact.JSONDocumentCodec(
		"run record resource fitness comparison", artifact.KindEvidence,
		resourceFitnessComparisonMediaType, resourceFitnessComparisonSchema,
		canonicalizeResourceFitnessComparison,
		func(value ResourceFitnessComparison) artifact.ID { return value.ID },
		func(value *ResourceFitnessComparison, id artifact.ID) { value.ID = id },
	)
})

// newResourceFitnessComparison validates, orders, and identifies one
// structurally canonical multi-lane comparison. It does not have a Reader and
// therefore cannot prove that the embedded stream aggregates match their raw
// chunks. Producers should use CompareResourceFitness; consumers should use
// RequireResourceFitnessComparison.
func newResourceFitnessComparison(lanes []ResourceFitnessLane) (ResourceFitnessComparison, error) {
	return resourceFitnessComparisonCodec().NewInitial(ResourceFitnessComparison{
		Lanes: cloneResourceFitnessLanes(lanes),
	})
}

// CompareResourceFitness constructs a comparison only after replaying every
// endpoint from its exact immutable summary head and reading the run each
// endpoint's attempt is, where it is one (completedRun): every such run
// succeeded, in the environment its stream names, timing the phases the
// baseline's timed. Current attempt aliases are deliberately irrelevant.
func CompareResourceFitness(
	ctx context.Context,
	reader artifact.Reader,
	lanes []ResourceFitnessLane,
) (ResourceFitnessComparison, error) {
	value, err := newResourceFitnessComparison(lanes)
	if err != nil {
		return ResourceFitnessComparison{}, err
	}
	if err := verifyResourceFitnessComparisonSources(ctx, reader, value); err != nil {
		return ResourceFitnessComparison{}, err
	}
	return value, nil
}

func verifyResourceFitnessComparisonSources(
	ctx context.Context,
	reader artifact.Reader,
	value ResourceFitnessComparison,
) error {
	if ctx == nil || reader == nil {
		return errors.New("run record: resource fitness comparison source reader is absent")
	}
	for _, lane := range value.Lanes {
		_, baselineCostObserved := lane.Baseline.Aggregate.Measure(ResourceCostUnits)
		_, candidateCostObserved := lane.Candidate.Aggregate.Measure(ResourceCostUnits)
		if slices.Contains(lane.RequiredMetrics, ResourceCostUnits) || baselineCostObserved || candidateCostObserved {
			provider := lane.Baseline.Scope.Provider
			if !provider.Valid() {
				return fmt.Errorf("run record: resource fitness lane %q cost provider is absent", lane.Name)
			}
			if _, err := RequireCapabilityIdentity(ctx, reader, provider); err != nil {
				return errors.Join(err, fmt.Errorf("run record: resource fitness lane %q cost provider is not an exact capability", lane.Name))
			}
		}
		var control Run
		for index, endpoint := range lane.endpoints() {
			head := endpoint.stream.SummaryIDs[len(endpoint.stream.SummaryIDs)-1]
			replayed, requireErr := RequireObservationStream(
				ctx, reader, endpoint.stream.Scope.Attempt, head,
				ObservationStreamBounds{
					MaxChunks:   len(endpoint.stream.SummaryIDs),
					MaxRawBytes: endpoint.stream.Coverage.RawBytes,
				},
			)
			if requireErr != nil || !reflect.DeepEqual(replayed, endpoint.stream) {
				return errors.Join(
					requireErr,
					fmt.Errorf("run record: resource fitness lane %q %s stream differs from exact sources", lane.Name, endpoint.name),
				)
			}
			if endpoint.stream.Scope.Attempt.Kind() != artifact.KindRun {
				continue
			}
			run, err := completedRun(ctx, reader, lane.Name, endpoint)
			if err != nil {
				return err
			}
			if index == 0 {
				control = run
			} else if !slices.EqualFunc(control.Phases, run.Phases, func(timed, other PhaseMetric) bool { return timed.Phase == other.Phase }) {
				return fmt.Errorf("run record: resource fitness lane %q %s run timed other phases than the baseline's: what one timed the other did outside its clock", lane.Name, endpoint.name)
			}
		}
	}
	return nil
}

// completedRun is the run an endpoint's stream is bound to, read to judge what the stream measured: a run that did not
// succeed measured no completed work, however short its wall, and a stream that names another environment than its
// run ran in carries that environment's timing into the lane.
func completedRun(ctx context.Context, reader artifact.Reader, lane string, endpoint resourceFitnessEndpoint) (Run, error) {
	run, err := RequireRun(ctx, reader, endpoint.stream.Scope.Attempt)
	if err != nil {
		return Run{}, errors.Join(err, fmt.Errorf("run record: resource fitness lane %q %s run is not readable", lane, endpoint.name))
	}
	if run.Outcome != OutcomeSucceeded {
		return Run{}, fmt.Errorf("run record: resource fitness lane %q %s run did not succeed: it ended %s", lane, endpoint.name, run.Outcome)
	}
	if run.Environment.Valid() && run.Environment != endpoint.stream.Scope.Hardware {
		return Run{}, fmt.Errorf("run record: resource fitness lane %q %s stream names environment %s, and its run ran in %s", lane, endpoint.name, endpoint.stream.Scope.Hardware, run.Environment)
	}
	return run, nil
}

// resourceFitnessEndpoint names one observation stream of a lane.
type resourceFitnessEndpoint struct {
	name   string
	stream ObservationStream
}

// endpoints lists every stream the lane judges: the baseline, each repeat
// of it, and the candidate.
func (lane ResourceFitnessLane) endpoints() []resourceFitnessEndpoint {
	endpoints := make([]resourceFitnessEndpoint, 0, len(lane.Repeats)+2)
	endpoints = append(endpoints, resourceFitnessEndpoint{name: "baseline", stream: lane.Baseline})
	for index, repeat := range lane.Repeats {
		endpoints = append(endpoints, resourceFitnessEndpoint{name: fmt.Sprintf("repeat %d", index+1), stream: repeat})
	}
	return append(endpoints, resourceFitnessEndpoint{name: "candidate", stream: lane.Candidate})
}

func canonicalizeResourceFitnessComparison(value *ResourceFitnessComparison) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || len(value.Lanes) == 0 ||
		len(value.Lanes) > MaximumAttemptPopulation {
		return errors.New("run record: invalid resource fitness comparison")
	}
	value.Lanes = cloneResourceFitnessLanes(value.Lanes)
	sort.Slice(value.Lanes, func(i, j int) bool { return value.Lanes[i].Name < value.Lanes[j].Name })
	seenAttempts := make(map[artifact.ID]struct{}, len(value.Lanes)+len(value.Lanes))
	strict := false
	for index := range value.Lanes {
		lane := &value.Lanes[index]
		if index > 0 && value.Lanes[index-1].Name == lane.Name {
			return errors.New("run record: duplicate resource fitness lane")
		}
		if err := canonicalizeResourceFitnessLane(lane); err != nil {
			return err
		}
		for _, endpoint := range lane.endpoints() {
			attempt := endpoint.stream.Scope.Attempt
			if _, duplicate := seenAttempts[attempt]; duplicate {
				return errors.New("run record: resource fitness attempt is reused across lanes")
			}
			seenAttempts[attempt] = struct{}{}
		}
		strict = strict || len(lane.StrictMetrics) != 0 || lane.StrictInteractions != nil
	}
	value.StrictImprovement = strict
	return nil
}

func canonicalizeResourceFitnessLane(lane *ResourceFitnessLane) error {
	if lane == nil || !validLabel(lane.Name) {
		return errors.New("run record: invalid resource fitness lane")
	}
	lane.RequiredMetrics = slices.Clone(lane.RequiredMetrics)
	slices.Sort(lane.RequiredMetrics)
	for index, metric := range lane.RequiredMetrics {
		if !metric.Valid() || index > 0 && lane.RequiredMetrics[index-1] == metric {
			return fmt.Errorf("run record: invalid required resource metric in lane %q", lane.Name)
		}
	}
	if len(lane.RequiredMetrics) == 0 && !lane.RequireInteractions {
		return fmt.Errorf("run record: resource fitness lane %q has no comparison contract", lane.Name)
	}
	lane.Repeats = slices.Clone(lane.Repeats)
	if len(lane.Repeats)+2 > MaximumAttemptPopulation {
		return fmt.Errorf("run record: resource fitness lane %q repeats exceed the attempt population", lane.Name)
	}
	endpoints := lane.endpoints()
	baselineScope := lane.Baseline.Scope
	// Legacy serving streams remain readable, but an unknown or changed
	// execution path cannot establish a matched performance improvement.
	if baselineScope.Surface == SurfaceServing && !baselineScope.RealizedResidency.Valid() {
		return fmt.Errorf("run record: resource fitness lane %q lacks realized serving residency", lane.Name)
	}
	baselineMeasures := lane.Baseline.Aggregate.Measures
	seenAttempts := make(map[artifact.ID]struct{}, len(endpoints))
	for _, endpoint := range endpoints {
		if err := validateMaterializedObservationStream(endpoint.stream); err != nil {
			return errors.Join(err, fmt.Errorf("run record: invalid resource fitness lane %q %s", lane.Name, endpoint.name))
		}
		scope := endpoint.stream.Scope
		if baselineScope.RealizedResidency != scope.RealizedResidency {
			return fmt.Errorf("run record: resource fitness lane %q realized residency differs", lane.Name)
		}
		if _, duplicate := seenAttempts[scope.Attempt]; duplicate ||
			baselineScope.Surface != scope.Surface || baselineScope.Hardware != scope.Hardware ||
			baselineScope.Provider != scope.Provider || baselineScope.Attempt.Kind() != scope.Attempt.Kind() {
			return fmt.Errorf("run record: resource fitness lane %q scopes are not comparable", lane.Name)
		}
		seenAttempts[scope.Attempt] = struct{}{}
		if !sameObservationProtocol(lane.Baseline.Coverage, endpoint.stream.Coverage) {
			return fmt.Errorf("run record: resource fitness lane %q observation protocols differ", lane.Name)
		}
		measures := endpoint.stream.Aggregate.Measures
		if len(baselineMeasures) != len(measures) {
			return fmt.Errorf("run record: resource fitness lane %q metric keysets differ", lane.Name)
		}
		for index := range baselineMeasures {
			if baselineMeasures[index].Metric != measures[index].Metric {
				return fmt.Errorf("run record: resource fitness lane %q metric keysets differ", lane.Name)
			}
		}
	}
	for _, required := range lane.RequiredMetrics {
		if _, found := lane.Baseline.Aggregate.Measure(required); !found {
			return fmt.Errorf("run record: resource fitness lane %q lacks required metric %q", lane.Name, required)
		}
	}
	if !baselineScope.Hardware.Valid() && slices.ContainsFunc(baselineMeasures, func(measure ResourceMeasure) bool {
		return measure.Metric == ResourceWallNS || measure.Metric.Hardware()
	}) {
		return fmt.Errorf("run record: resource fitness lane %q compares time or hardware use with no environment named: where work ran decides both", lane.Name)
	}
	// The noise envelope is the measured spread of the same work across the
	// baseline and its repeats; without repeats it is zero.
	lane.NoiseEnvelope = nil
	if len(lane.Repeats) != 0 {
		lane.NoiseEnvelope = make([]ResourceMeasure, len(baselineMeasures))
		for index, baseline := range baselineMeasures {
			low, high := baseline.Value, baseline.Value
			for _, repeat := range lane.Repeats {
				low = min(low, repeat.Aggregate.Measures[index].Value)
				high = max(high, repeat.Aggregate.Measures[index].Value)
			}
			lane.NoiseEnvelope[index] = ResourceMeasure{Metric: baseline.Metric, Value: high - low}
		}
	}
	candidateMeasures := lane.Candidate.Aggregate.Measures
	strictMetrics := make([]ResourceMeasure, 0, len(baselineMeasures))
	for index, baseline := range baselineMeasures {
		candidate := candidateMeasures[index]
		var envelope uint64
		if lane.NoiseEnvelope != nil {
			envelope = lane.NoiseEnvelope[index].Value
		}
		if candidate.Value > baseline.Value && candidate.Value-baseline.Value > envelope {
			return fmt.Errorf("run record: resource fitness lane %q regresses metric %q beyond its noise envelope %d", lane.Name, baseline.Metric, envelope)
		}
		if candidate.Value < baseline.Value && baseline.Value-candidate.Value > envelope {
			strictMetrics = append(strictMetrics, ResourceMeasure{
				Metric: baseline.Metric, Value: baseline.Value - candidate.Value,
			})
		}
	}
	if slices.ContainsFunc(tradedResources, func(metric ResourceMetric) bool {
		_, observed := lane.Baseline.Aggregate.Measure(metric)
		return !observed
	}) {
		strictMetrics = slices.DeleteFunc(strictMetrics, func(measure ResourceMeasure) bool { return slices.Contains(tradedResources, measure.Metric) })
	}
	lane.StrictMetrics = strictMetrics
	baselineInteractions, candidateInteractions := lane.Baseline.Aggregate.Interactions, lane.Candidate.Aggregate.Interactions
	if (baselineInteractions != nil) != (candidateInteractions != nil) ||
		lane.RequireInteractions && baselineInteractions == nil {
		return fmt.Errorf("run record: resource fitness lane %q interaction coverage differs", lane.Name)
	}
	lane.StrictInteractions = nil
	if baselineInteractions != nil {
		advantage, improved, err := interactionWorkAdvantage(*baselineInteractions, *candidateInteractions)
		if err != nil {
			return errors.Join(err, fmt.Errorf("run record: resource fitness lane %q interaction regression", lane.Name))
		}
		if improved {
			lane.StrictInteractions = &advantage
		}
	}
	return nil
}

// tradedResources are the costs a change can buy one with another: a wall time cut by more threads, a larger cache or a
// resident copy is paid in CPU time or memory, and memory saved by recomputing is paid in time. A lane shows a gain in
// one of them only when it observes them all; a gain in one where another goes unobserved is inconclusive, neither a
// regression nor an improvement.
var tradedResources = []ResourceMetric{ResourceWallNS, resourceCPUNS, ResourcePeakHostBytes, ResourcePeakDeviceBytes}

// sameObservationProtocol compares only observation denominators. Raw byte
// sizes, chunk boundaries, elapsed timestamps, and aggregate outcome values
// may legitimately differ between otherwise comparable executions.
func sameObservationProtocol(baseline, candidate observationStreamCoverage) bool {
	return baseline.Samples == candidate.Samples &&
		baseline.MeasuredSamples == candidate.MeasuredSamples &&
		baseline.HardwareMeasuredSamples == candidate.HardwareMeasuredSamples &&
		baseline.InteractionSamples == candidate.InteractionSamples &&
		slices.Equal(baseline.Metrics, candidate.Metrics) &&
		slices.Equal(baseline.HardwareMetrics, candidate.HardwareMetrics) &&
		slices.Equal(baseline.Kinds, candidate.Kinds)
}

func validateMaterializedObservationStream(stream ObservationStream) error {
	if len(stream.SummaryIDs) == 0 || len(stream.SummaryIDs) != len(stream.ChunkIDs) ||
		len(stream.SummaryIDs) > MaximumAttemptPopulation || stream.Coverage.RawBytes == 0 ||
		stream.Coverage.Samples == 0 || stream.Coverage.FirstOrdinal != traceSequenceStart ||
		stream.Coverage.LastOrdinal != stream.Coverage.Samples ||
		stream.Coverage.LastElapsedNS < stream.Coverage.FirstElapsedNS ||
		stream.Coverage.MeasuredSamples > stream.Coverage.Samples ||
		stream.Coverage.HardwareMeasuredSamples > stream.Coverage.MeasuredSamples ||
		stream.Coverage.InteractionSamples > stream.Coverage.Samples {
		return errors.New("run record: invalid materialized observation stream")
	}
	if err := stream.Aggregate.Validate(); err != nil || stream.Aggregate.Scope != stream.Scope {
		return errors.Join(err, errors.New("run record: materialized observation aggregate differs from scope"))
	}
	seenSummaries := make(map[artifact.ID]struct{}, len(stream.SummaryIDs))
	seenChunks := make(map[artifact.ID]struct{}, len(stream.ChunkIDs))
	for index := range stream.SummaryIDs {
		summary, chunk := stream.SummaryIDs[index], stream.ChunkIDs[index]
		if summary.Kind() != artifact.KindEvidence || chunk.Kind() != artifact.KindFile {
			return errors.New("run record: invalid materialized observation source")
		}
		if _, duplicate := seenSummaries[summary]; duplicate {
			return errors.New("run record: duplicate materialized observation summary")
		}
		if _, duplicate := seenChunks[chunk]; duplicate {
			return errors.New("run record: duplicate materialized observation chunk")
		}
		seenSummaries[summary], seenChunks[chunk] = struct{}{}, struct{}{}
	}
	if err := validateObservationCoverage(stream.Coverage, stream.Aggregate); err != nil {
		return err
	}
	return nil
}

func validateObservationCoverage(coverage observationStreamCoverage, aggregate ResourceFitness) error {
	if len(coverage.Metrics) != len(aggregate.Measures) ||
		(coverage.InteractionSamples != 0) != (aggregate.Interactions != nil) {
		return errors.New("run record: materialized observation coverage differs from aggregate")
	}
	for index, count := range coverage.Metrics {
		if !count.Metric.Valid() || count.Samples == 0 || count.Samples > coverage.Samples ||
			index > 0 && coverage.Metrics[index-1].Metric >= count.Metric ||
			aggregate.Measures[index].Metric != count.Metric {
			return errors.New("run record: invalid materialized observation metric coverage")
		}
	}
	for index, count := range coverage.HardwareMetrics {
		globalIndex, found := slices.BinarySearchFunc(coverage.Metrics, count.Metric, func(value ObservationMetricSamples, target ResourceMetric) int {
			return cmp.Compare(value.Metric, target)
		})
		if !count.Metric.Hardware() || count.Samples == 0 || count.Samples > coverage.HardwareMeasuredSamples ||
			index > 0 && coverage.HardwareMetrics[index-1].Metric >= count.Metric || !found ||
			count.Samples > coverage.Metrics[globalIndex].Samples {
			return errors.New("run record: invalid materialized observation hardware coverage")
		}
	}
	var kindTotal uint64
	for index, count := range coverage.Kinds {
		if !slices.Contains(observationSampleKinds, count.Kind) || count.Samples == 0 ||
			index > 0 && coverage.Kinds[index-1].Kind >= count.Kind {
			return errors.New("run record: invalid materialized observation kind coverage")
		}
		var ok bool
		kindTotal, ok = checked.Add64(kindTotal, uint64(count.Samples))
		if !ok {
			return errors.New("run record: materialized observation kind coverage overflows")
		}
	}
	if len(coverage.Kinds) == 0 || kindTotal != uint64(coverage.Samples) {
		return errors.New("run record: materialized observation sample coverage differs")
	}
	return nil
}

func interactionWorkAdvantage(baseline, candidate InteractionWork) (InteractionWork, bool, error) {
	if candidate.SemanticTransitions > baseline.SemanticTransitions ||
		candidate.Commits > baseline.Commits ||
		candidate.ArtifactReads > baseline.ArtifactReads ||
		candidate.BlobReads > baseline.BlobReads ||
		candidate.ScannedFacts > baseline.ScannedFacts ||
		candidate.ReturnedFacts > baseline.ReturnedFacts ||
		candidate.Bytes > baseline.Bytes ||
		candidate.Wakeups > baseline.Wakeups ||
		candidate.Failures > baseline.Failures ||
		candidate.Retries > baseline.Retries ||
		candidate.ModelTurns > baseline.ModelTurns ||
		candidate.ContextBytes > baseline.ContextBytes ||
		candidate.RepeatedContextIDs > baseline.RepeatedContextIDs ||
		candidate.ToolCalls > baseline.ToolCalls ||
		candidate.Waits > baseline.Waits {
		return InteractionWork{}, false, errors.New("run record: candidate interaction work increases")
	}
	advantage := InteractionWork{
		SemanticTransitions: baseline.SemanticTransitions - candidate.SemanticTransitions,
		Commits:             baseline.Commits - candidate.Commits,
		ArtifactReads:       baseline.ArtifactReads - candidate.ArtifactReads,
		BlobReads:           baseline.BlobReads - candidate.BlobReads,
		ScannedFacts:        baseline.ScannedFacts - candidate.ScannedFacts,
		ReturnedFacts:       baseline.ReturnedFacts - candidate.ReturnedFacts,
		Bytes:               baseline.Bytes - candidate.Bytes,
		Wakeups:             baseline.Wakeups - candidate.Wakeups,
		Failures:            baseline.Failures - candidate.Failures,
		Retries:             baseline.Retries - candidate.Retries,
		ModelTurns:          baseline.ModelTurns - candidate.ModelTurns,
		ContextBytes:        baseline.ContextBytes - candidate.ContextBytes,
		RepeatedContextIDs:  baseline.RepeatedContextIDs - candidate.RepeatedContextIDs,
		ToolCalls:           baseline.ToolCalls - candidate.ToolCalls,
		Waits:               baseline.Waits - candidate.Waits,
	}
	return advantage, advantage != (InteractionWork{}), nil
}

func cloneResourceFitnessLanes(lanes []ResourceFitnessLane) []ResourceFitnessLane {
	result := slices.Clone(lanes)
	for index := range result {
		result[index].RequiredMetrics = slices.Clone(result[index].RequiredMetrics)
		result[index].Baseline = cloneObservationStream(result[index].Baseline)
		result[index].Repeats = slices.Clone(result[index].Repeats)
		for repeat := range result[index].Repeats {
			result[index].Repeats[repeat] = cloneObservationStream(result[index].Repeats[repeat])
		}
		result[index].Candidate = cloneObservationStream(result[index].Candidate)
		result[index].NoiseEnvelope = slices.Clone(result[index].NoiseEnvelope)
		result[index].StrictMetrics = slices.Clone(result[index].StrictMetrics)
		if result[index].StrictInteractions != nil {
			work := *result[index].StrictInteractions
			result[index].StrictInteractions = &work
		}
	}
	return result
}

func cloneObservationStream(stream ObservationStream) ObservationStream {
	stream.SummaryIDs = slices.Clone(stream.SummaryIDs)
	stream.ChunkIDs = slices.Clone(stream.ChunkIDs)
	stream.Coverage.Metrics = slices.Clone(stream.Coverage.Metrics)
	stream.Coverage.HardwareMetrics = slices.Clone(stream.Coverage.HardwareMetrics)
	stream.Coverage.Kinds = slices.Clone(stream.Coverage.Kinds)
	stream.Aggregate = cloneResourceFitness(stream.Aggregate)
	return stream
}
