package benchmarkrecord

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
)

const (
	// PairedServingMediaType identifies the record of one load that served a frozen paired protocol.
	PairedServingMediaType = "application/vnd.overgo.paired-serving+json"
	// PairedServingSchema identifies its wire contract.
	PairedServingSchema = "overgo/paired-serving/v1"
	// PairedServingAliasRoot scopes the newest record of each protocol (PairedServingAlias).
	PairedServingAliasRoot = "benchmarks/paired-serving/"
)

// PairedServingProtocol is a paired serving comparison frozen before a candidate is measured: the checkpoint both arms
// load, the control path and the commit its code is, the candidate path, the prompts and the forced continuation every
// pass decodes, the prompt chunk the load reads them in, and how many warmup and measured passes each prompt takes.
// Sources says where each field's value came from; it explains the protocol and is no part of the identity a record
// binds (ID).
type PairedServingProtocol struct {
	Model     artifact.ID           `json:"model"`
	Control   PairedServingPath     `json:"control"`
	Candidate PairedServingPath     `json:"candidate"`
	Prompts   []PairedServingTokens `json:"prompts"`
	Forced    PairedServingTokens   `json:"forced"`
	Chunk     int                   `json:"chunk_tokens"`
	Warmups   int                   `json:"warmups"`
	Rounds    int                   `json:"rounds"`
	Sources   map[string]string     `json:"sources"`
}

// PairedServingPath names a serving path as an arm's record names it, and the commit its code is. A candidate's
// commit is the code a record measured (PairedServingRecord.Surface binds it), which no protocol frozen before it
// can name.
type PairedServingPath struct {
	Name   string `json:"name"`
	Commit string `json:"commit,omitzero"`
}

// PairedServingTokens names a token sequence by its length and the digest of its IDs.
type PairedServingTokens struct {
	Tokens int    `json:"tokens"`
	Digest string `json:"digest"`
}

// ParsePairedServingProtocol reads a frozen protocol: every field set, each with its source, two named paths of which
// only the control names a commit, distinct prompts, and at least two measured rounds, the fewest with a distance
// between them that says how far the control moves on its own.
func ParsePairedServingProtocol(data []byte) (PairedServingProtocol, error) {
	var protocol PairedServingProtocol
	if err := strictjson.DecodeBytes(data, &protocol); err != nil {
		return PairedServingProtocol{}, fmt.Errorf("benchmark: paired serving protocol: %w", err)
	}
	digests := make([]string, 0, len(protocol.Prompts))
	for _, prompt := range protocol.Prompts {
		if !validTokens(prompt) || slices.Contains(digests, prompt.Digest) {
			return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol names an empty or repeated prompt")
		}
		digests = append(digests, prompt.Digest)
	}
	if protocol.Model.Kind() != artifact.KindModel || strings.TrimSpace(protocol.Control.Name) == "" ||
		!validCodeCommit(protocol.Control.Commit) || strings.TrimSpace(protocol.Candidate.Name) == "" ||
		protocol.Candidate.Commit != "" || protocol.Candidate.Name == protocol.Control.Name ||
		len(protocol.Prompts) == 0 || !validTokens(protocol.Forced) || protocol.Chunk <= 0 ||
		protocol.Warmups < 0 || protocol.Rounds < 2 {
		return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol is incomplete")
	}
	fields := reflect.TypeFor[PairedServingProtocol]()
	for field := range fields.Fields() {
		name, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name != "sources" && strings.TrimSpace(protocol.Sources[name]) == "" {
			return PairedServingProtocol{}, fmt.Errorf("benchmark: paired serving protocol does not say where its %s comes from", name)
		}
	}
	if len(protocol.Sources) != fields.NumField()-1 {
		return PairedServingProtocol{}, errors.New("benchmark: paired serving protocol sources a field it does not have")
	}
	return protocol, nil
}

// ID identifies what the protocol freezes, its sources aside: a record measured under another protocol is no
// evidence for this one.
func (protocol PairedServingProtocol) ID() (artifact.ID, error) {
	protocol.Sources = nil
	return artifact.JSONID(artifact.KindProfile, protocol)
}

// PairedServingAlias names the newest record of the protocol identified by protocol.
func PairedServingAlias(protocol artifact.ID) string {
	return PairedServingAliasRoot + protocol.String()
}

// PairedServingRecord is what one load measured of a frozen protocol: on the model, under one environment, a binary
// whose inference surface (inferencesurface.Digest) is Surface ran both arms through every pass of each prompt in the
// protocol's order, the control leading pass i of a prompt where i is even, warmups counted first, each decoding the
// forced tokens. It keeps every pass, warmups and failures among them, and each arm's own peak, and states no verdict:
// CheckPairedServing derives it.
type PairedServingRecord struct {
	Version     uint16                `json:"version"`
	Protocol    artifact.ID           `json:"protocol"`
	Model       artifact.ID           `json:"model"`
	Environment artifact.ID           `json:"environment"`
	Surface     string                `json:"surface"`
	Forced      string                `json:"forced"`
	Chunk       int                   `json:"chunk_tokens"`
	Control     PairedServingArm      `json:"control"`
	Candidate   PairedServingArm      `json:"candidate"`
	Prompts     []PairedServingPrompt `json:"prompts"`
	ID          artifact.ID           `json:"-"`
}

// PairedServingArm is one arm of a load: the path the protocol names it by, the commit its code is, and the longest
// context the load could serve on it, its usable context.
type PairedServingArm struct {
	Path          string `json:"path"`
	Commit        string `json:"commit"`
	ContextTokens int    `json:"context_tokens"`
}

// PairedServingPrompt is one prompt's passes, its warmups and then its measured rounds.
type PairedServingPrompt struct {
	Tokens  int                 `json:"tokens"`
	Digest  string              `json:"digest"`
	Warmups []PairedServingTurn `json:"warmups"`
	Rounds  []PairedServingTurn `json:"rounds"`
}

// PairedServingTurn is one pass of both arms at a prompt, one after the other.
type PairedServingTurn struct {
	Control   PairedServingReading `json:"control"`
	Candidate PairedServingReading `json:"candidate"`
}

// PairedServingReading is what one arm read in one pass: the time to its first output, the forced tokens it decoded
// a second after that, the most device memory it held from the pass's start, and a digest of the kernels and
// precisions it executed, which a fallback changes; or why it failed, with no reading.
type PairedServingReading struct {
	FirstOutputMilliseconds   float64 `json:"first_output_ms,omitzero"`
	ThroughputTokensPerSecond float64 `json:"throughput_tokens_per_second,omitzero"`
	PeakDeviceBytes           uint64  `json:"peak_device_bytes,omitzero"`
	Executed                  string  `json:"executed,omitzero"`
	Failure                   string  `json:"failure,omitzero"`
}

var pairedServingCodec = sync.OnceValue(func() artifact.DocumentCodec[PairedServingRecord] {
	return artifact.JSONDocumentCodec(
		"paired serving record", artifact.KindEvidence, PairedServingMediaType, PairedServingSchema,
		canonicalizePairedServing,
		func(value PairedServingRecord) artifact.ID { return value.ID },
		func(value *PairedServingRecord, id artifact.ID) { value.ID = id },
	)
})

// PublishPairedServing commits the record data holds as the newest of protocol (PairedServingAlias), citing the
// checkpoint it loaded. The committing tree is the measured code: a record of another protocol, or whose inference
// surface is not surface, the committing tree's, is refused.
func PublishPairedServing(ctx context.Context, repository artifact.Repository, protocol PairedServingProtocol, data []byte, surface string) (PairedServingRecord, error) {
	id, err := protocol.ID()
	if err != nil {
		return PairedServingRecord{}, err
	}
	var value PairedServingRecord
	if err := strictjson.DecodeBytes(data, &value); err != nil {
		return PairedServingRecord{}, fmt.Errorf("benchmark: paired serving record: %w", err)
	}
	if value.Protocol != id || value.Surface != surface {
		return PairedServingRecord{}, fmt.Errorf("benchmark: the paired serving record measured protocol %s and inference surface %s, not %s and this tree's %s", value.Protocol, value.Surface, id, surface)
	}
	record, err := pairedServingCodec().NewInitial(value)
	if err != nil {
		return PairedServingRecord{}, err
	}
	alias := PairedServingAlias(id)
	previous, _, err := artifact.ResolveAlias(ctx, repository, alias)
	if err != nil {
		return PairedServingRecord{}, err
	}
	batch, err := pairedServingCodec().Batch(alias, record, artifact.DependencyLineage(record.ID, record.Model),
		[]artifact.AliasBinding{artifact.AliasMove(alias, record.ID, previous)})
	if err != nil {
		return PairedServingRecord{}, err
	}
	_, err = artifact.CommitBatch(ctx, repository, batch)
	return record, err
}

func canonicalizePairedServing(value *PairedServingRecord) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Protocol.Kind() != artifact.KindProfile ||
		value.Model.Kind() != artifact.KindModel || value.Environment.Kind() != artifact.KindEvidence ||
		!validLowerDigest(value.Surface, 32) || !validLowerDigest(value.Forced, 32) || value.Chunk <= 0 ||
		!validArm(value.Control) || !validArm(value.Candidate) || value.Control.Path == value.Candidate.Path ||
		len(value.Prompts) == 0 {
		return errors.New("run record: incomplete paired serving identity")
	}
	for _, prompt := range value.Prompts {
		if !validTokens(PairedServingTokens{Tokens: prompt.Tokens, Digest: prompt.Digest}) {
			return errors.New("run record: paired serving prompt is unnamed")
		}
		for _, pass := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if !validReading(pass.Control) || !validReading(pass.Candidate) {
				return fmt.Errorf("run record: a pass of the %d-token prompt is neither a reading nor a failure", prompt.Tokens)
			}
		}
	}
	return nil
}

func validArm(arm PairedServingArm) bool {
	return strings.TrimSpace(arm.Path) != "" && validCodeCommit(arm.Commit) && arm.ContextTokens > 0
}

func validTokens(tokens PairedServingTokens) bool {
	return tokens.Tokens > 0 && validLowerDigest(tokens.Digest, 32)
}

// validReading is a failure with no reading, or a reading of every metric and the path it executed.
func validReading(reading PairedServingReading) bool {
	if reading.Failure != "" {
		return reading == PairedServingReading{Failure: reading.Failure}
	}
	return finitePositive(reading.FirstOutputMilliseconds) && finitePositive(reading.ThroughputTokensPerSecond) &&
		reading.PeakDeviceBytes > 0 && validLowerDigest(reading.Executed, 32)
}

// PairedServingOutcome is what a paired serving record says of its candidate.
type PairedServingOutcome string

const (
	// PairedServingPass is complete comparable evidence with every protected bound held.
	PairedServingPass PairedServingOutcome = "pass"
	// PairedServingFail is measured harm: a candidate that failed a pass, or broke a protected bound.
	PairedServingFail PairedServingOutcome = "fail"
	// PairedServingInconclusive is missing, mismatched or short evidence, which is never a pass.
	PairedServingInconclusive PairedServingOutcome = "inconclusive"
)

// PairedServingVerdict is the outcome, every protected bound judged, and every fact that made it short of a pass.
type PairedServingVerdict struct {
	Protocol artifact.ID          `json:"protocol"`
	Record   artifact.ID          `json:"record,omitzero"`
	Outcome  PairedServingOutcome `json:"outcome"`
	Bounds   []PairedServingBound `json:"bounds,omitempty"`
	Reasons  []string             `json:"reasons,omitempty"`
}

// PairedServingBound is one protected metric judged at one prompt, or at none for the load's usable context: the
// median of each arm's measured rounds, how far the control moved between consecutive rounds of its own
// (tensorstats.ConsecutiveSpread), and how much worse than the control the candidate read in each round. It is broken
// when the candidate read worse in every round by more than the control moves alone.
type PairedServingBound struct {
	Tokens    int         `json:"tokens,omitzero"`
	Metric    metric.Name `json:"metric"`
	Control   float64     `json:"control"`
	Candidate float64     `json:"candidate"`
	Noise     float64     `json:"noise"`
	Harms     []float64   `json:"harms"`
	Broken    bool        `json:"broken"`
}

// usableContext names the longest context a load serves on an arm: no scorecard column, and a bound of the load.
const usableContext metric.Name = "usable-context"

// pairedServingMetrics are the bounds each prompt protects, each read from an arm's reading, and whether more of it is
// better.
var pairedServingMetrics = []struct {
	name   metric.Name
	read   func(PairedServingReading) float64
	higher bool
}{
	{metric.FirstOutput, func(reading PairedServingReading) float64 { return reading.FirstOutputMilliseconds }, false},
	{metric.Throughput, func(reading PairedServingReading) float64 { return reading.ThroughputTokensPerSecond }, true},
	{metric.PeakMemory, func(reading PairedServingReading) float64 { return float64(reading.PeakDeviceBytes) }, false},
}

// CheckPairedServing judges the protocol's newest record in reader (PairedServingAlias) for a tree whose inference
// surface is surface. A protocol no record measured is inconclusive.
func CheckPairedServing(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, surface string) (PairedServingVerdict, error) {
	id, err := protocol.ID()
	if err != nil {
		return PairedServingVerdict{}, err
	}
	record, found, err := pairedServingCodec().Resolve(ctx, reader, PairedServingAlias(id))
	if err != nil {
		return PairedServingVerdict{}, err
	}
	if !found {
		return PairedServingVerdict{Protocol: id, Outcome: PairedServingInconclusive,
			Reasons: []string{"no record measured the protocol: run its paired serving measurement first"}}, nil
	}
	return judgePairedServing(protocol, id, record, surface), nil
}

// judgePairedServing decides what record says of its candidate under protocol, identified by id, for a tree whose
// inference surface is surface. Evidence of another protocol, checkpoint, control, candidate path, chunk, forced continuation or code, or
// whose arms executed one path or changed path between passes, compares nothing: inconclusive. Otherwise a candidate
// that failed a pass or broke a bound of a fully measured prompt or of the load is measured harm: fail. Otherwise a
// prompt the record lacks or holds other than the protocol's warmups and rounds of, or a control that failed, leaves
// the evidence short: inconclusive. Only complete evidence with every bound held passes.
//
// A bound is broken when the candidate read worse than the control in every measured round by more than the control
// moved between consecutive rounds of its own, its noise as the scorecard measures a cell's (record.go judged). The
// scorecard allows a reading eight times that noise, a multiple it fitted to readings taken in separate runs beside
// other work; the arms here alternate on one load, so what moves both between runs is in neither arm's difference, and
// a bound asks every round to agree, so one noisy round breaks nothing. A peak memory or context that repeats to the
// unit has no noise, and the candidate breaks it by holding more memory, or serving less context, in every round.
func judgePairedServing(protocol PairedServingProtocol, id artifact.ID, record PairedServingRecord, surface string) PairedServingVerdict {
	verdict := PairedServingVerdict{Protocol: id, Record: record.ID}
	var mismatched, harmed, short []string
	if record.Protocol != id {
		mismatched = append(mismatched, fmt.Sprintf("the record measured protocol %s", record.Protocol))
	}
	if record.Model != protocol.Model {
		mismatched = append(mismatched, fmt.Sprintf("the record loaded %s, not the protocol's checkpoint %s", record.Model, protocol.Model))
	}
	if record.Surface != surface {
		mismatched = append(mismatched, fmt.Sprintf("the record measured inference surface %s, not the checked tree's %s", record.Surface, surface))
	}
	if record.Control.Path != protocol.Control.Name || record.Control.Commit != protocol.Control.Commit {
		mismatched = append(mismatched, fmt.Sprintf("the control ran %q at %s, not %q at %s", record.Control.Path, record.Control.Commit, protocol.Control.Name, protocol.Control.Commit))
	}
	if record.Candidate.Path != protocol.Candidate.Name {
		mismatched = append(mismatched, fmt.Sprintf("the candidate ran %q, not %q", record.Candidate.Path, protocol.Candidate.Name))
	}
	if record.Forced != protocol.Forced.Digest || record.Chunk != protocol.Chunk {
		mismatched = append(mismatched, "the record decoded another forced continuation or read prompts in another chunk")
	}
	var controlPaths, candidatePaths []string
	for _, prompt := range record.Prompts {
		for _, pass := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			controlPaths, candidatePaths = executedPaths(controlPaths, pass.Control), executedPaths(candidatePaths, pass.Candidate)
		}
	}
	if len(controlPaths) > 1 || len(candidatePaths) > 1 || len(controlPaths) == 1 && slices.Equal(controlPaths, candidatePaths) {
		mismatched = append(mismatched, fmt.Sprintf("the control executed %d paths and the candidate %d, which must be one each and differ", len(controlPaths), len(candidatePaths)))
	}
	if len(record.Prompts) > len(protocol.Prompts) {
		mismatched = append(mismatched, fmt.Sprintf("the record measured %d prompts, more than the protocol's %d", len(record.Prompts), len(protocol.Prompts)))
	}
	for index, want := range protocol.Prompts {
		if index >= len(record.Prompts) || record.Prompts[index].Tokens != want.Tokens || record.Prompts[index].Digest != want.Digest {
			short = append(short, fmt.Sprintf("the record holds no passes of the protocol's %d-token prompt in its place", want.Tokens))
			continue
		}
		prompt := record.Prompts[index]
		complete := len(prompt.Warmups) == protocol.Warmups && len(prompt.Rounds) == protocol.Rounds
		if !complete {
			short = append(short, fmt.Sprintf("the %d-token prompt holds %d warmups and %d rounds, not the protocol's %d and %d", want.Tokens, len(prompt.Warmups), len(prompt.Rounds), protocol.Warmups, protocol.Rounds))
		}
		for pass, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			if turn.Candidate.Failure != "" {
				harmed = append(harmed, fmt.Sprintf("the candidate failed pass %d of the %d-token prompt: %s", pass, want.Tokens, turn.Candidate.Failure))
				complete = false
			}
			if turn.Control.Failure != "" {
				short = append(short, fmt.Sprintf("the control failed pass %d of the %d-token prompt: %s", pass, want.Tokens, turn.Control.Failure))
				complete = false
			}
		}
		if !complete {
			continue
		}
		for _, protected := range pairedServingMetrics {
			controls, candidates := make([]float64, len(prompt.Rounds)), make([]float64, len(prompt.Rounds))
			for round, pass := range prompt.Rounds {
				controls[round], candidates[round] = protected.read(pass.Control), protected.read(pass.Candidate)
			}
			bound := pairedServingBound(want.Tokens, protected.name, controls, candidates, protected.higher)
			verdict.Bounds = append(verdict.Bounds, bound)
			if bound.Broken {
				harmed = append(harmed, fmt.Sprintf("%s at %d tokens: the candidate read %.9g against the control's %.9g, worse in every round by %v, more than the control's own %.9g", bound.Metric, bound.Tokens, bound.Candidate, bound.Control, bound.Harms, bound.Noise))
			}
		}
	}
	usable := pairedServingBound(0, usableContext, []float64{float64(record.Control.ContextTokens)}, []float64{float64(record.Candidate.ContextTokens)}, true)
	verdict.Bounds = append(verdict.Bounds, usable)
	if usable.Broken {
		harmed = append(harmed, fmt.Sprintf("%s: the candidate serves %d tokens where the control serves %d", usableContext, record.Candidate.ContextTokens, record.Control.ContextTokens))
	}
	switch {
	case len(mismatched) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingInconclusive, slices.Concat(mismatched, harmed, short)
	case len(harmed) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingFail, slices.Concat(harmed, short)
	case len(short) > 0:
		verdict.Outcome, verdict.Reasons = PairedServingInconclusive, short
	default:
		verdict.Outcome = PairedServingPass
	}
	return verdict
}

// executedPaths adds the path a reading executed to paths, once; a failure executed none it names.
func executedPaths(paths []string, reading PairedServingReading) []string {
	if reading.Executed == "" || slices.Contains(paths, reading.Executed) {
		return paths
	}
	return append(paths, reading.Executed)
}

// pairedServingBound judges one protected metric from each arm's readings in round order (PairedServingBound).
func pairedServingBound(tokens int, name metric.Name, controls, candidates []float64, higher bool) PairedServingBound {
	bound := PairedServingBound{Tokens: tokens, Metric: name, Control: tensorstats.Median(controls),
		Candidate: tensorstats.Median(candidates), Noise: tensorstats.ConsecutiveSpread(controls),
		Harms: make([]float64, len(controls)), Broken: true}
	for round := range controls {
		bound.Harms[round] = candidates[round] - controls[round]
		if higher {
			bound.Harms[round] = -bound.Harms[round]
		}
		bound.Broken = bound.Broken && bound.Harms[round] > bound.Noise
	}
	return bound
}
