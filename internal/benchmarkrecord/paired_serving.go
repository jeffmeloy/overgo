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
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
)

const (
	// PairedServingMediaType identifies the record of one load that served a frozen paired protocol.
	PairedServingMediaType = "application/vnd.overgo.paired-serving+json"
	// PairedServingSchema identifies its wire contract: v2 binds the observed environment and load, each arm's
	// projections, the execution order and each decode's graph reuse, which a v1 record did not, so none is read.
	PairedServingSchema = "overgo/paired-serving/v2"
	// PairedServingAliasRoot scopes the newest record of each protocol and measured tree (PairedServingAlias) and the
	// one record of each set of inputs.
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

// PairedServingPath names a serving path as an arm's record names it, the commit its code is, and the projections its
// load runs it on (inference.ProjectionPath's name), which an arm's executed arithmetic must be. A candidate's commit
// and projections are the code a record measured and the path that code serves (PairedServingRecord.Surface binds
// it), which no protocol frozen before it can name.
type PairedServingPath struct {
	Name        string `json:"name"`
	Commit      string `json:"commit,omitzero"`
	Projections string `json:"projections,omitzero"`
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
		!validCodeCommit(protocol.Control.Commit) || strings.TrimSpace(protocol.Control.Projections) == "" ||
		strings.TrimSpace(protocol.Candidate.Name) == "" || protocol.Candidate.Commit != "" ||
		protocol.Candidate.Projections != "" || protocol.Candidate.Name == protocol.Control.Name ||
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

// PairedServingAlias names the newest record of the protocol identified by protocol that a tree whose inference surface
// is surface measured: each measured tree's verdict stays its own, a later candidate's beside an earlier's.
func PairedServingAlias(protocol artifact.ID, surface string) string {
	return PairedServingAliasRoot + protocol.String() + "/" + surface
}

// PairedServingRecord is what one load measured of a frozen protocol: on the model, in the environment the load ran in
// (its host, card and device libraries, read after the load), a binary whose inference surface
// (inferencesurface.Digest) is Surface ran both arms through every pass of each prompt in the protocol's order, the
// control leading pass i of a prompt where i is even, warmups counted first, each decoding the forced tokens, and each
// reading numbered by its place in the load's order from 1 (PairedServingReading.Sequence). It keeps every pass,
// warmups and failures among them, and each arm's own peak, and states no verdict: CheckPairedServing derives it.
type PairedServingRecord struct {
	Version     uint16                `json:"version"`
	Protocol    artifact.ID           `json:"protocol"`
	Model       artifact.ID           `json:"model"`
	Environment runrecord.Environment `json:"environment"`
	Load        PairedServingLoad     `json:"load"`
	Surface     string                `json:"surface"`
	Forced      string                `json:"forced"`
	Chunk       int                   `json:"chunk_tokens"`
	Control     PairedServingArm      `json:"control"`
	Candidate   PairedServingArm      `json:"candidate"`
	Prompts     []PairedServingPrompt `json:"prompts"`
	ID          artifact.ID           `json:"-"`
}

// PairedServingLoad is the one load a record measured: the card it loaded on, as its environment names it, the recipe
// it served the model by and the residency its weights realized.
type PairedServingLoad struct {
	Device    string      `json:"device"`
	Recipe    artifact.ID `json:"recipe"`
	Residency string      `json:"residency"`
}

// PairedServingArm is one arm of a load: the path the protocol names it by, the commit its code is, the projections
// the load ran it on (inference.ProjectionPath's name), and the longest context the load could serve on it, its usable
// context.
type PairedServingArm struct {
	Path          string `json:"path"`
	Commit        string `json:"commit"`
	Projections   string `json:"projections"`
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

// PairedServingReading is what one arm read in one pass, the pass's place in the load's order (Sequence): the time to
// its first output, the forced tokens it decoded a second after that, the most device memory it held from the pass's
// start, a digest of the arithmetic its graphs executed (executor.RecordPrecision), which a fallback changes, a digest
// of the arithmetic its forced decode alone executed (DecodeExecuted), absent from records made before it, and the
// captured graphs its decode launched and instantiated, which show it reused them; or why it failed, with no reading.
type PairedServingReading struct {
	Sequence                  int     `json:"sequence"`
	FirstOutputMilliseconds   float64 `json:"first_output_ms,omitzero"`
	ThroughputTokensPerSecond float64 `json:"throughput_tokens_per_second,omitzero"`
	PeakDeviceBytes           uint64  `json:"peak_device_bytes,omitzero"`
	Executed                  string  `json:"executed,omitzero"`
	DecodeExecuted            string  `json:"decode_executed,omitzero"`
	GraphLaunches             uint64  `json:"graph_launches,omitzero"`
	GraphInstantiations       uint64  `json:"graph_instantiations,omitzero"`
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

// PublishPairedServing commits the record data holds, with the environment it ran in, as the newest of protocol that
// the tree whose inference surface is surface measured (PairedServingAlias), citing the checkpoint it loaded and the
// environment. The committing tree is the measured code: a record of another protocol, or whose inference surface is
// not surface, the committing tree's, is refused. Its inputs, every field but the readings, hold one record: the same
// record again is answered as committed, and other readings at the same inputs are refused, so a measurement taken
// again of unchanged code on an unchanged load cannot replace the one before.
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
	inputs, err := pairedServingInputsAlias(record)
	if err != nil {
		return PairedServingRecord{}, err
	}
	committed, found, err := pairedServingCodec().Resolve(ctx, repository, inputs)
	switch {
	case err != nil:
		return PairedServingRecord{}, err
	case found && committed.ID == record.ID:
		return committed, nil
	case found:
		return PairedServingRecord{}, fmt.Errorf("benchmark: the store holds paired serving record %s at the inputs of %s: other readings of unchanged code on an unchanged load are refused", committed.ID, record.ID)
	}
	environment, err := record.Environment.Batch(inputs + "/environment")
	if err != nil {
		return PairedServingRecord{}, err
	}
	// An environment an earlier record ran in is held already, which changes nothing.
	if _, err := artifact.Publish(ctx, repository, environment); err != nil {
		return PairedServingRecord{}, err
	}
	alias := PairedServingAlias(id, surface)
	previous, _, err := artifact.ResolveAlias(ctx, repository, alias)
	if err != nil {
		return PairedServingRecord{}, err
	}
	batch, err := pairedServingCodec().Batch(inputs, record, artifact.DependencyLineage(record.ID, record.Model, record.Environment.ID),
		[]artifact.AliasBinding{artifact.AliasMove(inputs, record.ID, artifact.ID{}), artifact.AliasMove(alias, record.ID, previous)})
	if err != nil {
		return PairedServingRecord{}, err
	}
	_, err = artifact.CommitBatch(ctx, repository, batch)
	return record, err
}

// pairedServingInputsAlias names the one record of record's inputs: every field of it but its readings.
func pairedServingInputsAlias(record PairedServingRecord) (string, error) {
	inputs := record
	inputs.ID = artifact.ID{}
	inputs.Prompts = slices.Clone(record.Prompts)
	for index := range inputs.Prompts {
		inputs.Prompts[index].Warmups, inputs.Prompts[index].Rounds = nil, nil
	}
	id, err := artifact.JSONID(artifact.KindProfile, inputs)
	return PairedServingAliasRoot + "inputs/" + id.String(), err
}

func canonicalizePairedServing(value *PairedServingRecord) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Protocol.Kind() != artifact.KindProfile ||
		value.Model.Kind() != artifact.KindModel ||
		!validLowerDigest(value.Surface, 32) || !validLowerDigest(value.Forced, 32) || value.Chunk <= 0 ||
		!validArm(value.Control) || !validArm(value.Candidate) || value.Control.Path == value.Candidate.Path ||
		value.Control.Projections == value.Candidate.Projections || len(value.Prompts) == 0 {
		return errors.New("run record: incomplete paired serving identity")
	}
	environment, err := runrecord.NewEnvironment(value.Environment)
	if err != nil {
		return fmt.Errorf("run record: paired serving environment: %w", err)
	}
	libraries := environment.Libraries
	if environment.Device != value.Load.Device || strings.TrimSpace(value.Load.Device) == "" ||
		libraries.Driver == "" || libraries.CUDA <= 0 || len(libraries.Numeric) == 0 ||
		value.Load.Recipe.Kind() != artifact.KindRecipe || strings.TrimSpace(value.Load.Residency) == "" {
		return errors.New("run record: a paired serving load names no card it ran on, the device libraries it ran on, its recipe or its residency")
	}
	value.Environment = environment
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
	return strings.TrimSpace(arm.Path) != "" && validCodeCommit(arm.Commit) && strings.TrimSpace(arm.Projections) != "" &&
		arm.ContextTokens > 0
}

func validTokens(tokens PairedServingTokens) bool {
	return tokens.Tokens > 0 && validLowerDigest(tokens.Digest, 32)
}

// validReading is a pass at its place in the load's order that failed, with no reading, or read every metric, the
// arithmetic it executed and its decode's graphs, none instantiated past those launched.
func validReading(reading PairedServingReading) bool {
	if reading.Sequence <= 0 {
		return false
	}
	if reading.Failure != "" {
		return reading == PairedServingReading{Sequence: reading.Sequence, Failure: reading.Failure}
	}
	return finitePositive(reading.FirstOutputMilliseconds) && finitePositive(reading.ThroughputTokensPerSecond) &&
		reading.PeakDeviceBytes > 0 && validLowerDigest(reading.Executed, 32) && reading.GraphInstantiations <= reading.GraphLaunches &&
		(reading.DecodeExecuted == "" || validLowerDigest(reading.DecodeExecuted, 32))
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

// PairedServingBound is one protected metric at one prompt, or at none for the load's usable context: the median of
// each arm's measured rounds, how far the control moved between consecutive rounds of its own
// (tensorstats.ConsecutiveSpread), and how much worse than the control the candidate read in each round. It is broken
// when the candidate read worse in every round by more than the control moves alone, and held when it read worse by no
// more than that in every round: positive evidence, round by round, that the candidate keeps the bound. A bound neither
// broken nor held is mixed, rounds of harm beside rounds within the control's own movement, or unread, a prompt the
// record holds no complete passes of (no harms): evidence of neither. A bound on the forced decode alone (throughput)
// also says whether both arms executed the same decode in every round (SameDecode): which arithmetic ran, never whether
// the bound holds, which its rounds alone decide, since the same arithmetic is not the same time.
type PairedServingBound struct {
	Tokens    int         `json:"tokens,omitzero"`
	Metric    metric.Name `json:"metric"`
	Control   float64     `json:"control"`
	Candidate float64     `json:"candidate"`
	Noise     float64     `json:"noise"`
	Harms     []float64   `json:"harms"`
	Broken    bool        `json:"broken"`
	Held      bool        `json:"held"`
	// SameDecode is both arms executing the same decode in every round (sameDecode), which explains the arithmetic a
	// throughput bound's rounds ran and judges nothing.
	SameDecode bool `json:"same_decode,omitzero"`
}

// usableContext names the longest context a load serves on an arm: no scorecard column, and a bound of the load.
const usableContext metric.Name = "usable-context"

// pairedServingMetrics are the bounds each prompt protects, each read from an arm's reading, whether more of it is
// better, and whether it reads the forced decode alone, whose arithmetic its bound reports (SameDecode).
var pairedServingMetrics = []struct {
	name   metric.Name
	read   func(PairedServingReading) float64
	higher bool
	decode bool
}{
	{metric.FirstOutput, func(reading PairedServingReading) float64 { return reading.FirstOutputMilliseconds }, false, false},
	{metric.Throughput, func(reading PairedServingReading) float64 { return reading.ThroughputTokensPerSecond }, true, true},
	{metric.PeakMemory, func(reading PairedServingReading) float64 { return float64(reading.PeakDeviceBytes) }, false, false},
}

// CheckPairedServing judges the newest record in reader of the protocol that a tree whose inference surface is surface
// measured (PairedServingAlias), for that tree on the machine named host. A tree no record measured is inconclusive.
func CheckPairedServing(ctx context.Context, reader artifact.Reader, protocol PairedServingProtocol, surface, host string) (PairedServingVerdict, error) {
	id, err := protocol.ID()
	if err != nil {
		return PairedServingVerdict{}, err
	}
	record, found, err := pairedServingCodec().Resolve(ctx, reader, PairedServingAlias(id, surface))
	if err != nil {
		return PairedServingVerdict{}, err
	}
	if !found {
		return PairedServingVerdict{Protocol: id, Outcome: PairedServingInconclusive,
			Reasons: []string{"no record measured the protocol on this tree: run its paired serving measurement first"}}, nil
	}
	return judgePairedServing(protocol, id, record, surface, host), nil
}

// judgePairedServing decides what record says of its candidate under protocol, identified by id, for a tree whose
// inference surface is surface on the machine named host. Evidence of another protocol, checkpoint, control or its
// projections, candidate path, chunk, forced continuation, code or machine, whose arms executed one path or changed
// path between passes, whose passes did not run one after another on one load in the protocol's order (their
// sequence), or whose decode replayed no graph it captured, compares nothing: inconclusive. Otherwise a candidate
// that failed a pass or broke a bound of a fully measured prompt or of the load is measured harm: fail. Otherwise a
// prompt the record lacks or holds other than the protocol's warmups and rounds of, a control that failed, or a bound
// the rounds hold mixed evidence of, leaves the evidence short: inconclusive. Only complete evidence with every bound
// held passes. The verdict reports each protected metric at each of the protocol's prompts and the load's usable
// context, the unread among them.
//
// A bound is broken when the candidate read worse than the control in every measured round by more than the control
// moved between consecutive rounds of its own, its noise as the scorecard measures a cell's (record.go judged), and held
// when it read worse by no more than that in every round. The scorecard allows a reading eight times that noise, a
// multiple it fitted to readings taken in separate runs beside other work; the arms here alternate on one load, so what
// moves both between runs is in neither arm's difference, and a bound asks every round to agree, so one noisy round
// neither breaks a bound nor holds it: four rounds that lose 10 ms and one that ties, against a control that does not
// move, are no evidence the candidate keeps its first output, and no more evidence it loses it than the tie denies. A
// peak memory or context that repeats to the unit has no noise: the candidate breaks it by holding more memory, or
// serving less context, in every round, and holds it by holding no more, or serving no less, in every round. Arms that
// executed the same decode arithmetic are judged by their rounds as any others are: the same arithmetic is not the same
// time, and a verdict reports it beside the throughput bound only to say what ran (SameDecode). The rule is frozen
// before the measurements it judges: no more rounds than the protocol's, no margin past the control's own.
func judgePairedServing(protocol PairedServingProtocol, id artifact.ID, record PairedServingRecord, surface, host string) PairedServingVerdict {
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
	if record.Environment.Host != host {
		mismatched = append(mismatched, fmt.Sprintf("the record ran on %s, not on this machine, %s", record.Environment.Host, host))
	}
	if record.Control.Path != protocol.Control.Name || record.Control.Commit != protocol.Control.Commit ||
		record.Control.Projections != protocol.Control.Projections {
		mismatched = append(mismatched, fmt.Sprintf("the control ran %q at %s on %s projections, not %q at %s on %s", record.Control.Path, record.Control.Commit, record.Control.Projections, protocol.Control.Name, protocol.Control.Commit, protocol.Control.Projections))
	}
	if record.Candidate.Path != protocol.Candidate.Name {
		mismatched = append(mismatched, fmt.Sprintf("the candidate ran %q, not %q", record.Candidate.Path, protocol.Candidate.Name))
	}
	if record.Forced != protocol.Forced.Digest || record.Chunk != protocol.Chunk {
		mismatched = append(mismatched, "the record decoded another forced continuation or read prompts in another chunk")
	}
	var controlPaths, candidatePaths []string
	sequence, ordered, reused := 1, true, true
	for _, prompt := range record.Prompts {
		for pass, turn := range slices.Concat(prompt.Warmups, prompt.Rounds) {
			controlPaths, candidatePaths = executedPaths(controlPaths, turn.Control), executedPaths(candidatePaths, turn.Candidate)
			first, second := turn.Control, turn.Candidate
			if pass%2 == 1 {
				first, second = second, first
			}
			ordered = ordered && first.Sequence == sequence && second.Sequence == sequence+1
			sequence += 2
			// A served greedy decode launches a captured graph each step and replays its captures after the first steps.
			for _, reading := range []PairedServingReading{turn.Control, turn.Candidate} {
				reused = reused && (reading.Failure != "" || reading.GraphLaunches >= uint64(protocol.Forced.Tokens) &&
					(protocol.Forced.Tokens <= 1 || reading.GraphLaunches > reading.GraphInstantiations))
			}
		}
	}
	if !ordered {
		mismatched = append(mismatched, "the record's passes did not run one after another on one load in the protocol's order, the control leading each prompt's even passes")
	}
	if !reused {
		mismatched = append(mismatched, "a pass's decode launched fewer captured graphs than its steps, or replayed none, which a served greedy decode's does")
	}
	if len(controlPaths) > 1 || len(candidatePaths) > 1 || len(controlPaths) == 1 && slices.Equal(controlPaths, candidatePaths) {
		mismatched = append(mismatched, fmt.Sprintf("the control executed %d paths and the candidate %d, which must be one each and differ", len(controlPaths), len(candidatePaths)))
	}
	if len(record.Prompts) > len(protocol.Prompts) {
		mismatched = append(mismatched, fmt.Sprintf("the record measured %d prompts, more than the protocol's %d", len(record.Prompts), len(protocol.Prompts)))
	}
	// unread reports each protected metric of a prompt the record holds no complete passes of, with no harms.
	unread := func(tokens int) {
		for _, protected := range pairedServingMetrics {
			verdict.Bounds = append(verdict.Bounds, PairedServingBound{Tokens: tokens, Metric: protected.name})
		}
	}
	for index, want := range protocol.Prompts {
		if index >= len(record.Prompts) || record.Prompts[index].Tokens != want.Tokens || record.Prompts[index].Digest != want.Digest {
			short = append(short, fmt.Sprintf("the record holds no passes of the protocol's %d-token prompt in its place", want.Tokens))
			unread(want.Tokens)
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
			unread(want.Tokens)
			continue
		}
		for _, protected := range pairedServingMetrics {
			controls, candidates := make([]float64, len(prompt.Rounds)), make([]float64, len(prompt.Rounds))
			for round, pass := range prompt.Rounds {
				controls[round], candidates[round] = protected.read(pass.Control), protected.read(pass.Candidate)
			}
			bound := pairedServingBound(want.Tokens, protected.name, controls, candidates, protected.higher)
			bound.SameDecode = protected.decode && sameDecode(prompt.Rounds)
			verdict.Bounds = append(verdict.Bounds, bound)
			switch {
			case bound.Broken:
				harmed = append(harmed, fmt.Sprintf("%s at %d tokens: the candidate read %.9g against the control's %.9g, worse in every round by %v, more than the control's own %.9g", bound.Metric, bound.Tokens, bound.Candidate, bound.Control, bound.Harms, bound.Noise))
			case !bound.Held:
				short = append(short, fmt.Sprintf("%s at %d tokens: the candidate read worse than the control by more than the control's own %.9g in some rounds and not in others (%v), evidence neither that it keeps the bound nor that it breaks it", bound.Metric, bound.Tokens, bound.Noise, bound.Harms))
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

// sameDecode reports whether both arms executed the same decode in every round: one decode arithmetic, read
// (PairedServingReading.DecodeExecuted), and as many captured graphs launched and instantiated.
func sameDecode(rounds []PairedServingTurn) bool {
	for _, turn := range rounds {
		control, candidate := turn.Control, turn.Candidate
		if control.DecodeExecuted == "" || control.DecodeExecuted != candidate.DecodeExecuted ||
			control.GraphLaunches != candidate.GraphLaunches || control.GraphInstantiations != candidate.GraphInstantiations {
			return false
		}
	}
	return len(rounds) > 0
}

// executedPaths adds the path a reading executed to paths, once; a failure executed none it names.
func executedPaths(paths []string, reading PairedServingReading) []string {
	if reading.Executed == "" || slices.Contains(paths, reading.Executed) {
		return paths
	}
	return append(paths, reading.Executed)
}

// pairedServingBound judges one protected metric from each arm's readings in round order, at least one round
// (PairedServingBound): broken where every round's harm is past the control's noise, held where none is.
func pairedServingBound(tokens int, name metric.Name, controls, candidates []float64, higher bool) PairedServingBound {
	bound := PairedServingBound{Tokens: tokens, Metric: name, Control: tensorstats.Median(controls),
		Candidate: tensorstats.Median(candidates), Noise: tensorstats.ConsecutiveSpread(controls),
		Harms: make([]float64, len(controls)), Broken: true, Held: true}
	for round := range controls {
		bound.Harms[round] = candidates[round] - controls[round]
		if higher {
			bound.Harms[round] = -bound.Harms[round]
		}
		past := bound.Harms[round] > bound.Noise
		bound.Broken, bound.Held = bound.Broken && past, bound.Held && !past
	}
	return bound
}
