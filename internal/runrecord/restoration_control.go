package runrecord

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/tensorstats"
)

const (
	// RestorationProtocolMediaType identifies a matched restoration control frozen before any candidate result.
	RestorationProtocolMediaType = "application/vnd.overgo.restoration-protocol+json"
	// RestorationProtocolSchema identifies its wire contract.
	RestorationProtocolSchema = "overgo/restoration-protocol/v1"
	// RestorationRecordMediaType identifies what one run of a frozen restoration control measured.
	RestorationRecordMediaType = "application/vnd.overgo.restoration-control+json"
	// RestorationRecordSchema identifies its wire contract.
	RestorationRecordSchema = "overgo/restoration-control/v1"
	// RestorationProtocolAliasRoot scopes the newest protocol frozen for each restoration key (RestorationProtocolAlias).
	RestorationProtocolAliasRoot = "restoration/protocol/"
)

// RestorationArm is one of the two builds a restoration control runs: the historical commit that set a target, or the
// candidate, the commit judged now.
type RestorationArm string

const (
	// ArmControl is the historical implementation, built from the commit whose attempts set the target.
	ArmControl RestorationArm = "control"
	// ArmCandidate is the implementation judged, built from the commit the run measured.
	ArmCandidate RestorationArm = "candidate"
)

// RestorationReading names what a comparison measures on its request, including the load phase or time to its
// whole output, which includes that load.
type RestorationReading string

const (
	// ReadingLoad is the attempt's load phase.
	ReadingLoad RestorationReading = "load phase"
	// ReadingWholeOutput is the attempt's time to its whole output, load included.
	ReadingWholeOutput RestorationReading = "time to the whole output"
	// ReadingWarmRate measures decode throughput on a repeated request.
	ReadingWarmRate RestorationReading = "repeat decode rate"
	// ReadingRequestPeak measures device bytes at the peak of the verified request.
	ReadingRequestPeak RestorationReading = "verified request peak"
	// ReadingPromptPeak measures device bytes at the peak of a fresh prompt.
	ReadingPromptPeak RestorationReading = "fresh prompt peak"
	// ReadingPromptPrefill measures the prefill time of a fresh prompt.
	ReadingPromptPrefill RestorationReading = "fresh prompt prefill"
)

// Unit returns the native unit of the scorecard measurement.
func (reading RestorationReading) Unit() string {
	switch reading {
	case ReadingLoad, ReadingWholeOutput, ReadingPromptPrefill:
		return "ms"
	case ReadingWarmRate:
		return "tok/s"
	case ReadingRequestPeak, ReadingPromptPeak:
		return "bytes"
	}
	return ""
}

// Direction says which way a measured value improves.
func (reading RestorationReading) Direction() Direction {
	if reading == ReadingWarmRate {
		return DirectionMaximize
	}
	return DirectionMinimize
}

// RestorationOrder is the order a control's trials run in. Its one value alternates the arms, the control first, so
// what drifts over the run (the card's clocks, the machine's other work) falls on both arms alike.
type RestorationOrder string

// RestorationAlternating runs trial i of the control and then trial i of the candidate, for every i.
const RestorationAlternating RestorationOrder = "alternating, control first"

// RestorationStop is when a control's run stops. Its one value runs every frozen trial: none is added after a reading
// is seen, none is dropped, and a failure ends nothing.
type RestorationStop string

// RestorationEveryTrial runs every trial the protocol freezes, in its order, and adds none.
const RestorationEveryTrial RestorationStop = "every trial, none added"

// RestorationCost is a cost the candidate may not raise over the control while it restores a timing.
type RestorationCost string

const (
	// CostPeakDevice is the device memory an attempt's record says it peaked at.
	CostPeakDevice RestorationCost = "peak device memory"
	// CostPeakHost is the resident memory the arm's process peaked at, as the kernel counted it.
	CostPeakHost RestorationCost = "peak host memory"
	// CostProcessor is the processor time, user and system, the arm's process took.
	CostProcessor RestorationCost = "processor time"
	// CostFailures is how many of an arm's trials failed.
	CostFailures RestorationCost = "failures"
)

// RestorationCosts are every cost a restoration control protects, in the order a verdict says them.
var RestorationCosts = []RestorationCost{CostPeakDevice, CostPeakHost, CostProcessor, CostFailures}

// RestorationComparison is one restoration key a control decides: the reading it compares, the target the plan holds
// the key to, which the verdict reports beside the arms and never compares, and the margin in its own unit by which
// the candidate may stand worse than the control and still restore it: the allowance the decline was filed with, or,
// for a target set to a reading by hand, the allowance its substitution is given.
type RestorationComparison struct {
	Key     string             `json:"key"`
	Reading RestorationReading `json:"reading"`
	Target  float64            `json:"target"`
	Margin  float64            `json:"margin_ms"`
	// Keep the original millisecond field and encoding of frozen protocols.
	// Other units and inference requests are explicit when present.
	Tolerance float64      `json:"tolerance,omitzero"`
	Request   ServingUsage `json:"request,omitzero"`
}

// Allowance is the maximum loss in the reading's own unit.
func (comparison RestorationComparison) Allowance() float64 {
	if comparison.Reading.Unit() == "ms" {
		return comparison.Margin
	}
	return comparison.Tolerance
}

func (comparison RestorationComparison) valid(task recipe.Task) bool {
	unit := comparison.Reading.Unit()
	if unit == "" || !finiteNonNegative(comparison.Target) || !finiteNonNegative(comparison.Allowance()) ||
		unit == "ms" && comparison.Tolerance != 0 || unit != "ms" && comparison.Margin != 0 {
		return false
	}
	switch comparison.Reading {
	case ReadingLoad, ReadingWholeOutput:
		return comparison.Request == (ServingUsage{})
	default:
		r := comparison.Request
		return task == recipe.TaskInference && r.InputTokens > 0 && r.CachedTokens <= r.InputTokens && r.OutputTokens > 0
	}
}

// RestorationInput is one file a measured load of the cell reads, by its path and its size when the protocol froze.
type RestorationInput struct {
	Path  string `json:"path"`
	Bytes uint64 `json:"bytes"`
	// File binds a native directory view's physical inputs. Its stored
	// component names the converted image, which has no file of its own.
	File artifact.ID `json:"file,omitzero"`
}

// RestorationProtocol is a matched restoration control frozen before any candidate result: the keys it decides; the
// cell both arms measure, by its model, recipe, task, request (a person's size, the preset) and policy; the files its
// load reads (Inputs); the machine both run on (Machine, plan.MachineIdentity's words with the host's name: driver,
// cards and device libraries); the historical commit the control builds; the package both arms build and the
// arguments both run it with; the page-cache state each trial's load starts from (Start); how many trials each arm
// runs, in what order, and when the run stops; the costs the candidate may not raise; and when it was frozen, which no
// candidate trial may precede. Sources says where each field's value came from.
type RestorationProtocol struct {
	Version      uint16                  `json:"version"`
	Comparisons  []RestorationComparison `json:"comparisons"`
	Model        artifact.ID             `json:"model"`
	Recipe       artifact.ID             `json:"recipe"`
	Task         recipe.Task             `json:"task"`
	UserSize     bool                    `json:"user_size,omitzero"`
	Preset       media.Preset            `json:"preset,omitzero"`
	Policy       artifact.ID             `json:"policy,omitzero"`
	Inputs       []RestorationInput      `json:"inputs"`
	Machine      string                  `json:"machine"`
	Control      string                  `json:"control"`
	Package      string                  `json:"package"`
	Arguments    []string                `json:"arguments"`
	Start        LoadStart               `json:"start"`
	Trials       int                     `json:"trials"`
	Order        RestorationOrder        `json:"order"`
	Protected    []RestorationCost       `json:"protected"`
	Stop         RestorationStop         `json:"stop"`
	FrozenUnixNS int64                   `json:"frozen_unix_ns"`
	Sources      map[string]string       `json:"sources"`
	ID           artifact.ID             `json:"-"`
}

// InputBytes is how many bytes the files the protocol froze hold together: what a trial's drop must find (LoadCache).
func (protocol RestorationProtocol) InputBytes() uint64 {
	var total uint64
	for _, input := range protocol.Inputs {
		total += input.Bytes
	}
	return total
}

// RestorationRecord is what one run of a frozen protocol measured: the commit its candidate built, each arm's build and
// its setup, and every trial in the order it ran, failures and trials no process ran among them. It states no
// verdict: scorecard.JudgeRestorationControl derives it.
type RestorationRecord struct {
	Version   uint16             `json:"version"`
	Protocol  artifact.ID        `json:"protocol"`
	Candidate string             `json:"candidate"`
	Builds    []RestorationBuild `json:"builds"`
	Trials    []RestorationTrial `json:"trials"`
	ID        artifact.ID        `json:"-"`
}

// RestorationBuild is one arm's build: the commit it built, in a worktree of its own, how long its setup took, the
// worktree and the build, and why it failed, where it did.
type RestorationBuild struct {
	Arm     RestorationArm `json:"arm"`
	Commit  string         `json:"commit"`
	SetupNS uint64         `json:"setup_ns"`
	Failure string         `json:"failure,omitzero"`
}

// RestorationTrial is one trial of one arm, numbered by its place in the run from 1: what of the frozen machine or
// inputs had changed before it, where something had, so no process ran; the page-cache state the run left its inputs
// in just before the arm's process started (Cache: their bytes, and those resident after the drop); how long that
// preparation took; the serving attempt the arm's process handed off; its process's wall, user and system time and the
// resident memory it peaked at; the build and test work the measurement saw beside it; and why the trial failed,
// where it did.
type RestorationTrial struct {
	Sequence int            `json:"sequence"`
	Arm      RestorationArm `json:"arm"`
	Changed  string         `json:"changed,omitzero"`
	Cache    LoadCache      `json:"cache,omitzero"`
	SetupNS  uint64         `json:"setup_ns"`
	Attempt  artifact.ID    `json:"attempt,omitzero"`
	// Requests follow the first request on the same inference load, in order.
	Requests      []artifact.ID `json:"requests,omitempty"`
	WallNS        uint64        `json:"wall_ns,omitzero"`
	UserNS        uint64        `json:"user_ns,omitzero"`
	SystemNS      uint64        `json:"system_ns,omitzero"`
	PeakHostBytes uint64        `json:"peak_host_bytes,omitzero"`
	Competing     []string      `json:"competing,omitempty"`
	Failure       string        `json:"failure,omitzero"`
}

// Attempts returns every observation handed off by this trial, in order.
func (trial RestorationTrial) Attempts() []artifact.ID {
	if !trial.Attempt.Valid() {
		return nil
	}
	return append([]artifact.ID{trial.Attempt}, trial.Requests...)
}

var restorationProtocolCodec = sync.OnceValue(func() artifact.DocumentCodec[RestorationProtocol] {
	return artifact.JSONDocumentCodec(
		"restoration protocol", artifact.KindEvidence, RestorationProtocolMediaType, RestorationProtocolSchema,
		canonicalizeRestorationProtocol,
		func(value RestorationProtocol) artifact.ID { return value.ID },
		func(value *RestorationProtocol, id artifact.ID) { value.ID = id },
	)
})

var restorationRecordCodec = sync.OnceValue(func() artifact.DocumentCodec[RestorationRecord] {
	return artifact.JSONDocumentCodec(
		"restoration control", artifact.KindEvidence, RestorationRecordMediaType, RestorationRecordSchema,
		canonicalizeRestorationRecord,
		func(value RestorationRecord) artifact.ID { return value.ID },
		func(value *RestorationRecord, id artifact.ID) { value.ID = id },
	)
})

// canonicalizeRestorationProtocol refuses a protocol that leaves any part of the comparison open: no key, a key twice,
// a reading it does not know or a margin that is no number; a cell, a machine, a control commit, a package or a request
// it does not name; an input with no path or no bytes; a start other than a recorded one; no trial; another order,
// stop or set of costs than the one each has; no time it was frozen at; or a field with no source, or a source with no
// field.
func canonicalizeRestorationProtocol(value *RestorationProtocol) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || len(value.Comparisons) == 0 {
		return errors.New("run record: a restoration protocol decides no key")
	}
	var keys []string
	for _, comparison := range value.Comparisons {
		if strings.TrimSpace(comparison.Key) == "" || slices.Contains(keys, comparison.Key) ||
			!comparison.valid(value.Task) {
			return fmt.Errorf("run record: restoration comparison %q is unnamed, repeated or reads no known reading", comparison.Key)
		}
		keys = append(keys, comparison.Key)
	}
	if value.Model.Kind() != artifact.KindModel || value.Recipe.Kind() != artifact.KindRecipe || !value.Task.Valid() ||
		value.Policy.Valid() && value.Policy.Kind() != artifact.KindProfile || strings.TrimSpace(value.Machine) == "" ||
		!validCodeCommit(value.Control) || strings.TrimSpace(value.Package) == "" || len(value.Arguments) == 0 || len(value.Inputs) == 0 {
		return errors.New("run record: a restoration protocol names no cell, machine, control commit, package, request or input")
	}
	for _, input := range value.Inputs {
		if strings.TrimSpace(input.Path) == "" || input.Bytes == 0 && !input.File.Valid() ||
			input.File.Valid() != value.Inputs[0].File.Valid() || input.File.Valid() && (input.File.Kind() != artifact.KindFile || value.Task != recipe.TaskInference) {
			return fmt.Errorf("run record: restoration input %q names no file or no bytes", input.Path)
		}
	}
	if value.Start != LoadStartDropped && value.Start != LoadStartResident || value.Trials <= 0 || value.Order != RestorationAlternating ||
		value.Stop != RestorationEveryTrial || !slices.Equal(value.Protected, RestorationCosts) || value.FrozenUnixNS <= 0 {
		return errors.New("run record: a restoration protocol freezes no recorded start, trials, order, stop rule, protected costs or time")
	}
	fields := reflect.TypeFor[RestorationProtocol]()
	named := 0
	for field := range fields.Fields() {
		name, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name == "-" || name == "sources" || name == "version" {
			continue
		}
		named++
		if strings.TrimSpace(value.Sources[name]) == "" {
			return fmt.Errorf("run record: a restoration protocol does not say where its %s comes from", name)
		}
	}
	if len(value.Sources) != named {
		return errors.New("run record: a restoration protocol sources a field it does not have")
	}
	return nil
}

// canonicalizeRestorationRecord refuses a record that names no protocol or candidate commit, a build of no arm or
// commit, or a trial with no place or arm, and orders nothing: the trials stay in the order they ran.
func canonicalizeRestorationRecord(value *RestorationRecord) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Protocol.Kind() != artifact.KindEvidence ||
		!validCodeCommit(value.Candidate) {
		return errors.New("run record: a restoration control names no protocol or candidate commit")
	}
	for _, build := range value.Builds {
		if build.Arm != ArmControl && build.Arm != ArmCandidate || !validCodeCommit(build.Commit) {
			return errors.New("run record: a restoration build names no arm or commit")
		}
	}
	for _, trial := range value.Trials {
		if trial.Sequence <= 0 || trial.Arm != ArmControl && trial.Arm != ArmCandidate || trial.Attempt.Valid() && trial.Attempt.Kind() != artifact.KindEvidence ||
			len(trial.Requests) != 0 && !trial.Attempt.Valid() || slices.ContainsFunc(trial.Requests, func(id artifact.ID) bool { return id.Kind() != artifact.KindEvidence }) {
			return errors.New("run record: a restoration trial names no place, arm or serving attempt")
		}
	}
	return nil
}

// finiteNonNegative says value is a number and not below zero.
func finiteNonNegative(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0
}

// NewRestorationProtocol identifies a frozen protocol, refusing one that leaves any part of the comparison open.
func NewRestorationProtocol(value RestorationProtocol) (RestorationProtocol, error) {
	return restorationProtocolCodec().NewInitial(value)
}

// RestorationProtocolAlias names the newest protocol frozen for the restoration key.
func RestorationProtocolAlias(key string) string {
	return RestorationProtocolAliasRoot + key
}

// PublishRestorationProtocol commits the frozen protocol as the newest of each key it decides (RestorationProtocolAlias),
// citing its model and recipe. The same protocol again changes nothing.
func PublishRestorationProtocol(ctx context.Context, repository artifact.Repository, value RestorationProtocol) (RestorationProtocol, error) {
	protocol, err := NewRestorationProtocol(value)
	if err != nil {
		return RestorationProtocol{}, err
	}
	var aliases []artifact.AliasBinding
	for _, comparison := range protocol.Comparisons {
		binding, moved, err := artifact.MoveAlias(ctx, repository, RestorationProtocolAlias(comparison.Key), protocol.ID)
		if err != nil {
			return RestorationProtocol{}, err
		}
		if moved {
			aliases = append(aliases, binding)
		}
	}
	batch, err := restorationProtocolCodec().Batch("restoration/protocols/"+protocol.ID.String(), protocol,
		artifact.DependencyLineage(protocol.ID, protocol.Model, protocol.Recipe), aliases)
	if err != nil {
		return RestorationProtocol{}, err
	}
	_, err = artifact.Publish(ctx, repository, batch)
	return protocol, err
}

// RestorationProtocolOf is the newest protocol frozen for the restoration key, and whether one is.
func RestorationProtocolOf(ctx context.Context, reader artifact.Reader, key string) (RestorationProtocol, bool, error) {
	return restorationProtocolCodec().Resolve(ctx, reader, RestorationProtocolAlias(key))
}

// RequireRestorationProtocol reads the frozen protocol id names.
func RequireRestorationProtocol(ctx context.Context, reader artifact.Reader, id artifact.ID) (RestorationProtocol, error) {
	return restorationProtocolCodec().Require(ctx, reader, id)
}

// PublishRestorationRecord commits what one run of a frozen protocol, or of a frozen calibration (RestorationCalibration),
// measured, depending on its protocol and on every
// serving attempt its trials handed off, so the record is found from either (RestorationRecordsOf), and the attempts it
// depends on are read by no live scorecard (scorecard's set-aside rule).
func PublishRestorationRecord(ctx context.Context, repository artifact.Repository, value RestorationRecord) (RestorationRecord, error) {
	record, err := restorationRecordCodec().NewInitial(value)
	if err != nil {
		return RestorationRecord{}, err
	}
	if _, err := RequireRestorationProtocol(ctx, repository, record.Protocol); err != nil {
		if _, calibrated := restorationCalibrationCodec().Require(ctx, repository, record.Protocol); calibrated != nil {
			return RestorationRecord{}, fmt.Errorf("run record: a restoration record's protocol %s is no frozen protocol (%w) and no frozen calibration (%w)", record.Protocol, err, calibrated)
		}
	}
	parents := []artifact.ID{record.Protocol}
	for _, trial := range record.Trials {
		for _, id := range trial.Attempts() {
			if !slices.Contains(parents, id) {
				parents = append(parents, id)
			}
		}
	}
	batch, err := restorationRecordCodec().DependentBatch("restoration/controls/"+record.ID.String(), record, parents...)
	if err != nil {
		return RestorationRecord{}, err
	}
	_, err = artifact.Publish(ctx, repository, batch)
	return record, err
}

// RestorationRecordsOf are the records published of the frozen protocol id, in the order of their identities.
func RestorationRecordsOf(ctx context.Context, reader artifact.Reader, id artifact.ID) ([]RestorationRecord, error) {
	children, err := reader.Children(ctx, id)
	if err != nil {
		return nil, err
	}
	var records []RestorationRecord
	for _, edge := range children {
		if edge.Relation != artifact.RelationDependsOn {
			continue
		}
		descriptor, found, err := reader.Artifact(ctx, edge.Child)
		if err != nil {
			return nil, err
		}
		if !found || descriptor.Schema != RestorationRecordSchema {
			continue
		}
		record, err := restorationRecordCodec().Require(ctx, reader, edge.Child)
		if err != nil {
			return nil, err
		}
		if record.Protocol == id {
			records = append(records, record)
		}
	}
	slices.SortFunc(records, func(a, b RestorationRecord) int { return strings.Compare(a.ID.String(), b.ID.String()) })
	return records, nil
}

const (
	// RestorationClaimMediaType identifies one trial of a restoration control claimed before its arm runs.
	RestorationClaimMediaType = "application/vnd.overgo.restoration-claim+json"
	// RestorationClaimSchema identifies its wire contract.
	RestorationClaimSchema = "overgo/restoration-claim/v1"
	// RestorationClaimAliasRoot scopes the claim open on each cell and commit (RestorationClaimAlias).
	RestorationClaimAliasRoot = "restoration/claim/"
)

// RestorationClaim is one trial of a restoration control, claimed in the store before its arm runs: the protocol, the
// arm and its place in the frozen order, the cell the arm measures (its model and recipe), the commit the arm built, and
// the store's head sequence when it was claimed. While the claim is open (RestorationClaimAlias binds it), every serving
// attempt of that cell by that commit the store introduced after the sequence is the trial's, and scorecard's set-aside
// rule reads it as set aside from the moment it exists, whatever becomes of the process that ran it: a historical arm
// cannot be told to publish its attempts set aside, so the run claims them before they exist. Closing the claim
// (CloseRestorationClaim) leaves set aside only the attempts the trial handed off, which the run sets aside by name
// first.
type RestorationClaim struct {
	Version  uint16         `json:"version"`
	Protocol artifact.ID    `json:"protocol"`
	Arm      RestorationArm `json:"arm"`
	Sequence int            `json:"sequence"`
	Model    artifact.ID    `json:"model"`
	Recipe   artifact.ID    `json:"recipe"`
	Commit   string         `json:"commit"`
	After    uint64         `json:"after"`
	ID       artifact.ID    `json:"-"`
}

var restorationClaimCodec = sync.OnceValue(func() artifact.DocumentCodec[RestorationClaim] {
	return artifact.JSONDocumentCodec(
		"restoration claim", artifact.KindEvidence, RestorationClaimMediaType, RestorationClaimSchema,
		canonicalizeRestorationClaim,
		func(value RestorationClaim) artifact.ID { return value.ID },
		func(value *RestorationClaim, id artifact.ID) { value.ID = id },
	)
})

// canonicalizeRestorationClaim refuses a claim that names no protocol, arm, place, model, recipe or commit.
func canonicalizeRestorationClaim(value *RestorationClaim) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion || value.Protocol.Kind() != artifact.KindEvidence || value.Arm != ArmControl && value.Arm != ArmCandidate ||
		value.Sequence <= 0 || value.Model.Kind() != artifact.KindModel || value.Recipe.Kind() != artifact.KindRecipe || !validCodeCommit(value.Commit) {
		return errors.New("run record: a restoration claim names no protocol, arm, place, cell or commit")
	}
	return nil
}

// NewRestorationClaim identifies a claim without committing it: the claim its fields make, as a journal that kept a
// claim, which keeps no identity, holds it.
func NewRestorationClaim(value RestorationClaim) (RestorationClaim, error) {
	return restorationClaimCodec().NewInitial(value)
}

// RestorationClaimAlias names the claim open on the cell of model and recipe at commit.
func RestorationClaimAlias(model, recipe artifact.ID, commit string) string {
	return RestorationClaimAliasRoot + model.String() + "/" + recipe.String() + "/" + commit
}

// OpenRestorationClaim commits the claim and binds its cell's alias to it, citing its protocol. It is refused where a
// claim is open on the cell and commit already: the run that left it open resumes it, closing it, first.
func OpenRestorationClaim(ctx context.Context, repository artifact.Repository, value RestorationClaim) (RestorationClaim, error) {
	claim, err := restorationClaimCodec().NewInitial(value)
	if err != nil {
		return RestorationClaim{}, err
	}
	batch, err := restorationClaimCodec().Batch("restoration/claims/"+claim.ID.String(), claim, artifact.DependencyLineage(claim.ID, claim.Protocol),
		[]artifact.AliasBinding{{Name: RestorationClaimAlias(claim.Model, claim.Recipe, claim.Commit), Target: claim.ID}})
	if err != nil {
		return RestorationClaim{}, err
	}
	_, err = artifact.Publish(ctx, repository, batch)
	return claim, err
}

// OpenRestorationClaimOf is the claim open on the cell of model and recipe at commit, and whether one is.
func OpenRestorationClaimOf(ctx context.Context, reader artifact.Reader, model, recipe artifact.ID, commit string) (RestorationClaim, bool, error) {
	return restorationClaimCodec().Resolve(ctx, reader, RestorationClaimAlias(model, recipe, commit))
}

// CloseRestorationClaim unbinds the claim's cell alias, where it binds the claim still, the claim its fields make
// (NewRestorationClaim), so one a journal kept, read back with no identity, closes too: from then on the cell's attempts
// at its commit are read as the store judges each by name.
func CloseRestorationClaim(ctx context.Context, repository artifact.Repository, claim RestorationClaim) error {
	claim, err := NewRestorationClaim(claim)
	if err != nil {
		return err
	}
	alias := RestorationClaimAlias(claim.Model, claim.Recipe, claim.Commit)
	current, open, err := repository.ResolveAlias(ctx, alias)
	if err != nil || !open || current != claim.ID {
		return err
	}
	_, err = artifact.Publish(ctx, repository, artifact.Batch{Key: "restoration/claims/closed/" + claim.ID.String(), Aliases: []artifact.AliasBinding{artifact.AliasRemoval(alias, claim.ID)}})
	return err
}

// OpenRestorationClaims are the claims open in store, in the order of their aliases: each a run left open, its trial's
// cell's attempts at its commit read as set aside until the run resumes and closes it.
func OpenRestorationClaims(ctx context.Context, store *overgodb.Store) ([]RestorationClaim, error) {
	var claims []RestorationClaim
	err := store.VisitAliases(ctx, RestorationClaimAliasRoot, func(alias overgodb.AliasView) error {
		claim, err := restorationClaimCodec().Require(ctx, store, alias.Target)
		claims = append(claims, claim)
		return err
	})
	return claims, err
}

const (
	// RestorationCalibrationMediaType identifies a control-against-control calibration of one substitution, frozen
	// before its trials.
	RestorationCalibrationMediaType = "application/vnd.overgo.restoration-calibration+json"
	// RestorationCalibrationSchema identifies its wire contract.
	RestorationCalibrationSchema = "overgo/restoration-calibration/v1"
	// RestorationCalibrationAliasRoot scopes the newest calibration frozen for each restoration key
	// (RestorationCalibrationAlias).
	RestorationCalibrationAliasRoot = "restoration/calibration/"
)

// RestorationCalibration is a control-against-control calibration of one restoration key whose target was set to a
// reading by hand, frozen before its trials: the terms both of its arms run (Terms, a protocol of the one key whose arms
// both build its control commit, a run's candidate being that commit too), and the owner's answers it is judged by,
// each with the decision that asked and the landing whose message recorded the answer (decided.RecordedAnswer):
// the practical cap, in milliseconds, the most a candidate may lose on the key's reading and still restore it; the
// one-sided confidence and the power the paired bound judges and sizes trials by (tensorstats.BoundLoss,
// tensorstats.NoninferiorityTrials); and the trials an arm it runs, its terms' trials. Its records are restoration
// records whose protocol is the calibration.
type RestorationCalibration struct {
	Version        uint16              `json:"version"`
	Terms          RestorationProtocol `json:"terms"`
	Cap            float64             `json:"cap_ms"`
	CapDecision    string              `json:"cap_decision"`
	CapCommit      string              `json:"cap_commit"`
	Confidence     float64             `json:"confidence"`
	Power          float64             `json:"power"`
	LevelsDecision string              `json:"levels_decision"`
	LevelsCommit   string              `json:"levels_commit"`
	RoundsDecision string              `json:"rounds_decision"`
	RoundsCommit   string              `json:"rounds_commit"`
	ID             artifact.ID         `json:"-"`
}

var restorationCalibrationCodec = sync.OnceValue(func() artifact.DocumentCodec[RestorationCalibration] {
	return artifact.JSONDocumentCodec(
		"restoration calibration", artifact.KindEvidence, RestorationCalibrationMediaType, RestorationCalibrationSchema,
		canonicalizeRestorationCalibration,
		func(value RestorationCalibration) artifact.ID { return value.ID },
		func(value *RestorationCalibration, id artifact.ID) { value.ID = id },
	)
})

// canonicalizeRestorationCalibration refuses a calibration whose terms leave any part of the comparison open
// (canonicalizeRestorationProtocol) or decide another count of keys than one, whose cap is no length of time above
// none, whose confidence or power decides nothing (tensorstats.ValidLevel), or whose cap, levels or rounds name no
// decision or no commit that recorded its answer.
func canonicalizeRestorationCalibration(value *RestorationCalibration) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion {
		return errors.New("run record: a restoration calibration has no version")
	}
	value.Terms.ID = artifact.ID{}
	if value.Terms.Version != artifact.InitialDocumentVersion {
		return errors.New("run record: a restoration calibration's terms have no version")
	}
	if err := canonicalizeRestorationProtocol(&value.Terms); err != nil {
		return err
	}
	switch {
	case len(value.Terms.Comparisons) != 1:
		return fmt.Errorf("run record: a restoration calibration decides %d keys, not one", len(value.Terms.Comparisons))
	case !finiteNonNegative(value.Cap) || value.Cap == 0:
		return fmt.Errorf("run record: restoration calibration of %s caps a loss at %v ms, no length of time above none", value.Terms.Comparisons[0].Key, value.Cap)
	case !tensorstats.ValidLevel(value.Confidence) || !tensorstats.ValidLevel(value.Power):
		return fmt.Errorf("run record: restoration calibration of %s judges at confidence %v and power %v, a level that decides nothing", value.Terms.Comparisons[0].Key,
			value.Confidence, value.Power)
	case strings.TrimSpace(value.CapDecision) == "" || !validCodeCommit(value.CapCommit) || strings.TrimSpace(value.LevelsDecision) == "" || !validCodeCommit(value.LevelsCommit) ||
		strings.TrimSpace(value.RoundsDecision) == "" || !validCodeCommit(value.RoundsCommit):
		return fmt.Errorf("run record: restoration calibration of %s names no decision or no commit that recorded its cap, levels or rounds", value.Terms.Comparisons[0].Key)
	}
	return nil
}

// RestorationCalibrationAlias names the newest calibration frozen for the restoration key.
func RestorationCalibrationAlias(key string) string {
	return RestorationCalibrationAliasRoot + key
}

// PublishRestorationCalibration commits the frozen calibration as the newest of its key (RestorationCalibrationAlias),
// depending on its terms' model and recipe.
func PublishRestorationCalibration(ctx context.Context, repository artifact.Repository, value RestorationCalibration) (RestorationCalibration, error) {
	calibration, err := restorationCalibrationCodec().NewInitial(value)
	if err != nil {
		return RestorationCalibration{}, err
	}
	var aliases []artifact.AliasBinding
	binding, moved, err := artifact.MoveAlias(ctx, repository, RestorationCalibrationAlias(calibration.Terms.Comparisons[0].Key), calibration.ID)
	if err != nil {
		return RestorationCalibration{}, err
	}
	if moved {
		aliases = append(aliases, binding)
	}
	batch, err := restorationCalibrationCodec().Batch("restoration/calibrations/"+calibration.ID.String(), calibration,
		artifact.DependencyLineage(calibration.ID, calibration.Terms.Model, calibration.Terms.Recipe), aliases)
	if err != nil {
		return RestorationCalibration{}, err
	}
	_, err = artifact.Publish(ctx, repository, batch)
	return calibration, err
}

// RestorationCalibrationOf is the newest calibration frozen for the restoration key, and whether one is.
func RestorationCalibrationOf(ctx context.Context, reader artifact.Reader, key string) (RestorationCalibration, bool, error) {
	return restorationCalibrationCodec().Resolve(ctx, reader, RestorationCalibrationAlias(key))
}

// Protocol is the calibration's terms as a run measures them and a judge reads them: the protocol whose identity is the
// calibration's, so its records name the calibration (PublishRestorationRecord) and its attempts are set aside under it.
func (calibration RestorationCalibration) Protocol() RestorationProtocol {
	protocol := calibration.Terms
	protocol.ID = calibration.ID
	return protocol
}
