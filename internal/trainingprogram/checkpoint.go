package trainingprogram

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unsafe"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/binaryschema"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/fsatomic"
	"overgo/internal/hostoptimizer"
	"overgo/internal/modelartifact"
	"overgo/internal/strictjson"
)

const (
	CheckpointFilename = "checkpoint.json"
	CheckpointWeights  = "model.safetensors"
	// CheckpointModel is the trained model a run over a GGUF base publishes
	// in that base's layout, the model the server opens: the first of two
	// shards, holding the base's metadata and every tensor training held.
	// A checkpoint binds the complete weights manifest, including the frozen
	// shard, as its weights in place of CheckpointWeights.
	CheckpointModel = "model-00001-of-00002.gguf"
	// CheckpointFrozenShard is the trained model's second shard: the base's
	// tensors training never held, the same bytes for every run over that
	// base, which the runs share.
	CheckpointFrozenShard = "model-00002-of-00002.gguf"
	// resumeFilename holds the resume sidecar's document: the optimizer
	// progress, dataset stream position and RNG only a continued run reads.
	resumeFilename = "resume.json"
	// momentumFilename holds the resume sidecar's momentum as raw
	// little-endian values in the dtype the trainer steps.
	momentumFilename = "momentum.bin"
	// momentumF32 and momentumF64 name the dtypes a momentum file holds, and
	// momentumF32F64 a file of f32 values then f64 ones, the momentum of a
	// trainer that steps its leading parameters on a device and the rest on
	// the host (hostoptimizer.State).
	momentumF32    = "f32"
	momentumF64    = "f64"
	momentumF32F64 = "f32+f64"
)

type RNGState struct {
	Name      string      `json:"name"`
	Algorithm artifact.ID `json:"algorithm"`
	Seed      uint64      `json:"seed"`
	Counter   uint64      `json:"counter"`
}

type LineageParent struct {
	Artifact artifact.ID       `json:"artifact"`
	Relation artifact.Relation `json:"relation"`
}

type DatasetState struct {
	Identity artifact.ID `json:"identity"`
	Position uint64      `json:"position"`
}

// RouterControllerState is the exact next-step selection state for one routed layer and dataset stratum.
type RouterControllerState struct {
	Policy   artifact.ID `json:"policy"`
	Stratum  artifact.ID `json:"stratum"`
	Layer    int         `json:"layer"`
	NextBias []float32   `json:"next_bias"`
}

// RouterControllerAuthority describes the policy and geometry allowed to resume stored router state.
type RouterControllerAuthority struct {
	Policy  artifact.ID
	Stratum artifact.ID
	Layer   int
	Experts int
}

type CheckpointSpec struct {
	RunPlan           artifact.ID
	Program           artifact.ID
	Model             artifact.ID
	Dataset           artifact.ID
	Split             artifact.ID
	Stream            DatasetState
	Optimizer         hostoptimizer.State
	ParameterCount    int
	RNG               []RNGState
	Processors        []artifact.ID
	Projectors        []artifact.ID
	Codecs            []artifact.ID
	Lineage           []LineageParent
	RouterControllers []RouterControllerState
	Accumulation      int
	// IdentityOnly has PublishCheckpoint identify the checkpoint and keep no
	// file: a training proof's verification reads the identity alone.
	IdentityOnly bool
}

type Checkpoint struct {
	version uint16
	id      artifact.ID
	RunPlan artifact.ID `json:"run_plan"`
	Program artifact.ID `json:"program"`
	Model   artifact.ID `json:"model"`
	Weights artifact.ID `json:"weights"`
	// Resume names the resume sidecar, which names Weights in turn.
	Resume            artifact.ID             `json:"resume"`
	Dataset           artifact.ID             `json:"dataset"`
	Split             artifact.ID             `json:"split"`
	ParameterCount    int                     `json:"parameter_count"`
	Processors        []artifact.ID           `json:"processors"`
	Projectors        []artifact.ID           `json:"projectors,omitempty"`
	Codecs            []artifact.ID           `json:"codecs,omitempty"`
	Lineage           []LineageParent         `json:"lineage"`
	RouterControllers []RouterControllerState `json:"router_controllers,omitempty"`
	Accumulation      int                     `json:"accumulation"`
	// Stream, Optimizer and RNG only continue the run: the resume sidecar
	// holds them, and a checkpoint read without it leaves them empty.
	Stream    DatasetState        `json:"-"`
	Optimizer hostoptimizer.State `json:"-"`
	RNG       []RNGState          `json:"-"`
	// momentum identifies the sidecar's momentum file, and companions the files the sidecar names beside it; both
	// are valid only while the sidecar's state is held.
	momentum   artifact.ID
	companions map[string]artifact.ID
}

type checkpointDocument struct {
	Version uint16 `json:"version"`
	Checkpoint
}

// resumeDocument is the resume sidecar's document, bound by digest to the
// weights it continues and to its momentum file.
type resumeDocument struct {
	Version      uint16               `json:"version"`
	Weights      artifact.ID          `json:"weights"`
	PlanIdentity string               `json:"plan_identity"`
	Config       hostoptimizer.Config `json:"config"`
	Step         int                  `json:"step"`
	Momentum     artifact.ID          `json:"momentum"`
	DType        string               `json:"dtype"`
	// F32Values is how many of an f32+f64 file's values are f32, the leading ones.
	F32Values int          `json:"f32_values,omitzero"`
	Stream    DatasetState `json:"stream"`
	RNG       []RNGState   `json:"rng"`
	// Companions is each file a run wrote in a directory of the checkpoint's own, the average and an adapter among
	// them, by its path there, with its digest: a resume holds each to it, as it holds the weights and the momentum.
	Companions map[string]artifact.ID `json:"companions,omitempty"`
}

func (c Checkpoint) ID() artifact.ID { return c.id }

var (
	// checkpointContract is the canonical checkpoint document's contract.
	checkpointContract = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/training-checkpoint/v2"}
	// Version 3 binds a complete TensorSet manifest, rather than one raw file.
	completeCheckpointContract = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/training-checkpoint/v3"}
	// resumeContract is the resume sidecar document's contract.
	resumeContract = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/training-resume/v1"}
)

// Content returns the canonical checkpoint document with its existing identity.
// Weight bytes and the resume sidecar remain separately identified.
func (c Checkpoint) Content() (artifact.Content, error) {
	if err := c.ValidateIdentity(); err != nil {
		return artifact.Content{}, err
	}
	return artifact.JSONContent(c.contract(), c.document())
}

const completeCheckpointVersion = 3

func (c Checkpoint) contract() artifact.DocumentContract {
	if c.version == completeCheckpointVersion {
		return completeCheckpointContract
	}
	return checkpointContract
}

func (c Checkpoint) document() checkpointDocument {
	if c.version == completeCheckpointVersion {
		return checkpointDocument{Version: completeCheckpointVersion, Checkpoint: c}
	}
	return checkpointDocument{Version: artifact.SecondDocumentVersion, Checkpoint: c}
}

func (c Checkpoint) resume() resumeDocument {
	_, dtype := momentumParts(c.Optimizer)
	document := resumeDocument{
		Version: artifact.InitialDocumentVersion, Weights: c.Weights,
		PlanIdentity: c.Optimizer.PlanIdentity, Config: c.Optimizer.Config, Step: c.Optimizer.Step,
		Momentum: c.momentum, DType: dtype, Stream: c.Stream, RNG: c.RNG, Companions: c.companions,
	}
	if dtype == momentumF32F64 {
		document.F32Values = len(c.Optimizer.MomentumF32)
	}
	return document
}

// Batch binds a complete on-disk checkpoint to its canonical document, its
// resume sidecar, weights, lineage and locations, each file identified by
// its digest. It does not copy weights or activate a model recipe.
func (c Checkpoint) Batch(key, directory string) (artifact.Batch, error) {
	if err := c.ValidateIdentity(); err != nil {
		return artifact.Batch{}, err
	}
	var contents []artifact.Content
	for _, document := range []struct {
		name     string
		contract artifact.DocumentContract
		id       artifact.ID
	}{{CheckpointFilename, c.contract(), c.id}, {resumeFilename, resumeContract, c.Resume}} {
		data, err := os.ReadFile(readnotes.Path(filepath.Join(directory, document.name)))
		if err != nil {
			return artifact.Batch{}, err
		}
		content, err := document.contract.ContentBytes(data)
		if err != nil || content.Descriptor.ID != document.id {
			return artifact.Batch{}, errors.Join(errors.New("training checkpoint: publication differs"), err)
		}
		contents = append(contents, content)
	}
	location, err := artifact.CanonicalLocalLocation(c.ID(), artifact.LocationDirectory, directory)
	if err != nil {
		return artifact.Batch{}, err
	}
	batch, err := artifact.NewDocumentBatch(key, contents, c.ArtifactLineage(), nil)
	if err != nil {
		return artifact.Batch{}, err
	}
	batch.Locations = []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}
	inventory, err := c.weights(directory)
	if err != nil {
		return artifact.Batch{}, err
	}
	weights, err := CheckpointWeightsPath(directory)
	if err != nil {
		return artifact.Batch{}, err
	}
	files := []struct {
		path, mediaType string
		id              artifact.ID
	}{{filepath.Join(directory, momentumFilename), "application/octet-stream", c.momentum}}
	if inventory.Manifest.ID.Valid() {
		model, err := inventory.Batch(key)
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Artifacts = model.Artifacts
		batch.Contents = append(batch.Contents, model.Contents...)
		batch.Manifests = model.Manifests
		weightsManifest, err := artifact.NewManifest(artifact.KindTensorSet, inventory.Manifest.Components)
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Manifests = append(batch.Manifests, weightsManifest)
		batch.Locations = append(batch.Locations, model.Locations...)
		batch.Lineage = append(batch.Lineage, model.Lineage...)
	} else {
		mediaType := "application/vnd.safetensors"
		if strings.EqualFold(filepath.Ext(weights), ".gguf") {
			mediaType = "application/vnd.gguf"
		}
		files = append(files, struct {
			path, mediaType string
			id              artifact.ID
		}{weights, mediaType, c.Weights})
	}
	for _, file := range files {
		info, err := os.Stat(file.path)
		if err != nil {
			return artifact.Batch{}, err
		}
		fileLocation, err := artifact.CanonicalLocalLocation(file.id, artifact.LocationFile, file.path)
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: file.id, Size: uint64(info.Size()), MediaType: file.mediaType})
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: fileLocation, Action: artifact.LocationAdd})
	}
	batch.Lineage = append(batch.Lineage,
		artifact.Lineage{Child: c.ID(), Parent: c.Weights, Relation: artifact.RelationContains},
		artifact.Lineage{Child: c.ID(), Parent: c.Resume, Relation: artifact.RelationDependsOn},
		artifact.Lineage{Child: c.Resume, Parent: c.Weights, Relation: artifact.RelationDependsOn},
		artifact.Lineage{Child: c.Resume, Parent: c.momentum, Relation: artifact.RelationContains},
	)
	return batch, batch.Validate()
}

// ValidateIdentity recomputes the checkpoint's identity, and its resume
// sidecar's while the sidecar's state is held.
func (c Checkpoint) ValidateIdentity() error {
	copy := c
	copy.RNG = slices.Clone(c.RNG)
	copy.Processors = slices.Clone(c.Processors)
	copy.Projectors = slices.Clone(c.Projectors)
	copy.Codecs = slices.Clone(c.Codecs)
	copy.Lineage = slices.Clone(c.Lineage)
	copy.RouterControllers = cloneRouterControllerStates(c.RouterControllers)
	if err := identify(&copy); err != nil || copy.Resume != c.Resume || copy.id != c.id {
		return errors.Join(err, errors.New("training checkpoint: identity differs"))
	}
	return nil
}

func (c Checkpoint) ArtifactLineage() []artifact.Lineage {
	result := make([]artifact.Lineage, len(c.Lineage))
	seen := make(map[artifact.Lineage]struct{}, len(c.Lineage)+len(c.RouterControllers)*2)
	for index, parent := range c.Lineage {
		result[index] = artifact.Lineage{Child: c.id, Parent: parent.Artifact, Relation: parent.Relation}
		seen[result[index]] = struct{}{}
	}
	for _, controller := range c.RouterControllers {
		for _, parent := range []artifact.ID{controller.Policy, controller.Stratum} {
			edge := artifact.Lineage{Child: c.id, Parent: parent, Relation: artifact.RelationDependsOn}
			if _, found := seen[edge]; found {
				continue
			}
			seen[edge] = struct{}{}
			result = append(result, edge)
		}
	}
	return result
}

// identify canonicalizes checkpoint and sets its document identity, and its
// resume sidecar's while the sidecar's state is held.
func identify(checkpoint *Checkpoint) error {
	if err := canonicalizeCheckpoint(checkpoint); err != nil {
		return err
	}
	if checkpoint.momentum.Valid() {
		if !checkpoint.Stream.Identity.Valid() {
			return errors.New("training checkpoint: invalid stream authority")
		}
		if err := canonicalRNG(&checkpoint.RNG); err != nil {
			return err
		}
		resume, err := artifact.JSONID(artifact.KindCheckpoint, checkpoint.resume())
		if err != nil {
			return err
		}
		checkpoint.Resume = resume
	}
	if checkpoint.Resume.Kind() != artifact.KindCheckpoint {
		return errors.New("training checkpoint: resume sidecar identity absent")
	}
	id, err := artifact.JSONID(artifact.KindCheckpoint, checkpoint.document())
	checkpoint.id = id
	return err
}

// ParseCheckpoint reads a checkpoint document without its resume sidecar.
func ParseCheckpoint(data []byte) (Checkpoint, error) {
	var document checkpointDocument
	if err := json.Unmarshal(data, &document); err != nil ||
		document.Version != artifact.SecondDocumentVersion && document.Version != completeCheckpointVersion {
		return Checkpoint{}, errors.Join(fmt.Errorf("training checkpoint: expected version %d or %d with momentum, stream and RNG in the resume sidecar; an earlier version inlined them and is republished from its run", artifact.SecondDocumentVersion, completeCheckpointVersion), err)
	}
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return Checkpoint{}, fmt.Errorf("training checkpoint: decode: %w", err)
	}
	checkpoint := document.Checkpoint
	checkpoint.version = document.Version
	if err := identify(&checkpoint); err != nil {
		return Checkpoint{}, err
	}
	return checkpoint, nil
}

// PublishCheckpoint publishes, at a fresh target, the weights writeWeights
// stages with the checkpoint document and resume sidecar that bind them. A
// spec that asks for the identity only gets the checkpoint a publication
// would name, the weights staged to be identified and then removed, and
// nothing at target.
func PublishCheckpoint(target string, spec CheckpointSpec, writeWeights func(string) error) (Checkpoint, error) {
	if strings.TrimSpace(target) == "" || writeWeights == nil {
		return Checkpoint{}, errors.New("training checkpoint: target and weight writer are required")
	}
	if err := hostoptimizer.ValidateState(spec.Optimizer, spec.Optimizer.PlanIdentity, spec.ParameterCount); err != nil {
		return Checkpoint{}, fmt.Errorf("training checkpoint: %w", err)
	}
	target, err := filepath.Abs(target)
	if err != nil {
		return Checkpoint{}, err
	}
	if _, err := os.Stat(target); err == nil {
		return Checkpoint{}, errors.New("training checkpoint: target already exists")
	} else if !errors.Is(err, os.ErrNotExist) {
		return Checkpoint{}, err
	}
	parent := filepath.Dir(target)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return Checkpoint{}, err
	}
	stage, err := os.MkdirTemp(parent, ".overgo-checkpoint-*")
	if err != nil {
		return Checkpoint{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = os.RemoveAll(stage)
		}
	}()
	if err := writeWeights(stage); err != nil {
		return Checkpoint{}, err
	}
	weightsID, inventory, err := identifyCheckpointWeights(stage, false)
	if err != nil {
		return Checkpoint{}, err
	}
	companions, err := companionFiles(stage)
	if err != nil {
		return Checkpoint{}, err
	}
	// The momentum is hashed and streamed to disk from the trainer's own
	// buffer.
	values, _ := momentumParts(spec.Optimizer)
	momentum, err := momentumID(values)
	if err != nil {
		return Checkpoint{}, err
	}
	checkpoint := Checkpoint{
		RunPlan: spec.RunPlan, Program: spec.Program, Model: spec.Model, Weights: weightsID,
		Dataset: spec.Dataset, Split: spec.Split, Stream: spec.Stream,
		Optimizer: spec.Optimizer, ParameterCount: spec.ParameterCount,
		RNG: slices.Clone(spec.RNG), Processors: slices.Clone(spec.Processors),
		Projectors: slices.Clone(spec.Projectors), Codecs: slices.Clone(spec.Codecs),
		Lineage: slices.Clone(spec.Lineage), RouterControllers: cloneRouterControllerStates(spec.RouterControllers),
		Accumulation: spec.Accumulation, momentum: momentum, companions: companions,
	}
	if inventory.Manifest.ID.Valid() {
		checkpoint.version = completeCheckpointVersion
	}
	if err := identify(&checkpoint); err != nil {
		return Checkpoint{}, err
	}
	if spec.IdentityOnly {
		// The stage is not committed, so it is removed on return.
		return checkpoint, nil
	}
	// Each document is written as the canonical bytes its identity hashes.
	if err := writeMomentum(filepath.Join(stage, momentumFilename), values); err != nil {
		return Checkpoint{}, err
	}
	for name, document := range map[string]any{CheckpointFilename: checkpoint.document(), resumeFilename: checkpoint.resume()} {
		data, err := json.Marshal(document)
		if err != nil {
			return Checkpoint{}, err
		}
		if err := atomicfile.Write(filepath.Join(stage, name), data, 0o644); err != nil {
			return Checkpoint{}, err
		}
	}
	// The checkpoint's name reaches the disk with what it names.
	if err := fsatomic.Replace(stage, target); err != nil {
		return Checkpoint{}, fmt.Errorf("training checkpoint: publish: %w", err)
	}
	committed = true
	return checkpoint, nil
}

// ReadCheckpoint verifies published metadata and weights without reading optimizer payloads.
func ReadCheckpoint(directory string) (Checkpoint, error) {
	data, err := os.ReadFile(readnotes.Path(filepath.Join(directory, CheckpointFilename)))
	if err != nil {
		return Checkpoint{}, err
	}
	checkpoint, err := ParseCheckpoint(data)
	if err != nil {
		return Checkpoint{}, err
	}
	if _, err := checkpoint.weights(directory); err != nil {
		return Checkpoint{}, err
	}
	return checkpoint, nil
}

// LoadCheckpoint reads a published checkpoint with its resume sidecar,
// holding each file to the digest the document chain names.
func LoadCheckpoint(directory string) (Checkpoint, error) {
	checkpoint, err := ReadCheckpoint(directory)
	if err != nil {
		return Checkpoint{}, err
	}
	data, err := os.ReadFile(readnotes.Path(filepath.Join(directory, resumeFilename)))
	if err != nil {
		return Checkpoint{}, fmt.Errorf("training checkpoint: resume sidecar: %w", err)
	}
	var resume resumeDocument
	if err := strictjson.DecodeBytes(data, &resume); err != nil {
		return Checkpoint{}, fmt.Errorf("training checkpoint: decode resume sidecar: %w", err)
	}
	if resume.Version != artifact.InitialDocumentVersion || resume.Weights != checkpoint.Weights {
		return Checkpoint{}, errors.New("training checkpoint: resume sidecar is bound to other weights")
	}
	// The state is the one its publication validated: the digests chain from
	// the checkpoint identity to every momentum byte.
	state, err := readMomentum(filepath.Join(directory, momentumFilename), resume, checkpoint.ParameterCount)
	if err != nil {
		return Checkpoint{}, err
	}
	if err := holdCompanions(directory, resume.Companions); err != nil {
		return Checkpoint{}, err
	}
	checkpoint.Stream, checkpoint.RNG, checkpoint.Optimizer, checkpoint.momentum = resume.Stream, resume.RNG, state, resume.Momentum
	checkpoint.companions = resume.Companions
	return checkpoint, checkpoint.ValidateIdentity()
}

// companionFiles identifies each file in a directory of the stage's own, by its slash path beneath the stage: what a run
// writes beside the weights, the moving average and an adapter, which the resume names so that a resume holds it.
func companionFiles(stage string) (map[string]artifact.ID, error) {
	entries, err := os.ReadDir(stage)
	if err != nil {
		return nil, err
	}
	companions := map[string]artifact.ID{}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		err := filepath.WalkDir(filepath.Join(stage, entry.Name()), func(path string, file fs.DirEntry, err error) error {
			if err != nil || file.IsDir() {
				return err
			}
			relative, err := filepath.Rel(stage, path)
			if err != nil {
				return err
			}
			companions[filepath.ToSlash(relative)], err = artifact.IdentifyFile(artifact.KindFile, path)
			return err
		})
		if err != nil {
			return nil, err
		}
	}
	return companions, nil
}

// holdCompanions refuses a checkpoint whose named companion is missing or holds other bytes than its digest names.
func holdCompanions(directory string, companions map[string]artifact.ID) error {
	for _, name := range slices.Sorted(maps.Keys(companions)) {
		id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(directory, filepath.FromSlash(name)))
		if err != nil {
			return fmt.Errorf("training checkpoint: the resume names %s, which cannot be read: %w", name, err)
		}
		if id != companions[name] {
			return fmt.Errorf("training checkpoint: %s differs from the digest the resume names", name)
		}
	}
	return nil
}

// momentumParts views the momentum state holds as its little-endian bytes
// in place, in parameter order, and names their dtypes: one, or f32 then f64
// for a state that holds both. The momentum file is written and read through
// the views, so streaming it never holds a second copy. Every target overgo
// builds for is little-endian.
func momentumParts(state hostoptimizer.State) ([][]byte, string) {
	f32 := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(state.MomentumF32))), len(state.MomentumF32)*binaryschema.Uint32Bytes)
	f64 := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(state.Momentum))), len(state.Momentum)*binaryschema.Uint64Bytes)
	switch {
	case len(state.MomentumF32) == 0:
		return [][]byte{f64}, momentumF64
	case len(state.Momentum) == 0:
		return [][]byte{f32}, momentumF32
	}
	return [][]byte{f32, f64}, momentumF32F64
}

// momentumID is the identity of the momentum file parts make, in order.
func momentumID(parts [][]byte) (artifact.ID, error) {
	hasher, err := artifact.NewHasher(artifact.KindFile)
	if err != nil {
		return artifact.ID{}, err
	}
	for _, part := range parts {
		hasher.Write(part)
	}
	id, _ := hasher.ID()
	return id, nil
}

// writeMomentum writes the momentum file parts make, in order, and flushes it to the disk.
func writeMomentum(path string, parts [][]byte) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	for _, part := range parts {
		if _, err := file.Write(part); err != nil {
			return errors.Join(err, file.Close())
		}
	}
	return errors.Join(file.Sync(), file.Close())
}

// CheckpointWeightsPath resolves current and legacy checkpoint layouts.
// A selected GGUF's declared shards are verified by the inventory owner.
func CheckpointWeightsPath(directory string) (string, error) {
	for _, name := range []string{CheckpointModel, "model.gguf", CheckpointWeights} {
		path := filepath.Join(directory, name)
		if _, err := os.Stat(readnotes.Path(path)); err == nil {
			return path, nil
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
	}
	return "", fmt.Errorf("training checkpoint: weights absent in %s: %w", directory, os.ErrNotExist)
}

func identifyCheckpointWeights(directory string, legacy bool) (artifact.ID, modelartifact.Inventory, error) {
	path, err := CheckpointWeightsPath(directory)
	if err != nil {
		return artifact.ID{}, modelartifact.Inventory{}, err
	}
	if strings.EqualFold(filepath.Ext(path), ".gguf") {
		inventory, err := modelartifact.FromGGUFPath(context.Background(), path, nil)
		if err != nil {
			return artifact.ID{}, modelartifact.Inventory{}, err
		}
		if legacy {
			if len(inventory.Components) != 1 {
				return artifact.ID{}, modelartifact.Inventory{}, errors.New("training checkpoint: v2 split weights lack complete identity; recover from the original run")
			}
			return inventory.Components[0].ID, modelartifact.Inventory{}, nil
		}
		manifest, err := artifact.NewManifest(artifact.KindTensorSet, inventory.Manifest.Components)
		return manifest.ID, inventory, err
	}
	file, err := os.Open(readnotes.Path(path))
	if err != nil {
		return artifact.ID{}, modelartifact.Inventory{}, err
	}
	id, _, identifyErr := artifact.Identify(artifact.KindTensorSet, file)
	return id, modelartifact.Inventory{}, errors.Join(identifyErr, file.Close())
}

func (c Checkpoint) weights(directory string) (modelartifact.Inventory, error) {
	id, inventory, err := identifyCheckpointWeights(directory, c.version != completeCheckpointVersion)
	if err != nil || id != c.Weights || c.version == completeCheckpointVersion && !inventory.Manifest.ID.Valid() {
		return modelartifact.Inventory{}, errors.Join(errors.New("training checkpoint: weights identity differs"), err)
	}
	return inventory, nil
}

// readMomentum reads the momentum file at path, in place, into the
// optimizer state resume names, holding the file to its digest and to
// parameters values.
func readMomentum(path string, resume resumeDocument, parameters int) (hostoptimizer.State, error) {
	state := hostoptimizer.State{PlanIdentity: resume.PlanIdentity, Config: resume.Config, Step: resume.Step}
	switch {
	case resume.DType == momentumF32F64 && resume.F32Values > 0 && resume.F32Values < parameters:
		state.MomentumF32, state.Momentum = make([]float32, resume.F32Values), make([]float64, parameters-resume.F32Values)
	case resume.DType == momentumF32 && resume.F32Values == 0:
		state.MomentumF32 = make([]float32, parameters)
	case resume.DType == momentumF64 && resume.F32Values == 0:
		state.Momentum = make([]float64, parameters)
	default:
		return state, fmt.Errorf("training checkpoint: momentum of dtype %q with %d f32 values of %d is none a trainer steps", resume.DType, resume.F32Values, parameters)
	}
	parts, _ := momentumParts(state)
	file, err := os.Open(readnotes.Path(path))
	if err != nil {
		return state, fmt.Errorf("training checkpoint: resume sidecar: %w", err)
	}
	defer file.Close()
	size := 0
	for _, part := range parts {
		size += len(part)
	}
	info, err := file.Stat()
	if err != nil || info.Size() != int64(size) {
		return state, errors.Join(fmt.Errorf("training checkpoint: the momentum file does not hold %d %s values", parameters, resume.DType), err)
	}
	for _, part := range parts {
		if _, err := io.ReadFull(file, part); err != nil {
			return state, err
		}
	}
	if id, err := momentumID(parts); err != nil || id != resume.Momentum {
		return state, errors.Join(errors.New("training checkpoint: momentum file differs from its resume sidecar"), err)
	}
	return state, nil
}

type ResumeAuthority struct {
	Model             artifact.ID
	Stream            DatasetState
	OptimizerPlan     string
	RouterControllers []RouterControllerAuthority
}

func ValidateResume(plan TrainingRunPlan, checkpoint Checkpoint, authority ResumeAuthority) error {
	if !checkpoint.momentum.Valid() {
		return errors.New("training checkpoint: resume needs the checkpoint's resume sidecar")
	}
	if err := checkpoint.ValidateIdentity(); err != nil {
		return err
	}
	checkpointControllers := make([]RouterControllerAuthority, len(checkpoint.RouterControllers))
	for index, state := range checkpoint.RouterControllers {
		checkpointControllers[index] = routerControllerAuthority(state)
	}
	if plan.InitialMode() != InitialResume || plan.checkpoint != checkpoint.ID() ||
		plan.Program().ID() != checkpoint.Program || plan.Program().OptimizerIdentity() != checkpoint.Optimizer.PlanIdentity ||
		authority.Model != checkpoint.Model || authority.Stream != checkpoint.Stream ||
		authority.OptimizerPlan != checkpoint.Optimizer.PlanIdentity ||
		plan.Dataset() != checkpoint.Dataset || plan.Split() != checkpoint.Split ||
		!slices.Equal(plan.Processors(), checkpoint.Processors) ||
		!slices.Equal(plan.Projectors(), checkpoint.Projectors) || !slices.Equal(plan.Codecs(), checkpoint.Codecs) ||
		!slices.Equal(canonicalRouterControllerAuthorities(authority.RouterControllers), checkpointControllers) {
		return errors.New("training checkpoint: resume authority differs")
	}
	return nil
}

func canonicalizeCheckpoint(checkpoint *Checkpoint) error {
	if checkpoint == nil || checkpoint.RunPlan.Kind() != artifact.KindRecipe ||
		checkpoint.Program.Kind() != artifact.KindRecipe || checkpoint.Model.Kind() != artifact.KindModel ||
		checkpoint.Weights.Kind() != artifact.KindTensorSet || checkpoint.Dataset.Kind() != artifact.KindDataset ||
		checkpoint.Split.Kind() != artifact.KindDatasetShard ||
		checkpoint.ParameterCount <= 0 || checkpoint.Accumulation != 0 {
		return errors.New("training checkpoint: invalid authority or accumulation boundary")
	}
	for label, ids := range map[string]*[]artifact.ID{
		"processor": &checkpoint.Processors, "projector": &checkpoint.Projectors, "codec": &checkpoint.Codecs,
	} {
		kind := artifact.KindProfile
		if label == "projector" {
			kind = artifact.KindProjector
		}
		if err := canonicalCheckpointIDs(label, ids, kind); err != nil {
			return err
		}
	}
	if len(checkpoint.Processors) == 0 || len(checkpoint.Lineage) == 0 {
		return errors.New("training checkpoint: processor or lineage authority absent")
	}
	slices.SortFunc(checkpoint.Lineage, func(left, right LineageParent) int {
		if order := cmp.Compare(left.Artifact.String(), right.Artifact.String()); order != 0 {
			return order
		}
		return cmp.Compare(left.Relation, right.Relation)
	})
	for index, parent := range checkpoint.Lineage {
		if !parent.Artifact.Valid() || parent.Relation == artifact.RelationInvalid ||
			index > 0 && parent == checkpoint.Lineage[index-1] {
			return errors.New("training checkpoint: invalid lineage")
		}
	}
	if err := canonicalRouterControllerStates(&checkpoint.RouterControllers); err != nil {
		return err
	}
	return nil
}

func cloneRouterControllerStates(states []RouterControllerState) []RouterControllerState {
	copy := slices.Clone(states)
	for index := range copy {
		copy[index].NextBias = slices.Clone(copy[index].NextBias)
	}
	return copy
}

func canonicalRouterControllerStates(states *[]RouterControllerState) error {
	slices.SortFunc(*states, func(left, right RouterControllerState) int {
		return compareRouterControllerAuthority(routerControllerAuthority(left), routerControllerAuthority(right))
	})
	for index, state := range *states {
		if state.Policy.Kind() != artifact.KindRecipe || state.Stratum.Kind() != artifact.KindDatasetShard ||
			state.Layer < 0 || len(state.NextBias) == 0 ||
			index > 0 && (*states)[index-1].Policy == state.Policy &&
				(*states)[index-1].Stratum == state.Stratum && (*states)[index-1].Layer == state.Layer {
			return errors.New("training checkpoint: invalid router controller state")
		}
		for _, bias := range state.NextBias {
			if math.IsNaN(float64(bias)) || math.IsInf(float64(bias), 0) {
				return errors.New("training checkpoint: non-finite router controller state")
			}
		}
	}
	return nil
}

func routerControllerAuthority(state RouterControllerState) RouterControllerAuthority {
	return RouterControllerAuthority{Policy: state.Policy, Stratum: state.Stratum, Layer: state.Layer, Experts: len(state.NextBias)}
}

func canonicalRouterControllerAuthorities(authorities []RouterControllerAuthority) []RouterControllerAuthority {
	result := slices.Clone(authorities)
	slices.SortFunc(result, compareRouterControllerAuthority)
	return result
}

func compareRouterControllerAuthority(left, right RouterControllerAuthority) int {
	if left.Policy != right.Policy {
		return artifact.CompareID(left.Policy, right.Policy)
	}
	if left.Stratum != right.Stratum {
		return artifact.CompareID(left.Stratum, right.Stratum)
	}
	return cmp.Compare(left.Layer, right.Layer)
}

func canonicalRNG(states *[]RNGState) error {
	slices.SortFunc(*states, func(left, right RNGState) int { return cmp.Compare(left.Name, right.Name) })
	required := map[string]bool{"augmentation": false, "data": false}
	for index, state := range *states {
		if strings.TrimSpace(state.Name) == "" || strings.ContainsAny(state.Name, "\x00\r\n") ||
			state.Algorithm.Kind() != artifact.KindProfile || index > 0 && state.Name == (*states)[index-1].Name {
			return errors.New("training checkpoint: invalid RNG state")
		}
		if _, ok := required[state.Name]; ok {
			required[state.Name] = true
		}
	}
	if !required["augmentation"] || !required["data"] {
		return errors.New("training checkpoint: data and augmentation RNG state required")
	}
	return nil
}

func canonicalCheckpointIDs(label string, ids *[]artifact.ID, kind artifact.Kind) error {
	slices.SortFunc(*ids, func(left, right artifact.ID) int { return cmp.Compare(left.String(), right.String()) })
	for index, id := range *ids {
		if id.Kind() != kind || index > 0 && id == (*ids)[index-1] {
			return fmt.Errorf("training checkpoint: invalid %s identities", label)
		}
	}
	return nil
}
