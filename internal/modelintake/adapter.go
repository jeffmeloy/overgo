package modelintake

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/hfconvert"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
)

// LatentPort 45d1c5430ac11a8c2dda0fdaa8165a5fb6df6b97, docs/model-cards,
// docs/native-abi.md and configs/compaction-compatibility.json. Each release
// names its immutable HF revision. Digests are from that revision's LFS
// metadata and raw config files, including the bridges' latentport.json.
// The license is the adapter's alone. Only the safetensors bridge is used.
//
//go:embed adapter_releases.json
var adapterReleases []byte

type adapterCatalog struct {
	Bases    map[string]adapterBase    `json:"bases"`
	Releases map[string]adapterRelease `json:"releases"`
}

type adapterBase struct {
	Config string   `json:"config"`
	Shards string   `json:"shards"`
	GGUF   []string `json:"gguf,omitempty"`
}

type adapterRelease struct {
	License string            `json:"license"`
	Source  string            `json:"source,omitempty"`
	Target  string            `json:"target"`
	Files   map[string]string `json:"files"`
}

type adapterRequest struct {
	Release   string `json:"release"`
	Directory string `json:"directory"`
	Source    string `json:"source,omitempty"`
}

type adapterCandidate struct {
	directory  string
	pin        adapterRelease
	batch      artifact.Batch
	definition recipe.Definition
}

// A model opts in with <model path>.adapters.json, an array of release
// (repository@commit), directory and, for a bridge, source model path.
// Relative paths start beside the model. A request supplies no trust facts.
func prepareAdapters(ctx context.Context, target Candidate, pins []byte) ([]adapterCandidate, error) {
	claims := target.Inventory.Claims
	if len(claims) == 0 {
		return nil, nil
	}
	path := claims[0].Path
	data, err := artifact.ReadContentFile(path + ".adapters.json")
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var requests []adapterRequest
	if err := strictjson.DecodeBytes(data, &requests); err != nil {
		return nil, err
	}
	if len(requests) == 0 {
		return nil, errors.New("model intake: empty state adapter request")
	}
	var catalog adapterCatalog
	if err := strictjson.DecodeBytes(pins, &catalog); err != nil {
		return nil, err
	}
	resolve := func(name string) string {
		if filepath.IsAbs(name) {
			return name
		}
		return filepath.Join(filepath.Dir(path), name)
	}
	var candidates []adapterCandidate
	checked := map[string]adapterBase{}
	for _, request := range requests {
		pin, ok := catalog.Releases[request.Release]
		if !ok || pin.License != "apache-2.0" || len(pin.Files) == 0 {
			return nil, fmt.Errorf("model intake: unverified adapter release %q", request.Release)
		}
		if request.Directory == "" || (request.Source == "") != (pin.Source == "") {
			return nil, fmt.Errorf("model intake: %s requires its adapter directory and only a bridge requires a source model", request.Release)
		}
		if _, ok := checked[pin.Target]; !ok {
			base := catalog.Bases[pin.Target]
			if err := base.verify(ctx, target); err != nil {
				return nil, fmt.Errorf("model intake: adapter target %s: %w", pin.Target, err)
			}
			checked[pin.Target] = base
		}
		profile := adapterProfile{Release: request.Release, adapterRelease: pin, TargetDigest: checked[pin.Target]}
		var source Candidate
		if pin.Source != "" {
			var err error
			source, err = PrepareInferenceCandidate(ctx, nil, resolve(request.Source), SessionOverride{}, recipe.ResidencyHybridNative)
			if err != nil {
				return nil, err
			}
			base := catalog.Bases[pin.Source]
			if err := base.verify(ctx, source); err != nil {
				return nil, fmt.Errorf("model intake: adapter source %s: %w", pin.Source, err)
			}
			profile.SourceDigest = &base
		}
		candidate, err := profile.prepare(ctx, resolve(request.Directory), target, source)
		if err != nil {
			return nil, fmt.Errorf("model intake: adapter %s: %w", request.Release, err)
		}
		candidates = append(candidates, candidate)
	}
	return candidates, nil
}

// The GGUF view of a directory has a different digest from the original
// shards. Verify the files that feed that view, and bind the recipe to the
// served manifest. A converted file needs its own explicit release digest.
func (pin *adapterBase) verify(ctx context.Context, candidate Candidate) error {
	inv := candidate.Inventory
	if len(inv.Claims) != 1 || len(inv.Manifest.Components) != 1 {
		return errors.New("no pinned single model or directory")
	}
	path := inv.Claims[0].Path
	stat, err := os.Stat(path)
	if err != nil {
		return err
	}
	if stat.IsDir() {
		config, _, err := modelartifact.ReadIdentity(ctx, filepath.Join(path, "config.json"), artifact.KindFile)
		if err != nil {
			return err
		}
		if config.DigestHex() != pin.Config {
			return fmt.Errorf("config.json: %w", artifact.ErrContentMismatch)
		}
		paths, err := safetensors.SourceFiles(path)
		if err != nil {
			return err
		}
		// SHA-256 of the canonical JSON object {shard filename: SHA-256}.
		shards := map[string]string{}
		for _, file := range paths {
			if filepath.Ext(file) == ".json" {
				continue
			}
			if filepath.Dir(file) != path {
				return fmt.Errorf("unexpected nested shard: %s", file)
			}
			id, _, err := modelartifact.ReadIdentity(ctx, file, artifact.KindTensorSet)
			if err != nil {
				return err
			}
			shards[filepath.Base(file)] = id.DigestHex()
		}
		digest, err := artifact.JSONID(artifact.KindTensorSet, shards)
		if err != nil {
			return err
		}
		if len(shards) == 0 || digest.DigestHex() != pin.Shards {
			return fmt.Errorf("safetensors shards: %w", artifact.ErrContentMismatch)
		}
		if candidate.readSource != inv.Claims[0] {
			actual, err := modelartifact.FromGGUFPath(ctx, path, hfconvert.OpenDirectory)
			if err != nil {
				return err
			}
			if actual.Manifest.ID != inv.Manifest.ID {
				return fmt.Errorf("served view: %w", artifact.ErrContentMismatch)
			}
		}
		pin.GGUF = nil
	} else {
		id, _, err := modelartifact.ReadIdentity(ctx, path, artifact.KindTensorSet)
		if err != nil {
			return err
		}
		if id != inv.Claims[0].ID || !slices.Contains(pin.GGUF, id.DigestHex()) {
			return fmt.Errorf("GGUF: %w", artifact.ErrContentMismatch)
		}
		*pin = adapterBase{GGUF: []string{id.DigestHex()}}
	}
	if id, _, ok := inv.Claim(path); !ok || id != inv.Manifest.Components[0].Artifact {
		return fmt.Errorf("model changed since inspection: %w", artifact.ErrContentMismatch)
	}
	return inv.Manifest.Validate()
}

type adapterProfile struct {
	Release string `json:"release"`
	adapterRelease
	TargetDigest adapterBase    `json:"target_digest"`
	SourceDigest *adapterBase   `json:"source_digest,omitempty"`
	TargetAxes   *recurrentAxes `json:"target_axes,omitempty"`
	SourceAxes   *recurrentAxes `json:"source_axes,omitempty"`
}

// For a runtime row v, column k, read B[layer, GroupedHead[head], k, v].
// GatedDeltaNetForward dots each row with the key then adds the value.
// hfgguf's default conversion tiles value heads across key groups. Native
// arithmetic retains the grouped order used by the released bias.
type recurrentAxes struct {
	Layers      []uint32 `json:"layers"`
	GroupedHead []uint32 `json:"grouped_head"`
	KeyStride   uint32   `json:"key_stride"`
	ValueStride uint32   `json:"value_stride"`
}

func adapterAxes(spec model.Spec) (*recurrentAxes, error) {
	groups, heads, width := spec.SSMGroupCount, spec.SSMTimeStepRank, spec.SSMStateSize
	if groups == 0 || heads == 0 || heads%groups != 0 || width == 0 {
		return nil, errors.New("adapter requires grouped recurrent state")
	}
	axes := &recurrentAxes{GroupedHead: make([]uint32, heads), KeyStride: width, ValueStride: 1}
	for layer := range spec.BlockCount {
		if spec.IsRecurrentLayer(layer) {
			axes.Layers = append(axes.Layers, layer)
		}
	}
	if len(axes.Layers) == 0 {
		return nil, errors.New("adapter requires recurrent layers")
	}
	for h := range heads {
		axes.GroupedHead[h] = h
		if spec.Arithmetic == "" {
			axes.GroupedHead[h] = (h%groups)*(heads/groups) + h/groups
		}
	}
	return axes, nil
}

func (profile adapterProfile) prepare(ctx context.Context, directory string, target, source Candidate) (adapterCandidate, error) {
	pin := profile.adapterRelease
	var specs []modelartifact.FileSpec
	for _, name := range slices.Sorted(maps.Keys(pin.Files)) {
		role := artifact.ComponentConfig
		if filepath.Ext(name) == ".safetensors" {
			role = artifact.ComponentWeights
		}
		specs = append(specs, modelartifact.FileSpec{Name: name, Path: filepath.Join(directory, name), Role: role})
	}
	inv, err := modelartifact.FromFiles(ctx, directory, specs, nil)
	if err != nil {
		return adapterCandidate{}, err
	}
	for _, part := range inv.Manifest.Components {
		if part.Artifact.DigestHex() != pin.Files[part.Name] {
			return adapterCandidate{}, fmt.Errorf("%s: %w", part.Name, artifact.ErrContentMismatch)
		}
	}
	// FromFiles inventories model components. Give these same files an
	// adapter owner so they never register as a standalone model.
	inv.Manifest, err = artifact.NewManifest(artifact.KindAdapter, inv.Manifest.Components)
	if err != nil {
		return adapterCandidate{}, err
	}
	inv.TensorInventory, err = modelartifact.NewTensorInventoryDocument(inv.Manifest.ID, inv.TensorInventory.Format, inv.TensorInventory.Tensors)
	if err != nil {
		return adapterCandidate{}, err
	}
	for i, loc := range inv.Locations {
		if loc.Kind == artifact.LocationDirectory {
			inv.Locations[i].Artifact = inv.Manifest.ID
		}
	}
	_, tune := pin.Files["lptune.safetensors"]
	if tune || pin.Source != "" {
		profile.TargetAxes, err = adapterAxes(target.Resolved.Spec)
		if err != nil {
			return adapterCandidate{}, err
		}
	}
	if tune {
		axes := profile.TargetAxes
		width := uint64(axes.KeyStride)
		for name, last := range map[string]uint64{"B": width, "G": 1} {
			fact, ok := inv.TensorInventory.Tensor("lptune.safetensors/" + name)
			want := []uint64{uint64(len(axes.Layers)), uint64(len(axes.GroupedHead)), width, last}
			if !ok || fact.Storage != "f32" || !slices.Equal(fact.Shape, want) {
				return adapterCandidate{}, fmt.Errorf("adapter %s requires F32 %v", name, want)
			}
		}
	}
	var batch artifact.Batch
	if pin.Source != "" {
		profile.SourceAxes, err = adapterAxes(source.Resolved.Spec)
		if err != nil {
			return adapterCandidate{}, err
		}
		batch, err = pairBatch(source.Inventory, inv)
	} else {
		batch, err = inv.Batch("recipe/facts/" + target.Inventory.Manifest.ID.String())
	}
	if err != nil {
		return adapterCandidate{}, err
	}
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/state-adapter/v1"}, profile)
	if err != nil {
		return adapterCandidate{}, err
	}
	batch.Contents = append(batch.Contents, content)
	definition, err := modelrecipe.AdapterDefinition(target.Inventory.Manifest.ID, source.Inventory.Manifest.ID, inv.Manifest.ID, content.Descriptor.ID)
	return adapterCandidate{batch: batch, definition: definition, directory: directory, pin: pin}, err
}
