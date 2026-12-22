package latentimage

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
)

// A media adapter (media-lora/unmerged) changes a model's weights by patches its file names: a projection by a
// low-rank pair, applied unmerged beside the weight as y = xW + s * scale * (x down) up at F32, so a request's
// strength s changes nothing resident; or a weight or bias by its full difference, added times s. Three formats name
// the patches:
//   - kohya: <name>.lora_down.weight [rank, in], <name>.lora_up.weight [out, rank] and an optional <name>.alpha;
//   - PEFT: <name>.lora_A.weight [rank, in] and <name>.lora_B.weight [out, rank];
//   - full differences: <name>.diff for a weight and <name>.diff_b for a bias;
//   - replacements: <name>.weight or <name>.bias named plainly, which ComfyUI sets in place of the model's whatever the
//     strength, and which may be wider (moss-control's video_embedder, which reads a control beside the latent).
//
// A pair's scale is alpha over its rank where the file holds an alpha tensor, and 1 where it holds none, as ComfyUI's
// calculate_weight reads it. A name may open with diffusion_model., which the graph's names do not. A joint block's
// fused layers.N.proj.qkv pair applies to the graph's q, k and v projections, each a third of its up rows, since the
// graph reads them apart.
const (
	adapterPrefix  = "diffusion_model."
	adapterDownKey = ".lora_down.weight"
	adapterUpKey   = ".lora_up.weight"
	adapterAKey    = ".lora_A.weight"
	adapterBKey    = ".lora_B.weight"
	adapterAlpha   = ".alpha"
	adapterDiff    = ".diff"
	adapterDiffB   = ".diff_b"
	// adapterThird names the graph input of a fused pair's third of its up rows: <up tensor>#<third>.
	adapterThird = "#"
)

// AppliedAdapter is one adapter a request applies: its name among the model's adapters
// (<model>/adapters/<name>.safetensors) and its strength, 1 where it states none.
type AppliedAdapter struct {
	Name     string   `json:"name"`
	Strength *float32 `json:"strength,omitempty"`
}

// strength is the strength the adapter is applied at, 1 where the request states none.
func (a AppliedAdapter) strength() float32 {
	if a.Strength == nil {
		return tensor.UnitScale
	}
	return *a.Strength
}

// mediaAdapter is an adapter file's patches by the graph weight each changes.
type mediaAdapter struct {
	path string
	// content is the file's identity by its bytes, as a request's reading names it (capabilityruntime.Contents), read
	// each time the adapter is: a merge and the pairs it reads are kept on the card under it (bindMerged), so a file
	// replaced under its name is merged again from its own pairs (moss-merge-time/identity, SQA-406).
	content string
	// source is the file, open while the sampling merges from it, its header read once (bf16Tensor, SQA-439): it had been
	// opened and its header parsed again for each tensor, 840 times for text to image Turbo's two adapters, 1.8 s of its
	// sampling. It is closed as the sampling ends (release).
	source   *safetensors.Source
	verified *safetensors.FileCheck
	// lowRank holds each projection's pair, by the graph's projection name (layers.0.proj.q).
	lowRank map[string]lowRankPatch
	// diffs holds each weight's or bias's full difference, by the graph's weight name (layers.0.norm1.weight), as the
	// file names the tensor.
	diffs map[string]string
	// replaced holds each weight or bias the adapter replaces outright, by the graph's weight name, as ComfyUI sets a
	// tensor a LoRA file names plainly: moss-control's video_embedder, widened to read its control beside the latent.
	replaced map[string]replacement
}

// replacement is a tensor an adapter replaces outright: the file's tensor and its shape, which may be wider than the
// weight it replaces.
type replacement struct {
	tensor string
	shape  []uint64
}

// lowRankPatch is one projection's pair: the file's down and up tensors, the rows of up it reads (all, or where split a
// third of a fused qkv), and its scale: the alpha the file holds for it over its rank in float64, as ComfyUI's
// calculate_weight divides them, or 1 where the file holds no alpha.
type lowRankPatch struct {
	down, up, alpha  string
	rank, rows, from uint64
	in, out          uint64
	split            bool
	scale            float64
}

// factor is what ComfyUI multiplies the pair's product by at a strength (comfy/weight_adapter/lora.py calculate_weight):
// the strength times the scale in float64, rounded to F32 as torch rounds a scalar it multiplies a BF16 tensor by.
func (patch lowRankPatch) factor(strength float32) float32 {
	return float32(float64(strength) * patch.scale)
}

// readMediaAdapter reads the patches of the adapter file at path, refusing a tensor no format above names, a pair
// missing a half, halves whose shapes do not compose, and a full difference of a matrix, which no projection applies:
// the graph adds a difference to a norm's weight or a bias alone (rotaryGraph.patched), and a matrix's had been
// accepted and left out of its projection, the request drawn as at strength 0 (SQA-440).
func readMediaAdapter(path string) (*mediaAdapter, error) {
	return adapterCatalog(path, nil)
}

// adapterCatalog keeps the verified shapes and scales alongside the resident
// weights. A cache hit must never read a new scale under the old identity.
func adapterCatalog(path string, previous *mediaAdapter) (*mediaAdapter, error) {
	content, err := fileContent(path)
	if err != nil {
		return nil, err
	}
	if previous != nil && previous.path == path && previous.content == content {
		return previous, nil
	}
	adapter, err := openMediaAdapter(path, content, nil)
	if err != nil {
		return nil, err
	}
	return adapter, adapter.release()
}

// openMediaAdapter reads the catalog and leaves the same checked handle
// open for the caller to read factors and release.
func openMediaAdapter(path, content string, verified *safetensors.FileCheck) (*mediaAdapter, error) {
	if verified == nil {
		verified = new(safetensors.FileCheck)
	}
	adapter := &mediaAdapter{path: path, content: content, verified: verified, lowRank: map[string]lowRankPatch{}, diffs: map[string]string{}, replaced: map[string]replacement{}}
	source, err := adapter.samplingSource()
	if err != nil {
		return nil, err
	}
	if err := adapter.readPatches(source); err != nil {
		return nil, errors.Join(err, adapter.release())
	}
	return adapter, nil
}

func (a *mediaAdapter) readPatches(source *safetensors.Source) error {
	path := a.path
	downs, ups := map[string]string{}, map[string]string{}
	type scaleTensor struct {
		name  string
		value float32
	}
	alphas := map[string]scaleTensor{}
	for name, value := range source.Tensors {
		base := strings.TrimPrefix(name, adapterPrefix)
		switch {
		case strings.HasSuffix(base, adapterDownKey):
			downs[strings.TrimSuffix(base, adapterDownKey)] = name
		case strings.HasSuffix(base, adapterAKey):
			downs[strings.TrimSuffix(base, adapterAKey)] = name
		case strings.HasSuffix(base, adapterUpKey):
			ups[strings.TrimSuffix(base, adapterUpKey)] = name
		case strings.HasSuffix(base, adapterBKey):
			ups[strings.TrimSuffix(base, adapterBKey)] = name
		case strings.HasSuffix(base, adapterAlpha):
			values, err := safetensors.ReadF32(value)
			if err != nil || len(values) != 1 {
				return errors.Join(err, fmt.Errorf("media adapter %s: alpha %s is no scalar", path, name))
			}
			alphas[strings.TrimSuffix(base, adapterAlpha)] = scaleTensor{name, values[0]}
		case strings.HasSuffix(base, adapterDiffB):
			a.diffs[strings.TrimSuffix(base, adapterDiffB)+".bias"] = name
		case strings.HasSuffix(base, adapterDiff):
			if len(value.Shape) != 1 {
				return fmt.Errorf("media adapter %s: %s is a full difference of a %v matrix, which no projection applies", path, name, value.Shape)
			}
			a.diffs[strings.TrimSuffix(base, adapterDiff)+".weight"] = name
		case strings.HasSuffix(base, ".weight") || strings.HasSuffix(base, ".bias"):
			a.replaced[base] = replacement{tensor: name, shape: slices.Clone(value.Shape)}
		default:
			return fmt.Errorf("media adapter %s: tensor %s is no patch this reader applies", path, name)
		}
	}
	for base, down := range downs {
		up, paired := ups[base]
		if !paired {
			return fmt.Errorf("media adapter %s: %s has a down half and no up half", path, base)
		}
		downShape, upShape := source.Tensors[down].Shape, source.Tensors[up].Shape
		if len(downShape) != 2 || len(upShape) != 2 || downShape[0] != upShape[1] || downShape[0] == 0 {
			return fmt.Errorf("media adapter %s: %s's halves %v and %v do not compose", path, base, downShape, upShape)
		}
		patch := lowRankPatch{down: down, up: up, rank: downShape[0], in: downShape[1], out: upShape[0], rows: upShape[0], scale: 1}
		if alpha, held := alphas[base]; held {
			patch.alpha = alpha.name
			patch.scale = float64(alpha.value) / float64(patch.rank)
		}
		if !fusedJointQKV(base) {
			a.lowRank[base] = patch
			continue
		}
		if patch.out%tensor.TripleExtent != 0 {
			return fmt.Errorf("media adapter %s: fused %s's %d rows are no three thirds", path, base, patch.out)
		}
		third := patch.out / tensor.TripleExtent
		for index, projection := range []string{"q", "k", "v"} {
			split := patch
			split.rows, split.from, split.out, split.split = third, uint64(index)*third, third, true
			a.lowRank[strings.TrimSuffix(base, "qkv")+projection] = split
		}
	}
	for base := range ups {
		if _, paired := downs[base]; !paired {
			return fmt.Errorf("media adapter %s: %s has an up half and no down half", path, base)
		}
	}
	if len(a.lowRank) == 0 && len(a.diffs) == 0 && len(a.replaced) == 0 {
		return fmt.Errorf("media adapter %s holds no patch", path)
	}
	return nil
}

// fusedJointQKV says the pair is a joint block's fused qkv, which the graph reads as three projections.
func fusedJointQKV(base string) bool {
	return strings.HasPrefix(base, "layers.") && strings.HasSuffix(base, ".proj.qkv")
}

// upInputName is the graph input of the patch's up rows: the file's tensor, or its third of a fused qkv.
func (patch lowRankPatch) upInputName() string {
	if !patch.split {
		return patch.up
	}
	return fmt.Sprintf("%s%s%d", patch.up, adapterThird, patch.from/patch.rows)
}

// adapterBinding resolves the physical tensor and checks the graph's view
// of a fused up matrix. A negative index means the whole tensor.
func adapterBinding(source *safetensors.Source, node *tensor.Tensor) (safetensors.Tensor, int, error) {
	stored, _, _ := strings.Cut(node.Name, adapterPlace)
	name, third, split := strings.Cut(stored, adapterThird)
	value, held := source.Tensors[name]
	if !held {
		return value, -1, fmt.Errorf("missing from the adapter %s", name)
	}
	if !split {
		return value, -1, nil
	}
	if len(value.Shape) != 2 || value.Shape[0]%tensor.TripleExtent != 0 {
		return value, -1, errors.New("a fused up tensor is no three thirds")
	}
	index := strings.Index("012", third)
	if index < 0 || len(third) != 1 || !tensor.IsMatrix(node.Shape, value.Shape[1], value.Shape[0]/tensor.TripleExtent) {
		return value, -1, errors.New("a third differs from the graph")
	}
	return value, index, nil
}

// adapterPayload reads an adapter input, borrowing the pass buffer for whole BF16 weights.
func (buf *weightBuffer) adapterPayload(source *safetensors.Source, node *tensor.Tensor) (func() ([]byte, error), error) {
	value, index, err := adapterBinding(source, node)
	if err != nil {
		return nil, err
	}
	if index < 0 {
		plain := *node
		plain.Name = value.Name
		return buf.payload(source, &plain)
	}
	return func() ([]byte, error) {
		reader, err := safetensors.F32Reader(value)
		if err != nil {
			return nil, err
		}
		width := value.Elements() / tensor.TripleExtent * 4
		if _, err := io.CopyN(io.Discard, reader, int64(uint64(index)*width)); err != nil {
			return nil, err
		}
		payload := make([]byte, width)
		_, err = io.ReadFull(reader, payload)
		return payload, err
	}, nil
}

// AdapterNames are the adapters the model in directory holds (<directory>/adapters/<name>.safetensors), in order, for a
// page to offer; none where it holds none.
func AdapterNames(directory string) ([]string, error) {
	matches, err := filepath.Glob(filepath.Join(directory, "adapters", "*.safetensors"))
	names := make([]string, 0, len(matches))
	for _, match := range matches {
		names = append(names, strings.TrimSuffix(filepath.Base(match), ".safetensors"))
	}
	return names, err
}

// adapterPath is the file of the adapter a request names among its model's: <model>/adapters/<name>.safetensors.
func adapterPath(modelRoot, name string) (string, error) {
	if name == "" || name != filepath.Base(name) || strings.ContainsAny(name, `/\`) {
		return "", fmt.Errorf("latent image: adapter %q is no file name", name)
	}
	return filepath.Join(modelRoot, "adapters", name+".safetensors"), nil
}

// fileContent is a file's identity by its bytes, as the store names a file (artifact.Identify), held from its first naming
// while the session that owns its model's directory lives (heldfile.Session, adapter-hold): a later request naming it
// reads nothing. Read with no session owning it, it is hashed and held by no one (held-release).
func fileContent(path string) (string, error) {
	id, err := heldfile.Session.Identity(path)
	return id.String(), err
}

// modelAdapter is the adapter a request names among its model's (adapterPath).
func modelAdapter(modelRoot, name string, previous *mediaAdapter) (*mediaAdapter, error) {
	path, err := adapterPath(modelRoot, name)
	if err != nil {
		return nil, err
	}
	// The asking is a read of the data root, whether or not the adapter is there (SQA-925).
	if _, err := os.Stat(dataroot.ReadPath(path)); err != nil {
		return nil, fmt.Errorf("latent image: the model holds no adapter %q: %w", name, err)
	}
	return adapterCatalog(path, previous)
}
