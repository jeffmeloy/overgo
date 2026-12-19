package model

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/strictjson"
	"overgo/internal/tensor"
)

//go:embed pinned_recipes.json
var pinnedRecipeCatalog []byte

// pinnedRecipe is one model release pinned as a single recipe: the repository revision its files come from, the
// trunk's GGUF shards in split order, its vision projector, the GGUF file type every shard's quantization belongs to,
// how many draft layers the trunk embeds, and the upstream reference its tokens are held to. Each file's SHA-256
// and size are what the download's receipt must name (hfrepo.SourceReceipt), and its tensor table's digest is what
// its header must hold, so a file of another release, quantization or model is refused from its header alone.
type pinnedRecipe struct {
	Name        string            `json:"name"`
	Source      string            `json:"source"`
	Revision    string            `json:"revision"`
	FileType    uint32            `json:"file_type"`
	DraftLayers uint32            `json:"draft_layers"`
	Shards      []pinnedFile      `json:"shards"`
	Projector   pinnedFile        `json:"projector"`
	Roles       map[string]string `json:"roles"`
	Reference   pinnedReference   `json:"-"`
}

// pinnedFile is one file of a pinned recipe: its path in the model's folder, SHA-256 and size as the receipt names
// them, and its header's tensor count and tensor-table digest (pinnedTensorTable).
type pinnedFile struct {
	Path    string `json:"path"`
	SHA256  string `json:"sha256"`
	Bytes   int64  `json:"bytes"`
	Tensors int    `json:"tensors"`
	Table   string `json:"table"`
}

// pinnedReference is the upstream vocabulary shared by releases of the same model.
// Each GGUF release declares its own token roles.
type pinnedReference struct {
	Source   string            `json:"source"`
	Revision string            `json:"revision"`
	Tokens   map[string]uint32 `json:"tokens"`
}

// lookupPinnedRecipe returns the pinned recipe of that name.
func lookupPinnedRecipe(name string) (pinnedRecipe, error) {
	var families []struct {
		Reference pinnedReference `json:"reference"`
		Releases  []pinnedRecipe  `json:"releases"`
	}
	if err := strictjson.DecodeBytes(pinnedRecipeCatalog, &families); err != nil {
		return pinnedRecipe{}, fmt.Errorf("model: decode pinned recipes: %w", err)
	}
	var selected pinnedRecipe
	for _, family := range families {
		for _, pin := range family.Releases {
			if pin.Name != name {
				continue
			}
			if selected.Name != "" || len(pin.Shards) == 0 || len(pin.Roles) == 0 || len(family.Reference.Tokens) == 0 {
				return pinnedRecipe{}, fmt.Errorf("model: ambiguous or incomplete pinned recipe %q", name)
			}
			pin.Reference = family.Reference
			selected = pin
		}
	}
	if selected.Name == "" {
		return pinnedRecipe{}, fmt.Errorf("model: no pinned recipe %q", name)
	}
	return selected, nil
}

// receipt is the download receipt the recipe's files must be covered by, in hfrepo's form.
func (p pinnedRecipe) receipt() hfrepo.SourceReceipt {
	receipt := hfrepo.SourceReceipt{Source: p.Source, Revision: p.Revision}
	for _, file := range append(slices.Clone(p.Shards), p.Projector) {
		receipt.Files = append(receipt.Files, hfrepo.SourceFile{Path: file.Path, SHA256: file.SHA256, Bytes: file.Bytes})
	}
	return receipt
}

// RecipeLayer is one block of a recipe's execution order: its index, whether it is a recurrent (gated-delta) layer
// or an attention layer, and whether it is an embedded draft layer after the trunk.
type RecipeLayer struct {
	Block     uint32
	Recurrent bool
	Draft     bool
}

// Recipe is a pinned recipe bound to its files' headers, before any tensor is read or allocated: the trunk's spec,
// the files in load order, and the shard each table the later steps read lives in; its fields are set by the bind
// alone.
type Recipe struct {
	pin        pinnedRecipe
	spec       Spec
	directory  string
	draftShard uint16
	tableShard uint16
}

// Spec is the trunk's spec, its embedded draft layers counted apart from its blocks.
func (r Recipe) Spec() Spec { return r.spec }

// Paths lists the trunk's shards in split order, then the projector.
func (r Recipe) Paths() []string {
	paths := make([]string, 0, len(r.pin.Shards)+1)
	for _, file := range append(slices.Clone(r.pin.Shards), r.pin.Projector) {
		paths = append(paths, filepath.Join(r.directory, filepath.FromSlash(file.Path)))
	}
	return paths
}

// Layers is the execution order: each trunk block, recurrent or attention as the spec declares it, then each
// embedded draft layer.
func (r Recipe) Layers() []RecipeLayer {
	layers := make([]RecipeLayer, 0, r.spec.BlockCount+r.spec.NextNPredictLayers)
	for block := range r.spec.BlockCount {
		layers = append(layers, RecipeLayer{Block: block, Recurrent: r.spec.IsRecurrentLayer(block)})
	}
	for offset := range r.spec.NextNPredictLayers {
		layers = append(layers, RecipeLayer{Block: r.spec.BlockCount + offset, Draft: true})
	}
	return layers
}

// DraftShard is the trunk shard that holds the embedded draft layer's tensors.
func (r Recipe) DraftShard() uint16 { return r.draftShard }

// TableShard is the trunk shard that holds the n-gram embedding table.
func (r Recipe) TableShard() uint16 { return r.tableShard }

// Tokens maps each upstream added token's text to the id the upstream reference gives it, which the trunk's
// vocabulary was checked to hold there.
func (r Recipe) Tokens() map[string]uint32 { return maps.Clone(r.pin.Reference.Tokens) }

// VerifyDigests hashes every file of the recipe and holds it to its pinned SHA-256 and size, the download receipt's
// own verification (hfrepo.SourceReceipt.Verify): the full check behind the headers OpenPinnedRecipe reads.
func (r Recipe) VerifyDigests(ctx context.Context) error {
	_, err := r.pin.receipt().Verify(ctx, r.directory)
	return err
}

// OpenPinnedRecipe binds the pinned recipe of that name to the files in directory, reading their headers only: the
// download receipt beside the folder (<directory>.source.json) must name the pin's source, revision and every file's
// SHA-256 and size, each file must have its pinned size, and bindPinnedRecipe must accept the headers. Every refusal
// comes before any tensor is read or allocated.
func OpenPinnedRecipe(name, directory string) (Recipe, error) {
	pin, err := lookupPinnedRecipe(name)
	if err != nil {
		return Recipe{}, err
	}
	data, err := os.ReadFile(readnotes.Path(filepath.Clean(directory) + ".source.json"))
	if err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s has no download receipt: %w", name, err)
	}
	var receipt hfrepo.SourceReceipt
	if err := strictjson.DecodeBytes(data, &receipt); err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s receipt: %w", name, err)
	}
	pinned := pin.receipt()
	if receipt.Source != pinned.Source || receipt.Revision != pinned.Revision {
		return Recipe{}, fmt.Errorf("model: recipe %s pins %s at %s, the receipt names %s at %s", name, pinned.Source, pinned.Revision, receipt.Source, receipt.Revision)
	}
	for _, file := range pinned.Files {
		if !receipt.Covers(file) {
			return Recipe{}, fmt.Errorf("model: recipe %s file %s: the receipt does not name its pinned SHA-256 and size", name, file.Path)
		}
		info, err := os.Stat(readnotes.Path(filepath.Join(directory, filepath.FromSlash(file.Path))))
		if err != nil {
			return Recipe{}, fmt.Errorf("model: recipe %s: %w", name, err)
		}
		if info.Size() != file.Bytes {
			return Recipe{}, fmt.Errorf("model: recipe %s file %s is %d bytes, pinned %d", name, file.Path, info.Size(), file.Bytes)
		}
	}
	recipe := Recipe{pin: pin, directory: directory}
	paths := recipe.Paths()
	trunk, err := gguf.Open(paths[0])
	if err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s trunk: %w", name, err)
	}
	defer trunk.Close()
	projector, err := gguf.Open(paths[len(paths)-1])
	if err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s projector: %w", name, err)
	}
	defer projector.Close()
	if !slices.Equal(trunk.SourcePaths(), paths[:len(paths)-1]) {
		return Recipe{}, fmt.Errorf("model: recipe %s trunk opens %v, pinned %v", name, trunk.SourcePaths(), paths[:len(paths)-1])
	}
	bound, err := bindPinnedRecipe(pin, trunk, projector)
	if err != nil {
		return Recipe{}, err
	}
	bound.directory = directory
	return bound, nil
}

// bindPinnedRecipe binds a pin to its trunk and projector headers: each shard and the projector must hold their pinned
// sizes and tensor tables, the trunk its pinned file type and embedded draft layers, the draft layer and the n-gram
// table their shapes in the trunk's geometry, the projector the trunk's embedding width, and the vocabulary every
// upstream token at its id and every token-id key the upstream token its role names.
func bindPinnedRecipe(pin pinnedRecipe, trunk, projector *gguf.File) (Recipe, error) {
	fail := func(format string, arguments ...any) (Recipe, error) {
		return Recipe{}, fmt.Errorf("model: recipe %s: "+format, append([]any{pin.Name}, arguments...)...)
	}
	if err := matchPinnedFiles(trunk, pin.Shards); err != nil {
		return fail("trunk: %w", err)
	}
	if err := matchPinnedFiles(projector, []pinnedFile{pin.Projector}); err != nil {
		return fail("projector: %w", err)
	}
	if value, ok := trunk.MetadataValue("general.file_type"); !ok || value.Data != pin.FileType {
		return fail("trunk file type is %v, pinned %d", value.Data, pin.FileType)
	}
	spec, err := ReadSpec(trunk)
	if err != nil {
		return fail("trunk spec: %w", err)
	}
	if spec.NextNPredictLayers != pin.DraftLayers {
		return fail("trunk embeds %d draft layers, pinned %d", spec.NextNPredictLayers, pin.DraftLayers)
	}
	catalog, err := newWeightCatalog(trunk)
	if err != nil {
		return fail("%w", err)
	}
	recipe := Recipe{pin: pin, spec: spec}
	if spec.NextNPredictLayers > tensor.FirstOffset {
		draft, err := bindEmbeddedHyperDraft(catalog, spec)
		if err != nil {
			return fail("embedded draft layer: %w", err)
		}
		recipe.draftShard = draft.EmbeddingProjection.Shard
	}
	if spec.NGram != nil {
		table, err := ngramTable(catalog, spec)
		if err != nil {
			return fail("%w", err)
		}
		recipe.tableShard = table.Shard
	}
	if value, ok := projector.MetadataValue("clip.vision.projection_dim"); !ok || value.Data != spec.EmbeddingLength {
		return fail("projector projects to width %v, the trunk is %d wide", value.Data, spec.EmbeddingLength)
	}
	if err := matchReferenceTokens(trunk, pin); err != nil {
		return fail("%w", err)
	}
	return recipe, nil
}

// bindEmbeddedHyperDraft binds the extra attention block with the trunk's
// loader. Keep it separate from ordinary serving weights. The input joins
// the embedding and hidden projections along the input dimension.
func bindEmbeddedHyperDraft(catalog weightCatalog, spec Spec) (HyperDraftWeights, error) {
	if spec.NextNPredictLayers != tensor.SingletonExtent || spec.Profile().LayerTopology != layerTopologyGatedHyper {
		return HyperDraftWeights{}, errors.New("expected a single embedded hyper-connection draft block")
	}
	width, wide := uint64(spec.EmbeddingLength), uint64(spec.EmbeddingLength)*uint64(spec.HyperConnectionCount)
	rank := uint64(spec.HyperConnectionRank)
	var draft HyperDraftWeights
	err := bindTensorProgram(catalog, fmt.Sprintf("blk.%d.nextn.", spec.BlockCount), []tensorBinding{
		requiredTensor("enorm.weight", &draft.EmbeddingNorm, width),
		requiredTensor("hnorm.weight", &draft.HiddenNorm, wide),
		requiredTensor("eh_proj.weight", &draft.EmbeddingProjection, tensor.PairedExtent*width, width),
		requiredTensor("hc_head_norm.weight", &draft.MixerNorm, wide),
		requiredTensor("hc_head_down.weight", &draft.MixerDown, wide, rank),
		requiredTensor("hc_head_up.weight", &draft.MixerUp, rank, wide),
	})
	if err != nil {
		return HyperDraftWeights{}, err
	}
	profile := spec.Profile()
	loader := layerCatalogLoader{catalog: catalog, spec: spec, profile: profile, firstBlock: spec.BlockCount, normPlan: profile.Runtime.normalizationPlan(spec, profile)}
	bound, err := loader.loadLayerCatalogs(Weights{Layers: make([]LayerWeights, 1)})
	if err != nil {
		return HyperDraftWeights{}, err
	}
	draft.Layer = bound.Layers[0]
	for _, info := range draft.Tensors() {
		if info.Shard != draft.EmbeddingProjection.Shard {
			return HyperDraftWeights{}, fmt.Errorf("draft tensor %q in shard %d differs from the input projection in shard %d", info.Name, info.Shard, draft.EmbeddingProjection.Shard)
		}
	}
	return draft, nil
}

// matchPinnedFiles holds a parsed file's shards to the pinned files: each one's size, tensor count and tensor table.
func matchPinnedFiles(file *gguf.File, pinned []pinnedFile) error {
	shards := file.Shards()
	if len(shards) != len(pinned) {
		return fmt.Errorf("%d shards, pinned %d", len(shards), len(pinned))
	}
	for index, shard := range shards {
		want := pinned[index]
		count, table := pinnedTensorTable(file, uint16(index))
		if int64(shard.Size) != want.Bytes || count != want.Tensors || table != want.Table {
			return fmt.Errorf("shard %d (%s) holds %d bytes and %d tensors of table %s, pinned %d bytes and %d tensors of table %s",
				index, want.Path, shard.Size, count, table, want.Bytes, want.Tensors, want.Table)
		}
	}
	return nil
}

// pinnedTensorTable is a shard's tensor count and the SHA-256 of its tensor table, a line per tensor in file order of
// its name, storage type, extents and offset: what a pin holds a shard's header to.
func pinnedTensorTable(file *gguf.File, shard uint16) (int, string) {
	hash, count := sha256.New(), 0
	for _, info := range file.Tensors {
		if info.Shard != shard {
			continue
		}
		extents := make([]string, info.Dimensions)
		for axis, extent := range info.Extents() {
			extents[axis] = strconv.FormatUint(extent, 10)
		}
		fmt.Fprintf(hash, "%s\t%d\t%s\t%d\n", info.Name, info.Type, strings.Join(extents, ","), info.Offset)
		count++
	}
	return count, hex.EncodeToString(hash.Sum(nil))
}

// matchReferenceTokens holds the trunk's vocabulary to the upstream reference: each upstream token's text at its
// id, and each token-id metadata key naming the upstream token its role gives.
func matchReferenceTokens(trunk *gguf.File, pin pinnedRecipe) error {
	reference := pin.Reference
	value, ok := trunk.MetadataValue("tokenizer.ggml.tokens")
	vocabulary, valid := value.Data.([]string)
	if !ok || !valid {
		return errors.New("trunk has no string vocabulary")
	}
	for _, text := range slices.Sorted(maps.Keys(reference.Tokens)) {
		id := reference.Tokens[text]
		if int(id) >= len(vocabulary) || vocabulary[id] != text {
			return fmt.Errorf("upstream token %q is %d, the trunk's vocabulary does not hold it there", text, id)
		}
	}
	for _, key := range slices.Sorted(maps.Keys(pin.Roles)) {
		text := pin.Roles[key]
		want, ok := reference.Tokens[text]
		if !ok {
			return fmt.Errorf("role %s names %q, which the reference does not declare", key, text)
		}
		if value, ok := trunk.MetadataValue(key); !ok || value.Data != want {
			return fmt.Errorf("trunk %s is %v, upstream %q is %d", key, value.Data, text, want)
		}
	}
	return nil
}
