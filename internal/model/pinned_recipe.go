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

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gguf"
	"overgo/internal/gitauthority"
	"overgo/internal/hfrepo"
	"overgo/internal/strictjson"
	"overgo/internal/tensor"
)

//go:embed pinned_recipes.json
var pinnedRecipeCatalog []byte

// HeaderOnly is an explicit intake state. An invalid serving profile never
// falls back to it. Reference tokens and companion files bind independently.
type pinnedRecipe struct {
	Architecture string            `json:"architecture"`
	HeaderOnly   bool              `json:"header_only"`
	Drafter      *pinnedFile       `json:"drafter"`
	Name         string            `json:"name"`
	Source       string            `json:"source"`
	Revision     string            `json:"revision"`
	FileType     uint32            `json:"file_type"`
	DraftLayers  uint32            `json:"draft_layers"`
	Shards       []pinnedFile      `json:"shards"`
	Projector    *pinnedFile       `json:"projector"`
	Roles        map[string]string `json:"roles"`
	Reference    pinnedReference   `json:"-"`

	Quantization *pinnedQuantization `json:"quantization"`
}

// A local conversion is separate from the publisher's download receipt.
// The two tensor tables bind the exact names behind each storage transition.
type pinnedQuantization struct {
	SourceSHA256  string         `json:"source_sha256"`
	Target        string         `json:"target"`
	ConvertedFrom map[string]int `json:"converted_from"`
	Preserved     map[string]int `json:"preserved"`
	File          pinnedFile     `json:"file"`
}

// A separate publication lives under the release directory with its own receipt.
type publication struct {
	Directory string `json:"directory"`
	Source    string `json:"source"`
	Revision  string `json:"revision"`
}

// A file path is relative to its publication. Table binds the GGUF tensor inventory.
type pinnedFile struct {
	Publication *publication `json:"publication,omitempty"`
	Path        string       `json:"path"`
	SHA256      string       `json:"sha256"`
	Bytes       int64        `json:"bytes"`
	Tensors     int          `json:"tensors"`
	Table       string       `json:"table"`
}

// pinnedReference holds upstream declarations shared by releases of the same model.
// Each GGUF release declares its own token roles.
type pinnedReference struct {
	Source   string            `json:"source"`
	Revision string            `json:"revision"`
	Tokens   map[string]uint32 `json:"tokens"`
	Loop     *loopDeclaration  `json:"loop"`
}

type pinnedFamily struct {
	Reference pinnedReference `json:"reference"`
	Releases  []pinnedRecipe  `json:"releases"`
}

func lookupPinnedRecipe(name string) (pinnedRecipe, error) {
	var families []pinnedFamily
	if err := strictjson.DecodeBytes(pinnedRecipeCatalog, &families); err != nil {
		return pinnedRecipe{}, fmt.Errorf("model: decode pinned recipes: %w", err)
	}
	var selected pinnedRecipe
	for _, family := range families {
		for _, pin := range family.Releases {
			if pin.Name != name {
				continue
			}
			if selected.Name != "" || len(pin.Shards) == 0 || pin.Architecture == "" || (pin.HeaderOnly && pin.DraftLayers != 0) ||
				(len(pin.Roles) > 0 && len(family.Reference.Tokens) == 0) ||
				((len(family.Reference.Tokens) > 0 || family.Reference.Loop != nil) && (family.Reference.Source == "" || !gitauthority.ValidObjectID(family.Reference.Revision))) {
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

// PinnedWeightDigests returns only the ordered trunk shards of the named
// release. An adapter bound to a different upstream revision cannot use it.
func PinnedWeightDigests(name, target string) ([]string, error) {
	pin, err := lookupPinnedRecipe(name)
	if err != nil {
		return nil, err
	}
	if err := pin.validateFiles(); err != nil {
		return nil, err
	}
	base, revision, ok := strings.Cut(target, "@")
	if !ok || pin.HeaderOnly || pin.Reference.Source != "https://huggingface.co/"+base+".git" || pin.Reference.Revision != revision {
		return nil, fmt.Errorf("model: recipe %q does not reference %q: %w", name, target, artifact.ErrContentMismatch)
	}
	digests := make([]string, len(pin.Shards))
	for i, shard := range pin.Shards {
		digests[i] = shard.SHA256
	}
	return digests, nil
}

func (p pinnedRecipe) files() []pinnedFile {
	files := slices.Clone(p.Shards)
	for _, part := range []*pinnedFile{p.Projector, p.Drafter} {
		if part != nil {
			files = append(files, *part)
		}
	}
	return files
}

func (f pinnedFile) folder() string {
	if f.Publication != nil {
		return f.Publication.Directory
	}
	return ""
}

func (p pinnedRecipe) validateFiles() error {
	if q := p.Quantization; q != nil {
		if len(p.Shards) != 1 || q.SourceSHA256 != p.Shards[0].SHA256 || q.File.Publication != nil ||
			!filepath.IsLocal(q.File.Path) || q.File.Path == p.Shards[0].Path || q.File.SHA256 == q.SourceSHA256 ||
			!artifact.ValidHexDigest(q.File.SHA256) || !artifact.ValidHexDigest(q.File.Table) ||
			q.File.Bytes <= 0 || q.File.Tensors != p.Shards[0].Tensors {
			return fmt.Errorf("invalid quantization %q or mismatched source", q.File.Path)
		}
	}
	sources := map[string]publication{"": {Source: p.Source, Revision: p.Revision}}
	paths := map[string]bool{}
	for i, f := range p.files() {
		dir := f.folder()
		if pub := f.Publication; pub != nil {
			if i < len(p.Shards) || !filepath.IsLocal(dir) || dir == "." || filepath.Clean(dir) != dir {
				return fmt.Errorf("invalid publication for %q", f.Path)
			}
			if other, ok := sources[dir]; ok && other != *pub {
				return fmt.Errorf("conflicting publications in %q", dir)
			}
			sources[dir] = *pub
		}
		src := sources[dir]
		path := filepath.Join(dir, f.Path)
		if src.Source == "" || !gitauthority.ValidObjectID(src.Revision) || !filepath.IsLocal(f.Path) || filepath.Clean(f.Path) != f.Path || paths[path] ||
			!artifact.ValidHexDigest(f.SHA256) || !artifact.ValidHexDigest(f.Table) || f.Bytes <= 0 || f.Tensors <= 0 {
			return fmt.Errorf("invalid or duplicate pinned file %q", path)
		}
		paths[path] = true
	}
	return nil
}

// Each separately published companion uses its own download directory and receipt.
func (p pinnedRecipe) receipts() map[string]hfrepo.SourceReceipt {
	result := map[string]hfrepo.SourceReceipt{"": {Source: p.Source, Revision: p.Revision}}
	for _, file := range p.files() {
		dir := file.folder()
		receipt := result[dir]
		if pub := file.Publication; pub != nil {
			receipt.Source, receipt.Revision = pub.Source, pub.Revision
		}
		receipt.Files = append(receipt.Files, hfrepo.SourceFile{Path: file.Path, SHA256: file.SHA256, Bytes: file.Bytes})
		result[dir] = receipt
	}
	return result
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
	Loop       *LoopRecipe
	pin        pinnedRecipe
	spec       Spec
	directory  string
	draftShard uint16
	tableShard uint16
}

// HeaderOnly reports whether the release was pinned without an execution profile.
func (r Recipe) HeaderOnly() bool { return r.pin.HeaderOnly }

// Spec returns the trunk geometry when an execution profile is available.
func (r Recipe) Spec() Spec { return r.spec }

// Paths lists the trunk shards in split order, then any projector and external drafter.
func (r Recipe) Paths() []string {
	var paths []string
	for _, file := range r.pin.files() {
		paths = append(paths, filepath.Join(r.directory, file.folder(), filepath.FromSlash(file.Path)))
	}
	return paths
}

// Layers is the execution order: each trunk block, recurrent or attention as the spec declares it, then each
// embedded draft layer.
func (r Recipe) Layers() []RecipeLayer {
	if r.HeaderOnly() {
		return []RecipeLayer{}
	}
	layers := make([]RecipeLayer, 0, r.spec.BlockCount+r.spec.NextNPredictLayers)
	if loop := r.spec.Loop; loop != nil {
		for _, block := range loop.Schedule(loop.DefaultLoops) {
			layers = append(layers, RecipeLayer{Block: block, Recurrent: r.spec.IsRecurrentLayer(block)})
		}
		return layers
	}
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
	receipts := r.pin.receipts()
	for _, folder := range slices.Sorted(maps.Keys(receipts)) {
		if _, err := receipts[folder].Verify(ctx, filepath.Join(r.directory, folder)); err != nil {
			return err
		}
	}
	return nil
}

// VerifiedQuantization identifies the exact source and output of a local conversion.
type VerifiedQuantization struct {
	SourceSHA256 string `json:"sourceSHA256"`
	Path         string `json:"path"`
	SHA256       string `json:"sha256"`
	Target       string `json:"target"`
	gguf.QuantizationInventory
}

// VerifyQuantization checks both files by digest and returns the inventory
// read from the local output. The original recipe still opens independently.
func (r Recipe) VerifyQuantization(ctx context.Context, directory string) (*VerifiedQuantization, error) {
	q := r.pin.Quantization
	if q == nil {
		return nil, fmt.Errorf("recipe %s has no pinned quantization", r.pin.Name)
	}
	path := filepath.Join(directory, q.File.Path)
	inventory, err := q.checkHeaders(r.Paths()[0], path)
	if err != nil {
		return nil, err
	}
	if err := r.VerifyDigests(ctx); err != nil {
		return nil, err
	}
	id, err := artifact.IdentifyFile(artifact.KindModel, path)
	if err != nil {
		return nil, err
	}
	if id.DigestHex() != q.File.SHA256 {
		return nil, fmt.Errorf("quantized file %s differs from pinned SHA-256", path)
	}
	return &VerifiedQuantization{
		SourceSHA256: q.SourceSHA256, Path: path, SHA256: id.DigestHex(),
		Target: q.Target, QuantizationInventory: inventory,
	}, nil
}

func (q pinnedQuantization) checkHeaders(source, path string) (gguf.QuantizationInventory, error) {
	var empty gguf.QuantizationInventory
	target, ok := gguf.ParseQuantizationType(q.Target, false)
	if !ok {
		return empty, fmt.Errorf("unsupported default quantization %q", q.Target)
	}
	input, err := gguf.Open(source)
	if err != nil {
		return empty, err
	}
	defer input.Close()
	output, err := gguf.Open(path)
	if err != nil {
		return empty, err
	}
	defer output.Close()
	if err := matchPinnedFiles(output, []pinnedFile{q.File}); err != nil {
		return empty, err
	}
	inventory, err := input.CheckQuantization(output, target)
	if err != nil {
		return empty, err
	}
	counts := func(groups map[string][]string) map[string]int {
		result := make(map[string]int)
		for kind, names := range groups {
			result[kind] = len(names)
		}
		return result
	}
	converted, preserved := counts(inventory.Converted), counts(inventory.Preserved)
	if !maps.Equal(converted, q.ConvertedFrom) || !maps.Equal(preserved, q.Preserved) {
		return empty, fmt.Errorf("quantization differs from pin: converted %v, preserved %v", converted, preserved)
	}
	return inventory, nil
}

func checkPinnedReceipt(name, directory string, pinned hfrepo.SourceReceipt) error {
	data, err := os.ReadFile(readnotes.Path(filepath.Clean(directory) + ".source.json"))
	if err != nil {
		return fmt.Errorf("model: recipe %s has no download receipt: %w", name, err)
	}
	var receipt hfrepo.SourceReceipt
	if err := strictjson.DecodeBytes(data, &receipt); err != nil {
		return fmt.Errorf("model: recipe %s receipt: %w", name, err)
	}

	if receipt.Source != pinned.Source || receipt.Revision != pinned.Revision {
		return fmt.Errorf("model: recipe %s pins %s at %s, the receipt names %s at %s", name, pinned.Source, pinned.Revision, receipt.Source, receipt.Revision)
	}
	for _, file := range pinned.Files {
		if !receipt.Covers(file) {
			return fmt.Errorf("model: recipe %s file %s: the receipt does not name its pinned SHA-256 and size", name, file.Path)
		}
		info, err := os.Stat(readnotes.Path(filepath.Join(directory, filepath.FromSlash(file.Path))))
		if err != nil {
			return fmt.Errorf("model: recipe %s: %w", name, err)
		}
		if info.Size() != file.Bytes {
			return fmt.Errorf("model: recipe %s file %s is %d bytes, pinned %d", name, file.Path, info.Size(), file.Bytes)
		}
	}
	return nil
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
	return pin.open(directory)
}

func (pin pinnedRecipe) open(directory string) (Recipe, error) {
	name := pin.Name
	if err := pin.validateFiles(); err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s: %w", name, err)
	}
	receipts := pin.receipts()
	for _, dir := range slices.Sorted(maps.Keys(receipts)) {
		if err := checkPinnedReceipt(name, filepath.Join(directory, dir), receipts[dir]); err != nil {
			return Recipe{}, err
		}
	}
	recipe := Recipe{pin: pin, directory: directory}
	paths := recipe.Paths()
	trunk, err := gguf.Open(paths[0])
	if err != nil {
		return Recipe{}, fmt.Errorf("model: recipe %s trunk: %w", name, err)
	}
	defer trunk.Close()
	if !slices.Equal(trunk.SourcePaths(), paths[:len(pin.Shards)]) {
		return Recipe{}, fmt.Errorf("model: recipe %s trunk opens %v, pinned %v", name, trunk.SourcePaths(), paths[:len(pin.Shards)])
	}
	var projector *gguf.File
	if pin.Projector != nil {
		projector, err = gguf.Open(paths[len(pin.Shards)])
		if err != nil {
			return Recipe{}, fmt.Errorf("model: recipe %s projector: %w", name, err)
		}
		defer projector.Close()
	}
	if pin.Drafter != nil {
		draft, err := gguf.Open(paths[len(paths)-1])
		if err == nil {
			defer draft.Close()
			err = matchPinnedFiles(draft, []pinnedFile{*pin.Drafter})
		}
		if err != nil {
			return Recipe{}, fmt.Errorf("model: recipe %s drafter: %w", name, err)
		}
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
	if v, ok := trunk.MetadataValue("general.architecture"); !ok || v.Data != pin.Architecture {
		return fail("trunk architecture is %v, pinned %s", v.Data, pin.Architecture)
	}
	if pin.Projector != nil {
		if err := matchPinnedFiles(projector, []pinnedFile{*pin.Projector}); err != nil {
			return fail("projector: %w", err)
		}
		width, _ := trunk.MetadataValue(pin.Architecture + ".embedding_length")
		length, _ := width.Data.(uint32)
		if value, ok := projector.MetadataValue("clip.vision.projection_dim"); !ok || length == 0 || value.Data != length {
			return fail("projector projects to width %v, the trunk is %d wide", value.Data, length)
		}
	}
	if value, ok := trunk.MetadataValue("general.file_type"); !ok || value.Data != pin.FileType {
		return fail("trunk file type is %v, pinned %d", value.Data, pin.FileType)
	}
	if len(pin.Reference.Tokens) > 0 {
		if err := matchReferenceTokens(trunk, pin); err != nil {
			return fail("%w", err)
		}
	}
	recipe := Recipe{pin: pin}
	if loop := pin.Reference.Loop; loop != nil {
		if err := recipe.bindLoop(trunk, *loop); err != nil {
			return fail("%w", err)
		}
	}
	if pin.HeaderOnly {
		return recipe, nil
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
	recipe.spec = spec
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
