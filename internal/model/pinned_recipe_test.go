package model

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/testcheck"
)

// qwen4Headers is the recorded fixture of the Qwen4 recipe's headers (recordQwen4Headers).
const qwen4Headers = "testdata/qwen4_headers.json"

// recordedHeaders is each pinned file's header as recorded: its metadata in file order and its tensor table, a line
// per tensor of its name, storage type and extents. The vocabulary arrays and the chat template stand in by their
// length (recordedMetadata), the control tokens kept at their ids.
type recordedHeaders struct {
	Files []recordedFile `json:"files"`
}

type recordedFile struct {
	Path     string             `json:"path"`
	Metadata []recordedMetadata `json:"metadata"`
	Tensors  []string           `json:"tensors"`
}

// recordedMetadata is one metadata entry: its value as JSON, or for a stood-in entry its element count, the bytes of
// its strings, the strings it keeps by index and the runs of its integers.
type recordedMetadata struct {
	Key     string            `json:"key"`
	Type    gguf.ValueType    `json:"type"`
	Element gguf.ValueType    `json:"element,omitzero"`
	Value   json.RawMessage   `json:"value,omitempty"`
	Count   int               `json:"count,omitzero"`
	Bytes   int               `json:"bytes,omitzero"`
	Entries map[string]string `json:"entries,omitempty"`
	Runs    [][2]int64        `json:"runs,omitempty"`
}

// standInKeys are the entries a recording keeps by length: the vocabulary, its token types, its merges and the chat
// template, which only the pinned SHA-256 binds.
var standInKeys = []string{"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template"}

// controlTokenType is the GGUF token type of a control token, which a recording keeps at its id.
const controlTokenType = 3

func pinnedHeaderFiles(t *testing.T) []headerFile {
	t.Helper()
	var headers recordedHeaders
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(qwen4Headers))(t), &headers))
	files := make([]headerFile, len(headers.Files))
	for index, file := range headers.Files {
		files[index] = decodeHeaderFile(t, file)
	}
	return files
}

func TestPinnedHyperTrunkBindsWithoutDraftExecution(t *testing.T) {
	t.Run("joined projections", func(t *testing.T) { checkGatedBlocks(t, true) })
	pin := testcheck.Must(lookupPinnedRecipe("Qwen4-35B-A3B"))(t)
	root := layOutRecipe(t, t.TempDir(), "base", pin, pinnedHeaderFiles(t), nil)
	recipe := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
	file := testcheck.Must(gguf.Open(recipe.Paths()[0]))(t)
	defer func() { testcheck.NoError(t, file.Close()) }()
	spec := recipe.Spec()
	weights := testcheck.Must(ReadWeights(file, spec))(t)
	plan := testcheck.Must(CompileModelPlanWithProfile(spec, weights, spec.Profile()))(t)
	draft := plan.Draft()
	if !draft.HasHead(0) || draft.SessionEligible() || draft.SupportsMTPOnly || weights.SingleCatalogDraft != nil {
		t.Fatalf("expected an embedded head outside the dense draft session, got %+v", draft)
	}
	if _, err := plan.DraftProgram(0); err == nil {
		t.Fatal("ordinary decode compiled an unqualified draft")
	}
	if len(weights.Layers) != 40 || !plan.HasCacheSchemas() || weights.NGramTokenEmbedding == nil || weights.NGramTokenEmbedding.Shard != 1 {
		t.Fatal("incomplete trunk, cache or lexical table")
	}
	for block, layer := range weights.Layers {
		compiled := testcheck.Must(plan.Layer(uint32(block)))(t)
		if layer.Recurrent != (block%4 != 3) || compiled.Recurrent != layer.Recurrent || (layer.NGramKey != nil) != (block == 1) {
			t.Fatalf("unexpected mixer or n-gram ownership at block %d", block)
		}
	}
	bound := make(map[string]gguf.TensorInfo)
	for _, info := range weights.TensorInfos() {
		bound[info.Name] = info
	}
	for _, info := range file.Tensors {
		if strings.HasPrefix(info.Name, "blk.40.") {
			if _, ok := bound[info.Name]; ok {
				t.Fatalf("draft tensor %s in ordinary decode", info.Name)
			}
		} else if bound[info.Name] != info {
			t.Fatalf("trunk tensor %s missing or changed", info.Name)
		}
	}
	for _, name := range []string{"blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_down_inject.weight",
		"blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.40.nextn.eh_proj.weight"} {
		i := slices.IndexFunc(file.Tensors, func(info gguf.TensorInfo) bool { return info.Name == name })
		if i < 0 {
			t.Fatalf("missing test tensor %s", name)
		}
		file.Tensors[i].Shape[1]--
		_, err := ReadWeights(file, spec)
		file.Tensors[i].Shape[1]++
		if err == nil || !strings.Contains(err.Error(), name) {
			t.Fatalf("wrong shape for %s returned %v", name, err)
		}
	}
	file.Tensors = append(file.Tensors, tensorInfo("blk.0.attn_gate.weight", 2048, 4096))
	if _, err := ReadWeights(file, spec); err == nil || !strings.Contains(err.Error(), "blk.0.attn_gate.weight") {
		t.Fatalf("ambiguous projection layout returned %v", err)
	}
}

// TestQwen4RecipeMatchesPinnedReference binds the Qwen4-35B-A3B recipe (two Unsloth Q8_0 shards, the draft layer the
// first embeds and the BF16 vision projector) to its recorded headers, laid out as the pinned files (each its pinned
// size, its tensor bytes absent), and checks what it derives: 40 trunk blocks of three gated-delta layers to an
// attention layer, the draft layer at block 40, 256 experts of which 8 route beside a shared one, four residual
// streams, the n-gram table in the second shard, and the upstream control, thinking, tool and image tokens. A missing,
// mixed or incompatible component is refused from the headers. With OVERGO_RECORD_QWEN4_HEADERS naming the model's
// folder it records the fixture from the real headers first and logs each file's tensor table for the pin.
func TestQwen4RecipeMatchesPinnedReference(t *testing.T) {
	pin := testcheck.Must(lookupPinnedRecipe("Qwen4-35B-A3B"))(t)
	if folder := os.Getenv("OVERGO_RECORD_QWEN4_HEADERS"); folder != "" {
		recordQwen4Headers(t, pin, folder)
	}
	files := pinnedHeaderFiles(t)
	root := t.TempDir()
	base := layOutRecipe(t, root, "base", pin, files, nil)

	recipe := testcheck.Must(OpenPinnedRecipe(pin.Name, base))(t)
	spec := recipe.Spec()
	if spec.BlockCount != 40 || spec.NextNPredictLayers != 1 || spec.EmbeddingLength != 2048 || spec.VocabularySize != 248320 {
		t.Fatalf("spec blocks %d, draft layers %d, width %d, vocabulary %d", spec.BlockCount, spec.NextNPredictLayers, spec.EmbeddingLength, spec.VocabularySize)
	}
	if spec.ExpertCount != 256 || spec.ExpertUsedCount != 8 || spec.ExpertFeedForward != 512 || spec.SharedExpertFF != 512 {
		t.Fatalf("experts %d, routed %d, widths %d and %d", spec.ExpertCount, spec.ExpertUsedCount, spec.ExpertFeedForward, spec.SharedExpertFF)
	}
	if spec.HyperConnectionCount != 4 || spec.HyperConnectionRank != 256 || spec.NGram == nil || spec.NGram.Layer != 1 {
		t.Fatalf("streams %d of rank %d, n-gram %+v", spec.HyperConnectionCount, spec.HyperConnectionRank, spec.NGram)
	}
	layers := recipe.Layers()
	if len(layers) != 41 || !layers[40].Draft || layers[40].Block != 40 {
		t.Fatalf("layers %+v", layers)
	}
	for _, layer := range layers[:40] {
		if layer.Draft || layer.Recurrent != (layer.Block%4 != 3) {
			t.Fatalf("layer %+v is not three gated-delta layers to an attention layer", layer)
		}
	}
	if recipe.DraftShard() != 0 || recipe.TableShard() != 1 {
		t.Fatalf("draft layer in shard %d, n-gram table in shard %d", recipe.DraftShard(), recipe.TableShard())
	}
	for text, want := range map[string]uint32{
		"<|im_start|>": 248045, "<|im_end|>": 248046, "<think>": 248068, "</think>": 248069, "<tool_call>": 248058,
		"</tool_call>": 248059, "<tool_response>": 248066, "</tool_response>": 248067, "<|image_pad|>": 248056,
		"<|vision_start|>": 248053, "<|vision_end|>": 248054,
	} {
		if id, ok := recipe.Tokens()[text]; !ok || id != want {
			t.Fatalf("token %q is %d (%v), want %d", text, id, ok, want)
		}
	}
	if paths := recipe.Paths(); len(paths) != 3 || filepath.Base(paths[2]) != "mmproj-BF16.gguf" {
		t.Fatalf("paths %v", paths)
	}
	t.Run("AtomicChat", func(t *testing.T) { checkAtomicChatHeaders(t, recipe, files) })

	trunk, table, projector := 0, 1, len(files)-1
	refused := []struct {
		name, want string
		repin      bool
		file       int
		edit       func(*testing.T, *headerFile)
		lay        func(t *testing.T, directory string)
	}{
		{name: "missing projector", want: "mmproj-BF16.gguf", lay: func(t *testing.T, directory string) {
			testcheck.NoError(t, os.Remove(filepath.Join(directory, pin.Projector.Path)))
		}},
		{name: "shards out of order", want: "is 21760487616 bytes", lay: func(t *testing.T, directory string) {
			first, second := filepath.Join(directory, pin.Shards[0].Path), filepath.Join(directory, pin.Shards[1].Path)
			testcheck.NoError(t, os.Rename(first, first+".swap"))
			testcheck.NoError(t, os.Rename(second, first))
			testcheck.NoError(t, os.Rename(first+".swap", second))
		}},
		{name: "a receipt of another revision", want: "the receipt names", lay: func(t *testing.T, directory string) {
			receipt := pin.receipt()
			receipt.Revision = strings.Repeat("0", len(receipt.Revision))
			testcheck.NoError(t, os.WriteFile(directory+".source.json", testcheck.Must(json.Marshal(receipt))(t), 0o600))
		}},
		{name: "a shard of another quantization", want: "shard 1", file: table, edit: func(t *testing.T, file *headerFile) {
			file.tensors[0].Type = gguf.DTypeQ4_0
		}},
		{name: "a projector of another model", want: "projects to width 2560", file: projector, edit: func(t *testing.T, file *headerFile) {
			setMetadata(t, file, "clip.vision.projection_dim", uint32(2560))
		}},
		{name: "no embedded draft layer", want: "embeds 0 draft layers", file: trunk, edit: func(t *testing.T, file *headerFile) {
			file.metadata = slices.DeleteFunc(file.metadata, func(item gguf.Metadata) bool { return item.Key == "qwen4exp.nextn_predict_layers" })
		}},
		{name: "a draft head that does not match", want: "nextn.eh_proj.weight", repin: true, file: trunk, edit: func(t *testing.T, file *headerFile) {
			for position, info := range file.tensors {
				if info.Name == "blk.40.nextn.eh_proj.weight" {
					file.tensors[position].Shape = []uint64{2048, 2048}
				}
			}
		}},
		{name: "a thinking token at another id", want: `think>" is 2480`, file: trunk, edit: func(t *testing.T, file *headerFile) {
			tokens := slices.Clone(metadataValue(t, file, "tokenizer.ggml.tokens").([]string))
			tokens[248068], tokens[248069] = tokens[248069], tokens[248068]
			setMetadata(t, file, "tokenizer.ggml.tokens", tokens)
		}},
		{name: "an end-of-turn id of another token", want: "tokenizer.ggml.eos_token_id", file: trunk, edit: func(t *testing.T, file *headerFile) {
			setMetadata(t, file, "tokenizer.ggml.eos_token_id", uint32(248044))
		}},
	}
	for index, test := range refused {
		t.Run(test.name, func(t *testing.T) {
			changed := slices.Clone(files)
			edited := map[int]bool{}
			if test.edit != nil {
				file := changed[test.file].clone()
				test.edit(t, &file)
				changed[test.file], edited[test.file] = file, true
			}
			candidate := pin
			candidate.Shards = slices.Clone(pin.Shards)
			directory := layOutRecipe(t, root, strconv.Itoa(index), pin, changed, edited)
			if test.lay != nil {
				test.lay(t, directory)
			}
			var err error
			if test.repin {
				_, err = bindRepinned(t, candidate, directory)
			} else {
				_, err = OpenPinnedRecipe(pin.Name, directory)
			}
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("got %v, want a refusal naming %q", err, test.want)
			}
		})
	}
}

// checkAtomicChatHeaders replays the header differences at dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd.
// The two captures differ at one tensor type. As in the control, the template
// stands in by its byte length and only the file digest proves the payloads.
func checkAtomicChatHeaders(t *testing.T, base Recipe, control []headerFile) {
	t.Helper()
	pin := testcheck.Must(lookupPinnedRecipe("AtomicChat-Qwen4-35B-A3B-Uncensored"))(t)
	files := slices.Clone(control)
	for i, file := range pin.receipt().Files {
		files[i] = files[i].clone()
		files[i].path = file.Path
		if i == int(base.TableShard()) {
			continue
		}
		files[i].metadata = slices.DeleteFunc(files[i].metadata, func(m gguf.Metadata) bool {
			return m.Key == "general.quantized_by" || m.Key == "general.repo_url"
		})
		setMetadata(t, &files[i], "general.tags", []string{"image-text-to-text"})
	}
	trunk := &files[0]
	setMetadata(t, trunk, "general.name", "Qwen4-35B-A3B-Uncensored")
	setMetadata(t, trunk, "tokenizer.chat_template", strings.Repeat("x", 11670))
	const bos = "tokenizer.ggml.bos_token_id"
	trunk.metadata = append(trunk.metadata,
		gguftest.Metadata(bos, gguf.ValueTypeUint32, uint32(248044)),
		gguftest.Metadata("quantize.imatrix.file", gguf.ValueTypeString, "imatrix.gguf"),
		gguftest.Metadata("quantize.imatrix.dataset", gguf.ValueTypeString, "calib_train.txt"),
		gguftest.Metadata("quantize.imatrix.entries_count", gguf.ValueTypeUint32, uint32(633)),
		gguftest.Metadata("quantize.imatrix.chunks_count", gguf.ValueTypeUint32, uint32(9412)))
	for i, tensor := range trunk.tensors {
		if tensor.Name == "blk.1.ple_conv1d.weight" {
			trunk.tensors[i].Type = gguf.DTypeBF16
		}
	}
	root := t.TempDir()
	dir := layOutRecipe(t, root, "base", pin, files, nil)
	bound := testcheck.Must(OpenPinnedRecipe(pin.Name, dir))(t)
	if !slices.Equal(bound.Layers(), base.Layers()) || bound.TableShard() != base.TableShard() || bound.DraftShard() != base.DraftShard() {
		t.Fatal("changed execution order or shard ownership")
	}
	file := testcheck.Must(gguf.Open(bound.Paths()[0]))(t)
	defer file.Close()
	weights := testcheck.Must(ReadWeights(file, bound.Spec()))(t)
	if conv := weights.Layers[1].NGramConv; conv == nil || conv.Type != gguf.DTypeBF16 {
		t.Fatal("missing BF16 lexical convolution")
	}
	if _, err := OpenPinnedRecipe(base.pin.Name, dir); err == nil || !strings.Contains(err.Error(), "the receipt names") {
		t.Fatalf("accepted another release under the original name: %v", err)
	}
	for i, other := range base.pin.receipt().Files {
		mixed := pin.receipt()
		mixed.Files[i].SHA256 = other.SHA256
		testcheck.NoError(t, os.WriteFile(dir+".source.json", testcheck.Must(json.Marshal(mixed))(t), 0o600))
		_, err := OpenPinnedRecipe(pin.Name, dir)
		if i == int(bound.TableShard()) {
			testcheck.NoError(t, err)
		} else if err == nil || !strings.Contains(err.Error(), "pinned SHA-256") {
			t.Fatalf("substituting component %d returned %v", i, err)
		}
	}
	setMetadata(t, trunk, bos, uint32(248045))
	wrong := layOutRecipe(t, root, "wrong-bos", pin, files, map[int]bool{0: true})
	if _, err := OpenPinnedRecipe(pin.Name, wrong); err == nil || !strings.Contains(err.Error(), bos) {
		t.Fatalf("wrong start token returned %v", err)
	}
}

// bindRepinned binds a pin whose tensor tables are the laid-out files' own to their headers, so a check behind the
// tables meets the change.
func bindRepinned(t *testing.T, pin pinnedRecipe, directory string) (Recipe, error) {
	t.Helper()
	trunk := testcheck.Must(gguf.Open(filepath.Join(directory, pin.Shards[0].Path)))(t)
	t.Cleanup(func() { _ = trunk.Close() })
	projector := testcheck.Must(gguf.Open(filepath.Join(directory, pin.Projector.Path)))(t)
	t.Cleanup(func() { _ = projector.Close() })
	for index := range pin.Shards {
		pin.Shards[index].Tensors, pin.Shards[index].Table = pinnedTensorTable(trunk, uint16(index))
	}
	return bindPinnedRecipe(pin, trunk, projector)
}

// headerFile is a recorded header decoded to what gguf writes.
type headerFile struct {
	path     string
	metadata []gguf.Metadata
	tensors  []gguf.TensorData
}

func (f headerFile) clone() headerFile {
	f.metadata, f.tensors = slices.Clone(f.metadata), slices.Clone(f.tensors)
	return f
}

func metadataValue(t *testing.T, file *headerFile, key string) any {
	t.Helper()
	index := slices.IndexFunc(file.metadata, func(item gguf.Metadata) bool { return item.Key == key })
	if index < 0 {
		t.Fatalf("%s has no %s", file.path, key)
	}
	return file.metadata[index].Value.Data
}

func setMetadata(t *testing.T, file *headerFile, key string, value any) {
	t.Helper()
	index := slices.IndexFunc(file.metadata, func(item gguf.Metadata) bool { return item.Key == key })
	if index < 0 {
		t.Fatalf("%s has no %s", file.path, key)
	}
	file.metadata[index].Value.Data = value
}

// layOutRecipe writes the pinned files in root/<name>/ from their headers, each extended to its pinned size with its
// tensor bytes left as a hole, and the download receipt beside the folder. Files not edited are linked from base.
func layOutRecipe(t *testing.T, root, name string, pin pinnedRecipe, files []headerFile, edited map[int]bool) string {
	t.Helper()
	directory := filepath.Join(root, name)
	pinned := append(slices.Clone(pin.Shards), pin.Projector)
	for index, file := range files {
		path := filepath.Join(directory, filepath.FromSlash(file.path))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
		if edited != nil && !edited[index] {
			testcheck.NoError(t, os.Link(filepath.Join(root, "base", filepath.FromSlash(file.path)), path))
			continue
		}
		testcheck.NoError(t, os.WriteFile(path, headerBytes(t, file), 0o600))
		testcheck.NoError(t, os.Truncate(path, pinned[index].Bytes))
	}
	testcheck.NoError(t, os.WriteFile(directory+".source.json", testcheck.Must(json.Marshal(pin.receipt()))(t), 0o600))
	return directory
}

// headerBytes is the header gguf writes for the file's metadata and tensor table, up to where its tensor bytes begin.
func headerBytes(t *testing.T, file headerFile) []byte {
	t.Helper()
	tensors := make([]gguf.ViewTensor, len(file.tensors))
	for index, info := range file.tensors {
		tensors[index] = gguf.ViewTensor{Name: info.Name, Shape: info.Shape, Type: info.Type, Payload: bytes.NewReader(nil)}
	}
	view := testcheck.Must(gguf.View(file.metadata, tensors, gguf.WriteOptions{}, ""))(t)
	header := make([]byte, view.DataOffset)
	_, err := view.Shards()[0].Source.ReadAt(header, 0)
	testcheck.NoError(t, err)
	return header
}

// decodeHeaderFile rebuilds a recorded header's metadata and tensor table, each stood-in entry as long as recorded.
func decodeHeaderFile(t *testing.T, file recordedFile) headerFile {
	t.Helper()
	decoded := headerFile{path: file.Path}
	for _, item := range file.Metadata {
		value := gguf.Value{Type: item.Type, ArrayType: item.Element}
		switch {
		case item.Type == gguf.ValueTypeString && item.Value == nil:
			value.Data = strings.Repeat("x", item.Bytes)
		case item.Element == gguf.ValueTypeString && item.Value == nil:
			value.Data = standInStrings(t, item)
		case item.Element == gguf.ValueTypeInt32 && item.Value == nil:
			var values []int32
			for _, run := range item.Runs {
				values = append(values, slices.Repeat([]int32{int32(run[0])}, int(run[1]))...)
			}
			value.Data = values
		default:
			value.Data = decodeValue(t, item.Type, item.Element, item.Value)
		}
		decoded.metadata = append(decoded.metadata, gguf.Metadata{Key: item.Key, Value: value})
	}
	for _, line := range file.Tensors {
		fields := strings.Fields(line)
		storage := testcheck.Must(strconv.ParseUint(fields[1], 10, 32))(t)
		var shape []uint64
		for extent := range strings.SplitSeq(fields[2], ",") {
			shape = append(shape, testcheck.Must(strconv.ParseUint(extent, 10, 64))(t))
		}
		decoded.tensors = append(decoded.tensors, gguf.TensorData{Name: fields[0], Shape: shape, Type: gguf.DType(storage)})
	}
	return decoded
}

// standInStrings is a stood-in string array: its kept entries at their indexes and the rest filler, together the
// recorded count and bytes.
func standInStrings(t *testing.T, item recordedMetadata) []string {
	t.Helper()
	values, kept, spare := make([]string, item.Count), map[int]bool{}, item.Bytes
	for key, text := range item.Entries {
		index := testcheck.Must(strconv.Atoi(key))(t)
		values[index], kept[index] = text, true
		spare -= len(text)
	}
	fill := item.Count - len(kept)
	for index := range values {
		if kept[index] {
			continue
		}
		length := spare / fill
		values[index] = strings.Repeat("x", length)
		spare, fill = spare-length, fill-1
	}
	return values
}

func decodeValue(t *testing.T, kind, element gguf.ValueType, raw json.RawMessage) any {
	t.Helper()
	if kind == gguf.ValueTypeArray {
		kind = element
		switch element {
		case gguf.ValueTypeInt32:
			return decodeAs[[]int32](t, raw)
		case gguf.ValueTypeUint64:
			return decodeAs[[]uint64](t, raw)
		case gguf.ValueTypeFloat32:
			return decodeAs[[]float32](t, raw)
		case gguf.ValueTypeBool:
			return decodeAs[[]bool](t, raw)
		case gguf.ValueTypeString:
			return decodeAs[[]string](t, raw)
		}
	} else {
		switch kind {
		case gguf.ValueTypeUint16:
			return decodeAs[uint16](t, raw)
		case gguf.ValueTypeUint32:
			return decodeAs[uint32](t, raw)
		case gguf.ValueTypeInt32:
			return decodeAs[int32](t, raw)
		case gguf.ValueTypeFloat32:
			return decodeAs[float32](t, raw)
		case gguf.ValueTypeBool:
			return decodeAs[bool](t, raw)
		case gguf.ValueTypeString:
			return decodeAs[string](t, raw)
		}
	}
	t.Fatalf("no recorded value of %v", kind)
	return nil
}

func decodeAs[T any](t *testing.T, raw json.RawMessage) T {
	t.Helper()
	var value T
	testcheck.NoError(t, json.Unmarshal(raw, &value))
	return value
}

// recordQwen4Headers records each pinned file's header in folder to the fixture and logs its tensor table for the pin.
func recordQwen4Headers(t *testing.T, pin pinnedRecipe, folder string) {
	t.Helper()
	var headers recordedHeaders
	for _, pinned := range append(slices.Clone(pin.Shards), pin.Projector) {
		handle := testcheck.Must(os.Open(filepath.Join(folder, filepath.FromSlash(pinned.Path))))(t)
		info := testcheck.Must(handle.Stat())(t)
		file := testcheck.Must(gguf.Parse(handle, uint64(info.Size()), gguf.DefaultOptions()))(t)
		count, table := pinnedTensorTable(file, 0)
		t.Logf("%s: %d bytes, %d tensors, table %s", pinned.Path, info.Size(), count, table)
		recorded := recordedFile{Path: pinned.Path}
		for _, item := range file.Metadata {
			recorded.Metadata = append(recorded.Metadata, recordMetadata(t, file, item))
		}
		for _, tensor := range file.Tensors {
			extents := make([]string, tensor.Dimensions)
			for axis, extent := range tensor.Extents() {
				extents[axis] = strconv.FormatUint(extent, 10)
			}
			recorded.Tensors = append(recorded.Tensors, fmt.Sprintf("%s %d %s", tensor.Name, tensor.Type, strings.Join(extents, ",")))
		}
		headers.Files = append(headers.Files, recorded)
		testcheck.NoError(t, handle.Close())
	}
	data := testcheck.Must(json.MarshalIndent(headers, "", " "))(t)
	testcheck.NoError(t, os.WriteFile(qwen4Headers, append(data, '\n'), 0o600))
}

func recordMetadata(t *testing.T, file *gguf.File, item gguf.Metadata) recordedMetadata {
	t.Helper()
	recorded := recordedMetadata{Key: item.Key, Type: item.Value.Type}
	if item.Value.Type == gguf.ValueTypeArray {
		recorded.Element = item.Value.ArrayType
	}
	if !slices.Contains(standInKeys, item.Key) {
		recorded.Value = testcheck.Must(json.Marshal(item.Value.Data))(t)
		return recorded
	}
	switch value := item.Value.Data.(type) {
	case string:
		recorded.Bytes = len(value)
	case []string:
		recorded.Count = len(value)
		types, _ := file.MetadataValue("tokenizer.ggml.token_type")
		kinds, _ := types.Data.([]int32)
		for index, text := range value {
			recorded.Bytes += len(text)
			if item.Key == "tokenizer.ggml.tokens" && kinds[index] == controlTokenType {
				if recorded.Entries == nil {
					recorded.Entries = map[string]string{}
				}
				recorded.Entries[strconv.Itoa(index)] = text
			}
		}
	case []int32:
		recorded.Count = len(value)
		for _, kind := range value {
			if last := len(recorded.Runs) - 1; last >= 0 && recorded.Runs[last][0] == int64(kind) {
				recorded.Runs[last][1]++
				continue
			}
			recorded.Runs = append(recorded.Runs, [2]int64{int64(kind), 1})
		}
	default:
		t.Fatalf("%s is not a stood-in kind", item.Key)
	}
	return recorded
}

// TestEmbeddedDraftChecksEveryTensorAgainstTheTrunk changes each extent
// separately, without relying on the pinned table hash to catch the change.
func TestEmbeddedDraftChecksEveryTensorAgainstTheTrunk(t *testing.T) {
	t.Parallel()
	pin := testcheck.Must(lookupPinnedRecipe("Qwen4-35B-A3B"))(t)
	root := layOutRecipe(t, t.TempDir(), "draft", pin, pinnedHeaderFiles(t), nil)
	recipe := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
	file := testcheck.Must(gguf.Open(recipe.Paths()[0]))(t)
	defer func() { testcheck.NoError(t, file.Close()) }()
	spec := recipe.Spec()
	catalog := testcheck.Must(newWeightCatalog(file))(t)
	testcheck.Must(bindEmbeddedHyperDraft(catalog, spec))(t)
	prefix := fmt.Sprintf("blk.%d.", spec.BlockCount)
	count := 0
	for i, original := range catalog.items {
		name := original.Name
		if !strings.HasPrefix(name, prefix) {
			continue
		}
		if original.Shard != 0 {
			t.Fatal("embedded draft outside first shard", name)
		}
		count++
		for axis := range original.Dimensions {
			changed := original
			changed.Shape[axis]--
			catalog.items[i] = changed
			if _, err := bindEmbeddedHyperDraft(catalog, spec); err == nil || !strings.Contains(err.Error(), name) {
				t.Errorf("changed %s axis %d returned %v", name, axis, err)
			}
		}
		moved := original
		moved.Shard++
		catalog.items[i] = moved
		if _, err := bindEmbeddedHyperDraft(catalog, spec); err == nil {
			t.Errorf("accepted draft split across shards at %s", name)
		}
		catalog.items[i] = original
	}
	if count != 30 {
		t.Fatal("changed embedded layer inventory", count)
	}
}
