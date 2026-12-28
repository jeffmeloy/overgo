package model

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

// qwen4Headers is the recorded fixture of the Qwen4 recipe's headers (recordHeaders).
const qwen4Headers = "testdata/qwen4_headers.json"

// recordedHeaders is each pinned file's header as recorded: its metadata in file order and its tensor table, a line
// per tensor of its name, storage type and extents. The vocabulary arrays and the chat template stand in by their
// length (recordedMetadata), the named control tokens kept at their ids. Reserved placeholders share the filler budget.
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
	return readHeaders(t, qwen4Headers)
}

func readHeaders(t *testing.T, path string) []headerFile {
	t.Helper()
	var headers recordedHeaders
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &headers))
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
	checkWrongShapes(t, file, spec, "blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_down_inject.weight",
		"blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight", "blk.40.nextn.eh_proj.weight")
	file.Tensors = append(file.Tensors, tensorInfo("blk.0.attn_gate.weight", 2048, 4096))
	if _, err := ReadWeights(file, spec); err == nil || !strings.Contains(err.Error(), "blk.0.attn_gate.weight") {
		t.Fatalf("ambiguous projection layout returned %v", err)
	}
}

func checkWrongShapes(t *testing.T, file *gguf.File, spec Spec, names ...string) {
	t.Helper()
	for _, name := range names {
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
}

// Every release replays recorded headers without reading the weights. AtomicChat
// records its differences from the common capture in checkAtomicChatHeaders.
func TestPinnedReleasesBindTheirHeaders(t *testing.T) {
	// Run this check even when a change removes the release from the catalog.
	t.Run("dory2", checkLoopHeaders)
	t.Run("muse-glimmer", checkGlimmerHeaders)
	var families []struct{ Releases []struct{ Name string } }
	testcheck.NoError(t, json.Unmarshal(pinnedRecipeCatalog, &families))
	for _, family := range families {
		for _, release := range family.Releases {
			if release.Name == "dory2" || release.Name == "muse-glimmer" {
				continue
			}
			t.Run(release.Name, func(t *testing.T) {
				pin := testcheck.Must(lookupPinnedRecipe(release.Name))(t)
				switch pin.Name {
				case "Qwen4-35B-A3B":
					checkQwen4Headers(t)
				case "AtomicChat-Qwen4-35B-A3B-Uncensored":
					control := testcheck.Must(lookupPinnedRecipe("Qwen4-35B-A3B"))(t)
					files := pinnedHeaderFiles(t)
					root := layOutRecipe(t, t.TempDir(), "base", control, files, nil)
					checkAtomicChatHeaders(t, testcheck.Must(OpenPinnedRecipe(control.Name, root))(t), files)
				default:
					files := readHeaders(t, filepath.Join("testdata", pin.Name+"_headers.json"))
					root := layOutRecipe(t, t.TempDir(), "base", pin, files, nil)
					bound := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
					if len(bound.Paths()) != len(files) {
						t.Fatal("incomplete release", bound.Paths())
					}
				}
			})
		}
	}
	t.Run("optional parts", checkOptionalParts)
}

func checkGlimmerHeaders(t *testing.T) {
	pin := testcheck.Must(lookupPinnedRecipe("muse-glimmer"))(t)
	const path = "testdata/muse-glimmer_headers.json"
	if folder := os.Getenv("OVERGO_RECORD_MUSE_GLIMMER_HEADERS"); folder != "" {
		bound := testcheck.Must(OpenPinnedRecipe(pin.Name, folder))(t)
		testcheck.NoError(t, bound.VerifyDigests(t.Context()))
		if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
			recordHeaders(t, pin, folder, path)
		} else if err != nil {
			t.Fatal(err)
		}
	}
	files := readHeaders(t, path)
	root := layOutRecipe(t, t.TempDir(), "base", pin, files, nil)
	bound := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
	if bound.HeaderOnly() || !bound.Spec().Profile().Runtime.MMQ || len(bound.Paths()) != 3 || len(bound.Layers()) != 52 || len(pin.receipts()) != 2 {
		t.Fatal("expected the 52-layer target and two separately published companions")
	}
	for _, file := range bound.Paths() {
		absent := file + ".absent"
		testcheck.NoError(t, os.Rename(file, absent))
		if _, err := OpenPinnedRecipe(pin.Name, root); err == nil {
			t.Fatalf("accepted missing %s", file)
		}
		testcheck.NoError(t, os.Rename(absent, file))
	}
	mutated := *pin.Drafter
	mutated.Table = pin.Projector.Table
	pin.Drafter = &mutated
	if _, err := pin.open(root); err == nil || !strings.Contains(err.Error(), "drafter") {
		t.Fatalf("mismatched drafter inventory: %v", err)
	}
}

func checkLoopHeaders(t *testing.T) {
	pin := testcheck.Must(lookupPinnedRecipe("dory2"))(t)
	const path = "testdata/dory2_headers.json"
	if folder := os.Getenv("OVERGO_RECORD_DORY2_HEADERS"); folder != "" {
		recordHeaders(t, pin, folder, path)
	}
	files := readHeaders(t, path)
	root := layOutRecipe(t, t.TempDir(), "base", pin, files, nil)
	bound := testcheck.Must(OpenPinnedRecipe(pin.Name, root))(t)
	t.Run("Q8_0", func(t *testing.T) {
		if pin.Quantization == nil || pin.Quantization.Target != "Q8_0" {
			t.Fatal("missing Q8_0 conversion")
		}
		// Replay the observed inventory independently of the quantizer.
		// Every BF16 entry changed, every F32 entry stayed in place.
		q := *pin.Quantization
		header := files[0].clone()
		setMetadata(t, &header, "general.file_type", uint32(7))
		var converted, preserved []string
		for i, tensor := range header.tensors {
			switch tensor.Type {
			case gguf.DTypeBF16:
				header.tensors[i].Type = gguf.DTypeQ8_0
				converted = append(converted, tensor.Name)
			case gguf.DTypeF32:
				preserved = append(preserved, tensor.Name)
			default:
				t.Fatalf("unexpected source type %s", tensor.Type)
			}
		}
		path := filepath.Join(t.TempDir(), q.File.Path)
		testcheck.NoError(t, os.WriteFile(path, headerBytes(t, header), 0o600))
		testcheck.NoError(t, os.Truncate(path, q.File.Bytes))
		got := testcheck.Must(q.checkHeaders(bound.Paths()[0], path))(t)
		if !slices.Equal(got.Converted["bf16"], converted) || !slices.Equal(got.Preserved["f32"], preserved) {
			t.Fatal("conversion inventory differs from recorded tensor names")
		}
		q.ConvertedFrom = map[string]int{"bf16": len(converted) - 1}
		if _, err := q.checkHeaders(bound.Paths()[0], path); err == nil || !strings.Contains(err.Error(), "converted") {
			t.Fatalf("wrong conversion count: %v", err)
		}
		q.SourceSHA256 = q.File.SHA256
		mismatched := pin
		mismatched.Quantization = &q
		if err := mismatched.validateFiles(); err == nil {
			t.Fatal("accepted conversion bound to a different source")
		}
	})
	spec := bound.Spec()
	if bound.HeaderOnly() || len(bound.Paths()) != 1 || spec.Loop == nil ||
		len(bound.Layers()) != int(bound.Loop.InputLayers+bound.Loop.RecurrentLayers*bound.Loop.DefaultLoops+bound.Loop.OutputLayers) ||
		spec.Loop.DefaultLoops != bound.Loop.DefaultLoops || spec.Loop.MaxLoops != bound.Loop.MaxLoops ||
		spec.HiddenActivation != "relu2" || spec.VocabularySize != 131072 {
		t.Fatal("loop profile differs from the checkpoint")
	}
	for key, got := range map[string]uint32{
		"block_count": spec.BlockCount, "embedding_length": spec.EmbeddingLength,
		"attention.head_count_kv": spec.HeadCountKV, "ssm.inner_size": spec.SSMInnerSize,
	} {
		if want := metadataValue(t, &files[0], pin.Architecture+"."+key); got != want {
			t.Fatalf("%s = %d, header declares %v", key, got, want)
		}
	}

	file := testcheck.Must(gguf.Open(bound.Paths()[0]))(t)
	defer func() { testcheck.NoError(t, file.Close()) }()
	weights := testcheck.Must(ReadWeights(file, spec))(t)
	if got := len(weights.TensorInfos()); got != len(file.Tensors) {
		t.Fatalf("profile bound %d of %d tensors", got, len(file.Tensors))
	}
	plan := testcheck.Must(CompileModelPlanWithProfile(spec, weights, spec.Profile()))(t)
	if !plan.HasCacheSchemas() || plan.LayerCount() != len(bound.Loop.LayerTypes) {
		t.Fatal("missing physical layer programs or cache schemas")
	}
	for _, count := range bound.Loop.Counts {
		checkLoopGraph(t, plan, weights, count)
	}
	checkWrongShapes(t, file, spec, "state_update.weight", "loop_cond_up.weight", "blk.14.loop_adapter_down.weight",
		"blk.0.ssm_conv1d.weight", "blk.0.ssm_beta.weight", "blk.51.loop_gate.weight")

	// Leave the tensor table and receipt intact. A mismatch must be detected
	// by the checkpoint comparison itself, even before hashing the weights.
	for i, item := range file.Metadata {
		if !strings.HasPrefix(item.Key, pin.Architecture+".") && !strings.HasPrefix(item.Key, "general.sampling.") {
			continue
		}
		value := &file.Metadata[i].Value
		switch v := item.Value.Data.(type) {
		case uint32:
			value.Data = v + 1
		case float32:
			value.Data = v + 1
		case bool:
			value.Data = !v
		case string:
			value.Data = v + "?"
		default:
			t.Fatalf("unexpected type %T for %s", v, item.Key)
		}
		_, err := bindPinnedRecipe(pin, file, nil)
		*value = item.Value
		if err == nil || !strings.Contains(err.Error(), item.Key) {
			t.Errorf("changed %s returned %v", item.Key, err)
		}
	}
}

// The header fixture supplies real storage types and extents without
// materializing any parameter. The same graph must reach the logits for
// each declared count, with one binding per shared physical tensor.
func checkLoopGraph(t *testing.T, plan ModelPlan, weights Weights, count uint32) {
	t.Helper()
	b := tensor.NewBuilder()
	bind := func(info gguf.TensorInfo) (*tensor.Tensor, error) {
		return b.Input(info.Name, info.Type, tensor.MustShape(info.Extents()...)), b.Err()
	}
	g, layers, err := weights.BindLoop(bind)
	testcheck.NoError(t, err)
	plan = testcheck.Must(plan.WithLoopCount(count))(t)
	spec := plan.Spec()
	x := floatInput(b, "embedded", uint64(spec.EmbeddingLength), 2)
	for i, layer := range spec.Loop.Schedule(count) {
		program := testcheck.Must(plan.LayerProgram(uint32(i)))(t)
		c := CachedBlockContext{Builder: b, Input: x, Layer: layer, Recurrent: program.Layer().Recurrent, Loop: g, Positions: []uint32{0, 1}}
		if c.Recurrent {
			schema := testcheck.Must(plan.CacheSchema(uint32(i), 2))(t).Primary
			if !tensor.HasDimensions(schema.Key.Value.Shape, 3, 11264) || !tensor.HasDimensions(schema.Value.Value.Shape, 64, 32, 96, 1) {
				t.Fatalf("invalid convolution or delta product cache at layer %d", layer)
			}
			c.PastKey = floatInput(b, fmt.Sprintf("conv%d", i), schema.Key.Value.Shape.Slice()...)
			c.PastValue = floatInput(b, fmt.Sprintf("state%d", i), schema.Value.Value.Shape.Slice()...)
		}
		x = testcheck.Must(program.Build(c, layers[layer]))(t).Output
	}
	x = b.WeightedRMSNorm(x, testcheck.Must(bind(weights.OutputNorm))(t), spec.RMSNormEpsilon)
	logits := b.MulMat(testcheck.Must(bind(*weights.Output))(t), x)
	testcheck.NoError(t, b.Err())
	testcheck.Must(tensor.CompileProgram(logits))(t)
	if !tensor.HasDimensions(logits.Shape, uint64(spec.VocabularySize), 2) || len(g.States) != int(count) || len(g.Conditions) != int(count) {
		t.Fatalf("incomplete %d-pass graph", count)
	}
}

func checkOptionalParts(t *testing.T) {
	root := t.TempDir()
	write := func(dir, name, arch string) pinnedFile {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
		path := filepath.Join(dir, name)
		gguftest.WriteGGUF(t, path, gguftest.Entries(arch, "general.file_type", 1, ".embedding_length", 2),
			[]gguf.TensorData{{Name: name + ".weight", Shape: []uint64{2}, Type: gguf.DTypeF32, Data: bytes.NewReader(make([]byte, 8))}})
		data := testcheck.Must(os.ReadFile(path))(t)
		file := testcheck.Must(gguf.Open(path))(t)
		defer file.Close()
		count, table := pinnedTensorTable(file, 0)
		return pinnedFile{Path: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(data)), Bytes: int64(len(data)), Tensors: count, Table: table}
	}
	base := filepath.Join(root, "release")
	trunk := write(base, "trunk.gguf", "unregistered")
	release := pinnedRecipe{Name: "new", Architecture: "unregistered", FileType: 1, HeaderOnly: true, Source: "main", Revision: strings.Repeat("1", 40), Shards: []pinnedFile{trunk}}
	writeReceipts(t, base, release)
	refuse := func(reason string) {
		t.Helper()
		if _, err := release.open(base); err == nil || !strings.Contains(err.Error(), reason) {
			t.Fatalf("want refusal naming %s, got %v", reason, err)
		}
	}
	bound := testcheck.Must(release.open(base))(t)
	if !bound.HeaderOnly() || len(bound.Paths()) != 1 || len(bound.Layers()) != 0 || len(bound.Tokens()) != 0 {
		t.Fatal("unexpected inferred components")
	}
	testcheck.NoError(t, bound.VerifyDigests(t.Context()))
	release.HeaderOnly = false
	refuse("trunk spec")
	release.HeaderOnly = true
	release.Architecture = "other"
	refuse("architecture")
	release.Architecture = "unregistered"
	folder := filepath.Join(base, "companions")
	draft := write(folder, "draft.gguf", "different")
	draft.Publication = &publication{Directory: "companions", Source: "other", Revision: strings.Repeat("1", 40)}
	release.Drafter = &draft
	writeReceipts(t, base, release)
	bound = testcheck.Must(release.open(base))(t)
	if !slices.Equal(bound.Paths(), []string{filepath.Join(base, trunk.Path), filepath.Join(folder, draft.Path)}) {
		t.Fatal(bound.Paths())
	}
	testcheck.NoError(t, bound.VerifyDigests(t.Context()))
	draft.Publication.Revision = strings.Repeat("2", 40)
	refuse("receipt names")
	draft.Publication.Revision = strings.Repeat("1", 40)
	table := draft.Table
	draft.Table = trunk.Table
	refuse("drafter")
	draft.Table = table
	path := bound.Paths()[1]
	data := testcheck.Must(os.ReadFile(path))(t)
	data[len(data)-1]++
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
	if err := bound.VerifyDigests(t.Context()); err == nil || !strings.Contains(err.Error(), "draft.gguf") {
		t.Fatal("missed changed drafter payload", err)
	}
}

func checkQwen4Headers(t *testing.T) {
	pin := testcheck.Must(lookupPinnedRecipe("Qwen4-35B-A3B"))(t)
	if folder := os.Getenv("OVERGO_RECORD_QWEN4_HEADERS"); folder != "" {
		recordHeaders(t, pin, folder, qwen4Headers)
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
			receipt := pin.receipts()[""]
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
	for i, file := range pin.receipts()[""].Files {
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
	for i, other := range base.pin.receipts()[""].Files {
		mixed := pin.receipts()[""]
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
	pinned := pin.files()
	if len(files) != len(pinned) {
		t.Fatalf("recorded %d files, pinned %d", len(files), len(pinned))
	}
	for index, file := range files {
		path := filepath.Join(directory, pinned[index].folder(), filepath.FromSlash(file.path))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
		if edited != nil && !edited[index] {
			testcheck.NoError(t, os.Link(filepath.Join(root, "base", pinned[index].folder(), filepath.FromSlash(file.path)), path))
			continue
		}
		testcheck.NoError(t, os.WriteFile(path, headerBytes(t, file), 0o600))
		testcheck.NoError(t, os.Truncate(path, pinned[index].Bytes))
	}
	writeReceipts(t, directory, pin)
	return directory
}

func writeReceipts(t *testing.T, directory string, pin pinnedRecipe) {
	t.Helper()
	for dir, receipt := range pin.receipts() {
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, dir)+".source.json", testcheck.Must(json.Marshal(receipt))(t), 0o600))
	}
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

// recordHeaders records each pinned file's header in folder to the fixture and logs its tensor table for the pin.
func recordHeaders(t *testing.T, pin pinnedRecipe, folder, path string) {
	t.Helper()
	var headers recordedHeaders
	for _, pinned := range pin.files() {
		handle := testcheck.Must(os.Open(filepath.Join(folder, pinned.folder(), filepath.FromSlash(pinned.Path))))(t)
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
	testcheck.NoError(t, os.WriteFile(path, append(data, '\n'), 0o600))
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
			if item.Key == "tokenizer.ggml.tokens" && kinds[index] == controlTokenType && !strings.HasPrefix(text, "<|reserved_special_token_") {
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
