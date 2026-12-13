package inference

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modeldevice"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// gemma4CellsTokenElements are the F32 cache elements a token takes in testutil.HermeticGemma4CellsGGUF's two layers,
// each keeping its keys and its values: the sliding layer's 8 K/V heads of 256, the global layer's one of 512.
const gemma4CellsTokenElements = 2*8*256 + 2*1*512

// gemma4CellsGlobalCellBytes are the bytes a cell of the fixture's global layer takes, its keys' and its values' pools:
// a byte a value of its one K/V head of 512 and an fp16 scale a 64-value group (attentionCellBytes).
const gemma4CellsGlobalCellBytes = 2 * (512 + 512/tensor.QSAScaleGroup*f16Bytes)

// cardlessGemma4Runner is a runner over the hermetic Gemma 4 12B miniature whose weights its open realized on the card,
// with no card: its cache layouts and their arithmetic read the model alone.
func cardlessGemma4Runner(t *testing.T, context uint32) *Runner {
	t.Helper()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, testutil.HermeticGemma4CellsGGUF(t, context),
		recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceF32))(t)
	file, _, spec, weights, program, _, err := loaded.Take()
	testcheck.NoError(t, err)
	t.Cleanup(func() { testcheck.NoError(t, file.Close()) })
	return &Runner{preparedModel: preparedModel{file: file, spec: spec, program: program, weights: weights,
		realizedResidency: recipe.RealizedDeviceF32, promptChunkTokens: devicePromptChunkTokens}}
}

// TestUsableContextIsTheCacheArithmetic switches a card-less Gemma 4 12B miniature between its paths and weighs each
// cache layout at the card budgets a load would read. On exact projections the cache is F32 with no cells, a sequence
// of tokens taking its capacity of every layer's keys and values; on native projections both layers keep int8 cells,
// whose sliding layer rings past a chunk and its window, so past that capacity the cells grow by the global layer's
// alone. Each layout's usable context is the most tokens whose storage, at the capacity a read of them takes, fits the
// budget, as the arithmetic of its layout says: the cells hold more than the F32 cache at every budget past a page,
// and a budget short of any storage holds none.
func TestUsableContextIsTheCacheArithmetic(t *testing.T) {
	const context = 1 << 16
	runner := cardlessGemma4Runner(t, context)
	capacity := func(tokens uint32) uint32 {
		return cachePageCapacity(tokens, context, modelrecipe.DecodeSessionCapacity)
	}
	exact := func(tokens uint32) uint64 {
		return testcheck.Must(executor.AllocatedBytes(uint64(capacity(tokens)) * gemma4CellsTokenElements * f32Bytes))(t)
	}
	cells := func(tokens uint32) uint64 {
		return testcheck.Must(executor.AllocatedBytes(runner.attentionCellBytes(cellCapacity(capacity(tokens)))))(t)
	}
	for _, layout := range []struct {
		path  ProjectionPath
		cells []bool
		bytes func(uint32) uint64
	}{{ExactProjections, nil, exact}, {NativeProjections, []bool{true, true}, cells}} {
		testcheck.NoError(t, runner.ServeProjections(t.Context(), layout.path))
		if !slices.Equal(runner.cellLayers, layout.cells) || runner.cacheType != dtype.F32 {
			t.Fatalf("the %s path laid out cells %v at %s, want %v at f32", layout.path, runner.cellLayers, runner.cacheType, layout.cells)
		}
		held := runner.lockCard()
		for _, tokens := range []uint32{1, 100, 4096, 4097, 20000, context} {
			if got, err := held.sequenceCacheBytes(tokens); err != nil || got != layout.bytes(tokens) {
				t.Errorf("the %s layout's storage for %d tokens = %d, %v, want its arithmetic's %d", layout.path, tokens, got, err, layout.bytes(tokens))
			}
		}
		runner.mu.Unlock()
	}
	// Past the ring's capacity the sliding cells stay where they are: doubling the capacity adds the global layer's
	// cells and the page tables' entries alone.
	ring := uint32(4 * devicePromptChunkTokens)
	added := runner.attentionCellBytes(2*ring) - runner.attentionCellBytes(ring)
	if want := uint64(ring)*gemma4CellsGlobalCellBytes + cellPageTables*uint64(ring/tensor.CellPageCells)*i32Bytes; added != want {
		t.Fatalf("doubling the cells past the ring added %d bytes, want the global layer's and the tables' %d", added, want)
	}
	usable := func(path ProjectionPath, budget uint64) uint32 {
		testcheck.NoError(t, runner.ServeProjections(t.Context(), path))
		return testcheck.Must(runner.UsableContext(budget))(t)
	}
	for _, budget := range []uint64{exact(1), 1 << 26, 1 << 30} {
		for _, layout := range []struct {
			path  ProjectionPath
			bytes func(uint32) uint64
		}{{ExactProjections, exact}, {NativeProjections, cells}} {
			got := usable(layout.path, budget)
			if got > 0 && layout.bytes(got) > budget || got < context && layout.bytes(got+1) <= budget {
				t.Errorf("the %s layout's usable context at %d bytes = %d tokens, not the most whose storage fits", layout.path, budget, got)
			}
		}
		if exactTokens, cellTokens := usable(ExactProjections, budget), usable(NativeProjections, budget); budget > cells(1) && cellTokens <= exactTokens {
			t.Errorf("at %d bytes the cells hold %d tokens and the F32 cache %d", budget, cellTokens, exactTokens)
		}
	}
	if got := usable(ExactProjections, exact(1)-1); got != 0 {
		t.Fatalf("a budget short of one token's storage holds %d tokens", got)
	}
}

// TestProjectionSwitchChangesOnlyTheArithmetic builds a BF16 projection over F32 inputs on each path of one runner: the
// two graphs differ in the product's compute alone, and a card-less executor's recording of them answers two digests,
// the same for each path over a longer input. The native products' arithmetic is a fallback on exact products, and the
// exact's on native ones; a pass that read no cells where its layout holds them, or stored no BF16 keys and values
// where it keeps them, fell back too. Every path of products and cache parses by its name, and the load realizes it:
// cells over both layers, an F32 cache, and BF16 where the miniature's attention reads it.
func TestProjectionSwitchChangesOnlyTheArithmetic(t *testing.T) {
	runner := cardlessGemma4Runner(t, 1<<10)
	card := new(executor.Executor)
	type built struct {
		product  *tensor.Tensor
		executed executor.ExecutedPrecision
	}
	build := func(path ProjectionPath, tokens uint64) built {
		t.Helper()
		testcheck.NoError(t, runner.ServeProjections(t.Context(), path))
		builder := runner.newGraphBuilder()
		product := builder.MulMat(builder.Input("blk.0.ffn_down.weight", dtype.BF16, tensor.MustShape(64, 64)), builder.Input("x", dtype.F32, tensor.MustShape(64, tokens)))
		compiled := testcheck.Must(executor.Compile(product))(t)
		stop := card.RecordPrecision()
		if _, err := card.ExecuteCompiled(t.Context(), compiled, nil, nil); err == nil {
			t.Fatal("a card-less executor ran a graph")
		}
		return built{product, stop()}
	}
	native, exact := build(NativeProjections, 16), build(ExactProjections, 16)
	if native.product.Op != exact.product.Op || native.product.Type != exact.product.Type || !native.product.Shape.Equal(exact.product.Shape) ||
		native.product.Name != exact.product.Name || len(native.product.Inputs) != len(exact.product.Inputs) {
		t.Fatalf("the paths built %+v and %+v, want one product", native.product, exact.product)
	}
	compute := func(product *tensor.Tensor) tensor.MulMatCompute {
		attributes, _ := product.Attrs.(tensor.MulMatAttributes)
		return attributes.Compute
	}
	if compute(native.product) != tensor.MulMatComputeNativeTensorCore || compute(exact.product) != tensor.MulMatComputeExact ||
		native.executed.Digest == exact.executed.Digest {
		t.Fatalf("the native path computed %d (%s) and the exact %d (%s), want two arithmetics", compute(native.product), native.executed.Digest, compute(exact.product), exact.executed.Digest)
	}
	if longer := build(NativeProjections, 48); longer.executed.Digest != native.executed.Digest {
		t.Fatalf("the native path over 48 tokens executed %s, over 16 %s", longer.executed.Digest, native.executed.Digest)
	}
	if err := ExactProjections.fellBack(native.executed.Keys); err == nil || !strings.Contains(err.Error(), tensor.OpMulMat.String()) {
		t.Fatalf("the native arithmetic on the exact path = %v, want a fallback naming its product", err)
	}
	nativeF32 := ProjectionPath{NativeProducts, F32Cache}
	if err := nativeF32.fellBack(exact.executed.Keys); err == nil {
		t.Fatal("the exact arithmetic on native products was no fallback")
	}
	if err := nativeF32.fellBack(native.executed.Keys); err != nil {
		t.Fatalf("the native arithmetic on native products over an F32 cache = %v", err)
	}
	for _, path := range []ProjectionPath{NativeProjections, {NativeProducts, BF16Cache}} {
		if err := path.fellBack(native.executed.Keys); err == nil {
			t.Fatalf("a pass that read no cells and stored no BF16 keys and values was no fallback on the %s path", path)
		}
	}
	for _, path := range ProjectionPaths() {
		testcheck.NoError(t, runner.ServeProjections(t.Context(), path))
		held := runner.lockCard()
		realized := held.realizedProjections()
		runner.mu.Unlock()
		parsed, err := ParseProjectionPath(path.String())
		if err != nil || parsed != path || realized.Products != path.Products ||
			path.Cache != BF16Cache && realized != path || (realized.Cache == BF16Cache) != (runner.cacheType == dtype.BF16) {
			t.Fatalf("the %s path parses as %s (%v) and realized %s over a %s cache", path, parsed, err, realized, runner.cacheType)
		}
	}
}

// promptLayers builds, on the runner's path, its layers over a prompt of tokens from cell 0 as a prompt read builds
// them (buildDeviceCachedBatchBranch): each layer's weights bound by its catalog
// (modeldevice.BindDeviceLayerGraphInputs) with its projections in BF16, as a native BF16 checkpoint keeps them, its
// side inputs bound (bindLayerSideInputs), a layer over cells reading them (cellStateInputs), and its compiled program
// building it (model.CompiledLayerProgram.Build). It answers the last layer's output.
func promptLayers(t *testing.T, runner *Runner, path ProjectionPath, tokens uint32) *tensor.Tensor {
	t.Helper()
	testcheck.NoError(t, runner.ServeProjections(t.Context(), path))
	builder := runner.newGraphBuilder()
	bind := func(builder *tensor.Builder, info gguf.TensorInfo) (*tensor.Tensor, driver.DevicePtr, error) {
		shape, err := tensor.NewShape(info.Extents()...)
		if err != nil {
			return nil, 0, err
		}
		storage := dtype.F32
		if shape.Rank == tensor.PairedExtent {
			storage = dtype.BF16
		}
		return builder.Input(info.Name, storage, shape), 0, builder.Err()
	}
	positions := make([]uint32, tokens)
	for index := range positions {
		positions[index] = uint32(index)
	}
	cells := cellCapacity(tokens)
	current := builder.Input("hidden", dtype.F32, tensor.MustShape(uint64(runner.spec.EmbeddingLength), uint64(tokens)))
	for layer, info := range runner.weights.Layers {
		program := runner.layerProgram(layer)
		weights, _, err := modeldevice.BindDeviceLayerGraphInputs(builder, info, bind)
		testcheck.NoError(t, err)
		sides := testcheck.Must(bindLayerSideInputs(builder, runner.spec, positions, program.Layer(),
			map[*tensor.Tensor]reference.Value{}, &weights, layerSideInputs{}))(t)
		var binding *model.CellBinding
		if runner.holdsCells(layer) {
			kvHeads, width, _ := program.AttentionCells()
			state, _ := cellStateInputs(builder, func(suffix string) string { return fmt.Sprintf("blk.%d.%s", layer, suffix) },
				kvHeads, width, cells, uint64(cells))
			binding = &model.CellBinding{State: state, Capacity: cells}
		}
		result := testcheck.Must(program.Build(model.CachedBlockContext{
			Builder: builder, Input: current, Positions: positions, CurrentPositions: sides.currentPositions,
			Layer: uint32(layer), CacheWrite: tensor.CacheWriteConcat, Sequences: tensor.SingletonExtent, Cells: binding,
		}, weights))(t)
		current = result.Output
	}
	testcheck.NoError(t, builder.Err())
	return current
}

// TestFreshPathExecutesItsArithmetic builds the hermetic Gemma 4 12B miniature's layers - a sliding layer of 8 K/V heads
// of 256 and a global layer of one of 512, both over int8 cells, 12B's layer kinds - over a prompt of 40 tokens from
// cell 0 as a prompt read builds them, its projections in BF16 as gemma-4-12B-it's native checkpoint keeps them, on the
// path that checkpoint serves (FreshProjections) and on the native path, and records how a card-less executor would
// have computed each. On the served path the prompt reads its own keys and values over native products: its own
// arithmetic, and a fallback on the native path, which reads the cells as stored. The native path's arithmetic is its
// own and a fallback on the served path.
func TestFreshPathExecutesItsArithmetic(t *testing.T) {
	runner := cardlessGemma4Runner(t, 1<<10)
	card := new(executor.Executor)
	record := func(path ProjectionPath) []executor.PrecisionKey {
		t.Helper()
		compiled := testcheck.Must(executor.Compile(promptLayers(t, runner, path, 40)))(t)
		stop := card.RecordPrecision()
		if _, err := card.ExecuteCompiled(t.Context(), compiled, nil, nil); err == nil {
			t.Fatal("a card-less executor ran a graph")
		}
		return stop().Keys
	}
	served, native := record(FreshProjections), record(NativeProjections)
	fresh := slices.ContainsFunc(served, func(key executor.PrecisionKey) bool { return key.FreshPrompt })
	if err := FreshProjections.fellBack(served); err != nil || !fresh {
		t.Fatalf("the served arithmetic on its path = %v (fresh %t)", err, fresh)
	}
	if err := NativeProjections.fellBack(served); err == nil {
		t.Fatal("the served arithmetic was no fallback on the native path")
	}
	if err := NativeProjections.fellBack(native); err != nil {
		t.Fatalf("the native arithmetic on its path = %v", err)
	}
	if err := FreshProjections.fellBack(native); err == nil {
		t.Fatal("the native arithmetic was no fallback on the served path")
	}
}
