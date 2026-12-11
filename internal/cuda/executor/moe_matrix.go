package executor

import (
	"errors"
	"math"
	"slices"
	"unsafe"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
)

const (
	// moeTileTokens, moeTileRows and moeTileThreads mirror the grouped expert
	// kernels' MOE_TILE_TOKENS, MOE_TILE_ROWS and MOE_TILE_THREADS: a block
	// multiplies one tile of up to 32 routed rows of an expert by 64 of its
	// weight rows with four warps.
	moeTileTokens  = uint32(32)
	moeTileRows    = uint32(64)
	moeTileThreads = uint32(128)
	// moeHiddenThreads mirrors MOE_HIDDEN_THREADS: the hidden products take a block of four warps for the gate rows and
	// four for the up rows.
	moeHiddenThreads = 2 * moeTileThreads
	// moeTileWords: a tile's plan words, its expert, first position and rows.
	moeTileWords = uint32(3)
	// moePlanWords bounds a routed row's plan words: its position and at
	// most one tile it opens.
	moePlanWords = uint64(moeTileWords + 1)
	// moeSlotAlignment starts the routed outputs, the copied experts' tables
	// and each copied expert on a CUDA allocation's alignment.
	moeSlotAlignment = uint64(256)
	// moeBanks bounds a routed node's banks: gate, up and down.
	moeBanks = uint64(3)
	// moeCopyBytes: the staging routed experts copied from host memory take.
	// The copy runs at the link's rate, where the kernels' own reads of host
	// memory ran at 9 to 33 GB/s, and once a group, where they ran once a tile. It trades the copies a group's
	// staging takes at once against the card memory it holds.
	moeCopyBytes = uint64(128 << 20)
	// moeCopyBuffers: a batch, 14 of Flash-Next's 2.33 MB experts, copies into each in turn, up to three batches ahead of
	// the one the products read: at the x8 link's 13 GB/s a batch copies in about the time its products take, and with
	// two buffers a batch's copy waited for the products two batches back (243 ms of a 16,718-token prompt): it trades a
	// copy's overlap with the products against the staging the buffers hold.
	moeCopyBuffers = 4
	moeBatchBytes  = moeCopyBytes / moeCopyBuffers
	// moeLaunchActivationBytes bounds the activations one launch of the grouped hidden products writes and its down
	// products read: one launch of a Flash-Next layer's card experts of an 8,192-token chunk, about 170 MB of them, took
	// its down products 3.2 ms a thousand tiles, launches of about 17 MB 1.9 ms, L2 (72 MB on the 4090 D) keeping them.
	moeLaunchActivationBytes = uint64(16 << 20)
	// moeMatrixStagingBytes bounds a prompt group's grouped-product staging:
	// its plan, each routed slot's output row and the copies. A group copies
	// every host expert its tokens route once, so the tokens one group holds
	// set how often a prompt copies a layer's host experts; at 2 GiB a
	// Flash-Next group holds about 20,000 tokens where 256 MiB held 1,962.
	// The prompt's memory check still bisects a chunk the card cannot hold. It trades the copies of a layer's host
	// experts a prompt makes against the card memory the staging holds.
	moeMatrixStagingBytes = uint64(2 << 30)
)

// moeMatrixGeometry sizes a prompt group's grouped expert products in the
// staging: the plan, each routed slot's output row, the copied experts'
// tables and the copied experts.
type moeMatrixGeometry struct {
	hidden, intermediate, experts uint64
	// tokenBytes: the staging one token takes, its slots' outputs and plan words.
	tokenBytes uint64
	// tensorCore holds whether an expert of enough routed rows takes its products on tensor cores (Strata's prefill), as
	// the node asks (MoEAttributes.TensorCores): gate and up in banks of their own and no expert biases.
	tensorCore bool
}

const (
	// moeTensorCoreRows is the fewest routed rows an expert of a prompt group takes its products on tensor cores with,
	// over its banks dequantized to f16, and fewer the grouped kernels: it trades an expert's dequantization and four
	// launches against the grouped tiles' products.
	moeTensorCoreRows = uint32(32)
	// moeTensorCoreChunk is the most routed rows of an expert one pass of its tensor-core products takes, which sizes
	// their scratch: it trades the scratch the staging holds against an expert's passes.
	moeTensorCoreChunk = uint64(1024)
)

// tensorCoreLayout is the staging an expert's tensor-core products take, offsets from its start: its gate and up banks
// side by side and its down bank as f16, a pass's rows as f16, their gate and up products, their activations as f16,
// and their down products.
type tensorCoreLayout struct {
	weights, down, rows, gateUp, activations, products, bytes uint64
}

func (g moeMatrixGeometry) tensorCoreLayout() tensorCoreLayout {
	var layout tensorCoreLayout
	if !g.tensorCore {
		return layout
	}
	offset := uint64(0)
	place := func(bytes uint64) uint64 {
		at := offset
		offset += moeAlign(bytes)
		return at
	}
	layout.weights = place(tensor.PairedExtent * g.intermediate * g.hidden * f16ScalarBytes())
	layout.down = place(g.hidden * g.intermediate * f16ScalarBytes())
	layout.rows = place(moeTensorCoreChunk * g.hidden * f16ScalarBytes())
	layout.gateUp = place(moeTensorCoreChunk * tensor.PairedExtent * g.intermediate * f32ScalarBytes())
	layout.activations = place(moeTensorCoreChunk * g.intermediate * f16ScalarBytes())
	layout.products = place(moeTensorCoreChunk * g.hidden * f32ScalarBytes())
	layout.bytes = offset
	return layout
}

// moeMatrixTokens is the fewest tokens a group of a routed node takes the grouped products with: a tile, or one for a
// prompt read's node (MoEAttributes.Prompt), whose few tokens follow a long read and its experts moved to host memory.
func moeMatrixTokens(a tensor.MoEAttributes) uint32 {
	if a.Prompt {
		return 1
	}
	return moeTileTokens
}

// nativeMoEMatrix reports the geometry of a routed node whose prompt groups
// take the grouped products: native compute over gated experts, in a prompt
// that fills a tile or is marked as a prompt read's.
func nativeMoEMatrix(node *tensor.Tensor) (moeMatrixGeometry, bool) {
	a, ok := node.Attrs.(tensor.MoEAttributes)
	if !ok || a.Compute != tensor.MulMatComputeNativeTensorCore || !a.Gated || node.Shape.Dims[1] < uint64(moeMatrixTokens(a)) {
		return moeMatrixGeometry{}, false
	}
	down := moeFirstBankInput + 1
	if !a.FusedGateUp {
		down++
	}
	if len(node.Inputs) <= down {
		return moeMatrixGeometry{}, false
	}
	bankShape := node.Inputs[down].Shape
	g := moeMatrixGeometry{hidden: node.Shape.Dims[0], intermediate: bankShape.Dims[0], experts: bankShape.Dims[bankShape.Rank-1],
		tensorCore: a.TensorCores && !a.FusedGateUp && !a.HasExpertBiases}
	if g.hidden == 0 || g.intermediate == 0 || g.experts == 0 || a.TopK == 0 || g.experts > math.MaxUint32 ||
		g.hidden > math.MaxUint32 || g.intermediate > math.MaxUint32 {
		return moeMatrixGeometry{}, false
	}
	g.tokenBytes = uint64(a.TopK) * (g.hidden + moePlanWords) * f32ScalarBytes()
	// A tile's outputs take the staging beside the copies, and its activations the scratch.
	activationBytes := uint64(a.TopK) * g.intermediate * f32ScalarBytes()
	return g, g.copyBytes() < moeMatrixStagingBytes &&
		max(g.tokenBytes, activationBytes)*uint64(moeTileTokens) <= moeMatrixStagingBytes-g.copyBytes()
}

// moeAlign rounds bytes up to moeSlotAlignment.
func moeAlign(bytes uint64) uint64 {
	return (bytes + moeSlotAlignment - 1) / moeSlotAlignment * moeSlotAlignment
}

// copyBytes is the staging the copied experts and their tables take, with the plan's and the outputs' alignment,
// the outputs of the experts the CPU computes and the tensor-core products' scratch.
func (g moeMatrixGeometry) copyBytes() uint64 {
	return moeAlign(moeBanks*g.experts*uint64(unsafe.Sizeof(driver.DevicePtr(0)))) + moeCopyBytes + moeBanks*moeSlotAlignment +
		g.hostRowsReserve() + moeSlotAlignment + g.tensorCoreLayout().bytes
}

// hostRowsReserve is the staging the CPU's outputs take at most: hostExpertSlotsMost slots an expert of every expert.
func (g moeMatrixGeometry) hostRowsReserve() uint64 {
	return hostRowsBytes(g, uint32(min(hostExpertSlotsMost*g.experts, math.MaxUint32)))
}

// tokenLimit is the tokens whose plan and outputs the staging holds beside the copies.
func (g moeMatrixGeometry) tokenLimit() uint64 {
	return (moeMatrixStagingBytes - g.copyBytes()) / g.tokenBytes
}

// planBytes is the staging a group's plan takes, aligned for its outputs.
func (g moeMatrixGeometry) planBytes(group uint32, topK uint32) uint64 {
	return moeAlign(uint64(group) * uint64(topK) * moePlanWords * f32ScalarBytes())
}

// copiesAt is the staging offset of the copied experts' tables, after the plan and the outputs.
func (g moeMatrixGeometry) copiesAt(group uint32, topK uint32) uint64 {
	return g.planBytes(group, topK) + moeAlign(uint64(group)*uint64(topK)*g.hidden*f32ScalarBytes())
}

// hostRowsAt is the staging offset of the CPU's outputs and their positions, after the plan, the outputs and the
// copies.
func (g moeMatrixGeometry) hostRowsAt(group uint32, topK uint32) uint64 {
	return moeAlign(g.copiesAt(group, topK) + moeAlign(moeBanks*g.experts*uint64(unsafe.Sizeof(driver.DevicePtr(0)))) + moeCopyBytes)
}

// tensorCoreAt is the staging offset of the tensor-core products' scratch, after the CPU's outputs.
func (g moeMatrixGeometry) tensorCoreAt(group uint32, topK uint32) uint64 {
	return moeAlign(g.hostRowsAt(group, topK) + g.hostRowsReserve())
}

func (g moeMatrixGeometry) stagingBytes(group uint32, topK uint32) uint64 {
	return g.tensorCoreAt(group, topK) + g.tensorCoreLayout().bytes
}

// launchMoEMatrices computes a prompt group's routed experts as grouped
// products over the encoded experts.
//   - the group's routes come to the host, and its routed rows, ordered by expert, form tiles of up to moeTileTokens rows
//   - a tile reads each weight of its expert once for all its rows
//   - experts in host memory are copied into the staging in batches, each once a group, beside the compute
//   - activations takes each routed row's activations in expert order, and the staging the plan and each slot's output
//   - routed, the host's view of the residency's flags where it keeps them, takes a flag for each routed expert
func launchMoEMatrices(state *device.State, functions functionSet, blas *blasState, node *tensor.Tensor,
	input, routeState, activations, output, gate, up, down, gateBias, upBias, downBias, expertScale driver.DevicePtr,
	count uint32, residency ExpertBanks, routed []byte) (launched bool, err error) {
	g, eligible := nativeMoEMatrix(node)
	if !eligible || count < moeMatrixTokens(node.Attrs.(tensor.MoEAttributes)) {
		return false, nil
	}
	a := node.Attrs.(tensor.MoEAttributes)
	upAt := moeFirstBankInput
	tables := []driver.DevicePtr{up, down}
	if !a.FusedGateUp {
		upAt++
		tables = []driver.DevicePtr{gate, up, down}
	}
	banks := node.Inputs[moeFirstBankInput : moeFirstBankInput+len(tables)]
	hidden, intermediate, topK, experts := uint32(g.hidden), uint32(g.intermediate), a.TopK, uint32(g.experts)
	divisor := max(a.ExpertIndexDivisor, 1)
	routeWords := uint32(moeSlotRouteWords)*topK + uint32(moeTokenRouteWords)
	if blas.staging == 0 || blas.stagingBytes < g.stagingBytes(count, topK) {
		return false, errors.New("grouped MoE staging is unavailable")
	}
	// A prompt group's tiles are planned on the host from its routes.
	if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
		return false, err
	}
	blas.moeRoutes = slices.Grow(blas.moeRoutes[:0], int(count*routeWords))[:count*routeWords]
	if err := state.Driver.MemcpyDtoH(driver.Bytes(blas.moeRoutes), routeState); err != nil {
		return false, err
	}
	blas.moeOffsets = slices.Grow(blas.moeOffsets[:0], int(experts)+1)[:experts+1]
	clear(blas.moeOffsets)
	for token := range count {
		for slot := range topK {
			expert := blas.moeRoutes[token*routeWords+slot] / divisor
			if expert >= experts {
				return false, errors.New("MoE route exceeds expert bank")
			}
			blas.moeOffsets[expert+1]++
		}
	}
	if routed != nil && len(routed) != int(experts) {
		return false, errors.New("MoE route flags disagree with the expert bank")
	}
	for expert := range experts {
		if routed != nil && blas.moeOffsets[expert+1] > 0 {
			routed[expert] = 1
		}
		blas.moeOffsets[expert+1] += blas.moeOffsets[expert]
	}
	// Each bank's expert addresses, and the pinned bytes of those in host memory.
	blas.moeSources = slices.Grow(blas.moeSources[:0], len(banks)*int(experts))[:len(banks)*int(experts)]
	blas.moeHosted = slices.Grow(blas.moeHosted[:0], len(banks)*int(experts))[:len(banks)*int(experts)]
	clear(blas.moeHosted)
	if residency != nil {
		for index, bank := range banks {
			if err := residency.ExpertSources(state, bank, blas.moeSources[index*int(experts):(index+1)*int(experts)],
				blas.moeHosted[index*int(experts):(index+1)*int(experts)]); err != nil {
				return false, err
			}
		}
	}
	blas.moePrefetch.observe(node, blas.moeOffsets)
	// The experts the node before copied ahead read where it put them, as card experts do.
	took, err := blas.moePrefetch.take(state, node, blas.moeSources, blas.moeHosted)
	if err != nil {
		return false, err
	}
	// Experts wholly in host memory that few slots route to are computed on the CPU where they lie, beside the
	// card's products (hybrid-experts); the others are copied or read as before.
	host, onHost := blas.planHostExperts(a, banks, g, count, gateBias != 0 || upBias != 0 || downBias != 0, residency)
	onCPU := func(expert uint32) bool { return onHost && host.onCPU[expert] }
	// copyBytes is an expert's bytes in host memory, aligned as copied; an
	// expert larger than a batch is read where it lies.
	copyBytes := func(expert uint32) uint64 {
		var bytes uint64
		for index := range banks {
			if host := blas.moeHosted[index*int(experts)+int(expert)]; len(host) > 0 {
				bytes += moeAlign(uint64(len(host)))
			}
		}
		if bytes > moeBatchBytes {
			return 0
		}
		return bytes
	}
	// Tiles of the card's experts, then of each batch of host experts; a
	// batch's end is its last tile and its experts follow in moeCopied.
	blas.moeTable = blas.moeTable[:0]
	blas.moeBatches = blas.moeBatches[:0]
	blas.moeCopied = blas.moeCopied[:0]
	// An expert of moeTensorCoreRows routed rows or more takes its products on tensor cores, in moeTensor, and no tiles.
	tensorCore := g.tensorCore && gateBias == 0 && upBias == 0 && downBias == 0
	blas.moeTensor = blas.moeTensor[:0]
	addTiles := func(expert uint32) {
		if tensorCore && blas.moeOffsets[expert+1]-blas.moeOffsets[expert] >= moeTensorCoreRows {
			blas.moeTensor = append(blas.moeTensor, expert)
			return
		}
		for start, end := blas.moeOffsets[expert], blas.moeOffsets[expert+1]; start < end; start += moeTileTokens {
			blas.moeTable = append(blas.moeTable, expert, start, min(moeTileTokens, end-start))
		}
	}
	for expert := range experts {
		if blas.moeOffsets[expert+1] > blas.moeOffsets[expert] && copyBytes(expert) == 0 && !onCPU(expert) {
			addTiles(expert)
		}
	}
	// One table names every batch's copies, each batch's in the next copy buffer, and keeps every other expert's address.
	copyTables := blas.staging + driver.DevicePtr(g.copiesAt(count, topK))
	copies := copyTables + driver.DevicePtr(moeAlign(moeBanks*g.experts*uint64(unsafe.Sizeof(driver.DevicePtr(0)))))
	blas.moeCopyTable = append(blas.moeCopyTable[:0], blas.moeSources...)
	free := uint64(0)
	for expert := range experts {
		bytes := copyBytes(expert)
		if bytes == 0 || blas.moeOffsets[expert+1] == blas.moeOffsets[expert] || onCPU(expert) {
			continue
		}
		if bytes > free {
			blas.moeBatches = append(blas.moeBatches, moeBatch{
				tile: uint32(len(blas.moeTable)) / moeTileWords, copied: len(blas.moeCopied), tensor: len(blas.moeTensor),
			})
			free = moeBatchBytes
		}
		at := copies + driver.DevicePtr(uint64(len(blas.moeBatches)-1)%moeCopyBuffers*moeBatchBytes+moeBatchBytes-free)
		for index := range banks {
			if host := blas.moeHosted[index*int(experts)+int(expert)]; len(host) > 0 {
				blas.moeCopyTable[index*int(experts)+int(expert)] = at
				at += driver.DevicePtr(moeAlign(uint64(len(host))))
			}
		}
		free -= bytes
		blas.moeCopied = append(blas.moeCopied, expert)
		addTiles(expert)
	}
	tiles := uint32(len(blas.moeTable)) / moeTileWords
	blas.moeBatches = append(blas.moeBatches, moeBatch{tile: tiles, copied: len(blas.moeCopied), tensor: len(blas.moeTensor)})
	// Each slot takes the next position of its expert's rows.
	blas.moeCounts = append(blas.moeCounts[:0], blas.moeOffsets[:experts]...)
	paired := int(count * topK)
	blas.moeTable = slices.Grow(blas.moeTable, paired)[:len(blas.moeTable)+paired]
	positions := blas.moeTable[tiles*moeTileWords:]
	for token := range count {
		for slot := range topK {
			expert := blas.moeRoutes[token*routeWords+slot] / divisor
			positions[blas.moeCounts[expert]] = token*topK + slot
			blas.moeCounts[expert]++
		}
	}
	table := blas.staging
	positionTable := table + driver.DevicePtr(uint64(tiles)*uint64(moeTileWords)*f32ScalarBytes())
	slots := blas.staging + driver.DevicePtr(g.planBytes(count, topK))
	blas.stagedNode = nil
	if err := state.Driver.MemcpyHtoD(table, driver.Bytes(blas.moeTable)); err != nil {
		return false, err
	}
	gateType := uint32(node.Inputs[moeFirstBankInput].Type)
	upType, downType := uint32(node.Inputs[upAt].Type), uint32(node.Inputs[upAt+1].Type)
	fused, activation, routing := kernelBool(a.FusedGateUp), uint32(a.Activation), uint32(a.Routing)
	clamp, indexed := a.SwiGLUClamp, kernelBool(residency != nil)
	block := driver.Dim3{X: moeTileThreads, Y: 1, Z: 1}
	// tensorExpert takes an expert's products on tensor cores (Strata's prefill): its banks dequantized to f16, gate and
	// up side by side, then a pass of up to moeTensorCoreChunk of its routed rows at a time gathered as f16, their gate
	// and up products, activations and down products, each row's written to its slot.
	layout := g.tensorCoreLayout()
	scratch := blas.staging + driver.DevicePtr(g.tensorCoreAt(count, topK))
	gateUpWeights, downWeights := scratch+driver.DevicePtr(layout.weights), scratch+driver.DevicePtr(layout.down)
	rows, gateUp := scratch+driver.DevicePtr(layout.rows), scratch+driver.DevicePtr(layout.gateUp)
	activated, products := scratch+driver.DevicePtr(layout.activations), scratch+driver.DevicePtr(layout.products)
	storages := []uint32{gateType, upType, downType}
	bankWeights := intermediate * hidden
	targets := []driver.DevicePtr{gateUpWeights, gateUpWeights + driver.DevicePtr(uint64(bankWeights)*f16ScalarBytes()), downWeights}
	tensorExpert := func(expert uint32) error {
		for index, bank := range banks {
			// An expert's bytes: where the residency or a batch's copy put them, or its place in its bank.
			source := blas.moeCopyTable[index*int(experts)+int(expert)]
			if residency == nil {
				bytes, err := bank.Shape.Bytes(bank.Type)
				if err != nil {
					return err
				}
				source = tables[index] + driver.DevicePtr(bytes/uint64(experts)*uint64(expert))
			}
			if err := launch1DABI(state, functions[kernelMoeExpertDequantF16], bankWeights,
				&source, &targets[index], &storages[index], &bankWeights); err != nil {
				return err
			}
		}
		for start := blas.moeOffsets[expert]; start < blas.moeOffsets[expert+1]; start += uint32(moeTensorCoreChunk) {
			routedRows := min(uint32(moeTensorCoreChunk), blas.moeOffsets[expert+1]-start)
			at := positionTable + driver.DevicePtr(uint64(start)*f32ScalarBytes())
			gathered, activatedCount := routedRows*hidden, routedRows*intermediate
			if err := launch1DABI(state, functions[kernelMoeGatherRowsF16], gathered,
				&input, &at, &rows, &hidden, &topK, &gathered); err != nil {
				return err
			}
			if err := blas.library.GEMMEx(
				blas.handle, cublas.OperationTranspose, cublas.OperationNone,
				int32(tensor.PairedExtent*intermediate), int32(routedRows), int32(hidden), gemmProductScale,
				gateUpWeights, cublas.DataF16, int32(hidden), rows, cublas.DataF16, int32(hidden), gemmAccumulatorScale,
				gateUp, cublas.DataF32, int32(tensor.PairedExtent*intermediate), cublas.ComputeF32, cublas.GemmDefault,
			); err != nil {
				return err
			}
			if err := launch1DABI(state, functions[kernelMoeActivateF16], activatedCount,
				&gateUp, &activated, &intermediate, &activation, &routing, &clamp, &activatedCount); err != nil {
				return err
			}
			if err := blas.library.GEMMEx(
				blas.handle, cublas.OperationTranspose, cublas.OperationNone,
				int32(hidden), int32(routedRows), int32(intermediate), gemmProductScale,
				downWeights, cublas.DataF16, int32(intermediate), activated, cublas.DataF16, int32(intermediate),
				gemmAccumulatorScale, products, cublas.DataF32, int32(hidden), cublas.ComputeF32, cublas.GemmDefault,
			); err != nil {
				return err
			}
			if err := launch1DABI(state, functions[kernelMoeScatterRowsF32], gathered,
				&products, &at, &slots, &hidden, &gathered); err != nil {
				return err
			}
		}
		return nil
	}
	// launch multiplies tiles first to end over the banks' tables, then the tensor-core experts beside them.
	// A launch takes at most launchTiles tiles, whose activations the down products read from L2 after the hidden
	// products write them.
	launchTiles := uint32(max(1, moeLaunchActivationBytes/(uint64(moeTileTokens)*uint64(intermediate)*f32ScalarBytes())))
	launch := func(first, end uint32, tables []driver.DevicePtr, tensorExperts []uint32) error {
		for ; first < end; first += launchTiles {
			last := min(end, first+launchTiles)
			tileTable := table + driver.DevicePtr(uint64(first)*uint64(moeTileWords)*f32ScalarBytes())
			gate, up, down := tables[0], tables[upAt-moeFirstBankInput], tables[upAt-moeFirstBankInput+1]
			if err := launchGridSharedABI(state, functions[kernelMoeGroupedHiddenF32],
				driver.Dim3{X: last - first, Y: (intermediate-1)/moeTileRows + 1, Z: 1}, driver.Dim3{X: moeHiddenThreads, Y: 1, Z: 1}, 0,
				&input, &tileTable, &positionTable, &gate, &up, &gateBias, &upBias, &activations, &hidden, &intermediate, &topK,
				&gateType, &upType, &fused, &activation, &routing, &clamp, &indexed); err != nil {
				return err
			}
			if err := launchGridSharedABI(state, functions[kernelMoeGroupedDownF32],
				driver.Dim3{X: last - first, Y: (hidden-1)/moeTileRows + 1, Z: 1}, block, 0,
				&activations, &tileTable, &positionTable, &down, &downBias, &slots, &hidden, &intermediate, &downType, &indexed); err != nil {
				return err
			}
		}
		for _, expert := range tensorExperts {
			if err := tensorExpert(expert); err != nil {
				return err
			}
		}
		return nil
	}
	// Experts in host memory copy on the copy stream, a batch into each copy
	// buffer in turn, while the compute stream multiplies the batch before and
	// a share of the card's tiles: a batch's tiles wait for the copies queued
	// before them, and a batch's copies for the tiles queued before them,
	// which read its buffer's last batch.
	hostBatches := len(blas.moeBatches) - 1
	cardShare := func(part int) uint32 { return uint32(int(blas.moeBatches[0].tile) * part / (hostBatches + 1)) }
	cardTensor := func(part int) []uint32 {
		share := func(part int) int { return blas.moeBatches[0].tensor * part / (hostBatches + 1) }
		return blas.moeTensor[share(part):share(part+1)]
	}
	copiedTables := make([]driver.DevicePtr, len(banks))
	for index := range copiedTables {
		copiedTables[index] = copyTables + driver.DevicePtr(uint64(index)*g.experts*uint64(unsafe.Sizeof(driver.DevicePtr(0))))
	}
	if blas.moeCopyStream == 0 {
		stream, err := state.Driver.StreamCreate(0)
		if err != nil {
			return false, err
		}
		blas.moeCopyStream = stream
	}
	if err := state.Driver.MemcpyHtoD(copyTables, driver.Bytes(blas.moeCopyTable)); err != nil {
		return false, err
	}
	if onHost {
		if err := blas.gatherHostInputs(state, functions, host, g, a, input, count, positions); err != nil {
			return false, err
		}
	}
	// A batch's copies wait for the products that last read its buffer, moeCopyBuffers batches back, and a batch's
	// products for its copies: copied marks each batch's copies on the copy stream, read each batch's products whose
	// buffer a later batch takes.
	copied := make([]driver.Event, hostBatches)
	read := make([]driver.Event, hostBatches)
	// A launch that fails releases the marks it recorded and no stream waited for; a wait clears the mark it consumes.
	defer func() {
		if err == nil {
			return
		}
		for _, mark := range slices.Concat(copied, read) {
			if mark != 0 {
				err = errors.Join(err, state.Driver.ReleaseEvent(mark))
			}
		}
	}()
	issue := func(batch int) error {
		if batch >= moeCopyBuffers {
			mark := read[batch-moeCopyBuffers]
			read[batch-moeCopyBuffers] = 0
			if err := state.Driver.WaitEvent(blas.moeCopyStream, mark); err != nil {
				return err
			}
		}
		for _, expert := range blas.moeCopied[blas.moeBatches[batch].copied:blas.moeBatches[batch+1].copied] {
			for index := range banks {
				source := index*int(experts) + int(expert)
				if host := blas.moeHosted[source]; len(host) > 0 {
					if err := state.Driver.MemcpyHtoDAsync(blas.moeCopyTable[source], host, blas.moeCopyStream); err != nil {
						return err
					}
				}
			}
		}
		var err error
		copied[batch], err = state.Driver.RecordEvent(blas.moeCopyStream)
		if err != nil {
			return err
		}
		// Each stream's queued work is submitted as soon as it is queued: under
		// Windows' display driver model a batch's copies otherwise wait in the
		// driver's buffer until the compute they overlap has ended, and every
		// copy ran apart from the products (Flash-Next's 20,605-token prompt,
		// 4.2 s of copies and none beside a kernel; submitted, 1.5 s beside).
		_, err = state.Driver.StreamQuery(blas.moeCopyStream)
		return err
	}
	// The copy buffers' last readers were the products queued before this group; the card's own share multiplies while
	// the first batch copies.
	if err := state.Driver.StreamWait(blas.moeCopyStream, state.Stream); err != nil {
		return false, err
	}
	// The card's share reads the copy table where it names experts copied ahead, which the bank tables do not.
	cardTables := tables
	if took {
		cardTables = copiedTables
	}
	if err := launch(cardShare(0), cardShare(1), cardTables, cardTensor(0)); err != nil {
		return false, err
	}
	if _, err := state.Driver.StreamQuery(state.Stream); err != nil {
		return false, err
	}
	if hostBatches > 0 {
		if err := issue(0); err != nil {
			return false, err
		}
	}
	for batch := range hostBatches {
		next := batch + 1
		// The next batch copies while this one multiplies, queued one batch ahead: a copy stream queued deeper signals
		// its first batch only once its last has copied under Windows' display driver model.
		if next < hostBatches {
			if err := issue(next); err != nil {
				return false, err
			}
		}
		mark := copied[batch]
		copied[batch] = 0
		if err := state.Driver.WaitEvent(state.Stream, mark); err != nil {
			return false, err
		}
		copiedTensor := blas.moeTensor[blas.moeBatches[batch].tensor:blas.moeBatches[batch+1].tensor]
		if err := launch(blas.moeBatches[batch].tile, blas.moeBatches[batch+1].tile, copiedTables, copiedTensor); err != nil {
			return false, err
		}
		if batch+moeCopyBuffers < hostBatches {
			var err error
			if read[batch], err = state.Driver.RecordEvent(state.Stream); err != nil {
				return false, err
			}
		}
		if err := launch(cardShare(next), cardShare(next+1), cardTables, cardTensor(next)); err != nil {
			return false, err
		}
		if _, err := state.Driver.StreamQuery(state.Stream); err != nil {
			return false, err
		}
	}
	// The next routed node's host experts copy while this node's products and the layer after them compute.
	if err := blas.moePrefetch.ahead(state, blas.moeCopyStream, node, count, took, residency); err != nil {
		return false, err
	}
	if onHost {
		if err := blas.computeHostExperts(state, functions, host, g, a, slots, count, positions); err != nil {
			return false, err
		}
	}
	normalize, scale := kernelBool(a.NormalizeTopKProb), a.Scale
	outputCount := count * hidden
	return true, launch1DABI(state, functions[kernelMoeCombineF32], outputCount,
		&routeState, &slots, &expertScale, &output, &hidden, &topK, &normalize, &scale, &divisor, &outputCount)
}

// moeBatch ends a batch of a group's tiles: the tile that follows it, the
// end of its experts copied from host memory and of its experts on tensor
// cores.
type moeBatch struct {
	tile           uint32
	copied, tensor int
}
