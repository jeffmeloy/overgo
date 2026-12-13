package modeldevice

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

const (
	// loadReaders is the reads a shard's pass keeps in flight, each through a
	// handle of its own: a drive reaches its rate only with several reads
	// queued, and one handle serializes them.
	loadReaders = 4
	// loadReaderBuffers is the blocks one reader holds: the one it fills while
	// the hash or the upload holds the one it filled before.
	loadReaderBuffers = 2
)

// Loader reads a model file once and uploads each routed tensor to the stores
// it is routed to. Shards are read concurrently, each in file order through
// its own readers, hasher and uploader. Given the identity every shard must
// carry, the same pass feeds every byte of every shard, header, padding and
// unrouted tensors included, to that shard's hasher before the byte is
// uploaded, converted or placed in the expert residency; it publishes nothing,
// and frees every allocation, unless every digest matches. A Loader runs once.
type Loader struct {
	file       *gguf.File
	chunkBytes uint64
	routed     []*segment
	byName     map[string]*segment
	experts    *expertRoute
	open       func(path string) (shardFile, uint64, error)
	err        error
}

// expertRoute is the banks a pass places in a store's expert residency, and
// the card bytes the residency may hold; zero takes the free memory, read
// once every other route holds its allocation, less expertFillHeadroomBytes.
// ranking, when set, is the profile whose top-ranked experts take the card.
type expertRoute struct {
	store   *DeviceWeights
	infos   []gguf.TensorInfo
	limit   uint64
	ranking *ExpertProfile
}

// segment is a routed tensor: where its bytes lie in its shard and where
// they go.
type segment struct {
	shard  int
	offset uint64
	length uint64

	info     gguf.TensorInfo
	routes   []route
	pointers []driver.DevicePtr // each route's allocation, made before the pass reads
	hosts    [][]byte           // a mapped route's pinned host bytes, which the card reads at its pointer
	carry    []byte             // a converting tensor's partial storage block, which its next bytes complete
	bank     *expertBank        // the residency's bank, for a tensor routed to experts
}

// route is one destination of a tensor's bytes: a raw device copy, a
// converted one, or the slots of an expert bank.
type route struct {
	store         *deviceTensorStore
	encode        convertedTensorEncoder // nil: the bytes upload as stored
	bytesPerValue uint64
	expert        bool
	// mapped places the bytes as stored in pinned host memory the card maps (Mapped).
	mapped bool
}

// NewLoader starts a pass over the file with no tensors routed.
func NewLoader(file *gguf.File) *Loader {
	return &Loader{file: file, chunkBytes: model.WeightChunkSize, byName: make(map[string]*segment), open: openShardFile}
}

// Raw routes tensors into the store as the file stores them.
func (l *Loader) Raw(store *DeviceWeights, infos []gguf.TensorInfo) {
	for _, info := range infos {
		l.route(info, route{store: store.deviceTensorStore})
	}
}

// Mapped routes tensors into the store as the file stores them, in pinned host memory the card maps rather than on the
// card, as Strata keeps its token embedding ("token embedding Q8_0 in mapped host memory"): a table whose rows a step
// reads a few of at a time costs the card nothing, and leaves its memory to the expert cache.
func (l *Loader) Mapped(store *DeviceWeights, infos []gguf.TensorInfo) {
	for _, info := range infos {
		l.route(info, route{store: store.deviceTensorStore, mapped: true})
	}
}

// Converted routes tensors into the store dequantized and encoded to its
// storage type. One tensor may take several routes and is read once.
func (l *Loader) Converted(store *DeviceConvertedWeights, infos []gguf.TensorInfo) {
	for _, info := range infos {
		l.route(info, route{store: store.deviceTensorStore, encode: store.encode, bytesPerValue: store.bytesPerValue})
	}
}

// Experts routes routed-expert banks into the store's expert residency: the
// pass copies each expert, from the bytes it reads and hashes, to a card slot
// while limit allows and to pinned host memory the card maps otherwise, and
// the store serves the banks from the tables the pass publishes.
func (l *Loader) Experts(store *DeviceWeights, infos []gguf.TensorInfo, limit uint64) {
	if l.experts != nil {
		l.err = errors.New("expert banks are routed twice")
		return
	}
	l.experts = &expertRoute{store: store, infos: infos, limit: limit}
	for _, info := range infos {
		l.route(info, route{store: store.deviceTensorStore, expert: true})
	}
}

// RankExperts places on the card the experts the profile ranks first, each layer's banks together, where the pass
// would otherwise place them in index order.
func (l *Loader) RankExperts(profile ExpertProfile) {
	if l.experts == nil {
		l.err = errors.New("an expert profile ranks no routed expert banks")
		return
	}
	l.experts.ranking = &profile
}

func (l *Loader) route(info gguf.TensorInfo, destination route) {
	known := l.byName[info.Name]
	if known == nil {
		known = &segment{info: info}
		l.byName[info.Name] = known
		l.routed = append(l.routed, known)
	}
	if slices.ContainsFunc(known.routes, func(other route) bool { return other.store == destination.store }) {
		l.err = fmt.Errorf("%s tensor %q is routed twice", destination.store.kind, info.Name)
		return
	}
	known.routes = append(known.routes, destination)
}

// converts reports whether a route takes the tensor decoded.
func (s *segment) converts() bool {
	return slices.ContainsFunc(s.routes, func(r route) bool { return r.encode != nil })
}

// Load runs the pass. expect is the identity of each shard in file order, or
// empty to load without verifying; a shard that carries another identity
// fails the load with artifact.ErrContentMismatch.
func (l *Loader) Load(ctx context.Context, expect []artifact.ID) error {
	if l.err != nil {
		return l.err
	}
	shards := l.file.Shards()
	if len(expect) != 0 && len(expect) != len(shards) {
		return fmt.Errorf("model load: %d claimed identities for %d shards", len(expect), len(shards))
	}
	run := &loadRun{shards: shards, paths: l.file.SourcePaths(), open: l.open}
	var err error
	if run.segments, err = l.segments(shards); err != nil {
		return err
	}
	for _, id := range expect {
		hasher, err := artifact.NewHasher(id.Kind())
		if err != nil {
			return err
		}
		run.hashers = append(run.hashers, hasher)
	}
	err = run.allocate(ctx)
	if err == nil && l.experts != nil {
		err = run.prepareExperts(ctx, l.file, l.experts)
	}
	if err == nil {
		err = run.pipeline(ctx, l.chunkBytes)
	}
	if err == nil {
		err = run.verify(expect)
	}
	if err == nil {
		err = run.publish(ctx)
	}
	if err != nil {
		return errors.Join(err, run.release())
	}
	return nil
}

// segments lists each shard's routed tensors in file order. The directory
// the file was parsed from bounds every tensor, so a descriptor that is not
// its entry is refused.
func (l *Loader) segments(shards []gguf.Shard) ([][]*segment, error) {
	perShard := make([][]*segment, len(shards))
	for _, routed := range l.routed {
		info := routed.info
		if listed, found := l.file.Tensor(info.Name); !found || listed != info {
			return nil, fmt.Errorf("tensor %q does not match the GGUF directory", info.Name)
		}
		if len(routed.routes) > 1 && slices.ContainsFunc(routed.routes, func(r route) bool { return r.expert }) {
			return nil, fmt.Errorf("expert bank %q takes another route", info.Name)
		}
		routed.shard = int(info.Shard)
		routed.offset = shards[routed.shard].DataOffset + info.Offset
		routed.length = info.Size
		routed.pointers, routed.hosts = make([]driver.DevicePtr, len(routed.routes)), make([][]byte, len(routed.routes))
		perShard[routed.shard] = append(perShard[routed.shard], routed)
	}
	for _, routed := range perShard {
		slices.SortFunc(routed, func(left, right *segment) int { return cmp.Compare(left.offset, right.offset) })
	}
	return perShard, nil
}

// heldTensor is an upload no store has adopted yet.
type heldTensor struct {
	store *deviceTensorStore
	name  string
	value DeviceTensor
	// host is a mapped tensor's pinned host bytes.
	host []byte
	// pooled says the tensor lies in its store's one allocation for the load (heldBlock), freed with it.
	pooled bool
}

// free frees the upload: a mapped tensor's host bytes, another's card allocation; a pooled one's block frees it.
func (h heldTensor) free(ctx context.Context) error {
	switch {
	case h.pooled:
		return nil
	case h.host != nil:
		return h.store.mem.(hostMappedMemory).freeHosted(ctx, [][]byte{h.host})
	}
	return h.store.mem.free(ctx, []driver.DevicePtr{h.value.Pointer})
}

// heldBlock is the one card allocation a load makes for a store's tensors, no store has adopted yet.
type heldBlock struct {
	store   *deviceTensorStore
	pointer driver.DevicePtr
}

// residentAlignment is where each tensor of a store's one allocation begins, the alignment a card allocation itself
// gives, so a kernel reads a tensor as it read one allocated alone.
const residentAlignment = 256

type loadRun struct {
	shards   []gguf.Shard
	paths    []string
	open     func(path string) (shardFile, uint64, error)
	segments [][]*segment
	hashers  []*artifact.Hasher
	held     []heldTensor
	pools    []heldBlock
	// experts is the residency the pass fills, owned by expertStore until it publishes.
	experts     *expertResidency
	expertStore *DeviceWeights
}

// allocate makes every upload's device memory before the pass reads a byte,
// so an expert residency measures the card against what the rest will hold.
// A store's card tensors share one allocation, each at an aligned offset: the
// card gives memory in pages of mebibytes, so a tensor allocated alone loses up
// to a page to rounding.
func (r *loadRun) allocate(ctx context.Context) error {
	type pending struct {
		piece  *segment
		index  int
		value  DeviceTensor
		offset uint64
	}
	var order []*deviceTensorStore
	totals, placed := map[*deviceTensorStore]uint64{}, map[*deviceTensorStore][]pending{}
	for _, routed := range r.segments {
		for _, piece := range routed {
			info := piece.info
			for index, destination := range piece.routes {
				if destination.expert {
					continue
				}
				value := DeviceTensor{Info: info}
				size := info.Size
				if destination.encode != nil {
					// A conversion decodes whole storage blocks as they arrive (convert): a type that keeps more
					// for each row than its blocks cannot be decoded so.
					if traits, known := info.Type.Traits(); !known || traits.TypeSize == 0 || traits.BlockSize == 0 || info.Type.AuxiliaryRowBytes() != 0 {
						return fmt.Errorf("%s tensor %q: %s storage cannot be converted block by block", destination.store.kind, info.Name, info.Type)
					}
					shape, err := tensor.NewShape(info.Extents()...)
					if err != nil {
						return fmt.Errorf("%s tensor %q shape: %w", destination.store.kind, info.Name, err)
					}
					elements, err := shape.Elements()
					bytes, fits := checked.Bytes(elements, destination.bytesPerValue)
					if err != nil || !fits {
						return fmt.Errorf("%s tensor %q size overflows", destination.store.kind, info.Name)
					}
					value.Shape, value.Size, size = shape, bytes, bytes
				}
				if destination.mapped {
					mapper, ok := destination.store.mem.(hostMappedMemory)
					if !ok || destination.encode != nil {
						return fmt.Errorf("%s tensor %q cannot be mapped from host memory", destination.store.kind, info.Name)
					}
					host, pointer, err := mapper.hostAlloc(ctx, size)
					if err != nil {
						return fmt.Errorf("allocate %s tensor %q in mapped host memory: %w", destination.store.kind, info.Name, err)
					}
					value.Pointer, piece.pointers[index], piece.hosts[index] = pointer, pointer, host
					r.held = append(r.held, heldTensor{store: destination.store, name: info.Name, value: value, host: host})
					continue
				}
				store := destination.store
				aligned, fits := checked.Align(size, residentAlignment)
				if !fits {
					return fmt.Errorf("%s tensor %q size overflows", store.kind, info.Name)
				}
				if _, seen := totals[store]; !seen {
					order = append(order, store)
				}
				placed[store] = append(placed[store], pending{piece, index, value, totals[store]})
				totals[store] += aligned
			}
		}
	}
	for _, store := range order {
		block, err := store.mem.alloc(ctx, totals[store])
		if err != nil {
			return fmt.Errorf("allocate %s tensors: %w", store.kind, err)
		}
		r.pools = append(r.pools, heldBlock{store, block})
		for _, tensor := range placed[store] {
			pointer := block + driver.DevicePtr(tensor.offset)
			tensor.value.Pointer, tensor.piece.pointers[tensor.index] = pointer, pointer
			r.held = append(r.held, heldTensor{store: store, name: tensor.piece.info.Name, value: tensor.value, pooled: true})
		}
	}
	return nil
}

// prepareExperts allocates the residency the pass fills, on the store's
// worker, and names each routed bank's place in it.
func (r *loadRun) prepareExperts(ctx context.Context, file *gguf.File, experts *expertRoute) error {
	r.expertStore = experts.store
	return experts.store.onDevice(ctx, func(state *device.State, mem expertMemory) error {
		if experts.store.experts != nil {
			return errors.New("expert residency is already configured")
		}
		limit := experts.limit
		if limit == 0 {
			free, err := mem.available(ctx)
			if err != nil {
				return err
			}
			limit = free - min(free, expertFillHeadroomBytes)
		}
		residency, err := newExpertResidency(ctx, file, experts.infos, limit, mem, experts.ranking)
		if err != nil {
			return err
		}
		residency.state, residency.limit, r.experts = state, cmp.Or(experts.limit, math.MaxUint64), residency
		for _, routed := range r.segments {
			for _, piece := range routed {
				piece.bank = residency.banks[piece.info.Name]
			}
		}
		return nil
	})
}

// block is one read of a shard: length bytes from start into buffer, of
// which [from, to) belong to the pass.
type block struct {
	start, length, from, to uint64
	buffer                  []byte
	reader                  int
}

// bytes are the block's bytes that belong to the pass.
func (b block) bytes() []byte { return b.buffer[b.from-b.start : b.to-b.start] }

// pipeline runs every shard's pass concurrently. The first stage to fail
// stops the others and names the error; a caller's cancellation returns the
// caller's own error.
func (r *loadRun) pipeline(parent context.Context, blockBytes uint64) error {
	ctx, cancel := context.WithCancelCause(parent)
	defer cancel(nil)
	var passes sync.WaitGroup
	for shard := range r.shards {
		passes.Go(func() {
			if err := r.pass(ctx, shard, blockBytes); err != nil {
				cancel(err)
			}
		})
	}
	passes.Wait()
	return context.Cause(ctx)
}

// pass reads one shard in blocks, loadReaders at a time, hashes the blocks
// in file order and hands each routed tensor's bytes in them to its routes.
// It reads the whole shard when it hashes, and only the routed tensors
// otherwise.
func (r *loadRun) pass(parent context.Context, shard int, blockBytes uint64) error {
	routed := r.segments[shard]
	hashing := len(r.hashers) != 0
	if !hashing && len(routed) == 0 {
		return nil
	}
	files, align, err := r.openShard(shard)
	if err != nil {
		return err
	}
	blocks, largest, err := r.blocks(shard, blockBytes, align)
	if err != nil {
		return errors.Join(err, closeShard(files))
	}
	ctx, cancel := context.WithCancelCause(parent)
	defer cancel(nil)
	var stages sync.WaitGroup
	filled := make([]chan block, min(len(files), len(blocks)))
	free := make([]chan []byte, len(filled))
	for reader := range filled {
		filled[reader], free[reader] = make(chan block, loadReaderBuffers), make(chan []byte, loadReaderBuffers)
		for range loadReaderBuffers {
			free[reader] <- alignedBuffer(largest, align)
		}
		stages.Go(func() {
			if err := r.read(ctx, shard, files[reader], blocks, reader, len(filled), free[reader], filled[reader]); err != nil {
				cancel(err)
			}
		})
	}
	ordered := make(chan block, loadReaderBuffers)
	stages.Go(func() {
		defer close(ordered)
		r.order(ctx, shard, len(blocks), filled, ordered)
	})
	// A conversion decodes at most a block's bytes of F32 at once.
	cursor, scratch := 0, conversion{limit: blockBytes / binaryschema.Uint32Bytes}
	for next := range ordered {
		if err := r.dispatch(ctx, routed, &cursor, next, &scratch); err != nil {
			cancel(err)
			break
		}
		free[next.reader] <- next.buffer
	}
	stages.Wait()
	return errors.Join(context.Cause(ctx), closeShard(files))
}

// openShard opens a shard once for each reader: by its path, so that each
// read has its own handle, or through the source a file parsed from a reader
// was given. align is the boundary every read keeps.
func (r *loadRun) openShard(shard int) ([]shardFile, uint64, error) {
	files := make([]shardFile, 0, loadReaders)
	align := uint64(1)
	for range loadReaders {
		if len(r.paths) == 0 {
			files = append(files, readerAtFile{source: r.shards[shard].Source})
			continue
		}
		file, fileAlign, err := r.open(r.paths[shard])
		if err != nil {
			return nil, 0, errors.Join(err, closeShard(files))
		}
		files, align = append(files, file), max(align, fileAlign)
	}
	return files, align, nil
}

func closeShard(files []shardFile) error {
	var errs []error
	for _, file := range files {
		errs = append(errs, file.close())
	}
	return errors.Join(errs...)
}

// byteRange is the bytes from start up to end of a shard.
type byteRange struct{ start, end uint64 }

// blocks cuts the ranges of the shard the pass reads into aligned reads of
// at most blockBytes: the whole shard when it hashes, else each routed
// tensor. It returns the longest read.
func (r *loadRun) blocks(shard int, blockBytes, align uint64) ([]block, uint64, error) {
	extents := []byteRange{{0, r.shards[shard].Size}}
	if len(r.hashers) == 0 {
		extents = nil
		for _, piece := range r.segments[shard] {
			extents = append(extents, byteRange{piece.offset, piece.offset + piece.length})
		}
	}
	step, ok := checked.RoundUpMultiple(blockBytes, align)
	var blocks []block
	var largest uint64
	for _, extent := range extents {
		end, fits := checked.RoundUpMultiple(extent.end, align)
		if !ok || !fits {
			return nil, 0, errors.New("model load: shard read range overflows")
		}
		for at := extent.start - extent.start%align; at < end; at += step {
			length := min(step, end-at)
			blocks = append(blocks, block{start: at, length: length, from: max(at, extent.start), to: min(at+length, extent.end)})
			largest = max(largest, length)
		}
	}
	return blocks, largest, nil
}

// read fills every count-th block from first, in order, and passes each on.
// It returns nil when the pass was cancelled, which its caller reports.
func (r *loadRun) read(ctx context.Context, shard int, file shardFile, blocks []block, first, count int, free <-chan []byte, filled chan<- block) error {
	for index := first; index < len(blocks); index += count {
		next := blocks[index]
		select {
		case next.buffer = <-free:
		case <-ctx.Done():
			return nil
		}
		n, err := file.readAt(next.buffer[:next.length], next.start)
		if err == nil && uint64(n) < next.to-next.start {
			err = io.ErrUnexpectedEOF
		}
		if err != nil {
			return fmt.Errorf("read model file %d at %d: %w", shard, next.start, err)
		}
		next.reader = first
		select {
		case filled <- next:
		case <-ctx.Done():
			return nil
		}
	}
	return nil
}

// order passes the blocks on in file order, each through its shard's hasher
// first.
func (r *loadRun) order(ctx context.Context, shard, count int, filled []chan block, out chan<- block) {
	for index := range count {
		var next block
		select {
		case next = <-filled[index%len(filled)]:
		case <-ctx.Done():
			return
		}
		if len(r.hashers) != 0 {
			_, _ = r.hashers[shard].Write(next.bytes())
		}
		select {
		case out <- next:
		case <-ctx.Done():
			return
		}
	}
}

// dispatch hands the bytes of the routed tensors a block holds to their
// routes; cursor is the first tensor of the shard not yet complete.
func (r *loadRun) dispatch(ctx context.Context, routed []*segment, cursor *int, next block, scratch *conversion) error {
	for ; *cursor < len(routed); *cursor++ {
		piece := routed[*cursor]
		end := piece.offset + piece.length
		if piece.offset >= next.to {
			return nil
		}
		if from, to := max(piece.offset, next.from), min(end, next.to); from < to {
			if err := r.upload(ctx, piece, from-piece.offset, next.buffer[from-next.start:to-next.start], scratch); err != nil {
				return err
			}
		}
		if end > next.to {
			return nil
		}
	}
	return nil
}

// upload sends bytes of a routed tensor, offset bytes into it, to its raw
// routes or its expert slots, and converts them for its other routes.
func (r *loadRun) upload(ctx context.Context, piece *segment, offset uint64, data []byte, scratch *conversion) error {
	info := piece.info
	if piece.bank != nil {
		return r.experts.place(ctx, r.expertStore.onDevice, piece.bank, offset, data)
	}
	for index, destination := range piece.routes {
		if destination.encode != nil {
			continue
		}
		if host := piece.hosts[index]; host != nil {
			copy(host[offset:], data)
			continue
		}
		if err := destination.store.mem.write(ctx, piece.pointers[index]+driver.DevicePtr(offset), data); err != nil {
			return fmt.Errorf("upload tensor %q at %d: %w", info.Name, offset, err)
		}
	}
	if !piece.converts() {
		return nil
	}
	return r.convert(ctx, piece, offset, data, scratch)
}

// conversion is a pass's own memory for converting routes, reused tensor to
// tensor: the values of up to limit elements, decoded once, and the encoding
// of them a route copies (convertedTensorEncoder), one route at a time.
type conversion struct {
	limit   uint64
	values  []float32
	encoded []byte
}

// convert decodes a tensor's bytes, offset bytes into it, as they arrive: the
// whole storage blocks among them, no more of them at once than the pass's
// conversion holds, each decoded once and uploaded through every converting
// route at its place. A block the bytes end within waits in the tensor's
// carry for the bytes that complete it.
func (r *loadRun) convert(ctx context.Context, piece *segment, offset uint64, data []byte, scratch *conversion) error {
	info := piece.info
	traits, _ := info.Type.Traits()
	// Every byte before the carry is in a block already converted.
	element := (offset - uint64(len(piece.carry))) / traits.TypeSize * traits.BlockSize
	if len(piece.carry) != 0 {
		taken := min(traits.TypeSize-uint64(len(piece.carry)), uint64(len(data)))
		piece.carry, data = append(piece.carry, data[:taken]...), data[taken:]
		if uint64(len(piece.carry)) < traits.TypeSize {
			return nil
		}
		if err := r.convertBlocks(ctx, piece, traits, element, piece.carry, scratch); err != nil {
			return err
		}
		element, piece.carry = element+traits.BlockSize, nil
	}
	whole := uint64(len(data)) / traits.TypeSize * traits.TypeSize
	step := max(scratch.limit/traits.BlockSize, 1) * traits.TypeSize
	for at := uint64(0); at < whole; at += step {
		blocks := data[at:min(at+step, whole)]
		if err := r.convertBlocks(ctx, piece, traits, element, blocks, scratch); err != nil {
			return err
		}
		element += uint64(len(blocks)) / traits.TypeSize * traits.BlockSize
	}
	if rest := data[whole:]; len(rest) != 0 {
		piece.carry = append(make([]byte, 0, traits.TypeSize), rest...)
	}
	return nil
}

// convertBlocks decodes whole storage blocks, the tensor's from element on,
// into the pass's values and writes their encoding through each converting
// route.
func (r *loadRun) convertBlocks(ctx context.Context, piece *segment, traits dtype.Traits, element uint64, blocks []byte, scratch *conversion) error {
	info := piece.info
	count := uint64(len(blocks)) / traits.TypeSize * traits.BlockSize
	if uint64(cap(scratch.values)) < count {
		scratch.values = make([]float32, count)
	}
	values := scratch.values[:count]
	if err := quant.DequantizeInto(info.Type, blocks, values); err != nil {
		return fmt.Errorf("dequantize tensor %q at element %d: %w", info.Name, element, err)
	}
	for index, destination := range piece.routes {
		if destination.encode == nil {
			continue
		}
		store := destination.store
		encoded := destination.encode(&scratch.encoded, values)
		if err := store.mem.write(ctx, piece.pointers[index]+driver.DevicePtr(element*destination.bytesPerValue), encoded); err != nil {
			return fmt.Errorf("upload %s tensor %q at element %d: %w", store.kind, info.Name, element, err)
		}
	}
	return nil
}

// verify compares what each shard hashed to with the identity it was claimed under.
func (r *loadRun) verify(expect []artifact.ID) error {
	for index, hasher := range r.hashers {
		id, count := hasher.ID()
		if id != expect[index] || count != r.shards[index].Size {
			return fmt.Errorf("%w: shard %d is %s over %d bytes, claimed %s", artifact.ErrContentMismatch, index, id, count, expect[index])
		}
	}
	return nil
}

// publish hands the uploads to their stores and the expert residency to its
// store together, its tables written first: all of them, or none.
func (r *loadRun) publish(ctx context.Context) error {
	if r.experts != nil {
		if err := r.expertStore.onDevice(ctx, func(*device.State, expertMemory) error { return r.experts.publish(ctx) }); err != nil {
			return err
		}
	}
	var stores []*deviceTensorStore
	lock := func(store *deviceTensorStore) {
		if !slices.Contains(stores, store) {
			stores = append(stores, store)
			store.mu.Lock()
		}
	}
	defer func() {
		for _, store := range stores {
			store.mu.Unlock()
		}
	}()
	for _, upload := range r.held {
		lock(upload.store)
	}
	if r.experts != nil {
		lock(r.expertStore.deviceTensorStore)
	}
	for _, store := range stores {
		if store.closed {
			return fmt.Errorf("%s weights are closed", store.kind)
		}
	}
	for _, upload := range r.held {
		if _, exists := upload.store.tensors[upload.name]; exists {
			return fmt.Errorf("%s tensor %q is already loaded", upload.store.kind, upload.name)
		}
	}
	for _, pool := range r.pools {
		pool.store.blocks = append(pool.store.blocks, pool.pointer)
	}
	r.pools = nil
	for _, upload := range r.held {
		upload.store.tensors[upload.name] = upload.value
		if upload.pooled {
			if upload.store.pooled == nil {
				upload.store.pooled = make(map[string]bool)
			}
			upload.store.pooled[upload.name] = true
		}
		if upload.host != nil {
			if upload.store.hosted == nil {
				upload.store.hosted = make(map[string][]byte)
			}
			upload.store.hosted[upload.name] = upload.host
		}
	}
	r.held = nil
	if r.experts != nil {
		r.expertStore.experts, r.experts = r.experts, nil
	}
	return nil
}

// release frees every upload no store adopted, and the residency its store
// did not adopt.
func (r *loadRun) release() error {
	var errs []error
	for _, upload := range r.held {
		errs = append(errs, upload.free(context.Background()))
	}
	for _, pool := range r.pools {
		errs = append(errs, pool.store.mem.free(context.Background(), []driver.DevicePtr{pool.pointer}))
	}
	r.held, r.pools = nil, nil
	if residency := r.experts; residency != nil {
		r.experts = nil
		errs = append(errs, r.expertStore.onDevice(context.Background(), func(*device.State, expertMemory) error { return residency.close() }))
	}
	return errors.Join(errs...)
}
