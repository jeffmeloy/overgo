package drama3

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/modeldevice"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// What the tower's file does not state (mtmd's drama3-gen.cpp at llama.cpp b13584).
const (
	towerRotary    = 64 // of each head's dimensions, the first
	towerRopeBase  = 1e7
	towerNormGuard = 1e-6
	towerRows      = 4096 // the most rows a take's tower reads, its prompt's among them
	towerRoot      = "a.gen.code."
)

// towerMatrices and towerNorms are a tower layer's tensors, by the last part of their names.
var (
	towerMatrices = [...]string{"eh_proj", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_out", "ffn_gate", "ffn_up", "ffn_down"}
	towerNorms    = [...]string{"enorm", "hnorm", "ln1", "attn_q_norm", "attn_k_norm", "ln2", "out_norm"}
)

// Row is one position of the text model: its hidden row, the frame it was given and the frame that follows it, each
// nil for text.
type Row struct {
	Hidden       []float32
	Given, Codes []int32
}

// Tower draws a frame's nine other codes from the text model's row and the frame's main code. Its layers follow one
// another over the row, each given an embedding of the code before it: the first ones share the main code, and each of
// the last nine draws its codebook's. It runs on the card, over keys and values it keeps for one take at a time.
type Tower struct {
	file           *gguf.File
	worker         *device.Worker
	runtime        *executor.Executor
	weights        *modeldevice.DeviceWeights
	layers, shared int
	width, head    uint64
	// codes are each layer's code embeddings, books those of the ten codebooks after one another, bookSize each, and
	// mains the text model's rows of the main codes.
	codes        []gguf.TensorInfo
	books, mains gguf.TensorInfo
	bookSize     uint32
	// history holds every layer's keys and values, of which rows are the take's.
	heads    modeldevice.DeviceTensor
	history  *executor.DeviceBuffer
	cells    []executor.DeviceValue
	rows     uint32
	drawing  map[int]*stretch
	infos    map[string]gguf.TensorInfo
	keyWidth uint64
}

// OpenTower reads the tower of Drama 3's mmproj file onto the card. The file stays open for the tower's code rows.
func OpenTower(ctx context.Context, file *gguf.File) (_ *Tower, err error) {
	t := &Tower{file: file, drawing: map[int]*stretch{}, infos: map[string]gguf.TensorInfo{}}
	defer func() {
		if err != nil {
			err = errors.Join(err, t.Close())
		}
	}()
	var missing error
	info := func(name string) gguf.TensorInfo {
		value, found := file.Tensor(towerRoot + name)
		if !found {
			missing = errors.Join(missing, fmt.Errorf("drama3: the file has no %s", towerRoot+name))
		}
		return value
	}
	var raw []gguf.TensorInfo
	card := func(name string) gguf.TensorInfo {
		t.infos[name] = info(name)
		raw = append(raw, t.infos[name])
		return t.infos[name]
	}
	heads := card("head.weight")
	for {
		if _, more := file.Tensor(fmt.Sprintf("%sblk.%d.embd.weight", towerRoot, t.layers)); !more {
			break
		}
		name := fmt.Sprintf("blk.%d.", t.layers)
		t.codes = append(t.codes, info(name+"embd.weight"))
		for _, part := range towerMatrices {
			card(name + part + ".weight")
		}
		for _, part := range towerNorms {
			card(name + part + ".weight")
		}
		t.layers++
	}
	t.books, t.mains = info("embd.weight"), info("out_embd.weight")
	if missing != nil {
		return nil, missing
	}
	t.width, t.bookSize, t.shared = heads.Shape[0], uint32(heads.Shape[1]), t.layers-int(heads.Shape[2])
	if heads.Shape[2] != codebooks-1 || t.shared < 0 {
		return nil, fmt.Errorf("drama3: a tower of %d layers with %d heads", t.layers, heads.Shape[2])
	}
	t.head, t.keyWidth = t.infos["blk.0.attn_q_norm.weight"].Shape[0], t.infos["blk.0.attn_k.weight"].Shape[1]
	if t.worker, err = device.New(0); err != nil {
		return nil, err
	}
	if t.runtime, err = executor.NewWithWorker(t.worker); err != nil {
		return nil, err
	}
	if t.weights, err = modeldevice.NewDeviceWeights(t.worker); err != nil {
		return nil, err
	}
	loader := modeldevice.NewLoader(file)
	loader.Raw(t.weights, raw)
	if err = loader.Load(ctx, nil); err != nil {
		return nil, err
	}
	t.heads, _ = t.weights.Lookup(towerRoot + "head.weight")
	shape := tensor.MustShape(t.head, t.keyWidth/t.head, towerRows)
	bytes, err := shape.Bytes(dtype.F32)
	if err != nil {
		return nil, err
	}
	if t.history, err = t.runtime.AllocateDeviceBuffer(ctx, bytes*uint64(t.layers)*tensor.PairedExtent); err != nil {
		return nil, err
	}
	whole, err := t.history.Value(tensor.MustShape(t.keyWidth, towerRows, uint64(t.layers)*tensor.PairedExtent))
	for index := range t.layers * tensor.PairedExtent {
		t.cells = append(t.cells, executor.DeviceValue{Pointer: whole.Pointer + driver.DevicePtr(uint64(index)*bytes), Shape: shape, CapacityBytes: bytes})
	}
	return t, err
}

// Close gives back the card's memory.
func (t *Tower) Close() error {
	var errs []error
	if t.history != nil {
		errs = append(errs, t.history.Release())
	}
	if t.weights != nil {
		errs = append(errs, t.weights.Close())
	}
	if t.runtime != nil {
		errs = append(errs, t.runtime.Close())
	}
	if t.worker != nil {
		errs = append(errs, t.worker.Close())
	}
	return errors.Join(errs...)
}

// stretch is a run of the tower's layers over some rows, compiled once: what it is fed, what it gives and the
// attributes that follow the take's position.
type stretch struct {
	graph          *executor.IndexedGraph
	input          *tensor.Tensor
	codes          []*tensor.Tensor
	output, logits *tensor.Tensor
	feeds          map[*tensor.Tensor]reference.Value
	targets        *executor.RetainedTargets
	attributes     *executor.RuntimeAttributes
	positions      []uint32
	attention      *tensor.AttentionAttributes
	write          *tensor.CacheAppendAttributes
}

// compile builds the layers from through to-1 over rows rows. The last one's head draws where draws is set; otherwise
// the layers only write their keys and values.
func (t *Tower) compile(from, to int, rows uint64, draws bool) (*stretch, error) {
	b := tensor.NewBuilder()
	b.SetCacheAppendPlan(tensor.CacheAppendPlan{SourceCapacityTokens: towerRows, CapacityTokens: towerRows})
	s := &stretch{feeds: map[*tensor.Tensor]reference.Value{}, positions: make([]uint32, rows)}
	var pointers tensor.InputBindings[driver.DevicePtr]
	var bindErr error
	held := func(info gguf.TensorInfo) *tensor.Tensor {
		node, pointer, err := t.weights.Input(b, info.Name)
		bindErr = errors.Join(bindErr, err)
		pointers.Add(node, pointer)
		return node
	}
	past := func(index int) *tensor.Tensor {
		node := b.Input(fmt.Sprintf("tower.cells.%d", index), dtype.F32, t.cells[index].Shape)
		pointers.Add(node, t.cells[index].Pointer)
		return node
	}
	shape := tensor.MustShape(t.width, rows)
	s.input = b.Input("tower.hidden", dtype.F32, shape)
	var written, turned, attended []*tensor.Tensor
	x := s.input
	for layer := from; layer < to; layer++ {
		weight := func(part string) *tensor.Tensor { return held(t.infos[fmt.Sprintf("blk.%d.%s.weight", layer, part)]) }
		normed := func(value *tensor.Tensor, part string) *tensor.Tensor {
			return b.WeightedRMSNorm(value, weight(part), towerNormGuard)
		}
		code := b.Input(fmt.Sprintf("tower.code.%d", layer), dtype.F32, shape)
		s.codes = append(s.codes, code)
		mixed := b.MulMat(weight("eh_proj"), b.Concat(normed(code, "enorm"), normed(x, "hnorm"), 0))
		h := normed(mixed, "ln1")
		split := func(part string, width uint64) *tensor.Tensor {
			return b.Reshape(b.MulMat(weight(part), h), t.head, width/t.head, rows)
		}
		rotated := func(value *tensor.Tensor) *tensor.Tensor {
			node := b.RoPEWithOptions(value, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: s.positions,
				RotaryDimensions: towerRotary, FrequencyBase: towerRopeBase, FrequencyScale: 1})
			turned = append(turned, node)
			return node
		}
		queryWidth := t.infos[fmt.Sprintf("blk.%d.attn_q.weight", layer)].Shape[1]
		query := rotated(normed(split("attn_q", queryWidth), "attn_q_norm"))
		keys := b.AppendCache(past(layer*tensor.PairedExtent), rotated(normed(split("attn_k", t.keyWidth), "attn_k_norm")), 2)
		values := b.AppendCache(past(layer*tensor.PairedExtent+1), split("attn_v", t.keyWidth), 2)
		attention := b.AttentionWithOptions(query, keys, values, tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(float64(t.head))), Causal: true})
		written, attended = append(written, keys, values), append(attended, attention)
		gated := b.Multiply(b.Reshape(attention, queryWidth, rows), b.Sigmoid(b.MulMat(weight("attn_gate"), h)))
		x = b.Add(mixed, b.MulMat(weight("attn_out"), gated))
		h = normed(x, "ln2")
		x = b.Add(x, b.MulMat(weight("ffn_down"), b.SwiGLU(b.MulMat(weight("ffn_gate"), h), b.MulMat(weight("ffn_up"), h))))
		x = normed(x, "out_norm")
	}
	s.output = x
	read := []*tensor.Tensor{x}
	if draws {
		// The heads lie one after another in one tensor.
		head, stored := t.infos["head.weight"], t.heads
		node := b.Input("tower.head", head.Type, tensor.MustShape(t.width, uint64(t.bookSize)))
		pointers.Add(node, stored.Pointer+driver.DevicePtr(uint64(to-1-t.shared)*head.Size/head.Shape[2]))
		s.logits = b.MulMat(node, x)
		read = append(read, s.logits)
	}
	if err := errors.Join(b.Err(), bindErr); err != nil {
		return nil, err
	}
	var err error
	if s.graph, err = executor.CompileIndexed(append(read, written...)...); err != nil {
		return nil, err
	}
	if draws {
		err = s.graph.Graph.ReadBack(read...)
	}
	if err = errors.Join(err, s.graph.Inputs.Bind(pointers)); err != nil {
		return nil, err
	}
	s.targets, s.attributes = s.graph.Graph.NewRetainedTargets(), s.graph.Graph.NewRuntimeAttributes()
	for index, node := range written {
		err = errors.Join(err, s.targets.Set(node, t.cells[from*tensor.PairedExtent+index]))
	}
	// Every layer reads and writes the same rows, so the layers' nodes share their attributes.
	rope, attention, write := turned[0].Attrs.(tensor.RoPEAttributes), attended[0].Attrs.(tensor.AttentionAttributes), written[0].Attrs.(tensor.CacheAppendAttributes)
	rope.Positions, s.attention, s.write = s.positions, &attention, &write
	set := func(nodes []*tensor.Tensor, value tensor.Attributes) {
		for _, node := range nodes {
			err = errors.Join(err, s.attributes.Set(node, value))
		}
	}
	set(turned, &rope)
	set(written, s.write)
	set(attended, s.attention)
	return s, err
}

// run gives the stretch its hidden rows and its layers' code rows, at the take's position, and answers what it reads
// back: its last layer's rows and its head's logits, none for a stretch that only writes.
func (t *Tower) run(ctx context.Context, s *stretch, hidden []float32, codes [][]float32) (rows, logits []float32, err error) {
	shape := s.input.Shape
	s.feeds[s.input] = reference.Value{Shape: shape, Data: hidden}
	for index, node := range s.codes {
		s.feeds[node] = reference.Value{Shape: shape, Data: codes[index]}
	}
	for index := range s.positions {
		s.positions[index] = t.rows + uint32(index)
	}
	s.write.Offset, s.attention.QueryStart, s.attention.KeyValueTokens = t.rows, t.rows, t.rows+uint32(len(s.positions))
	execute := t.runtime.ExecuteRetainedCompiled
	if s.logits == nil {
		execute = t.runtime.ExecuteRetainedCompiledOnce
	}
	given, err := execute(ctx, s.graph.Graph, s.feeds, s.graph.Inputs, s.targets, s.attributes)
	if err != nil || s.logits == nil {
		return nil, nil, errors.Join(err, given.Release())
	}
	x, err := given.CopyToHost(ctx, s.output)
	drawn, drawnErr := given.CopyToHost(ctx, s.logits)
	return x.Data, drawn.Data, errors.Join(err, drawnErr, given.Release())
}

// addCode adds a code's row of a table to sum, read from the file: 2 KB, and a frame needs 23 of them.
func (t *Tower) addCode(sum []float32, table gguf.TensorInfo, code uint32) error {
	bytes, err := table.Type.StorageBytes(t.width, t.width)
	if err != nil {
		return err
	}
	stored, row := make([]byte, bytes), make([]float32, t.width)
	if err := t.file.ReadTensorRange(table, uint64(code)*bytes, stored); err != nil {
		return err
	}
	if err := quant.DequantizeInto(table.Type, stored, row); err != nil {
		return err
	}
	hostmath.AddBias(sum, row)
	return nil
}

// embed gives a layer its rows: each row's code embedding at that layer, and at the first one the codes past the second
// of the frame the row was given. A row before text has no code, and its embedding is zero.
func (t *Tower) embed(layer int, rows []Row) ([]float32, error) {
	width := int(t.width)
	embedded := make([]float32, len(rows)*width)
	for at, row := range rows {
		sum := embedded[at*width:][:width]
		if row.Codes != nil {
			if err := t.addCode(sum, t.codes[layer], uint32(row.Codes[max(0, layer-t.shared)])); err != nil {
				return nil, err
			}
		}
		if layer != 0 || row.Given == nil {
			continue
		}
		for book := 2; book < codebooks; book++ {
			if err := t.addCode(sum, t.books, uint32(book)*t.bookSize+uint32(row.Given[book])); err != nil {
				return nil, err
			}
		}
	}
	return embedded, nil
}

// Begin forgets the take before.
func (t *Tower) Begin() { t.rows = 0 }

// Read gives the tower rows whose next frames are known: a prompt's, all but its last.
func (t *Tower) Read(ctx context.Context, rows []Row) error {
	if len(rows) == 0 {
		return nil
	}
	if uint64(t.rows)+uint64(len(rows)) > towerRows {
		return fmt.Errorf("drama3: the text and its speech take more than %d rows, 190 seconds; read it in parts", towerRows)
	}
	s, err := t.compile(0, t.layers, uint64(len(rows)), false)
	if err != nil {
		return err
	}
	var hidden []float32
	for _, row := range rows {
		hidden = append(hidden, row.Hidden...)
	}
	codes := make([][]float32, t.layers)
	for layer := range codes {
		if codes[layer], err = t.embed(layer, rows); err != nil {
			return err
		}
	}
	if _, _, err = t.run(ctx, s, hidden, codes); err == nil {
		t.rows += uint32(len(rows))
	}
	return err
}

// Draw makes the frame that follows the row, whose main code is main, and answers its codes: pick draws a codebook's
// from its logits.
func (t *Tower) Draw(ctx context.Context, row Row, main int32, pick func(logits []float32) (int, error)) ([]int32, error) {
	if t.rows == towerRows {
		return nil, fmt.Errorf("drama3: the text and its speech take more than %d rows, 190 seconds; read it in parts", towerRows)
	}
	row.Codes = append(make([]int32, 0, codebooks), main)
	hidden := row.Hidden
	for from := 0; from < t.layers; {
		to := max(from, t.shared) + 1
		s := t.drawing[from]
		if s == nil {
			var err error
			if s, err = t.compile(from, to, 1, true); err != nil {
				return nil, err
			}
			t.drawing[from] = s
		}
		codes := make([][]float32, 0, to-from)
		for layer := from; layer < to; layer++ {
			embedded, err := t.embed(layer, []Row{row})
			if err != nil {
				return nil, err
			}
			codes = append(codes, embedded)
		}
		var logits []float32
		var err error
		if hidden, logits, err = t.run(ctx, s, hidden, codes); err != nil {
			return nil, err
		}
		code, err := pick(logits)
		if err != nil {
			return nil, err
		}
		row.Codes = append(row.Codes, int32(code))
		from = to
	}
	t.rows++
	return row.Codes, nil
}

// Embedding is the row a frame gives the text model: its main code's and its second code's, of equal weight.
func (t *Tower) Embedding(frame []int32) ([]float32, error) {
	row := make([]float32, t.width)
	err := errors.Join(t.addCode(row, t.mains, uint32(frame[0])), t.addCode(row, t.books, t.bookSize+uint32(frame[1])))
	for index := range row {
		row[index] *= math.Sqrt2 / 2
	}
	return row, err
}
