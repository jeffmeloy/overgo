package executor

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// precisionDigestDomain separates the digest of a recorded pass's arithmetic (RecordPrecision) from any other SHA-256
// over the same bytes.
const precisionDigestDomain = "overgo/executor/precision/v1"

// PrecisionKey is how one node computes where a precision choice decides it (precisionKey): its operation, the type it
// writes and the types it reads, for a product the compute it multiplies at, for a cell attention whether a prompt
// chunk that starts the cells reads its own keys and values (tensor.CellAttentionAttributes.FreshPrompt), and Name, the
// key's text, which the digest of a recording reads.
type PrecisionKey struct {
	Op          tensor.Op
	Output      dtype.Type
	Inputs      []dtype.Type
	Compute     tensor.MulMatCompute
	FreshPrompt bool
	Name        string
}

// ExecutedPrecision is how the graphs a recording kept computed (RecordPrecision): each precision key once, in the order
// of their names, and the digest of the names.
type ExecutedPrecision struct {
	Keys   []PrecisionKey
	Digest string
}

// precisionRecord is what the executor keeps while a pass records how it computes (RecordPrecision): each graph it ran,
// once, read only when the recording stops, so the pass's runs pay a pointer's keeping and nothing more.
type precisionRecord struct {
	mu     sync.Mutex
	graphs map[*CompiledGraph]struct{}
}

// add keeps graph.
func (r *precisionRecord) add(graph *CompiledGraph) {
	r.mu.Lock()
	r.graphs[graph] = struct{}{}
	r.mu.Unlock()
}

// precisionRecords are the recordings running at once (RecordPrecision): a list a run reads with one load and adds its
// graph to each of, which a start or a stop replaces whole under mu.
type precisionRecords struct {
	mu      sync.Mutex
	running atomic.Pointer[[]*precisionRecord]
}

// add keeps graph in every running recording.
func (r *precisionRecords) add(graph *CompiledGraph) {
	if running := r.running.Load(); running != nil {
		for _, record := range *running {
			record.add(graph)
		}
	}
}

// start runs record beside the recordings running.
func (r *precisionRecords) start(record *precisionRecord) {
	r.mu.Lock()
	defer r.mu.Unlock()
	var running []*precisionRecord
	if current := r.running.Load(); current != nil {
		running = slices.Clone(*current)
	}
	running = append(running, record)
	r.running.Store(&running)
}

// stop ends record, leaving every other recording running; with none left, a run reads none.
func (r *precisionRecords) stop(record *precisionRecord) {
	r.mu.Lock()
	defer r.mu.Unlock()
	current := r.running.Load()
	if current == nil {
		return
	}
	running := slices.DeleteFunc(slices.Clone(*current), func(held *precisionRecord) bool { return held == record })
	if len(running) == 0 {
		r.running.Store(nil)
		return
	}
	r.running.Store(&running)
}

// RecordPrecision starts keeping every graph the executor runs, and stop ends the recording and answers how they
// computed: the precision key of each of their nodes whose arithmetic a precision choice decides (precisionKey), each
// once whatever its shape or how often it ran, and their digest. A pass that runs the same arithmetic over a longer
// prompt, or replays a captured graph, answers the same digest; one whose product, attention or cache fell to other
// types or another compute answers another. Recordings may overlap, each keeping every graph run while it lasts, so a
// pass records a part of itself apart inside its whole: a measured pass its decode (inference.MeasuredPass).
func (e *Executor) RecordPrecision() (stop func() ExecutedPrecision) {
	record := &precisionRecord{graphs: make(map[*CompiledGraph]struct{})}
	e.precision.start(record)
	return func() ExecutedPrecision {
		e.precision.stop(record)
		record.mu.Lock()
		defer record.mu.Unlock()
		var executed ExecutedPrecision
		for graph := range record.graphs {
			for _, node := range graph.order {
				if key, decided := precisionKey(node); decided {
					executed.Keys = append(executed.Keys, key)
				}
			}
		}
		slices.SortFunc(executed.Keys, func(left, right PrecisionKey) int { return cmp.Compare(left.Name, right.Name) })
		executed.Keys = slices.CompactFunc(executed.Keys, func(left, right PrecisionKey) bool { return left.Name == right.Name })
		sum := sha256.New()
		sum.Write([]byte(precisionDigestDomain))
		for _, key := range executed.Keys {
			sum.Write([]byte{'\n'})
			sum.Write([]byte(key.Name))
		}
		executed.Digest = hex.EncodeToString(sum.Sum(nil))
		return executed
	}
}

// precisionKey names how a node computes where a precision choice decides it: a node that declares its arithmetic (a
// product's compute, an expert bank's, an attention's tensor-core, 8-bit, native or exact F32 path, a cell
// attention's), a product, or one that reads or writes a value in fewer bits than F32 (a half-precision or quantized
// weight, int8 cells, a BF16 cache). Its key holds its operation, the types it writes and reads and the arithmetic its
// attributes declare, and not its shape, positions or window, which a longer prompt moves. Every other node computes in
// F32 as its inputs fix, and names nothing.
func precisionKey(node *tensor.Tensor) (PrecisionKey, bool) {
	// An input holds what the graph is given, a checkpoint's weights in their own types among them: the nodes that read
	// it name its type.
	if node.Op == tensor.OpInput {
		return PrecisionKey{}, false
	}
	key := PrecisionKey{Op: node.Op, Output: node.Type}
	var name strings.Builder
	fmt.Fprintf(&name, "%s %s", node.Op, node.Type)
	decided := node.Op == tensor.OpMulMat || reducedPrecision(node.Type)
	for _, input := range node.Inputs {
		if input != nil {
			key.Inputs = append(key.Inputs, input.Type)
			fmt.Fprintf(&name, " %s", input.Type)
			decided = decided || reducedPrecision(input.Type)
		}
	}
	switch attributes := node.Attrs.(type) {
	case tensor.MulMatAttributes:
		key.Compute, decided = attributes.Compute, true
		if attributes.StageQ8 {
			name.WriteString(" staged-q8")
		}
	case tensor.MoEAttributes:
		key.Compute, decided = attributes.Compute, true
		fmt.Fprintf(&name, " tensor-cores=%t", attributes.TensorCores)
	case tensor.AttentionAttributes:
		decided = true
		fmt.Fprintf(&name, " native=%t naive-f32=%t panel-f32=%t tensor-cores=%t eight-bit=%t registers=%t int8=%t",
			attributes.NativeMath, attributes.NaiveF32, attributes.MemoryEfficientF32, attributes.TensorCores,
			attributes.EightBit, attributes.ScoresInRegisters, attributes.Int8)
		if attributes.NonCausalFlash {
			name.WriteString(" non-causal-flash")
		}
	case tensor.CellAttentionAttributes:
		// A prompt chunk read over its own keys and values names it; one that reads the cells keeps the key it had.
		_, key.FreshPrompt = freshPromptOf(node)
		decided = true
		if key.FreshPrompt {
			name.WriteString(" fresh-prompt")
		}
	}
	if !decided {
		return PrecisionKey{}, false
	}
	if node.Op == tensor.OpMulMat || node.Op == tensor.OpMoE {
		fmt.Fprintf(&name, " compute=%d", key.Compute)
	}
	key.Name = name.String()
	return key, true
}

// reducedPrecision reports whether a value of type holds fewer bits of a real number than F32 does: a half-precision,
// eight-bit or quantized type, and not F32 itself or an index.
func reducedPrecision(value dtype.Type) bool {
	return value == dtype.BF16 || value == dtype.F16 || value == dtype.F8E4M3 || value == dtype.I8 || value == dtype.I8ConvRot ||
		value.IsQuantized()
}
