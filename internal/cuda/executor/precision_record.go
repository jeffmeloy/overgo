package executor

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"slices"
	"strings"
	"sync"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// precisionDigestDomain separates the digest of a recorded pass's arithmetic (RecordPrecision) from any other SHA-256
// over the same bytes.
const precisionDigestDomain = "overgo/executor/precision/v1"

// PrecisionKey is how one node computes where a precision choice decides it (precisionKey): its operation, the type it
// writes and the types it reads, for a product the compute it multiplies at, and Name, the key's text, which the digest
// of a recording reads.
type PrecisionKey struct {
	Op      tensor.Op
	Output  dtype.Type
	Inputs  []dtype.Type
	Compute tensor.MulMatCompute
	Name    string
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

// RecordPrecision starts keeping every graph the executor runs, and stop ends the recording and answers how they
// computed: the precision key of each of their nodes whose arithmetic a precision choice decides (precisionKey), each
// once whatever its shape or how often it ran, and their digest. A pass that runs the same arithmetic over a longer
// prompt, or replays a captured graph, answers the same digest; one whose product, attention or cache fell to other
// types or another compute answers another. One recording runs at a time: a start replaces the recording before it,
// whose stop then answers what it kept until then.
func (e *Executor) RecordPrecision() (stop func() ExecutedPrecision) {
	record := &precisionRecord{graphs: make(map[*CompiledGraph]struct{})}
	e.precision.Store(record)
	return func() ExecutedPrecision {
		e.precision.CompareAndSwap(record, nil)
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
	case tensor.MoEAttributes:
		key.Compute, decided = attributes.Compute, true
		fmt.Fprintf(&name, " tensor-cores=%t", attributes.TensorCores)
	case tensor.AttentionAttributes:
		decided = true
		fmt.Fprintf(&name, " native=%t naive-f32=%t panel-f32=%t tensor-cores=%t eight-bit=%t registers=%t int8=%t",
			attributes.NativeMath, attributes.NaiveF32, attributes.MemoryEfficientF32, attributes.TensorCores,
			attributes.EightBit, attributes.ScoresInRegisters, attributes.Int8)
	case tensor.CellAttentionAttributes:
		decided = true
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
