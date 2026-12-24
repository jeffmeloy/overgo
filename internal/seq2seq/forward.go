// Forward for the layered-attention seq2seq capability: bidirectional RoPE
// encoder, full-recompute teacher-forced decode, and the shared per-layer
// pieces the incremental session reuses. All math is per-row identical
// between the full and incremental paths, so both decode forms agree
// bit-for-bit (asserted by the parity tests).
package seq2seq

import (
	"fmt"

	"overgo/internal/hostmath"
	"overgo/internal/tensor/dtype"
)

// embedRows: dst[rows,d] = embed[token]*sqrt(d) — the reference's scaled
// word embedding.
func (m *Model) embedRows(dst []float32, tokens []int) error {
	d := m.Dims.DModel
	for i, token := range tokens {
		if token < 0 || token >= m.Dims.Vocab {
			return fmt.Errorf("seq2seq: token %d at position %d outside vocab %d", token, i, m.Dims.Vocab)
		}
		row, source := dst[i*d:(i+1)*d], m.embed[token*d:(token+1)*d]
		for j, value := range source {
			row[j] = dtype.BF16ToFloat32(value) * m.embedScale
		}
	}
	return nil
}

// projectQ: normed hidden -> per-head-normed, roped (posBase.. for self;
// rope skipped when roped=false for cross), score-scale-folded queries.
// Score scale folds into q because the hostmath cores run scale 1; with a
// power-of-two head dim the fold is bit-exact against scaling the scores.
func (m *Model) projectQ(dst, normed []float32, rows int, block *attnBlock, posBase int, roped bool) {
	m.projectQTrace(dst, nil, normed, rows, block, posBase, roped)
}

func (m *Model) projectQTrace(dst, raw, normed []float32, rows int, block *attnBlock, posBase int, roped bool) {
	heads, hd := m.Dims.Heads, m.Dims.HeadDim
	projected := dst
	if raw != nil {
		projected = raw
	}
	hostmath.LinearBF16(projected, normed, block.q, rows, m.Dims.DModel, heads*hd)
	hostmath.RMSNormInto(dst, projected, block.qNorm, rows*heads, hd, m.Dims.RMSEps)
	if roped {
		m.ropeRows(dst, rows, heads, posBase)
	}
	for i := range dst {
		dst[i] *= m.scoreScale
	}
}

// projectKV: normed source rows -> per-head-normed roped keys and raw values.
func (m *Model) projectKV(dstK, dstV, source []float32, rows int, block *attnBlock, posBase int, roped bool) {
	m.projectKVTrace(dstK, dstV, nil, source, rows, block, posBase, roped)
}

func (m *Model) projectKVTrace(dstK, dstV, rawK, source []float32, rows int, block *attnBlock, posBase int, roped bool) {
	kv, hd := m.Dims.KVHeads, m.Dims.HeadDim
	projectedK := dstK
	if rawK != nil {
		projectedK = rawK
	}
	hostmath.LinearBF16(projectedK, source, block.k, rows, m.Dims.DModel, kv*hd)
	hostmath.RMSNormInto(dstK, projectedK, block.kNorm, rows*kv, hd, m.Dims.RMSEps)
	if roped {
		m.ropeRows(dstK, rows, kv, posBase)
	}
	hostmath.LinearBF16(dstV, source, block.v, rows, m.Dims.DModel, kv*hd)
}

// ropeRows: rotate-half every head of rows whose absolute positions start
// at posBase.
func (m *Model) ropeRows(x []float32, rows, heads, posBase int) {
	hd := m.Dims.HeadDim
	for p := range rows {
		for h := range heads {
			hostmath.ApplyRotaryHalf(x[(p*heads+h)*hd:(p*heads+h+1)*hd], m.invFreq, posBase+p)
		}
	}
}

// gatedResidualOut: hidden += gate * (attn @ o_proj) per row. It returns the
// projection it added.
func (m *Model) gatedResidualOut(hidden, attn []float32, oProj []uint16, rows int, gate float32) []float32 {
	d := m.Dims.DModel
	projected := make([]float32, rows*d)
	hostmath.LinearBF16(projected, attn, oProj, rows, m.Dims.Heads*m.Dims.HeadDim, d)
	addGatedResidual(hidden, projected, gate)
	return projected
}

// openAttention norms hidden into normed and projects the block's queries
// from it, and its roped keys and values too when the block attends over its
// own rows. Cross attention passes no k: its keys come from the encoder
// memory. A trace keeps what the backward pass reads.
func (m *Model) openAttention(q, k, v, normed, hidden []float32, rows int, block *attnBlock, trace *attentionTrainingTrace) {
	own := k != nil
	hostmath.RMSNormInto(normed, hidden, block.inNorm, rows, m.Dims.DModel, m.Dims.RMSEps)
	var rawQ, rawK []float32
	if trace != nil {
		trace.input = append(trace.input[:0], hidden...)
		trace.normed = append(trace.normed[:0], normed...)
		trace.qRaw = make([]float32, len(q))
		rawQ = trace.qRaw
		if own {
			trace.kRaw = make([]float32, len(k))
			rawK = trace.kRaw
		}
	}
	m.projectQTrace(q, rawQ, normed, rows, block, 0, own)
	if own {
		m.projectKVTrace(k, v, rawK, normed, rows, block, 0, true)
	}
}

// closeAttention adds the block's gated projection of attn to hidden.
func (m *Model) closeAttention(hidden, attn, q, k, v []float32, rows int, block *attnBlock, trace *attentionTrainingTrace) {
	projected := m.gatedResidualOut(hidden, attn, block.o, rows, block.gate)
	if trace != nil {
		trace.attention = append(trace.attention[:0], attn...)
		trace.q = append(trace.q[:0], q...)
		trace.k = append(trace.k[:0], k...)
		trace.v = append(trace.v[:0], v...)
		trace.projected = projected
	}
}

func addGatedResidual(hidden, projected []float32, gate float32) {
	for i, value := range projected {
		hidden[i] += gate * value
	}
}

// Encode runs the bidirectional encoder over source token ids and returns
// the final-normed memory [len(src), d].
func (m *Model) Encode(src []int) ([]float32, error) {
	return m.encodeTrace(src, nil)
}

type encoderTrainingTrace struct {
	layers []attentionTrainingTrace
	hidden []float32
}

func (m *Model) encodeTrace(src []int, trace *encoderTrainingTrace) ([]float32, error) {
	if len(src) == 0 {
		return nil, fmt.Errorf("seq2seq: empty source")
	}
	if trace != nil {
		trace.layers = make([]attentionTrainingTrace, len(m.encoder))
	}
	dims := m.Dims
	rows, d := len(src), dims.DModel
	hidden := make([]float32, rows*d)
	if err := m.embedRows(hidden, src); err != nil {
		return nil, err
	}
	normed := make([]float32, rows*d)
	q := make([]float32, rows*dims.Heads*dims.HeadDim)
	k := make([]float32, rows*dims.KVHeads*dims.HeadDim)
	v := make([]float32, rows*dims.KVHeads*dims.HeadDim)
	attn := make([]float32, rows*dims.Heads*dims.HeadDim)
	for layer := range m.encoder {
		block := &m.encoder[layer]
		var layerTrace *attentionTrainingTrace
		if trace != nil {
			layerTrace = &trace.layers[layer]
		}
		m.openAttention(q, k, v, normed, hidden, rows, block, layerTrace)
		hostmath.MaskedBidirectionalAttention(attn, q, k, v, rows, rows, dims.Heads, dims.KVHeads, dims.HeadDim, nil)
		m.closeAttention(hidden, attn, q, k, v, rows, block, layerTrace)
	}
	if trace != nil {
		trace.hidden = append(trace.hidden[:0], hidden...)
	}
	hostmath.RMSNormInto(hidden, hidden, m.encFinalNorm, rows, d, dims.RMSEps)
	return hidden, nil
}

// crossMemory: per-decoder-layer static cross-attention K/V, projected once
// from the encoder memory (keys per-head normed; no RoPE on cross rows).
type crossMemory struct {
	k, v [][]float32
	rows int
}

// projectCrossMemory computes every cross layer's static K/V from memory.
// Shared by full and incremental decode so both read identical values.
func (m *Model) projectCrossMemory(memory []float32, memRows int) (*crossMemory, error) {
	return m.projectCrossMemoryTrace(memory, memRows, nil)
}

func (m *Model) projectCrossMemoryTrace(memory []float32, memRows int, trace *decoderTrainingTrace) (*crossMemory, error) {
	if memRows <= 0 || len(memory) != memRows*m.Dims.DModel {
		return nil, fmt.Errorf("seq2seq: memory %d values for %d rows of width %d", len(memory), memRows, m.Dims.DModel)
	}
	cross := &crossMemory{rows: memRows}
	width := memRows * m.Dims.KVHeads * m.Dims.HeadDim
	for layer := range m.decoderCross {
		block := &m.decoderCross[layer]
		k, v := make([]float32, width), make([]float32, width)
		if trace != nil {
			layerTrace := &trace.layers[layer].cross
			layerTrace.source = memory
			layerTrace.kRaw = make([]float32, width)
			m.projectKVTrace(k, v, layerTrace.kRaw, memory, memRows, block, 0, false)
		} else {
			m.projectKV(k, v, memory, memRows, block, 0, false)
		}
		cross.k = append(cross.k, k)
		cross.v = append(cross.v, v)
	}
	return cross, nil
}

// projectLogits: logits[vocab] = rmsnorm(hiddenRow) @ embed^T (tied head).
func (m *Model) projectLogits(logits, hiddenRow, normedScratch []float32) {
	d := m.Dims.DModel
	hostmath.RMSNormInto(normedScratch[:d], hiddenRow, m.decFinalNorm, 1, d, m.Dims.RMSEps)
	hostmath.LinearBF16(logits[:m.Dims.Vocab], normedScratch[:d], m.embed, 1, d, m.Dims.Vocab)
}

// DecodeFull teacher-forces tgt through the decoder in one full-sequence
// pass and returns logits [len(tgt), vocab] — the recompute reference the
// incremental session is checked against.
func (m *Model) DecodeFull(memory []float32, memRows int, tgt []int) ([]float32, error) {
	hidden, err := m.decodeHiddenFull(memory, memRows, tgt)
	if err != nil {
		return nil, err
	}
	rows, d := len(tgt), m.Dims.DModel
	logits := make([]float32, rows*m.Dims.Vocab)
	scratch := make([]float32, d)
	for row := range rows {
		m.projectLogits(logits[row*m.Dims.Vocab:(row+1)*m.Dims.Vocab], hidden[row*d:(row+1)*d], scratch)
	}
	return logits, nil
}

func (m *Model) decodeHiddenFull(memory []float32, memRows int, tgt []int) ([]float32, error) {
	return m.decodeHiddenFullTrace(memory, memRows, tgt, nil)
}

type attentionTrainingTrace struct {
	projected, attention  []float32
	input, normed, source []float32
	qRaw, kRaw, q, k, v   []float32
}

type decoderLayerTrainingTrace struct{ self, cross attentionTrainingTrace }

type decoderTrainingTrace struct{ layers []decoderLayerTrainingTrace }

func (m *Model) decodeHiddenFullTrace(memory []float32, memRows int, tgt []int, trace *decoderTrainingTrace) ([]float32, error) {
	if len(tgt) == 0 {
		return nil, fmt.Errorf("seq2seq: empty target")
	}
	if trace != nil {
		trace.layers = make([]decoderLayerTrainingTrace, len(m.decoderSelf))
	}
	cross, err := m.projectCrossMemoryTrace(memory, memRows, trace)
	if err != nil {
		return nil, err
	}
	dims := m.Dims
	rows, d := len(tgt), dims.DModel
	hidden := make([]float32, rows*d)
	if err := m.embedRows(hidden, tgt); err != nil {
		return nil, err
	}
	normed := make([]float32, rows*d)
	q := make([]float32, rows*dims.Heads*dims.HeadDim)
	k := make([]float32, rows*dims.KVHeads*dims.HeadDim)
	v := make([]float32, rows*dims.KVHeads*dims.HeadDim)
	attn := make([]float32, rows*dims.Heads*dims.HeadDim)
	for layer := range m.decoderSelf {
		self, crossBlock := &m.decoderSelf[layer], &m.decoderCross[layer]
		var selfTrace, crossTrace *attentionTrainingTrace
		if trace != nil {
			selfTrace, crossTrace = &trace.layers[layer].self, &trace.layers[layer].cross
		}
		m.openAttention(q, k, v, normed, hidden, rows, self, selfTrace)
		hostmath.CausalAttention(attn, q, k, v, rows, dims.Heads, dims.KVHeads, dims.HeadDim)
		m.closeAttention(hidden, attn, q, k, v, rows, self, selfTrace)

		m.openAttention(q, nil, nil, normed, hidden, rows, crossBlock, crossTrace)
		hostmath.MaskedBidirectionalAttention(attn, q, cross.k[layer], cross.v[layer], rows, cross.rows, dims.Heads, dims.KVHeads, dims.HeadDim, nil)
		m.closeAttention(hidden, attn, q, cross.k[layer], cross.v[layer], rows, crossBlock, crossTrace)
	}
	return hidden, nil
}
