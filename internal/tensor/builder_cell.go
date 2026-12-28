package tensor

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/tensor/dtype"
)

// Cell attention: an attention layer over Strata's int8 K/V cells (kernels/cuda/strata_qsa.cu, ported from Strata at
// 296b59d2, MIT: kv_q8's append and qsa_decode_attn's and qsa_prompt_attn's attention, instantiated for the layer's
// geometry), as one operation over a per-sequence state it appends to in place. Its inputs are the layer's normed and
// rotated query and key and its value for the step's tokens, and the layer's cells. A step appends its tokens' keys and
// values as cells, each 64-value group of a head quantized against its fp16 scale, then each token attends over the
// cells it reads: its causal prefix, or its sliding window's last cells; a token as Strata's decode layer attends, a
// chunk as its prompt read does.

// CellPageCells is a cell page's cells: the page table maps a sequence's pages to the pools' pages, and a sliding layer
// takes back the pages its window has passed.
const CellPageCells = 64

// The geometries the cell attention's kernels are instantiated for (kernels/cuda/strata_qsa.cu STRATA_CELL_ENTRIES), a
// head width and the query heads a K/V head each: 2 K/V heads of 128 under 16 or 32 query heads,
// gemma-4-12B's sliding layers (8 K/V heads of 256 under 16) and global layers (one K/V head of 512 under 16), and the
// qwen35 family's attention layers, 4 K/V heads of 256 under 16 query heads (Qwen3.5-9B) and under 24 (Qwen3.8-27B).
const (
	cellLlamaWidth, cellLlamaGroup     = 128, 8
	cellWideGroup                      = 16
	cellSlidingWidth, cellSlidingGroup = 256, 2
	cellGlobalWidth, cellGlobalGroup   = 512, 16
	cellQwenWidth                      = 256
	cellQwen35Group, cellQwen38Group   = 4, 6
)

// CellAttentionGeometries are the geometries the cell attention's kernels are instantiated for, in the order of their
// entries.
var CellAttentionGeometries = [][PairedExtent]uint64{
	{cellLlamaWidth, cellLlamaGroup}, {cellSlidingWidth, cellSlidingGroup}, {cellGlobalWidth, cellGlobalGroup},
	{cellQwenWidth, cellQwen35Group}, {cellQwenWidth, cellQwen38Group},
	{cellLlamaWidth, cellWideGroup},
}

// CellTokenAxis is the token axis of a cell attention step's rows, (width, heads, tokens), of cellRowRank axes.
const (
	cellRowRank   = 3
	CellTokenAxis = cellRowRank - 1
)

// CellAttentionHolds reports whether the cell attention's kernels serve a layer of query heads over kvHeads K/V heads of
// width.
func CellAttentionHolds(width, heads, kvHeads uint64) bool {
	return kvHeads > 0 && heads%kvHeads == 0 && slices.Contains(CellAttentionGeometries, [PairedExtent]uint64{width, heads / kvHeads})
}

// PackedCellRows places each flattened token in a cell of a shared table.
// Bases repeats the first cell of each sequence's pages for all its tokens.
type PackedCellRows struct {
	Cells, Bases []uint32
}

// CellState is one layer's cells for one sequence at a capacity of cells, which a step appends to in place: the int8
// K/V codes and their fp16 scales in pages of CellPageCells cells `[page][kv_head][CellPageCells][width]` behind the
// page table, which maps each of the capacity's pages to one of the pools'. The pools hold the capacity's pages, or
// fewer, which a sliding layer's table takes in turn as its window passes them.
type CellState struct {
	KeyCodes, ValueCodes   *Tensor         // I8 (width, kvHeads x pooled cells)
	KeyScales, ValueScales *Tensor         // F16 (width / 64, kvHeads x pooled cells)
	PageTable              *Tensor         // I32 (capacity / CellPageCells)
	Rows                   *PackedCellRows // overrides the layer's consecutive step for independent sequences
}

// CellAttentionAttributes are a cell attention step's tokens: the cells they occupy (consecutive within a sequence), the state's capacity,
// the sliding window a token reads the last cells of (zero for every cell before it) and the scores' scale. Each
// token's step record - its cell, the cells then held, the first cell it reads and the cells it reads - is staged to
// the device as the node's runtime words.
type CellAttentionAttributes struct {
	Cells    []uint32
	Bases    []uint32 // packed page bases, one per token, empty for one sequence
	Capacity uint32
	Window   uint32
	Scale    float32
	// Reach is, for each token, the last cell it reads where it reads past its own: a token of a bidirectional
	// attention block reads to its block's end, its window still beginning where its own cell's begins, as the masked
	// attention reads later keys of the query's own block. Empty where every token reads to its own cell.
	Reach []uint32
	// FreshPrompt reads a prompt chunk that starts the cells, at cell 0 with no reach, over the keys and values the
	// chunk computed, unrounded, rather than the int8 cells it writes them to (Builder.SetFreshPromptCells): a precision
	// choice the CUDA executor takes for a chunk past its decode span that its prompt attention admits, as a product's
	// compute is one (MulMatAttributes.Compute). A decode step, a chunk after another, and the reference executor read
	// the cells.
	FreshPrompt bool
	// MMQ preserves the projection path's attention arithmetic on a fresh prompt.
	MMQ bool
}

func (CellAttentionAttributes) validFor(op Op) bool { return sameOp(op, OpCellAttention) }

// steps are the attributes' step records, QSAStepWords each.
func (a CellAttentionAttributes) steps() []uint32 {
	words := make([]uint32, 0, QSAStepWords*len(a.Cells))
	for i, cell := range a.Cells {
		first, count := a.ReadsAt(i)
		words = append(words, cell, cell+1, first, count)
	}
	return words
}

// ReadsAt returns the visible range for token i of this step. A bidirectional
// block extends the right edge without moving the token's window start.
func (a CellAttentionAttributes) ReadsAt(i int) (first, count uint32) {
	if len(a.Bases) != 0 {
		first = a.Bases[i]
	}
	held := a.Cells[i] + 1
	if a.Window > 0 && held > a.Window {
		first = max(first, held-a.Window)
	}
	if len(a.Reach) != 0 {
		held = a.Reach[i] + 1
	}
	return first, held - first
}

// CellAttentionInputs is the operation's inputs: the query, the key and the value, then the state's five tensors.
const CellAttentionInputs = 8

// CellAttention builds one cell attention step over the state. query is (width, heads, tokens), key and value
// (width, kvHeads, tokens); the output is the attention (width, heads, tokens).
func (b *Builder) CellAttention(query, key, value *Tensor, state CellState, attributes CellAttentionAttributes) *Tensor {
	if b == nil || b.err != nil {
		return nil
	}
	if state.Rows != nil {
		attributes.Cells, attributes.Bases = state.Rows.Cells, state.Rows.Bases
	}
	if err := validateCellAttention(query, key, value, state, attributes); err != nil {
		b.setError(err)
		return nil
	}
	attributes.Cells, attributes.Reach = slices.Clone(attributes.Cells), slices.Clone(attributes.Reach)
	attributes.Bases = slices.Clone(attributes.Bases)
	attributes.FreshPrompt = len(attributes.Bases) == 0 && (attributes.FreshPrompt || b.freshPromptCells)
	attributes.MMQ = attributes.FreshPrompt && b.mulMatCompute == MulMatComputeMMQ
	inputs := []*Tensor{query, key, value, state.KeyCodes, state.ValueCodes, state.KeyScales, state.ValueScales, state.PageTable}
	return b.add("", dtype.F32, query.Shape, OpCellAttention, inputs, attributes)
}

func validateCellAttention(query, key, value *Tensor, state CellState, attributes CellAttentionAttributes) error {
	tokens := uint64(len(attributes.Cells))
	if query == nil || key == nil || value == nil || tokens == 0 {
		return errors.New("cell attention inputs are missing")
	}
	for _, input := range []*Tensor{query, key, value} {
		if input.Type != dtype.F32 || input.Shape.Rank != cellRowRank || input.Shape.Dims[CellTokenAxis] != tokens {
			return errors.New("cell attention takes F32 (width, heads, tokens) rows, a token a cell")
		}
	}
	width, heads, kvHeads := query.Shape.Dims[0], query.Shape.Dims[1], key.Shape.Dims[1]
	if key.Shape != value.Shape || key.Shape.Dims[0] != width || !CellAttentionHolds(width, heads, kvHeads) {
		return errors.New("cell attention geometry has no kernels")
	}
	// A window wider than the state reads every cell, as a short sequence's sliding layer does.
	capacity := uint64(attributes.Capacity)
	if capacity == 0 || capacity%CellPageCells != 0 {
		return errors.New("cell attention capacity is not whole pages")
	}
	if err := attributes.ValidateCells(); err != nil {
		return err
	}
	if state.KeyCodes == nil || state.KeyCodes.Shape.Rank != PairedExtent {
		return errors.New("cell attention state does not hold the layer's cells")
	}
	pooled := state.KeyCodes.Shape.Dims[1] / kvHeads
	if pooled == 0 || pooled%CellPageCells != 0 || pooled > capacity || len(attributes.Bases) != 0 && pooled != capacity {
		return errors.New("cell attention pools are not whole pages within the capacity")
	}
	codes := MustShape(width, kvHeads*pooled)
	scales := MustShape(width/QSAScaleGroup, kvHeads*pooled)
	for _, part := range []struct {
		tensor *Tensor
		kind   dtype.Type
		shape  Shape
	}{
		{state.KeyCodes, dtype.I8, codes}, {state.ValueCodes, dtype.I8, codes},
		{state.KeyScales, dtype.F16, scales}, {state.ValueScales, dtype.F16, scales},
		{state.PageTable, dtype.I32, MustShape(capacity / CellPageCells)},
	} {
		if part.tensor == nil || part.tensor.Type != part.kind || part.tensor.Shape != part.shape {
			return errors.New("cell attention state does not hold the layer's cells")
		}
	}
	return nil
}

// ValidateCells checks the cells and visible bounds when building or replaying a step.
func (a CellAttentionAttributes) ValidateCells() error {
	if len(a.Cells) == 0 {
		return errors.New("cell attention step is empty")
	}
	if len(a.Bases) != 0 {
		// The decode grid has one z slice per token and signed cell indices.
		if len(a.Cells) > math.MaxUint16 || a.Capacity > math.MaxInt32 {
			return errors.New("cell attention packed step exceeds device limits")
		}
		if len(a.Bases) != len(a.Cells) || a.Bases[0] != 0 || len(a.Reach) != 0 {
			return errors.New("cell attention packed rows require one base per causal token")
		}
		for i, cell := range a.Cells {
			base := a.Bases[i]
			if base%CellPageCells != 0 || cell < base || cell >= a.Capacity {
				return errors.New("cell attention packed cell outside its pages")
			}
			if i == 0 {
				continue
			}
			if base != a.Bases[i-1] {
				if base <= a.Cells[i-1] {
					return errors.New("cell attention packed rows overlap")
				}
			} else if cell != a.Cells[i-1]+1 {
				return errors.New("cell attention packed row skips a cell")
			}
		}
		return nil
	}
	for index, cell := range a.Cells {
		if cell >= a.Capacity || index > 0 && cell != a.Cells[index-1]+1 {
			return errors.New("cell attention cells are not consecutive inside the state")
		}
	}
	return validateCellAttentionReach(a)
}

// validateCellAttentionReach refuses a reach that is not, for each token, its own cell or a later cell of the step:
// a token reads no further than the step's last cell, which this step appends, so none it has not written.
func validateCellAttentionReach(attributes CellAttentionAttributes) error {
	if len(attributes.Reach) == 0 {
		return nil
	}
	if len(attributes.Reach) != len(attributes.Cells) {
		return errors.New("cell attention reaches are not a token's each")
	}
	last := attributes.Cells[len(attributes.Cells)-1]
	for index, cell := range attributes.Cells {
		if reach := attributes.Reach[index]; reach < cell || reach > last {
			return errors.New("cell attention reaches are not each a token's own cell or a later one of its step")
		}
	}
	return nil
}
