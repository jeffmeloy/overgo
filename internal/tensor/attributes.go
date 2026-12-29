package tensor

import (
	"errors"
	"fmt"
	"math"
	"reflect"
)

// Attributes: closed operation-attribute contract.
type Attributes interface {
	validFor(Op) bool
}

type emptyAttributes struct{}

func sameOp(got, want Op) bool { return got == want }

func (emptyAttributes) validFor(op Op) bool {
	switch op {
	case OpInput, OpAdd, OpMultiply, OpSoftmax, OpSiLU, OpMulMat, OpReshape,
		OpSigmoid, OpSoftplus, OpSSMConv, OpSSMScan, OpTranspose2D, OpGELU,
		OpReLUSquared, OpGroupedMulMat, OpTanh, OpExp, OpWKV6, OpSumRows,
		OpWKV7, OpFWHT, OpGatherLast, OpReLU, OpDivide, OpBF16Round, OpGELUErf,
		OpAtan, OpGatedDeltaGates, OpCacheStore, OpMOSSSituHalves:
		return true
	default:
		return false
	}
}

func (ScaleAttributes) validFor(op Op) bool      { return sameOp(op, OpScale) }
func (ClampAttributes) validFor(op Op) bool      { return sameOp(op, OpClamp) }
func (SignedSqrtAttributes) validFor(op Op) bool { return sameOp(op, OpSignedSqrt) }
func (RMSNormAttributes) validFor(op Op) bool    { return sameOp(op, OpRMSNorm) }
func (NativeMathAttributes) validFor(op Op) bool {
	return sameOp(op, OpGELUErf) || sameOp(op, OpExp) || sameOp(op, OpSoftplus) || sameOp(op, OpSiLU)
}
func (NativeBF16Attributes) validFor(op Op) bool { return sameOp(op, OpBF16Round) }
func (MADNormAttributes) validFor(op Op) bool    { return sameOp(op, OpMADNorm) }
func (LayerNormAttributes) validFor(op Op) bool  { return sameOp(op, OpLayerNorm) }
func (L2NormAttributes) validFor(op Op) bool     { return sameOp(op, OpL2Norm) }
func (XIELUAttributes) validFor(op Op) bool      { return sameOp(op, OpXIELU) }
func (MulMatAttributes) validFor(op Op) bool     { return sameOp(op, OpMulMat) }
func (GetRowsAttributes) validFor(op Op) bool    { return sameOp(op, OpGetRows) }
func (RoPEAttributes) validFor(op Op) bool {
	return sameOp(op, OpRoPENeoX) || sameOp(op, OpRoPENormal)
}
func (RoPEMultiAttributes) validFor(op Op) bool { return sameOp(op, OpRoPEMulti) }
func (AttentionAttributes) validFor(op Op) bool { return sameOp(op, OpAttention) }
func (Conv1DAttributes) validFor(op Op) bool    { return sameOp(op, OpConv1DSame) }
func (Conv2DAttributes) validFor(op Op) bool    { return sameOp(op, OpConv2D) }
func (Window2DAttributes) validFor(op Op) bool {
	return sameOp(op, OpWindowPartition2D) || sameOp(op, OpWindowUnpartition2D)
}
func (PixelShuffle2DAttributes) validFor(op Op) bool { return sameOp(op, OpPixelShuffle2D) }
func (SAMAttentionAttributes) validFor(op Op) bool   { return sameOp(op, OpSAMAttention) }
func (GroupNormAttributes) validFor(op Op) bool      { return sameOp(op, OpGroupNorm) }
func (MoEAttributes) validFor(op Op) bool            { return sameOp(op, OpMoE) }
func (CompressedAttentionAttributes) validFor(op Op) bool {
	return sameOp(op, OpCompressedAttention)
}
func (GatedDeltaNetAttributes) validFor(op Op) bool { return sameOp(op, OpGatedDeltaNet) }
func (GatedLinearAttentionAttributes) validFor(op Op) bool {
	return sameOp(op, OpGatedLinearAttention)
}
func (RepeatHeadsAttributes) validFor(op Op) bool { return sameOp(op, OpRepeatHeads) }
func (ConcatAttributes) validFor(op Op) bool      { return sameOp(op, OpConcat) }
func (GroupSliceAttributes) validFor(op Op) bool  { return sameOp(op, OpGroupSlice) }
func (FlatSliceAttributes) validFor(op Op) bool   { return sameOp(op, OpFlatSlice) }
func (CacheAppendAttributes) validFor(op Op) bool { return sameOp(op, OpCacheAppend) }
func (SparseAttentionAttributes) validFor(op Op) bool {
	return sameOp(op, OpSparseAttention)
}
func (IndexerScoreAttributes) validFor(op Op) bool  { return sameOp(op, OpIndexerScore) }
func (EmbeddedInputAttributes) validFor(op Op) bool { return sameOp(op, OpInput) }
func (LoRAMergeAttributes) validFor(op Op) bool     { return sameOp(op, OpLoRAMerge) }

func (HyperConnectionAttributes) validFor(op Op) bool {
	return sameOp(op, OpHyperConnectionInit) || sameOp(op, OpHyperConnectionPre) ||
		sameOp(op, OpHyperConnectionPost) || sameOp(op, OpHyperConnectionHead)
}

func (GatedDeltaConvAttributes) validFor(op Op) bool { return sameOp(op, OpGatedDeltaConv) }

func (TopKAttributes) validFor(op Op) bool {
	return sameOp(op, OpTopK) || sameOp(op, OpTopKPairs) || sameOp(op, OpTopKPartials)
}

func copyRuntimeWords(destination, values []uint32) int {
	if destination != nil {
		copy(destination, values)
	}
	return len(values)
}

// RuntimeAttributeWords compiles device-visible typed attributes.
//   - every attribute a decode step changes is a word, because a replayed CUDA graph keeps the launch arguments it captured.
func RuntimeAttributeWords(node *Tensor, attributes Attributes, destination []uint32) (int, error) {
	var values []uint32
	switch value := attributes.(type) {
	case GetRowsAttributes:
		values = value.Rows
	case RoPEAttributes:
		values = value.Positions
	case RoPEMultiAttributes:
		written := FirstOffset
		for axis := range value.Positions {
			var target []uint32
			if destination != nil {
				target = destination[written:]
			}
			written += copyRuntimeWords(target, value.Positions[axis])
		}
		return written, nil
	case AttentionAttributes:
		tokens := value.KeyValueTokens
		if tokens == FirstOffset {
			if node == nil || len(node.Inputs) <= SingletonExtent {
				return FirstOffset, errors.New("attention KV input is unavailable")
			}
			extent := node.Inputs[SingletonExtent].Shape.Dims[PairedExtent]
			if extent > math.MaxUint32 {
				return FirstOffset, errors.New("attention KV capacity exceeds uint32")
			}
			tokens = uint32(extent)
		}
		values = []uint32{tokens}
	case CacheAppendAttributes:
		values = []uint32{value.Offset}
	case TopKAttributes:
		if value.BlockSize != FirstOffset {
			values = []uint32{value.QueryStart}
		}
	case SparseAttentionAttributes:
		values = []uint32{value.QueryStart}
	case QSAAttentionAttributes:
		values = value.steps()
	case CellAttentionAttributes:
		values = value.steps()
	}
	return copyRuntimeWords(destination, values), nil
}

// ValidateOperationAttributes checks one operation/descriptor pair.
//   - a pointer to an attribute type is refused, because each executor asserts an operation's attributes by their value type.
func ValidateOperationAttributes(op Op, attributes Attributes) error {
	if _, ok := DescribeOperation(op); !ok {
		return fmt.Errorf("operation %d is invalid", op)
	}
	if attributes == nil {
		attributes = emptyAttributes{}
	}
	if reflect.TypeOf(attributes).Kind() == reflect.Pointer {
		return fmt.Errorf("%s attributes are the pointer %T, want its value type", op, attributes)
	}
	if attributes.validFor(op) {
		return nil
	}
	return fmt.Errorf("%s attributes are invalid", op)
}
