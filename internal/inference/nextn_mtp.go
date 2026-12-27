package inference

import (
	"errors"

	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
)

func (r *Runner) validateNextNCache(session *MTPSession, layer model.LayerPlan) error {
	sparseTopK := layer.AuxiliaryInput == model.AuxiliarySparseTopK ||
		layer.AuxiliaryOutput == model.AuxiliarySparseTopK
	indexerState, hasIndexerState := session.Layer.States[model.CacheStateIndexerKey]
	if layer.Attention == model.AttentionSparseLatent && !sparseTopK {
		wantTokens := uint64(session.Position - session.MTPStart)
		_, unheld := reference.BorrowedValue(indexerState.Value.Shape, indexerState.Value.Data)
		if (wantTokens == 0 && hasIndexerState) || (wantTokens > 0 &&
			(!hasIndexerState || !indexerState.Mode.TokenAligned() ||
				!tensor.HasDimensions(indexerState.Value.Shape,
					uint64(r.spec.IndexerKeyLength), tensor.SingletonExtent, wantTokens) ||
				unheld != nil)) {
			return errors.New("inference: NextN MTP indexer cache is incompatible")
		}
	} else if hasIndexerState {
		return errors.New("inference: NextN MTP session has unexpected indexer state")
	}
	if sparseTopK {
		auxiliary := session.Layer.Auxiliary
		incompatible := auxiliary == nil || !tensor.IsMatrix(auxiliary.Shape, uint64(r.spec.IndexerTopK), tensor.SingletonExtent)
		if !incompatible {
			_, unheld := reference.BorrowedValue(auxiliary.Shape, auxiliary.Data)
			incompatible = unheld != nil
		}
		if incompatible {
			return errors.New("inference: GLM-DSA NextN MTP top-k handoff is incompatible")
		}
	} else if session.Layer.Auxiliary != nil {
		return errors.New("inference: NextN MTP session has unexpected auxiliary state")
	}
	return nil
}
