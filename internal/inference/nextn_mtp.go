package inference

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// NextNMTPSession: trunk snapshot plus draft state.
type NextNMTPSession = MTPSession

func (r heldRunner) advanceNextNMTPLocked(
	ctx context.Context,
	tokenID tokenizer.TokenID,
	session *NextNMTPSession,
) (reference.Value, *NextNMTPSession, error) {
	if r.Runner == nil || session == nil {
		return reference.Value{}, nil, errors.New("inference: NextN MTP session is invalid")
	}
	if r.closed {
		return reference.Value{}, nil, errors.New("inference: NextN MTP runner is unavailable")
	}
	if err := r.validateNextNMTP(); err != nil {
		return reference.Value{}, nil, err
	}
	if err := r.validateNextNMTPSession(session); err != nil {
		return reference.Value{}, nil, err
	}
	if tokenID < 0 || int(tokenID) >= r.vocab.Len() {
		return reference.Value{}, nil, fmt.Errorf("inference: token ID %d is out of range", tokenID)
	}
	mtp := &r.weights.AppendedSingleDraft[0]
	embeddingInfo := r.weights.TokenEmbedding
	if mtp.TokenEmbedding != nil {
		embeddingInfo = *mtp.TokenEmbedding
	}
	tokenEmbedding, err := r.gatherTensor(ctx, embeddingInfo, []uint32{uint32(tokenID)})
	if err != nil {
		return reference.Value{}, nil, err
	}
	graph := r.newInferenceGraphRuntime(ctx)
	builder := graph.builder
	tokenInput := graph.input("nextn_mtp.token", tokenEmbedding)
	hiddenInput := graph.input("nextn_mtp.hidden", session.PendingHidden)
	graphWeights, err := graph.layer(mtp.Layer, fmt.Sprintf("blk.%d.", r.spec.BlockCount))
	if err != nil {
		return reference.Value{}, nil, err
	}
	embeddingNorm, err := graph.weight(mtp.EmbeddingNorm)
	if err != nil {
		return reference.Value{}, nil, err
	}
	hiddenNorm, err := graph.weight(mtp.HiddenNorm)
	if err != nil {
		return reference.Value{}, nil, err
	}
	projection, err := graph.weight(mtp.EHProjection)
	if err != nil {
		return reference.Value{}, nil, err
	}
	draftProgram, err := r.draftLayerProgram(0)
	if err != nil {
		return reference.Value{}, nil, err
	}
	current, err := draftProgram.BuildDraftInput(
		builder, tokenInput, hiddenInput, embeddingNorm, hiddenNorm, projection,
	)
	if err != nil {
		return reference.Value{}, nil, err
	}
	var pastKey, pastValue, pastIndexerKey, previousTopK *tensor.Tensor
	if session.Layer.Key.Defined() {
		pastKey = graph.input("nextn_mtp.past_key", session.Layer.Key)
		pastValue = graph.input("nextn_mtp.past_value", session.Layer.Value)
	}
	if state, ok := session.Layer.States[model.CacheStateIndexerKey]; ok {
		pastIndexerKey = graph.input("nextn_mtp.past_indexer_key", state.Value)
	}
	if session.Layer.Auxiliary != nil {
		previousTopK = graph.input("nextn_mtp.previous_top_k", *session.Layer.Auxiliary)
	}
	plan := draftProgram.Layer()
	block, err := draftProgram.Build(model.CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{session.Position},
		PastKey: pastKey, PastValue: pastValue,
		PastStates: model.CacheStates[*tensor.Tensor]{
			model.CacheStateIndexerKey: {Mode: model.CacheStateToken, Value: pastIndexerKey},
		},
		PerLayerInput: previousTopK, Layer: plan.Layer, Recurrent: plan.Recurrent,
	}, graphWeights)
	if err != nil {
		return reference.Value{}, nil, err
	}
	outputNormInfo := r.outputNormTensorFor(mtp.OutputNorm, mtp.LayerOutputNorm)
	outputNorm, err := graph.weight(outputNormInfo)
	if err != nil {
		return reference.Value{}, nil, err
	}
	outputInfo := r.outputTensorFor(mtp.Output)
	output, err := graph.weight(outputInfo)
	if err != nil {
		return reference.Value{}, nil, err
	}
	logits, nextHidden, err := draftProgram.BuildDraftOutputs(builder, block.Output, outputNorm, output)
	if err != nil {
		return reference.Value{}, nil, err
	}
	outputs := []*tensor.Tensor{logits, nextHidden, block.Key, block.Value}
	indexerState, hasIndexerState := block.States[model.CacheStateIndexerKey]
	if hasIndexerState {
		outputs = append(outputs, indexerState.Value)
	}
	results, err := graph.execute(outputs...)
	if err != nil {
		return reference.Value{}, nil, err
	}
	logitValue := results[logits]
	logitValue.Data = r.finalizeLogits(logitValue.Data)
	nextLayer := LayerCache{Key: results[block.Key], Value: results[block.Value]}
	if hasIndexerState {
		nextLayer.States = LayerStates{
			model.CacheStateIndexerKey: {
				Mode: indexerState.Mode, Value: results[indexerState.Value],
			},
		}
	}
	if block.Auxiliary != nil {
		value := *session.Layer.Auxiliary
		nextLayer.Auxiliary = &value
	}
	next := &NextNMTPSession{
		TrunkCache:    session.TrunkCache,
		Layer:         nextLayer,
		PendingHidden: results[nextHidden], MTPStart: session.MTPStart,
		Position: session.Position + 1, targetModel: session.targetModel,
		deviceTrunk: session.deviceTrunk,
	}
	return logitValue, next, nil
}

func (r *Runner) validateNextNMTP() error {
	if !r.hasNextNMTP() {
		return errors.New("inference: model has no supported NextN MTP block")
	}
	return nil
}

// hasNextNMTP says the model holds a NextN MTP block a draft session supports.
func (r *Runner) hasNextNMTP() bool {
	return r != nil && r.hasDraftSession(model.DraftAppendedSingle, len(r.weights.AppendedSingleDraft))
}

func (r *Runner) validateNextNMTPSession(session *NextNMTPSession) error {
	if err := r.validateSingleHeadMTPSession(session, "NextN MTP", false); err != nil {
		return err
	}
	program, err := r.draftLayerProgram(0)
	if err != nil {
		return err
	}
	layer := program.Layer()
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
