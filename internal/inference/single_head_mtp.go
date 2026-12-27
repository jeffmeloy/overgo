package inference

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// MTPSession holds the draft layer's own cache. The trunk stays in the
// device span that supplied PendingHidden at MTPStart.
type MTPSession struct {
	Layer              LayerCache
	PendingHidden      reference.Value
	MTPStart, Position uint32
}

func (r *Runner) lookupSingleHeadMTP() (model.DraftPlan, model.DraftWeightCatalog, bool) {
	if r == nil {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	plan := r.program.Model.Draft()
	supported := plan.SingleCatalog && plan.Session == model.DraftSessionSingle
	if plan.Kind == model.DraftAppendedSingle {
		supported = len(r.weights.AppendedSingleDraft) == int(plan.Heads)
	}
	if !supported || !plan.SessionEligible() {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	catalog, ok := r.weights.DraftCatalog(plan.Kind, 0)
	if !ok || catalog.Kind != plan.Kind {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	return plan, catalog, true
}

func (r *Runner) mtpProgram(session *MTPSession) (model.DraftWeightCatalog, model.CompiledLayerProgram, error) {
	plan, catalog, ok := r.lookupSingleHeadMTP()
	if !ok {
		return model.DraftWeightCatalog{}, model.CompiledLayerProgram{}, errors.New("inference: model has no complete single-head MTP program")
	}
	program, err := r.draftLayerProgram(0)
	if err == nil {
		err = r.validateMTPSession(session, plan, program.Layer())
	}
	return catalog, program, err
}

func (r *Runner) validateMTPSession(session *MTPSession, plan model.DraftPlan, layer model.LayerPlan) error {
	nextN := plan.Kind == model.DraftAppendedSingle
	label := "MTP"
	if nextN {
		label = "NextN MTP"
	}
	if session == nil {
		return fmt.Errorf("inference: %s session is invalid", label)
	}
	if r.spec.ValidateSequenceRow(session.PendingHidden) != nil || session.Position == math.MaxUint32 {
		return fmt.Errorf("inference: %s session state is incompatible", label)
	}
	tokens := uint64(session.Position - session.MTPStart)
	emptyCache := !session.Layer.Key.Defined() && !session.Layer.Value.Defined()
	validCache := session.Position >= session.MTPStart &&
		((emptyCache && tokens == 0) ||
			(tensor.HasDimensions(session.Layer.Key.Shape, uint64(r.spec.KeyLength), uint64(r.spec.HeadCountKV), tokens) &&
				tensor.HasDimensions(session.Layer.Value.Shape, uint64(r.spec.ValueLength), uint64(r.spec.HeadCountKV), tokens))) &&
		(nextN || !session.Layer.Key.Defined() || tokens < uint64(r.spec.ContextLength))
	if !validCache {
		return fmt.Errorf("inference: %s layer cache is incompatible", label)
	}
	if nextN {
		return r.validateNextNCache(session, layer)
	}
	return nil
}

func (r heldRunner) advanceMTPLocked(
	ctx context.Context,
	tokenID tokenizer.TokenID,
	session *MTPSession,
) (reference.Value, *MTPSession, error) {
	if r.Runner == nil || session == nil {
		return reference.Value{}, nil, errors.New("inference: MTP session is invalid")
	}
	if r.closed {
		return reference.Value{}, nil, errors.New("inference: MTP runner is unavailable")
	}
	mtp, draftProgram, err := r.mtpProgram(session)
	if err != nil {
		return reference.Value{}, nil, err
	}
	prefix := "mtp"
	if mtp.Kind == model.DraftAppendedSingle {
		prefix = "nextn_mtp"
	}
	if tokenID < 0 || int(tokenID) >= r.vocab.Len() {
		return reference.Value{}, nil, fmt.Errorf("inference: token ID %d is out of range", tokenID)
	}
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
	tokenInput := graph.input(prefix+".token", tokenEmbedding)
	hiddenInput := graph.input(prefix+".hidden", session.PendingHidden)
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
	current, err := draftProgram.BuildDraftInput(
		builder, tokenInput, hiddenInput, embeddingNorm, hiddenNorm, projection,
	)
	if err != nil {
		return reference.Value{}, nil, err
	}
	plan := draftProgram.Layer()
	inputs := model.CachedBlockContext{Builder: builder, Input: current, Positions: []uint32{session.Position}, Layer: plan.Layer}
	if session.Layer.Key.Defined() {
		inputs.PastKey = graph.input(prefix+".past_key", session.Layer.Key)
		inputs.PastValue = graph.input(prefix+".past_value", session.Layer.Value)
	}
	if mtp.Kind == model.DraftAppendedSingle {
		inputs.Recurrent = plan.Recurrent
		var pastIndexerKey *tensor.Tensor
		if state, ok := session.Layer.States[model.CacheStateIndexerKey]; ok {
			pastIndexerKey = graph.input(prefix+".past_indexer_key", state.Value)
		}
		inputs.PastStates = model.CacheStates[*tensor.Tensor]{
			model.CacheStateIndexerKey: {Mode: model.CacheStateToken, Value: pastIndexerKey},
		}
		if session.Layer.Auxiliary != nil {
			inputs.PerLayerInput = graph.input(prefix+".previous_top_k", *session.Layer.Auxiliary)
		}
	} else {
		inputs.CacheWrite, inputs.Sequences = tensor.CacheWriteConcat, 1
	}
	block, err := draftProgram.Build(inputs, graphWeights)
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
	if block.Auxiliary != nil && session.Layer.Auxiliary != nil {
		value := *session.Layer.Auxiliary
		nextLayer.Auxiliary = &value
	}
	next := &MTPSession{
		Layer:         nextLayer,
		PendingHidden: results[nextHidden], MTPStart: session.MTPStart,
		Position: session.Position + 1,
	}
	return logitValue, next, nil
}
