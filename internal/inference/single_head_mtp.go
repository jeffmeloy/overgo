package inference

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/model"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// MTPSession: target snapshot plus independent single-head draft state.
type MTPSession struct {
	TrunkCache    *KVCache
	Layer         LayerCache
	PendingHidden reference.Value
	MTPStart      uint32
	Position      uint32
	targetModel   [32]byte
	// deviceTrunk marks a session whose trunk lives in a device KV cache:
	// PendingHidden is seeded from device span hidden rows and no host
	// trunk cache exists to validate against.
	deviceTrunk bool
}

const mtpLabel = "MTP"

func (r *Runner) singleHeadMTP() (model.DraftPlan, model.DraftWeightCatalog, error) {
	if r == nil {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, errors.New("inference: MTP runner is nil")
	}
	plan, catalog, ok := r.lookupSingleHeadMTP()
	if !ok {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, errors.New("inference: model has no complete single-head MTP program")
	}
	return plan, catalog, nil
}

func (r *Runner) lookupSingleHeadMTP() (model.DraftPlan, model.DraftWeightCatalog, bool) {
	if r == nil {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	plan := r.program.Model.Draft()
	if !plan.SingleCatalog || plan.Session != model.DraftSessionSingle || !plan.SessionEligible() {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	catalog, ok := r.weights.DraftCatalog(plan.Kind, 0)
	if !ok || catalog.Kind != plan.Kind {
		return model.DraftPlan{}, model.DraftWeightCatalog{}, false
	}
	return plan, catalog, true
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
	_, catalog, err := r.singleHeadMTP()
	if err != nil {
		return reference.Value{}, nil, err
	}
	if err := r.validateMTPSession(session); err != nil {
		return reference.Value{}, nil, err
	}
	if tokenID < 0 || int(tokenID) >= r.vocab.Len() {
		return reference.Value{}, nil, fmt.Errorf("inference: token ID %d is out of range", tokenID)
	}
	program, err := r.draftLayerProgram(0)
	if err != nil {
		return reference.Value{}, nil, err
	}
	return r.advanceSingleHeadMTP(ctx, tokenID, session, singleHeadMTPAdapter{
		nodePrefix: "mtp", layer: catalog.Layer, program: program,
		embeddingNorm: catalog.EmbeddingNorm, hiddenNorm: catalog.HiddenNorm, project: catalog.EHProjection,
		tokenEmbedding: catalog.TokenEmbedding, outputNorm: catalog.OutputNorm, output: catalog.Output,
	})
}

func (r *Runner) validateMTPSession(session *MTPSession) error {
	_, _, err := r.singleHeadMTP()
	if err != nil {
		return err
	}
	return r.validateSingleHeadMTPSession(session, mtpLabel, true)
}
