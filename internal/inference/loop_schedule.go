package inference

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"

	"overgo/internal/model"
	"overgo/internal/modelapi"
)

// A forward receives its own schedule through the held view. The open
// runner keeps its default plan and the same physical weights for all counts.
type loopSchedule struct {
	plan  model.ModelPlan
	count uint32
	cache string
}

func (r *Runner) LoopProfile() modelapi.LoopProfile {
	if l := r.spec.Loop; l != nil {
		return modelapi.LoopProfile{Default: l.DefaultLoops, Maximum: l.MaxLoops, Cache: l.KVCacheMode}
	}
	return modelapi.LoopProfile{}
}

func (r heldRunner) withLoops(count uint32, cache string) (heldRunner, error) {
	count, cache, err := r.LoopProfile().Resolve(count, cache)
	if err != nil || count == 0 {
		return r, err
	}
	plan, err := r.program.Model.WithLoopCount(count)
	if err != nil {
		return r, err
	}
	r.loops = &loopSchedule{plan: plan, count: count, cache: cache}
	return r, nil
}

func (r heldRunner) executionPlan() *model.ModelPlan {
	if r.loops != nil {
		return &r.loops.plan
	}
	return &r.program.Model
}

func (r heldRunner) currentAdapterSignature() [32]byte {
	if r.loops == nil {
		return r.edit.Signature(r.Runner.currentAdapterSignature())
	}
	return r.scheduleSignature(r.loops.count, r.loops.cache)
}

func (r *Runner) currentAdapterSignature() [32]byte {
	if r == nil || r.spec.Loop == nil {
		return r.adapterSignature()
	}
	l := r.spec.Loop
	return r.scheduleSignature(l.DefaultLoops, l.KVCacheMode)
}

func (r *Runner) scheduleSignature(count uint32, cache string) [32]byte {
	base := r.adapterSignature()
	data := binary.LittleEndian.AppendUint32(base[:], count)
	return sha256.Sum256(append(data, cache...))
}

// Only attention inside the repeated block shares the previous tokens.
// Each visit computes its own current keys. Only the final visit persists.
func (r heldRunner) cacheLayer(visit int) model.LayerPlan {
	p, err := r.executionPlan().Layer(uint32(visit))
	if err != nil {
		panic(err)
	}
	return r.cacheVisit(visit, p)
}

func (r heldRunner) cacheVisit(visit int, p model.LayerPlan) model.LayerPlan {
	if r.loops != nil && r.loops.cache == "last_loop" {
		l := r.spec.Loop
		if p.Layer >= l.InputLayers && p.Layer < l.InputLayers+l.RecurrentLayers && l.Pattern[p.Layer] == '*' && p.Layer != uint32(visit) {
			p.SharedKV, p.KVSource = true, p.Layer
		}
	}
	return p
}

func (r heldRunner) scheduledSchema(layer int, tokens uint32) (model.LayerCacheSchema, error) {
	if r.loops != nil {
		return r.loops.plan.CacheSchema(uint32(layer), tokens)
	}
	_, schema, err := r.deviceCacheSchema(layer, tokens)
	return schema, err
}

var errLoopDevice = errors.New("inference: a loop schedule requires a persistent device cache")
