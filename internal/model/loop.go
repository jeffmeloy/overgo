package model

import (
	"errors"
	"math"
	"strings"

	"overgo/internal/gguf"
)

// LoopSpec describes physical layers. Schedule indexes the same weights on
// each pass, while the position in that schedule indexes independent caches.
type LoopSpec struct {
	InputLayers, RecurrentLayers, OutputLayers uint32
	DefaultLoops, MaxLoops, ConditioningWidth  uint32
	AdapterRank, Householders                  uint32
	InputMixing                                bool
	Pattern, KVCacheMode                       string
}

func (l LoopSpec) is(layer uint32, kind byte) bool {
	return int(layer) < len(l.Pattern) && l.Pattern[layer] == kind
}

// Schedule returns the physical block for each virtual layer, or nil for
// counts outside the conditioning range. Zero selects the checkpoint default.
func (l LoopSpec) Schedule(count uint32) []uint32 {
	if count == 0 {
		count = l.DefaultLoops
	}
	// Limits of the pinned loader (llama-hparams.h and load_arch_hparams).
	const maxLayers = 512
	n := uint64(l.InputLayers) + uint64(l.RecurrentLayers)*uint64(count) + uint64(l.OutputLayers)
	if count == 0 || count > l.MaxLoops || l.RecurrentLayers == 0 || n > maxLayers {
		return nil
	}
	order := make([]uint32, 0, n)
	for i := range l.InputLayers {
		order = append(order, i)
	}
	for range count {
		for i := range l.RecurrentLayers {
			order = append(order, l.InputLayers+i)
		}
	}
	for i := range l.OutputLayers {
		order = append(order, l.InputLayers+l.RecurrentLayers+i)
	}
	return order
}

func (m specMetadata) readLoop(s *Spec) error {
	l := new(LoopSpec)
	s.Loop = l
	if err := readRequiredMetadataFields(m.values, m.prefix, gguf.ValueTypeUint32,
		metadataDestination("input_layer_count", &l.InputLayers),
		metadataDestination("recurrent_layer_count", &l.RecurrentLayers),
		metadataDestination("output_layer_count", &l.OutputLayers),
		metadataDestination("num_loops", &l.DefaultLoops),
		metadataDestination("loop_conditioning.hidden_size", &l.ConditioningWidth),
		metadataDestination("loop_conditioning.max_loops", &l.MaxLoops),
		metadataDestination("loop_adapter_rank", &l.AdapterRank),
		metadataDestination("ssm.householder_count", &l.Householders),
	); err != nil {
		return err
	}
	if err := readRequiredMetadataFields(m.values, m.prefix, gguf.ValueTypeString,
		metadataDestination("layer_pattern", &l.Pattern),
		metadataDestination("recurrent_kv_cache_mode", &l.KVCacheMode),
	); err != nil {
		return err
	}
	var err error
	l.InputMixing, err = required[bool](m.values, m.prefix+"loop_input_mixing", gguf.ValueTypeBool)
	s.HiddenActivation = "relu2"
	return err
}

func (s Spec) validateLoop() error {
	l := s.Loop
	if (l != nil) != (s.Profile().LayerTopology == layerTopologyLoop) {
		return errors.New("loop metadata disagrees with layer topology")
	}
	if l == nil {
		return nil
	}
	if uint64(l.InputLayers)+uint64(l.RecurrentLayers)+uint64(l.OutputLayers) != uint64(s.BlockCount) ||
		len(l.Pattern) != int(s.BlockCount) || strings.Trim(l.Pattern, "M*-") != "" ||
		l.Schedule(l.DefaultLoops) == nil || l.Schedule(l.MaxLoops) == nil ||
		l.KVCacheMode != "per_loop" && l.KVCacheMode != "last_loop" {
		return errors.New("invalid loop layout, count or cache mode")
	}
	if l.ConditioningWidth == 0 || l.ConditioningWidth%2 != 0 || l.ConditioningWidth > s.EmbeddingLength ||
		l.AdapterRank > s.EmbeddingLength || l.Householders == 0 || l.Householders > 16 ||
		s.KeyLength != s.ValueLength || !validGroupedSSM(s) || !s.RopeDisabled || s.HiddenActivation != "relu2" {
		return errors.New("invalid loop conditioning or delta product dimensions")
	}
	if uint64(s.SSMStateSize)*uint64(s.SSMInnerSize) > math.MaxUint32 ||
		s.deltaChannels() > math.MaxUint32/uint64(s.SSMConvKernel-1) {
		return errors.New("loop cache dimensions overflow")
	}
	return nil
}

func (s Spec) deltaChannels() uint64 {
	updates := uint64(1)
	if s.Loop != nil {
		updates = uint64(s.Loop.Householders)
	}
	return updates*uint64(s.SSMInnerSize) + (updates+1)*uint64(s.SSMStateSize)*uint64(s.SSMGroupCount)
}
