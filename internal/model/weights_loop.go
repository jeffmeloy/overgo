package model

import "overgo/internal/gguf"

// The loop's global projections bind once, regardless of the number of
// passes. Per-layer modulation and adapters use the ordinary layer schema.
type loopWeights[T any] struct {
	CondUp, CondUpBias, CondDown, CondDownBias                      T
	EntryNorm, EntryGamma, EntryGammaBias, EntryBeta, EntryBetaBias T
	InputMix, InputMixBias, ExitGate, ExitGateBias                  T
	StateAlpha, StateUpdate, StateUpdateBias                        T
}

func (s Spec) loopBindings(w *loopWeights[gguf.TensorInfo]) []tensorBinding {
	c, d := uint64(s.Loop.ConditioningWidth), uint64(s.EmbeddingLength)
	bindings := []tensorBinding{
		requiredTensor("loop_entry_norm.weight", &w.EntryNorm, d),
		requiredTensor("state_alpha.weight", &w.StateAlpha, d),
	}
	linear := func(name string, weight, bias *gguf.TensorInfo, in, out uint64) {
		bindings = append(bindings, requiredTensor(name+".weight", weight, in, out), requiredTensor(name+".bias", bias, out))
	}
	linear("loop_cond_up", &w.CondUp, &w.CondUpBias, 2*c, c)
	linear("loop_cond_down", &w.CondDown, &w.CondDownBias, c, c)
	linear("loop_entry_gamma", &w.EntryGamma, &w.EntryGammaBias, c, d)
	linear("loop_entry_beta", &w.EntryBeta, &w.EntryBetaBias, c, d)
	linear("loop_exit_gate", &w.ExitGate, &w.ExitGateBias, c, d)
	if s.Loop.InputMixing {
		linear("loop_input_mix", &w.InputMix, &w.InputMixBias, c, d)
	}
	linear("state_update", &w.StateUpdate, &w.StateUpdateBias, d, d)
	return bindings
}

func (s Spec) modulationBindings(w *LayerWeights) []tensorBinding {
	c, d, rank := uint64(s.Loop.ConditioningWidth), uint64(s.EmbeddingLength), uint64(s.Loop.AdapterRank)
	bindings := []tensorBinding{
		requiredTensorPointer("loop_gamma.weight", &w.LoopGamma, c, d),
		requiredTensorPointer("loop_gamma.bias", &w.LoopGammaBias, d),
		requiredTensorPointer("loop_beta.weight", &w.LoopBeta, c, d),
		requiredTensorPointer("loop_beta.bias", &w.LoopBetaBias, d),
		requiredTensorPointer("loop_gate.weight", &w.LoopGate, c, d),
		requiredTensorPointer("loop_gate.bias", &w.LoopGateBias, d),
	}
	if rank != 0 {
		bindings = append(bindings,
			requiredTensorPointer("loop_adapter_gate.weight", &w.LoopAdapterGate, c, rank),
			requiredTensorPointer("loop_adapter_gate.bias", &w.LoopAdapterGateBias, rank),
			requiredTensorPointer("loop_adapter_down.weight", &w.LoopAdapterDown, d, rank),
			requiredTensorPointer("loop_adapter_up.weight", &w.LoopAdapterUp, rank, d),
		)
	}
	return bindings
}
