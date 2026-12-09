package speechsynth

import ()

// FlowForward computes F(cond, s, t, x): cond [d], x [latent] -> [latent].
func (m *Model) FlowForward(cond []float32, s, t float64, x []float32) []float32 {
	out := make([]float32, m.Dims.LatentDim)
	m.flowForwardInto(out, cond, s, t, x)
	return out
}
