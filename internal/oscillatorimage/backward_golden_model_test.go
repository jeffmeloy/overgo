//go:build modeltest

package oscillatorimage

import (
	"encoding/json"
	"testing"
)

// TestConv2dBackwardMatchesTorch: conv VJP (dx, dW, dB) vs torch autograd
// (protocol: adaptive TestUn0Conv2dBackwardMatchesTorch, gate 1e-4).
func TestConv2dBackwardMatchesTorch(t *testing.T) {
	var m map[string]json.RawMessage
	loadReferenceGolden(t, "un0_conv_bwd_golden.json", &m)
	gi := func(k string) int { var v int; json.Unmarshal(m[k], &v); return v }
	gf := func(k string) []float64 { var v []float64; json.Unmarshal(m[k], &v); return v }
	b, cin, cout, h, w := gi("b"), gi("cin"), gi("cout"), gi("h"), gi("w")
	dx, dW, dB := conv2dSame3x3Backward(f32of(gf("x")), f32of(gf("weight")), f32of(gf("dout")), b, cin, cout, h, w)
	requireWithin(t, "dx", dx, gf("dx"), tolOperator)
	requireWithin(t, "dW", dW, gf("dW"), tolOperator)
	requireWithin(t, "dB", dB, gf("dB"), tolOperator)
}

// TestResizeConvBlockBackwardMatchesTorch: decoder-block VJP vs torch
// autograd (protocol: adaptive TestUn0ResizeConvBlockBackwardMatchesTorch).
func TestResizeConvBlockBackwardMatchesTorch(t *testing.T) {
	var m map[string]json.RawMessage
	loadReferenceGolden(t, "un0_block_bwd_golden.json", &m)
	gi := func(k string) int { var v int; json.Unmarshal(m[k], &v); return v }
	gf := func(k string) []float64 { var v []float64; json.Unmarshal(m[k], &v); return v }
	b, cin, cout, h, w := gi("b"), gi("cin"), gi("cout"), gi("h"), gi("w")
	dx, dW1, dB1, dW2, dB2 := resizeConvBlockBackward(
		f32of(gf("x")), f32of(gf("w1")), f32of(gf("b1")), f32of(gf("w2")), f32of(gf("b2")),
		f32of(gf("dout")), b, cin, cout, h, w, decoderNegativeSlope)
	requireWithin(t, "dx", dx, gf("dx"), tolOperator)
	requireWithin(t, "dW1", dW1, gf("dW1"), tolOperator)
	requireWithin(t, "dB1", dB1, gf("dB1"), tolOperator)
	requireWithin(t, "dW2", dW2, gf("dW2"), tolOperator)
	requireWithin(t, "dB2", dB2, gf("dB2"), tolOperator)
}
