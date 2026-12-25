package executor

import (
	"errors"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
)

// The routed attention's launch (tensor.AttentionAttributes.Routed) over F32 heads of 128 channels interleaved
// [token][head][channel]: each head's key blocks (routed_attention_blocks_f32), their centre (routed_attention_center_f32)
// and the attention (routed_attention_f32, the tensor-core kernel reading the key tiles a query block routes). The key
// blocks are its staging, kept in the score staging.

// routedAttentionRows are the rows of the head's width a head's staging holds beyond routedAttentionParts a key block:
// the mean of its mean keys and their variance.
const (
	routedAttentionParts = uint64(3)
	routedAttentionRows  = uint64(2)
)

// routedAttentionBlocks is the key blocks of a routed attention's tokens.
func routedAttentionBlocks(tokens uint32) uint32 {
	return (tokens + tensor.RoutedAttentionBlock - 1) / tensor.RoutedAttentionBlock
}

// routedStagingBytes is the routed attention's staging: for each head a mean key, summed values and a mean query a key
// block, then routedAttentionRows more.
func (geometry eightBitGeometry) routedStagingBytes() uint64 {
	rows := routedAttentionParts*uint64(routedAttentionBlocks(geometry.keyValueTokens)) + routedAttentionRows
	return uint64(geometry.keyValueHeads) * rows * uint64(attentionFlashMiddleWidth) * f32ScalarBytes()
}

// launchRoutedBlocks writes each head's key blocks into route, then takes their centre out of its mean keys
// (routed_attention_blocks_f32, routed_attention_center_f32).
func launchRoutedBlocks(state *device.State, functions functionSet, query, key, value, route driver.DevicePtr, heads, tokens uint32) error {
	channels := driver.Dim3{X: attentionFlashMiddleWidth, Y: 1, Z: 1}
	if err := launchGridABI(state, functions[kernelRoutedAttentionBlocksF32], driver.Dim3{X: routedAttentionBlocks(tokens), Y: heads, Z: 1},
		channels, &query, &key, &value, &route, &heads, &tokens); err != nil {
		return err
	}
	return launchGridABI(state, functions[kernelRoutedAttentionCenterF32], driver.Dim3{X: heads, Y: 1, Z: 1}, channels, &route, &tokens)
}

// launchRoutedAttention runs the routed attention's three launches over the F32 heads query, key and value, writing
// output in the query's layout, its staging the score staging.
func launchRoutedAttention(state *device.State, functions functionSet, blas *blasState, query, key, value, output driver.DevicePtr,
	geometry eightBitGeometry, scale float32, routed tensor.RoutedAttention) error {
	if blas == nil || blas.scores == 0 || geometry.routedStagingBytes() > blas.scoreBytes {
		return errors.New("routed attention staging is unavailable")
	}
	route, heads, tokens := blas.scores, geometry.keyValueHeads, geometry.keyValueTokens
	blocks, width := routedAttentionBlocks(tokens), attentionFlashMiddleWidth
	if err := launchRoutedBlocks(state, functions, query, key, value, route, heads, tokens); err != nil {
		return err
	}
	// The tiles, then a score a key block and the pooled terms' values.
	sharedFloats := attentionFlashMiddleKeys*(2*width+attentionFlashKeyPad+attentionFlashValuePad) + blocks + width
	return launchGridSharedABI(state, functions[kernelRoutedAttentionF32], driver.Dim3{X: blocks, Y: heads, Z: 1},
		driver.Dim3{X: attentionFlashThreads, Y: 1, Z: 1}, sharedFloats*uint32(f32ScalarBytes()),
		&query, &key, &value, &route, &output, &heads, &tokens, &scale,
		&routed.Tau, &routed.SinkKeyBlocks, &routed.SinkQueryBlocks[0], &routed.SinkQueryBlocks[1])
}
