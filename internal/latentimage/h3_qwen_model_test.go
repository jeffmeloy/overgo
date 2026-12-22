//go:build modeltest

package latentimage

import (
	"image"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// Compare both endpoint embeddings and all three DeepStack taps with the
// same pictures encoded separately, including the transfer cost of each.
func TestH3KeyframeTowerReuse(t *testing.T) {
	ctx := t.Context()
	path := testcheck.Must(dataroot.Resolve())(t).References("minimax-h3", "74f340a66930dc5c", "text_encoders", "p-h3-image_text_encoder_int8_convrot.safetensors")
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer func() { testcheck.NoError(t, source.Close()) }()
	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, session.Close(ctx)) }()
	encode := func(pictures ...image.Image) ([4][]float32, uint64) {
		p := H3QwenPrompt{IDs: make([]int32, len(pictures))}
		for i := range pictures {
			p.images = append(p.images, h3QwenSpan{start: i, height: 1, width: 1})
		}
		out := make([]float32, len(pictures)*int(h3VideoVision.output))
		before := testcheck.Must(session.Stats())(t)
		taps := testcheck.Must(p.KeyframeVision(ctx, session, source, path, pictures, out))(t)
		after := testcheck.Must(session.Stats())(t)
		return [4][]float32{out, taps[0], taps[1], taps[2]}, after.Execution.HostToDeviceBytes - before.Execution.HostToDeviceBytes
	}
	first, last := image.NewGray(image.Rect(0, 0, 32, 32)), image.NewGray(image.Rect(0, 0, 32, 32))
	for i := range last.Pix {
		last.Pix[i] = 255
	}
	a, left := encode(first)
	b, right := encode(last)
	pair, both := encode(first, last)
	for i, row := range pair {
		if slices.Equal(a[i], b[i]) || !slices.Equal(row[:len(a[i])], a[i]) || !slices.Equal(row[len(a[i]):], b[i]) {
			t.Fatal("endpoint features differ from separate draws", i)
		}
	}
	t.Logf("host to device bytes separate %d paired %d", left+right, both)
	if both >= left+right {
		t.Fatal("two keyframes uploaded the tower twice")
	}
}
