//go:build modeltest

package latentimage

import (
	"bytes"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestImageEightBitAttentionPresetDrawsItsOwnPictureAtAPersonsSize holds the eight-bit-attention preset of Krea-2-Turbo
// and MOSS on the card at the size a person draws, Krea's 2048 x 2048 and MOSS's 1024 x 1024 (eight-bit-attention/
// images-wiring): a session given the preset by Reset computes its denoiser's attention in 8 bits and draws a picture
// other than its full-precision one, each drawn once. How fast it draws is the scorecard's to measure, against its
// baseline, where a test had asked it to be faster on whatever else the machine was doing (no-budget-tests); whether
// its pictures are as good is its suite's to read (eight-bit-attention/images).
func TestImageEightBitAttentionPresetDrawsItsOwnPictureAtAPersonsSize(t *testing.T) {
	ctx := t.Context()
	for _, model := range []struct {
		directory string
		side      int
	}{{"Krea-2-Turbo", 2048}, {"MOSS-Image-SFT-797fa8e678b4f", 1024}} {
		directory := testutil.ModelArtifactDir(t, model.directory)
		profile := testcheck.Must(ResolveProfile(directory))(t)
		request := Request{Prompt: "a red fox licking a vanilla ice cream cone in snow", Width: model.side, Height: model.side, Seed: 42}
		generator := testcheck.Must(LoadGenerator(ctx, directory, profile, request))(t)
		var pictures [2][]byte
		for arm, preset := range []string{"", "eight-bit-attention"} {
			request.Preset = preset
			if arm > 0 {
				testcheck.NoError(t, generator.Reset(ctx, request))
			}
			drawn, _ := runResidentGeneration(t, ctx, generator, request)
			pictures[arm] = drawn.Data
			if generator.request.EightBitAttention != (preset != "") {
				t.Errorf("%s's session given preset %q computes its attention in 8 bits: %t", model.directory, preset, generator.request.EightBitAttention)
			}
		}
		closeReporting(t, ctx, generator)
		if bytes.Equal(pictures[0], pictures[1]) {
			t.Errorf("%s drew the full-precision picture under the preset, so its attention was not the 8-bit kernel's", model.directory)
		}
	}
}
