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
// images-wiring). Switching attention on must change pixels. Switching it off
// in the same session must recover the original picture bit for bit. Two steps
// exercise the initial prediction and a prediction on the updated latent.
// Full schedules and quality belong to the checkpoint and comparison suites.
func TestImageEightBitAttentionPresetDrawsItsOwnPictureAtAPersonsSize(t *testing.T) {
	ctx := t.Context()
	for _, model := range []struct {
		directory string
		side      int
	}{{"Krea-2-Turbo", 2048}, {"MOSS-Image-SFT-797fa8e678b4f", 1024}} {
		directory := testutil.ModelArtifactDir(t, model.directory)
		profile := testcheck.Must(ResolveProfile(directory))(t)
		const presetName = "eight-bit-attention"
		if got := testcheck.Must(Request{Preset: presetName}.withPreset(CatalogIn(directory)))(t); got != (Request{EightBitAttention: true}) {
			t.Fatalf("%s preset changed more than attention: %+v", model.directory, got)
		}
		request := Request{Prompt: "a red fox licking a vanilla ice cream cone in snow", Width: model.side, Height: model.side, Seed: 42, Steps: 2}
		generator := testcheck.Must(LoadGenerator(ctx, directory, profile, request))(t)
		var original []byte
		for arm, preset := range []string{"", presetName, ""} {
			request.Preset = preset
			if arm > 0 {
				testcheck.NoError(t, generator.Reset(ctx, request))
			}
			drawn, elapsed := runResidentGeneration(t, ctx, generator, request)
			t.Logf("%s draw %d preset %q: %d steps in %v", model.directory, arm, preset, drawn.Preset.Steps, elapsed)
			if drawn.Preset.Steps != request.Steps {
				t.Errorf("requested %d steps, ran %d", request.Steps, drawn.Preset.Steps)
			}
			pixels := turboPixels(t, request, drawn.Data)
			if arm == 0 {
				original = pixels
			} else if bytes.Equal(original, pixels) != (preset == "") {
				t.Errorf("%s draw %d with preset %q: expected original pixels only after resetting to default attention", model.directory, arm, preset)
			}
			if generator.request.EightBitAttention != (preset != "") {
				t.Errorf("%s's session given preset %q computes its attention in 8 bits: %t", model.directory, preset, generator.request.EightBitAttention)
			}
		}
		closeReporting(t, generator)
	}
}
