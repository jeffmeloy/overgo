//go:build modeltest

package latentimage

import (
	"encoding/binary"
	"math"
	"testing"

	"overgo/internal/mediatest"
	"overgo/internal/testcheck"
)

// ultraConditioningPin is the exact pin (the package record) of the MOSS Ultra workflow's text to image
// conditioning, its prompt's hidden rows and then its negative prompt's as little-endian F32 bits, as overgo encodes it
// since ce8b3ccfb in ComfyUI's arithmetic, in F32 over weights decoded into F32 (moss-encoder-own). The workflow's two
// prompts, the empty prompt and its default negative, are golden prompts whose states ComfyUI recorded
// (comfyEncoderGolden), and the run holds the conditioning to them as TestTheUltraEncoderConditionsAsComfyUIDoes holds
// its encoder (holdToComfyEncoder): a run records the pin where that parity holds. The card's decode is held to the
// host's float32 stages bit for bit (executor's TestTheCardDecodesConvRotAsTheHost).
const ultraConditioningPin = "latentimage/TestTheUltraEncoderDecodesItsWeightsOnTheCard/conditioning"

// TestTheUltraEncoderDecodesItsWeightsOnTheCard holds the MOSS Ultra encoder's preparation to its weights' int8 ConvRot
// rows (moss-first-run/do): a session's first preparation of the workflow's text to image request, which places the
// encoder's weights block by block, copies to the card under three fifths of the BF16 bytes those weights decode to,
// its ConvRot weights decoded there from their int8 rows and scales, and its conditioning is ComfyUI's within the
// encoder's tolerance and the one pinned, bit for bit (ultraConditioningPin). The host had decoded them on one core and
// copied each at twice its stored bytes: 51 s of the workflow's first run went to that preparation, 41 s of it to the
// decode (moss-first-run/quiet's split).
func TestTheUltraEncoderDecodesItsWeightsOnTheCard(t *testing.T) {
	ctx := t.Context()
	root := ultraModelRoot(t)
	profile := testcheck.Must(ResolveProfile(root))(t)
	request := workflowTextToImage(t, readComfySection(t, "pass-1", "text-to-image"))
	generator := testcheck.Must(LoadGenerator(ctx, root, profile, request))(t)
	defer closeReporting(t, ctx, generator)
	before := testcheck.Must(generator.rotary.runtime.Stats())(t).Execution.HostToDeviceBytes
	testcheck.Must(generator.prepare(ctx, request))(t)
	copied := testcheck.Must(generator.rotary.runtime.Stats())(t).Execution.HostToDeviceBytes - before
	var decoded uint64
	for _, binding := range generator.rotary.conditioner.catalog.Bindings() {
		decoded += binding.TargetBytes
	}
	var bits []byte
	for _, row := range [][]float32{generator.rotary.positive, generator.rotary.negative} {
		for _, value := range row {
			bits = binary.LittleEndian.AppendUint32(bits, math.Float32bits(value))
		}
	}
	conditioning := sha256Hex(bits)
	t.Logf("the text to image preparation copied %.2f GiB to the card, its encoder's weights %.2f GiB in BF16; its conditioning hashes %s",
		float64(copied)/(1<<30), float64(decoded)/(1<<30), conditioning)
	if copied*5 >= decoded*3 {
		t.Errorf("the encoder's preparation copied %d bytes, its weights %d in BF16; want under three fifths, its ConvRot weights decoded on the card from their int8 rows", copied, decoded)
	}
	gap := holdToComfyEncoder(t, readComfyEncoderGolden(t), map[string][]float32{
		request.Prompt: generator.rotary.positive, request.NegativePrompt: generator.rotary.negative,
	}, int(generator.rotary.conditioner.catalog.Spec.EmbeddingLength))
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/latentimage.json", ultraConditioningPin, conditioning, mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: "ComfyUI's MOSS Ultra encoder states of the workflow's prompt and negative prompt (fixtures/comfy/moss-ultra/encoder.json)",
			Gap: gap, Holds: !t.Failed()}
	})
}
