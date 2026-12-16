//go:build modeltest

package latentimage

import (
	"bytes"
	"maps"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// TestSecondWorkloadUsesItsOwnAdmittedAttentionLayout compares the same
// MOSS picture with and without launch recording. Only the cold request
// encodes both prompts. The warm profile is bracketed by ordinary draws.
func TestSecondWorkloadUsesItsOwnAdmittedAttentionLayout(t *testing.T) {
	ctx := t.Context()
	g, request := openUltraTextToImage(t)
	spec := g.rotary.transformer
	c := g.rotary.conditioner
	// The encoder's recurrent layers have no dense read. Derive both
	// unpadded lengths and each dense layer's geometry from the recipe.
	expected := make(map[processmeasure.AttentionShape]int)
	jointRows := make(map[processmeasure.AttentionShape]int)
	// This workflow guides both steps. The negative pass skips the
	// blocks declared by its schedule, even when the prompts differ in length.
	settings := g.rotarySettings(g.request, g.schedule, g.rotary.guidance)
	for branch, prompt := range []string{request.prompt(), request.NegativePrompt} {
		text := testcheck.Must(renderTextInput(c.tokenizer, prompt, c.template))(t)
		rows := uint32(len(text.IDs))
		total := rows + uint32(g.shape.Height*g.shape.Width)
		joint := processmeasure.AttentionShape{
			QueryTokens: total, KeyTokens: total, Sequences: 1,
			QueryHeads: uint32(spec.Heads), KeyValueHeads: uint32(spec.Heads), Width: uint32(spec.HeadDim),
		}
		for step := range request.Steps {
			jointRows[joint] += spec.Layers
			if branch == negativeBranch {
				jointRows[joint] -= len(settings.override.At(step, request.Steps))
			}
		}
		for i, layer := range c.catalog.Weights.Layers {
			if !layer.Recurrent {
				block := uint32(i)
				model := c.catalog.Spec
				expected[processmeasure.AttentionShape{
					QueryTokens: rows, KeyTokens: rows, Sequences: 1, Causal: true,
					QueryHeads: model.LayerHeadCount(block), KeyValueHeads: model.LayerKVHeadCount(block),
					Width: model.LayerKeyLength(block),
				}]++
			}
		}
	}
	var control []byte
	for round, record := range []bool{true, false, true, false} {
		if round != 0 {
			testcheck.NoError(t, g.Reset(ctx, request))
		}
		testcheck.NoError(t, g.rotary.runtime.Do(ctx, func(s *device.State) error {
			s.Driver.ResetPeakBytes()
			return nil
		}))
		run := ctx
		var encoder, joint int
		var encodeMS, packMS, jointMS float64
		seen := make(map[processmeasure.AttentionShape]int)
		jointReads := make(map[processmeasure.AttentionShape]int)
		encoding := true
		if record {
			profiled, stages := processmeasure.WithStages(ctx)
			run = profiled
			stages.Launches = func(l processmeasure.Launch) {
				if l.Attention == nil {
					return
				}
				a := *l.Attention
				if encoding {
					// Count one completed read per layer. The tiled BLAS
					// path also launches init, softmax and both products.
					if l.Phase == processmeasure.LaunchPhaseLibrary || l.Phase == processmeasure.LaunchPhaseKernel {
						encodeMS += l.Milliseconds
					}
					if l.Phase == processmeasure.LaunchPhaseKernel && (l.Kernel == "attention_online_f32" || l.Kernel == "attention_online_finalize_f32") {
						seen[a] += l.Launches
						encoder += l.Launches
					}
					return
				}
				if l.Phase == processmeasure.LaunchPhasePreparation {
					packMS += l.Milliseconds
				}
				if l.Phase == processmeasure.LaunchPhaseKernel && l.Kernel == "int8_attention_bf16_f32" {
					jointReads[a] += l.Launches
					joint += l.Launches
					jointMS += l.Milliseconds
				}
			}
		}
		start := time.Now()
		session := testcheck.Must(g.prepare(run, request))(t)
		prepared := time.Since(start)
		encoding = false
		before := testcheck.Must(g.rotary.runtime.Stats())(t).Execution
		began := time.Now()
		testcheck.Must(g.integrate(run, session))(t)
		sampling := time.Since(began)
		after := testcheck.Must(g.rotary.runtime.Stats())(t).Execution
		image := testcheck.Must(g.decode(ctx, session))(t)
		elapsed := time.Since(start)
		peak := testcheck.Must(g.PeakDeviceBytes())(t)
		if round == 0 {
			control = image.Data
		}
		if len(control) == 0 || image.Width != request.Width || image.Height != request.Height || !bytes.Equal(control, image.Data) {
			t.Fatalf("round %d changed the drawn picture at %d x %d", round, image.Width, image.Height)
		}
		t.Logf("round %d profile %t at %dx%d, prepare %s sampling %s (%d steps) to picture %s peak-device-memory %d, sampling transfers up %d down %d", round, record, image.Width, image.Height, prepared, sampling, request.Steps, elapsed, peak, after.HostToDeviceBytes-before.HostToDeviceBytes, after.DeviceToHostBytes-before.DeviceToHostBytes)
		if record {
			t.Logf("encoder %d reads %.3f ms, sampling attention preparation %.3f ms, joint %d kernels %.3f ms, layouts %+v", encoder, encodeMS, packMS, joint, jointMS, jointReads)
			if round == 0 && !maps.Equal(expected, seen) {
				t.Errorf("encoder reads %v, want %v", seen, expected)
			}
			if !maps.Equal(jointRows, jointReads) {
				t.Errorf("joint attention %v, want %v", jointReads, jointRows)
			}
			if (encoder > 0) != (round == 0) || jointMS <= 0 || packMS <= 0 {
				t.Fatal("missing declared image attention or unexpected encoder work")
			}
		}
	}
}
