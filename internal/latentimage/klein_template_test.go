package latentimage

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestKleinTemplateRows binds the admitted template to the denoiser input.
func TestKleinTemplateRows(t *testing.T) {
	t.Parallel()
	entry := testcheck.Must(lookupCatalogProfile("Flux2KleinPipeline"))(t)
	policy := *entry.Packed
	p := Profile{Classes: entry.classes(), Prompt: entry.Prompt, Packed: &policy, Sampling: samplingPolicy{DefaultSteps: entry.DefaultSteps, TrainTimesteps: entry.TrainTimesteps, TimestepFrequencyBase: entry.TimestepFrequencyBase}}
	testcheck.NoError(t, p.validatePacked())
	if policy.MinTokens != 512 || policy.PadSide != "right" || !policy.MaskPaddedKeys || policy.CFGScale != 1 || p.Prompt.Prefix != "<|im_start|>user\n" || p.Prompt.Suffix != "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" {
		t.Fatal("changed Klein positive template, padding or branch count")
	}
	policy.MinTokens--
	if p.validatePacked() == nil {
		t.Fatal("admitted a conditioning cache shorter than the denoiser input")
	}
}
