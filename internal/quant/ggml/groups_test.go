package ggml

import (
	"math"
	"testing"
)

// TestGroupCutoffsAreTheFloatsGGMLCompares holds each cutoff to the float32 its define compiles to in the pinned
// source, read from a program that prints the defines' bits: a group is skipped by a float32 comparison with it.
func TestGroupCutoffsAreTheFloatsGGMLCompares(t *testing.T) {
	t.Parallel()
	if math.Float32bits(GroupMaxEps) != 0x26901d7d {
		t.Errorf("GroupMaxEps is the float32 %#08x, and GROUP_MAX_EPS compiles to 0x26901d7d", math.Float32bits(GroupMaxEps))
	}
	if math.Float32bits(GroupMaxEpsIQ3XXS) != 0x322bcc77 {
		t.Errorf("GroupMaxEpsIQ3XXS is the float32 %#08x, and GROUP_MAX_EPS_IQ3_XXS compiles to 0x322bcc77", math.Float32bits(GroupMaxEpsIQ3XXS))
	}
}
