//go:build modeltest

package routedlm

import (
	"math/rand"
	"os"
	"testing"

	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// Section widths must come from the checkpoint's norm tensor shapes and the
// thetas from the config keys the binding names — verified against the real
// SenseNova artifact (READ-ONLY).
func TestCompileRopePlanSenseNovaRealArtifact(t *testing.T) {
	if _, err := os.Stat(senseNovaDir(t)); err != nil {
		t.Fatalf("UNAVAILABLE: artifact absent at %s: %v", senseNovaDir(t), err)
	}
	binding := SenseNovaBinding()
	cfg := testcheck.Must(LoadConfig(senseNovaDir(t), binding))(t)
	src := testcheck.Must(safetensors.OpenSource(senseNovaDir(t)))(t)
	defer src.Close()
	plan := testcheck.Must(CompileRopePlan(src, cfg, binding))(t)
	want := []RopeSection{
		{Width: 64, Theta: 5e6, Axis: AxisTime},
		{Width: 32, Theta: 1e4, Axis: AxisHeight},
		{Width: 32, Theta: 1e4, Axis: AxisWidth},
	}
	if len(plan.Sections) != len(want) {
		t.Fatalf("sections = %+v, want %+v", plan.Sections, want)
	}
	total := 0
	for i, section := range plan.Sections {
		if section != want[i] {
			t.Fatalf("section %d = %+v, want %+v", i, section, want[i])
		}
		if len(plan.invFreq[i]) != section.Width/2 {
			t.Fatalf("section %d invFreq len %d, want %d", i, len(plan.invFreq[i]), section.Width/2)
		}
		total += section.Width
	}
	if total != cfg.HeadDim {
		t.Fatalf("sections span %d, head_dim %d", total, cfg.HeadDim)
	}
	// hw rotations must depend on (H, W), not Time.
	rng := rand.New(rand.NewSource(7))
	base := make([]float32, cfg.HeadDim)
	for i := range base {
		base[i] = rng.Float32() - 0.5
	}
	rowA := append([]float32(nil), base...)
	rowB := append([]float32(nil), base...)
	plan.applyRotary(rowA, RowPosition{Branch: 1, Time: 3, H: 1, W: 2})
	plan.applyRotary(rowB, RowPosition{Branch: 1, Time: 3, H: 2, W: 1})
	textWidth := plan.Sections[0].Width
	sameText, sameHW := true, true
	for i := range rowA {
		if rowA[i] != rowB[i] {
			if i < textWidth {
				sameText = false
			} else {
				sameHW = false
			}
		}
	}
	if !sameText || sameHW {
		t.Fatalf("text section shared=%v hw section differs=%v, want true/true", sameText, !sameHW)
	}
}
