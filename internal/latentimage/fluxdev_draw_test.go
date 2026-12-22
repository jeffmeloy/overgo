package latentimage

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

func TestBookStudioFluxServing(t *testing.T) {
	for _, tc := range []struct {
		checkpoint string
		steps      int
		guidance   float32
		ref        string
	}{
		{"flux1-krea-dev_fp8_scaled.safetensors", 28, 3.5, ""},
		{"flux1-dev-kontext_fp8_scaled.safetensors", 24, 2.5, "portrait"},
	} {
		root := t.TempDir()
		dir := filepath.Join(root, "diffusion_models")
		testcheck.NoError(t, os.Mkdir(dir, 0755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, tc.checkpoint), nil, 0644))
		_, p, err := ResolvePackedFiles(root)
		testcheck.NoError(t, err)
		r := Request{Width: 768, Height: 1024, Steps: tc.steps, GuidanceScale: &tc.guidance, Prompt: "red cup", Seed: 42, Reference1: tc.ref}
		if tc.ref == "" {
			// Krea opens a session before it needs any weights.
			g := testcheck.Must(LoadGenerator(t.Context(), root, p, r))(t)
			if g.flow == nil {
				t.Fatal("Krea bypassed the staged flow")
			}
			testcheck.NoError(t, g.Close(t.Context()))
		}
		next := testcheck.Must(packedRequest(p, r))(t)
		if next.Reference1 != tc.ref || next.Steps != tc.steps {
			t.Fatal("changed BookStudio conditioning")
		}
		wrong := r
		unit := float32(1)
		wrong.GuidanceScale = &unit
		if _, err := packedRequest(p, wrong); err == nil {
			t.Fatal("accepted Klein guidance")
		}
		wrong = r
		if tc.ref == "" {
			wrong.Reference1 = "unexpected"
		} else {
			wrong.Reference1 = ""
		}
		if _, err := packedRequest(p, wrong); err == nil {
			t.Fatal("accepted wrong reference count")
		}
	}
}
