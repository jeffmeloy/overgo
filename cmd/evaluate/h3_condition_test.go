package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestRef2VAConditionRequest(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root := roots.References("bookstudio")
	out := filepath.Join(t.TempDir(), "out")
	runCondition := func(settings string) error {
		return runEvaluationCommand("-condition-ref2va", "A bell rings.", "-media-out", out, "-model-path", root, "-render-set", settings)
	}
	for _, settings := range []string{"audio=4", "audio=-1", "audio=1.5", "width=976"} {
		if err := runCondition(settings); err == nil {
			t.Fatalf("accepted %s", settings)
		}
		if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s started output: %v", settings, err)
		}
	}
	// With just the 32B file present, audio labels should reach the tokenizer
	// without demanding any still denoiser, VAE, or waveform.
	testcheck.WriteTextFile(t, root, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "fixture")
	err := runCondition("audio=3")
	var missing *os.PathError
	if !errors.As(err, &missing) || filepath.Dir(missing.Path) != filepath.Join(root, "tokenizers", "qwen25_tokenizer") {
		t.Fatalf("expected tokenizer read: %v", err)
	}
}
