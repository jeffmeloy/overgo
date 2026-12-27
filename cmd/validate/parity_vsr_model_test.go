//go:build modeltest

package main

import (
	"bytes"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestKandinskyVideoSRFlow(t *testing.T) {
	t.Parallel()
	var log bytes.Buffer
	testcheck.NoError(t, runParity([]string{"kandinsky-vsr"}, &log))
	for _, line := range []string{"x2: tiles=1, exact BF16 updates=2", "x2.25: tiles=4, exact BF16 updates=8", "x4: tiles=1, exact BF16 updates=2"} {
		if !strings.Contains(log.String(), line+", frames=5, peak RGB error=") {
			t.Fatalf("missing comparison for %s in %s", line, log.String())
		}
	}
	t.Log(log.String())
}

func TestKandinskyVideoSRLatents(t *testing.T) {
	t.Parallel()
	var log bytes.Buffer
	testcheck.NoError(t, runParity([]string{"kandinsky-vsr", "-latents"}, &log))
	for _, part := range []string{"x2: tiles=1,", "x2.25: tiles=4,", "x4: tiles=1,"} {
		if !strings.Contains(log.String(), "video SR CUDA "+part) {
			t.Fatalf("missing latent comparison for %s in %s", part, log.String())
		}
	}
	t.Log(log.String())
}
