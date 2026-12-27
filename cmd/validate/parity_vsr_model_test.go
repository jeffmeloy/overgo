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
	testcheck.NoError(t, runParity(t.Context(), []string{"kandinsky-vsr"}, &log))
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
	testcheck.NoError(t, runParity(t.Context(), []string{"kandinsky-vsr", "-latents"}, &log))
	for _, part := range []string{"x2: tiles=1,", "x2.25: tiles=4,", "x4: tiles=1,"} {
		if !strings.Contains(log.String(), "video SR CUDA "+part) {
			t.Fatalf("missing latent comparison for %s in %s", part, log.String())
		}
	}
	t.Log(log.String())
}

func TestKandinskyVideoSRCodec(t *testing.T) {
	t.Parallel()
	var log bytes.Buffer
	testcheck.NoError(t, runParity(t.Context(), []string{"kandinsky-vsr", "-codec"}, &log))
	for _, name := range []string{"x2", "x2.25", "x4"} {
		if !strings.Contains(log.String(), "video SR encoder "+name+": values=") {
			t.Fatalf("missing %s encoder comparison in %s", name, log.String())
		}
	}
	for _, key := range []string{"x2_0", "x2.25_0", "x2.25_1", "x2.25_2", "x2.25_3", "x4_0"} {
		if !strings.Contains(log.String(), "video SR decoder "+key+": values=") {
			t.Fatalf("missing %s decoder comparison in %s", key, log.String())
		}
	}
	t.Log(log.String())
}

func TestKandinskyVideoSRTransformer(t *testing.T) {
	t.Parallel()
	var log bytes.Buffer
	testcheck.NoError(t, runParity(t.Context(), []string{"kandinsky-vsr", "-transformer"}, &log))
	for _, tile := range []string{"x2 tile 0", "x2.25 tile 0", "x2.25 tile 1", "x2.25 tile 2", "x2.25 tile 3", "x4 tile 0"} {
		if !strings.Contains(log.String(), "video SR noise "+tile+":") || !strings.Contains(log.String(), "video SR velocity "+tile+" step 0:") || !strings.Contains(log.String(), "video SR velocity "+tile+" step 1:") {
			t.Fatalf("incomplete transformer comparison for %s in %s", tile, log.String())
		}
	}
	t.Log(log.String())
}
