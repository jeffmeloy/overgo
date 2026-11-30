package latentimage

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// finishedRequestBytes bounds what a finished request leaves on the device beside
// the weights its session keeps, the executor's own small handles (512 bytes
// when written).
const finishedRequestBytes = 1 << 16

// TestMOSSBoundedResidency holds a session to its bounded stages: a request
// leaves on the device its sampling's programs, which the session keeps for the
// next (moss-resident), as many bytes as a fresh session's same request leaves,
// and nothing else, a prompt met again places no text encoder on the device,
// two new prompts place it once, and none of this changes a picture from a
// fresh session's.
func TestMOSSBoundedResidency(t *testing.T) {
	cudatest.Require(t)
	root, source := compactGeneratorFixture(t)
	profile := testcheck.Must(ResolveProfile(root))(t)
	base := Request{Prompt: "blue cube", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 42}
	load := func(request Request) *Generator {
		t.Helper()
		g := testcheck.Must(LoadGenerator(t.Context(), root, profile, request))(t)
		t.Cleanup(testutil.Closer(t, context.Background(), g))
		return g
	}
	stats := func(g *Generator) graphruntime.ResidentStats {
		t.Helper()
		s := testcheck.Must(g.rotary.runtime.Stats(t.Context()))(t)
		return s
	}
	// kept are the static bytes each session's last finished request left: its sampling's programs, the transformer's
	// weights and that request's conditioning, which the next sampling binds again or releases.
	kept := map[*Generator]uint64{}
	finish := func(g *Generator) []byte {
		t.Helper()
		session := testcheck.Must(g.integrate(t.Context(), g))(t)
		image := testcheck.Must(g.decode(t.Context(), session))(t)
		s := stats(g)
		if kept[g] = s.StaticBytes; s.StaticBytes == 0 || s.Device.CurrentBytes > s.StaticBytes+finishedRequestBytes {
			t.Fatalf("a finished request left %d bytes of weights and %d bytes on the device; want its sampling's programs kept and nothing beside them", s.StaticBytes, s.Device.CurrentBytes)
		}
		if peak, err := g.PeakDeviceBytes(); err != nil || peak == 0 {
			t.Fatalf("a finished request read a device peak of %d: %v", peak, err)
		}
		return image.Data
	}
	prepare := func(g *Generator, request Request) uint64 {
		t.Helper()
		before := stats(g)
		if _, err := g.prepare(t.Context(), request); err != nil {
			t.Fatal(err)
		}
		return stats(g).Execution.HostToDeviceBytes - before.Execution.HostToDeviceBytes
	}
	g := load(base)
	var observedPixels []float32
	g.observe = func(boundary string, actual []float32) error {
		if boundary == "pixels" {
			observedPixels = append([]float32(nil), actual...)
		}
		return nil
	}
	bothNew := prepare(g, base)
	native := finish(g)
	g.observe = nil
	// Verify native pixels against the frozen float authority rather than a single
	// GPU/cuDNN PNG digest; canonical PNG decoding confirms the encoded bytes are
	// well-formed, and the reuse cases below hold every later run to exact match.
	_ = testutil.CanonicalPNG(t, native)
	var contract struct {
		Comparison struct {
			Tolerances map[string]mossStageTolerance `json:"dtype_tolerances"`
		}
	}
	testcheck.NoError(t, readJSON(filepath.Join("..", "..", "fixtures", "moss", "oracle-contract.json"), &contract))
	wantItem, ok := source.Tensors["rectangle.pixels"]
	if !ok {
		t.Fatal("generation reference lacks rectangle.pixels")
	}
	wantPixels := testcheck.Must(safetensors.ReadF32(wantItem))(t)
	failed, unequal, worst := compareMOSSValues(observedPixels, wantPixels, contract.Comparison.Tolerances[wantItem.DType])
	if !mossBoundaryAccepted("pixels", failed, unequal, true) {
		t.Fatalf("native compact image violates float authority: failed=%d unequal=%d max_abs=%g", failed, unequal, worst)
	}
	unit := float32(1)
	cases := []struct {
		name    string
		request Request
		cached  bool
		before  func()
	}{
		{name: "same request", request: base, cached: true},
		{name: "new seed", request: Request{Prompt: "blue cube", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 7}, cached: true},
		{name: "new positive", request: Request{Prompt: "green tree", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 7}},
		{name: "new negative", request: Request{Prompt: "green tree", NegativePrompt: "blue sky", Width: 48, Height: 32, Steps: 3, Seed: 7}},
		{name: "guidance one", request: Request{Prompt: "green tree", NegativePrompt: "never encoded", GuidanceScale: &unit, Width: 48, Height: 32, Steps: 3, Seed: 7}, cached: true},
		{name: "evicted", request: base, before: func() {
			g.rotary.conditioned = media.ConditioningCache{Limit: g.rotary.conditioned.Limit, Kept: g.rotary.conditioned.Kept}
		}},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if test.before != nil {
				test.before()
			}
			testcheck.NoError(t, g.Reset(t.Context(), test.request))
			transferred := prepare(g, test.request)
			if test.cached && transferred != 0 {
				t.Fatalf("a prompt met again uploaded %d bytes", transferred)
			}
			if !test.cached && transferred == 0 {
				t.Fatal("a new prompt did not encode")
			}
			actual := finish(g)
			cold := load(test.request)
			if _, err := cold.prepare(t.Context(), test.request); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(actual, finish(cold)) {
				t.Fatal("session reuse changed the fresh image")
			}
			if kept[g] != kept[cold] {
				t.Fatalf("a reused session kept %d static bytes after the request and a fresh one %d; want the same, nothing kept from an earlier request", kept[g], kept[cold])
			}
			testcheck.NoError(t, cold.Close(t.Context()))
		})
	}
	t.Run("two prompts place the encoder once", func(t *testing.T) {
		testcheck.NoError(t, g.Reset(t.Context(), Request{Prompt: "yellow hat", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 7}))
		onePrompt := prepare(g, Request{Prompt: "yellow hat", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 7})
		finish(g)
		// The second prompt of a two-prompt request adds its token rows, never
		// the weights again.
		if bothNew >= onePrompt+onePrompt/2 {
			t.Fatalf("two prompts uploaded %d bytes, one uploads %d", bothNew, onePrompt)
		}
	})
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	before := stats(g)
	if err := g.Reset(cancelled, base); !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled reset accepted", err)
	}
	if after := stats(g); after.Execution != before.Execution {
		t.Fatal("cancelled reset performed device work")
	}
	testcheck.NoError(t, g.Reset(t.Context(), base))
	if _, err := g.prepare(cancelled, base); !errors.Is(err, context.Canceled) {
		t.Fatal("cancelled preparation accepted", err)
	}
	if g.prepared {
		t.Fatal("cancelled preparation published completion")
	}
	testcheck.NoError(t, g.Close(cancelled))
	if g.rotary != nil {
		t.Fatal("closed session retained conditioning")
	}
}
