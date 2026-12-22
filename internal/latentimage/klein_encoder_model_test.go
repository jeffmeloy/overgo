//go:build modeltest

package latentimage

import (
	"encoding/binary"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// The prompt encoder runs after binding the transformer. Its working
// memory must fit beside the weights even on the first request.
func TestKleinPromptHeadroom(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	files, profile, err := ResolvePackedFiles(roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"))
	testcheck.NoError(t, err)
	denoiser := testcheck.Must(NewKleinDenoiser(t.Context(), files, profile, 1344, 768))(t)
	defer func() { testcheck.NoError(t, denoiser.Close(t.Context())) }()
	stats := testcheck.Must(denoiser.session.Stats())(t)
	if stats.StaticBytes == 0 || stats.Device.CurrentBytes > stats.HeldBytes {
		t.Fatalf("before prompt: %d bytes on device for %d bytes of bound storage (%d payload)",
			stats.Device.CurrentBytes, stats.HeldBytes, stats.StaticBytes)
	}
}

// The pinned 532d2c15c4 capture uses the campaign device. Stream-K splits
// depend on its SM count. Compare every row, including padded queries whose
// keys are masked but whose residuals still condition the image.
func TestFlowQwen3Conditioning(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	files, p, err := ResolvePackedFiles(roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"))
	testcheck.NoError(t, err)
	ids, hidden, err := qwen3Conditioning{
		parts: []weightedSpan{{p.Prompt.Prefix, unweighted}, {"A red cup on the table.", unweighted}, {p.Prompt.Suffix, unweighted}},
		width: p.Packed.TextHidden, blocks: p.Packed.ResidualAfterBlocks,
		parseSpecial: p.Packed.ParseSpecial, padID: p.Packed.PadID, rows: kleinContextRows,
	}.encode(t.Context(), files.TextEncoder)
	testcheck.NoError(t, err)
	// Independent IDs and raw token-major taps from blocks 9, 18 and 27.
	for _, check := range []struct {
		name   string
		data   any
		digest string
	}{
		{"ids.i32", ids, "caaa4af70cff09115354dd2e15c1e404e1d70ce90a13426439318aa5b414a688"},
		{"hidden.f32", hidden, "7ac9c85db46707c34b7b5a90ca83ea18245be62551457903aa4996411f0c4327"},
	} {
		raw := testcheck.Must(binary.Append(nil, binary.LittleEndian, check.data))(t)
		if got := artifact.SHA256Hex(raw); got != check.digest {
			t.Fatalf("live %s differs from sd-server wide Klein capture, got %s", check.name, got)
		}
	}
}
