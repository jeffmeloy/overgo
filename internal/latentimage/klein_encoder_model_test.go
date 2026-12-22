//go:build modeltest

package latentimage

import (
	"encoding/binary"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/mediatest"
	"overgo/internal/testcheck"
)

// Opening the session checks the transformer without uploading it.
func TestKleinPromptHeadroom(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	files, profile, err := ResolvePackedFiles(roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"))
	testcheck.NoError(t, err)
	denoiser := testcheck.Must(NewKleinDenoiser(t.Context(), files, profile, 1344, 768))(t)
	defer func() { testcheck.NoError(t, denoiser.Close(t.Context())) }()
	if denoiser.session == nil {
		return
	}
	stats := testcheck.Must(denoiser.session.Stats())(t)
	if stats.StaticBytes != 0 || stats.Execution.HostToDeviceBytes != 0 {
		t.Fatalf("placed %d bytes before the prompt, transferred %d", stats.StaticBytes, stats.Execution.HostToDeviceBytes)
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
	raw := testcheck.Must(binary.Append(nil, binary.LittleEndian, ids))(t)
	if artifact.SHA256Hex(raw) != "caaa4af70cff09115354dd2e15c1e404e1d70ce90a13426439318aa5b414a688" {
		t.Fatal("Qwen3 prompt or padding differs from the server")
	}
	mediatest.KleinHidden(t, roots.References("flux2-klein-4b", "532d2c15c4", "1344x768", "hidden.f32"), testcheck.Must(binary.Append(nil, binary.LittleEndian, hidden))(t))
}
