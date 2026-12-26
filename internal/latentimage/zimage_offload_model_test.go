//go:build modeltest

package latentimage

import (
	"bytes"
	"encoding/json"
	"image"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

type turboMeasurement struct {
	Plan                                     graphruntime.StreamPlan
	Budget, PeakDevice, PeakPinned, H2D, D2H uint64
	// Placement alone must leave every byte unchanged.
	Hidden, Velocity, Latent, Pixels string
	ServerError                      [2]int64
}

// TestCPUOffloadStaysWithinVRAMAndMatchesResident runs each placement in
// its own process because the CUDA allocator reads its budget once and RSS
// has a process-wide high water mark. The 532d2c15c4 control is the same
// seed correspondence check as TestServedPackedImages.
func TestCPUOffloadStaysWithinVRAMAndMatchesResident(t *testing.T) {
	const output = "OVERGO_TEST_TURBO_MEASUREMENT"
	if path := os.Getenv(output); path != "" {
		measurement := measureTurboDraw(t)
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(measurement))(t), 0600))
		return
	}
	run := func(gib string) turboMeasurement {
		path := filepath.Join(t.TempDir(), "draw.json")
		receipt := runTurboBudget(t, gib, output+"="+path)
		var m turboMeasurement
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &m))
		t.Logf("budget %q GiB, peak RSS %d bytes, wall %d ns, %+v", gib, receipt.PeakResidentBytes, receipt.WallNS, m)
		if receipt.PeakResidentBytes == 0 || m.PeakDevice == 0 || m.H2D == 0 || m.D2H == 0 || m.ServerError[0] >= m.ServerError[1] {
			t.Fatal("missing measured resources or wrong 532d2c15c4 seed")
		}
		return m
	}
	resident, offload := run(""), run("7")
	if resident.Budget != 0 || resident.Plan.StreamedBlocks != 0 || offload.Budget != 7<<30 || offload.PeakDevice > offload.Budget || offload.PeakDevice >= resident.PeakDevice {
		t.Fatal("incorrect device cap or no peak reduction")
	}
	p := offload.Plan
	staged := p.BlockBytes * uint64(p.StreamedBlocks)
	if p.ResidentBlocks+p.StreamedBlocks != zImageLayers || staged == 0 || p.StagingSlots != 2 || offload.PeakPinned < staged {
		t.Fatal("missing staged weight transfers")
	}
	if resident.Hidden != offload.Hidden || resident.Velocity != offload.Velocity || resident.Latent != offload.Latent || resident.Pixels != offload.Pixels {
		t.Fatal("placement changed prompt, first velocity, final latent or decoded pixels")
	}
}

func measureTurboDraw(t *testing.T) turboMeasurement {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	files, profile, err := ResolvePackedFiles(roots.References("z-image-turbo", "f3474f68ad26d594"))
	testcheck.NoError(t, err)
	r := Request{Width: 1344, Height: 768, Seed: 42, Steps: 8, Prompt: "A red cup on the table."}
	s := testcheck.Must(NewFlowSession(ctx, files, profile, r.Width, r.Height))(t)
	defer func() { testcheck.NoError(t, s.Close()) }()
	session := s.(*turboSession)
	session.hostWeights = make(map[string][]byte)
	out := testcheck.Must(s.Draw(ctx, r))(t)
	d := session.denoiser
	stats := testcheck.Must(d.session.Stats())(t)
	if len(out.Hidden) == 0 || len(out.Velocity) == 0 || len(out.Latent) != len(out.Velocity) {
		t.Fatal("incomplete draw")
	}
	m := turboMeasurement{
		Budget: d.budget, PeakDevice: driver.ProcessPeakBytes(), PeakPinned: stats.Device.PeakPinnedHostBytes,
		H2D: stats.Execution.HostToDeviceBytes, D2H: stats.Execution.DeviceToHostBytes,
		Hidden: artifact.SHA256Hex(driver.Bytes(out.Hidden)), Velocity: artifact.SHA256Hex(driver.Bytes(out.Velocity)), Latent: artifact.SHA256Hex(driver.Bytes(out.Latent)),
	}
	if d.blocks != nil {
		m.Plan = d.blocks.Plan
		// A server must restore exactly the resident blocks from the same
		// host payloads while preserving the pinned layers for every step.
		warm := testcheck.Must(s.Draw(ctx, r))(t)
		if !bytes.Equal(warm.PNG, out.PNG) || artifact.SHA256Hex(driver.Bytes(warm.Latent)) != m.Latent {
			t.Fatal("warm placement changed the draw")
		}
		if session.denoiser != d || stats.Device.PinnedHostBytes == 0 {
			t.Fatal("identical warm request discarded the graph or pinned transfers")
		}
		after := testcheck.Must(d.session.Stats())(t)
		if after.Device.PinnedHostBytes != stats.Device.PinnedHostBytes || after.Execution.HostToDeviceBytes-stats.Execution.HostToDeviceBytes >= m.H2D {
			t.Fatal("warm request duplicated pinned storage or reloaded more than the cold draw")
		}
		// Count the warm transfers directly. The monolithic graph includes
		// repeated rotary tables that the streamed graph uploads only once.
		minimum := uint64(r.Steps*m.Plan.StreamedBlocks) * m.Plan.BlockBytes
		for _, node := range d.graph.weights[d.graph.first : d.graph.first+d.graph.stride] {
			minimum += uint64(m.Plan.ResidentBlocks * len(session.hostWeights[node.Name]))
		}
		if sent := after.Execution.HostToDeviceBytes - stats.Execution.HostToDeviceBytes; sent < minimum {
			t.Fatalf("warm draw transferred %d bytes, weights require %d", sent, minimum)
		}
		// Restoring each resident weight and prefetching each streamed layer
		// leaves one upload per refiner and output graph, plus the decoder.
		// Re-uploading the joint metadata on every layer exceeds this bound.
		copies := after.Execution.HostToDeviceCopies - stats.Execution.HostToDeviceCopies
		limit := m.Plan.ResidentBlocks*d.graph.stride + r.Steps*(m.Plan.StreamedBlocks+2) + 1
		if copies > uint64(limit) {
			t.Fatalf("warm draw issued %d host uploads, want at most %d", copies, limit)
		}
		m.PeakDevice = driver.ProcessPeakBytes()
	}
	got := turboPixels(t, r, out.PNG)
	m.Pixels = artifact.SHA256Hex(got)
	for i, pin := range []string{"4cb4e9c723896bb4b11014689b298b49ea7bcc42cdbc1ccb60efe3766f93db0b", "71b605901a9598c412acdd44e174486a309de1849101f87b1b9450844920820c"} {
		data := testcheck.Must(artifact.ReadContentFile(roots.References("z-image-turbo", "532d2c15c4", strconv.Itoa(42+i)+".png")))(t)
		if artifact.SHA256Hex(data) != pin {
			t.Fatal("sd-server seed control changed")
		}
		for j, x := range turboPixels(t, r, data) {
			delta := int64(x) - int64(got[j])
			m.ServerError[i] += delta * delta
		}
	}
	return m
}

func runTurboBudget(t *testing.T, gib, marker string) processcontrol.Receipt {
	t.Helper()
	var logs bytes.Buffer
	receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
		Path: os.Args[0], Args: []string{"-test.run=^" + t.Name() + "$", "-test.timeout=0"},
		Env:    append(os.Environ(), marker, "OVERGO_DEVICE_BUDGET_GIB="+gib),
		Stdout: &logs, Stderr: &logs,
	})
	if err != nil || receipt.ExitCode != 0 {
		t.Fatalf("budget %q: %v, exit %d\n%s", gib, err, receipt.ExitCode, logs.Bytes())
	}
	return receipt
}

func TestZImageCappedCaptionChange(t *testing.T) {
	const child = "OVERGO_TEST_CAPPED_CAPTION"
	roots := testcheck.Must(dataroot.Resolve())(t)
	// The first two changing prompts from the full-stack HTTP control. Both processes open its pictures: a pass keeps
	// no note of a recording that only a second process read.
	pins := []struct{ prompt, hash string }{
		{"a hammer on a table", "450775c6c346acb730680823f58ba2d12030298ef4eb7f022de90fde916470e2"},
		{"A grey and orange fire hydrant next to a street.", "a81486ab4437d620914b7d2fe6fedbe386bc6744fefb6a9da3e1d80ca8083dd4"},
	}
	controls := make([][]byte, len(pins))
	for i, pin := range pins {
		path := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-http", "heldout", "z-held-native", strconv.Itoa(42+i)+".png")
		if controls[i] = testcheck.Must(artifact.ReadContentFile(path))(t); artifact.SHA256Hex(controls[i]) != pin.hash {
			t.Fatalf("%s is not the recorded control", path)
		}
	}
	if os.Getenv(child) == "" {
		runTurboBudget(t, "16", child+"=1")
		return
	}
	ctx := t.Context()
	files, profile, err := ResolvePackedFiles(roots.References("z-image-turbo", "f3474f68ad26d594"))
	testcheck.NoError(t, err)
	r := Request{Width: 1024, Height: 1024, Seed: 42, Steps: 8}
	s := testcheck.Must(NewFlowSession(ctx, files, testcheck.Must(profile.WithSageAttention())(t), r.Width, r.Height))(t).(*turboSession)
	defer func() { testcheck.NoError(t, s.Close()) }()
	s.hostWeights = make(map[string][]byte)
	var first *ZImageDenoiser
	for i, pin := range pins {
		r.Prompt = pin.prompt
		out := testcheck.Must(s.Draw(ctx, r))(t)
		if !bytes.Equal(turboPixels(t, r, controls[i]), turboPixels(t, r, out.PNG)) {
			t.Fatalf("%q differs from full HTTP control", pin.prompt)
		}
		if first == nil {
			first = s.denoiser
		}
	}
	if first.budget != 16<<30 || driver.ProcessPeakBytes() > first.budget || first != s.denoiser || len(s.hostWeights) != 0 || s.encoder.program == nil {
		t.Fatalf("caption change under %d retained %d host weights, reused transformer %t, encoder bound %t, peak %d", first.budget, len(s.hostWeights), first == s.denoiser, s.encoder.program != nil, driver.ProcessPeakBytes())
	}
}

func turboPixels(t *testing.T, r Request, data []byte) []byte {
	src := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
	dst := image.NewRGBA(image.Rect(0, 0, r.Width, r.Height))
	if src.Bounds() != dst.Rect {
		t.Fatal("wrong image extent", src.Bounds())
	}
	draw.Draw(dst, dst.Rect, src, image.Point{}, draw.Src)
	return dst.Pix
}
