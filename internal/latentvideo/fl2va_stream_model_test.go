//go:build modeltest

package latentvideo

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/processcontrol"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

type fl2vaPlacement struct {
	Video, Audio          [2]string
	Peak, Pinned, Uploads uint64
}

// Compare independent processes because the allocator latches its cap on first use.
// The two Euler steps exercise reuse of both staging slots across a complete pass.
func TestFL2VAStreamedVelocity(t *testing.T) {
	const output = "OVERGO_TEST_H3_PLACEMENT"
	if path := os.Getenv(output); path != "" {
		result := measureFL2VAPlacement(t)
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(result))(t), 0600))
		return
	}
	run := func(budget string) fl2vaPlacement {
		path := filepath.Join(t.TempDir(), "placement.json")
		var logs bytes.Buffer
		receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^" + t.Name() + "$"},
			Env:    append(os.Environ(), output+"="+path, "OVERGO_DEVICE_BUDGET_GIB="+budget),
			Stdout: &logs, Stderr: &logs,
		})
		if err != nil || receipt.ExitCode != 0 {
			t.Fatalf("cap %q: %v exit %d\n%s", budget, err, receipt.ExitCode, logs.Bytes())
		}
		var r fl2vaPlacement
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &r))
		t.Logf("cap %q GiB, peak RSS %d, wall %d ns, %+v", budget, receipt.PeakResidentBytes, receipt.WallNS, r)
		return r
	}
	limited, full := run("12"), run("")
	if full.Video != limited.Video || full.Audio != limited.Audio || full.Video[0] == full.Video[1] || full.Audio[0] == full.Audio[1] {
		t.Fatal("placement changed video or audio, or the second step reused the first velocity")
	}
	// The pinned suffix has to cross PCIe again on the second step.
	if limited.Peak > 12<<30 || limited.Peak >= full.Peak || limited.Pinned == 0 || limited.Uploads < full.Uploads+limited.Pinned {
		t.Fatal("missing capped transfer or peak reduction")
	}
}

func measureFL2VAPlacement(t *testing.T) fl2vaPlacement {
	ctx := t.Context()
	root := testcheck.Must(dataroot.Resolve())(t).References("minimax-h3", "74f340a66930dc5c")
	files, path := FL2VAFiles(root)
	lora := latentimage.FlowLoRA{Path: path, File: testcheck.Must(artifact.ParseID("file:sha256:c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc"))(t), Multiplier: 1, Verified: new(safetensors.FileCheck)}
	r := latentimage.FlowInputs{Video: FL2VA(true, true, true), Width: 864, Height: 480, Frames: 5, FPS: 24, Steps: 4, LoRA: &lora}
	c := testcheck.Must(latentimage.BindFlowConditioning(files, r))(t)
	// Fix the text states independently of the prompt encoder and device placement.
	noise := func(n int, seed uint64) []float32 {
		x := make([]float32, n)
		sampling.FillPlanarNormalNoise(x, seed)
		return x
	}
	var weights FL2VAWeights
	defer func() { testcheck.NoError(t, weights.Close(ctx)) }()
	open := func(seed uint64) *fl2vaDiT {
		return testcheck.Must(openFL2VADiT(ctx, &weights, files.Transformer, c, nil, noise(16*fl2vaDiTTextWidth, seed), nil, r.Width, r.Height, r.Frames))(t)
	}
	seed := uint64(41)
	if os.Getenv("OVERGO_DEVICE_BUDGET_GIB") == "" {
		seed = 40
	}
	d := open(seed)
	defer func() { testcheck.NoError(t, d.close(ctx)) }()
	video, audio := noise(d.layout.video*fl2vaDiTFeatures, 42), noise(d.layout.audio*audioChannels, 43)
	var m fl2vaPlacement
	sigmas := latentimage.DiscreteSigmas(r.Steps, 1000, FL2VA(true, true, true).Shift, false)
	// Change only the prompt, preserving its shape. Compare the warm
	// prediction with the fresh streamed one in the other process.
	var extra uint64
	if d.stream == nil {
		before := testcheck.Must(d.session.Stats())(t)
		first, _, err := d.predict(ctx, video, audio, sigmas[0])
		testcheck.NoError(t, err)
		session := d.session
		testcheck.NoError(t, d.finish(ctx, &weights, true))
		d = open(41)
		after := testcheck.Must(d.session.Stats())(t)
		// The capped process has only one prompt. Compare both placements
		// over the same initial load and two Euler steps.
		extra = after.Execution.HostToDeviceBytes - before.Execution.HostToDeviceBytes
		if d.session != session || extra >= before.StaticBytes {
			t.Fatalf("reloaded transformer: %v then %v", before, after)
		}
		m.Video[0] = artifact.SHA256Hex(driver.Bytes(first))
	}
	for i := range m.Video {
		dv, da, err := d.predict(ctx, video, audio, sigmas[i])
		testcheck.NoError(t, err)
		if i == 0 && m.Video[0] == artifact.SHA256Hex(driver.Bytes(dv)) {
			t.Fatal("reused the previous prompt")
		}
		m.Video[i], m.Audio[i] = artifact.SHA256Hex(driver.Bytes(dv)), artifact.SHA256Hex(driver.Bytes(da))
		for j, v := range dv {
			video[j] += v * (sigmas[i+1] - sigmas[i])
		}
		for j, v := range da {
			audio[j] += v * (sigmas[i+1] - sigmas[i])
		}
	}
	stats := testcheck.Must(d.session.Stats())(t)
	m.Peak, m.Pinned, m.Uploads = driver.ProcessPeakBytes(), stats.Device.PinnedHostBytes, stats.Execution.HostToDeviceBytes-extra
	return m
}

func TestFL2VAFirstPromptPlacement(t *testing.T) {
	ctx := t.Context()
	files, path := FL2VAFiles(testcheck.Must(dataroot.Resolve())(t).References("minimax-h3", "74f340a66930dc5c"))
	files.Tokenizer = testcheck.Must(fl2vaTokenizer())(t)
	o := FL2VAOutput{files: files, profile: FL2VA(true, true, true), weights: new(FL2VAWeights),
		lora: latentimage.FlowLoRA{Path: path, File: testcheck.Must(artifact.ParseID("file:sha256:c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc"))(t), Multiplier: 1, Verified: new(safetensors.FileCheck)}}
	defer func() { testcheck.NoError(t, o.weights.Close(ctx)) }()
	v := SourceVideo{Width: 864, Height: 480, Frames: 56, Channels: 3}
	p := testcheck.Must(o.prepare(ctx, FL2VAClip{Prompt: "A red cup on the table.", Seed: 42, Video: v, Format: webmClip}))(t)
	s := o.weights.transformer.session
	if os.Getenv("OVERGO_DEVICE_BUDGET_GIB") != "" {
		if s != nil {
			t.Fatal("placed full transformer on capped device")
		}
		return
	}
	if s == nil || s.StaticBytes() == 0 {
		t.Fatal("first prompt left the full transformer upload to sampling")
	}
	before := testcheck.Must(s.Stats())(t)
	d := testcheck.Must(openFL2VADiT(ctx, o.weights, files.Transformer, p.conditioning, p.keys, p.hidden, p.tags, v.Width, v.Height, v.Frames))(t)
	defer func() { testcheck.NoError(t, d.close(ctx)) }()
	after := testcheck.Must(d.session.Stats())(t)
	if d.session != s || after.Execution.HostToDeviceBytes-before.Execution.HostToDeviceBytes >= before.StaticBytes {
		t.Fatal("sampling reloaded the transformer")
	}
}
