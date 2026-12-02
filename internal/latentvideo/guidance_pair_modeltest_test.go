//go:build modeltest

package latentvideo

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/torchrng"
)

// TestAGuidedStepRunsItsTwoPassesTogether holds Wan's shared video denoiser
// step cure (video-step-cures/guidance-pair): when live free VRAM fits both
// passes, a guided step batches its prompted and unprompted passes in one
// launch with fewer kernel launches and unchanged latent output; when live
// free VRAM fits one pass but not both, the session admits single-branch
// execution and runs the two passes sequentially with the same output; and an
// unguided step (guide_scale == 1) never runs a paired launch.
func TestAGuidedStepRunsItsTwoPassesTogether(t *testing.T) {
	cudatest.Require(t)
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	profile := testcheck.Must(declaredProfile())(t)

	ditPath := filepath.Join(wanRoot, "diffusion_models", "wan2.1_t2v_1.3B_fp16.safetensors")
	umt5Path := filepath.Join(wanRoot, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
	ditCfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)

	posPrompt := "a small wooden sailboat drifting across a quiet mountain lake at sunrise, gentle ripples on the water"
	negPrompt := readWanTemplateNegativePrompt(t, testutil.FixturePath(t, "fixtures/comfy/wan-official/text_to_video_wan.json"))
	textSpec := TextConditioningSpec{
		EncoderCheckpoint:   umt5Path,
		SequenceLength:      ditCfg.TextLen,
		RelativeMaxDistance: 128,
		NormEps:             1e-6,
		Card:                true,
	}
	projWeights, projBytes, err := loadProjectionWeights(ditPath)
	testcheck.NoError(t, err)
	conditioned := testcheck.Must(textConditioningsWithWeights(t.Context(), textSpec, projWeights, projBytes, posPrompt, negPrompt))(t)
	_ = testcheck.Must(ReleaseCardEncoders(t.Context()))(t)

	geom := testcheck.Must(ditCfg.CompileLatentGeometry(33, 832, 480))(t)
	initNoise := testcheck.Must(torchrng.CPUNormal(10101, geom.Elements()))(t)
	precision := DenoiserPrecision{
		MatmulWeights:         dtype.BF16,
		RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
	}

	openSession := func() *DenoiserCUDASession {
		t.Helper()
		weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
		program := testcheck.Must(compileDenoiserProgram(
			ditCfg, weights, geom, precision, denoiserHistory{}, sampling.NormalizedAttention{},
		))(t)
		session, sessionErr := NewDenoiserCUDASession(program, 0)
		closeErr := weights.Close()
		testcheck.NoError(t, sessionErr)
		testcheck.NoError(t, closeErr)
		return session
	}

	// 1. Paired execution on full card: both guided passes run together in one launch.
	pairSession := openSession()
	defer func() {
		if pairSession != nil {
			testcheck.NoError(t, pairSession.Close())
		}
	}()
	if !pairSession.PairedReady() {
		t.Fatal("expected DenoiserCUDASession to admit paired CFG on 832x480x33 with full card free")
	}
	guidedReq := DenoiseRequest{
		Steps:         2,
		Shift:         8.0,
		GuideScale:    6.0,
		Sampler:       WanSamplerComfyUniPC,
		Schedule:      sampling.ScheduleSimple,
		CondContext:   conditioned[0].Context,
		UncondContext: conditioned[1].Context,
		InitialSample: initNoise,
		TraceSteps:    true,
	}
	beforePair := testcheck.Must(pairSession.ExecutionStats())(t)
	pairedRes := testcheck.Must(pairSession.Denoise(t.Context(), guidedReq))(t)
	afterPair := testcheck.Must(pairSession.ExecutionStats())(t)
	pairedLaunches := afterPair.KernelLaunches - beforePair.KernelLaunches
	if pairedRes.PairedSteps != 2 || pairedRes.SequentialSteps != 0 {
		t.Fatalf("paired run recorded PairedSteps=%d SequentialSteps=%d, want 2 and 0", pairedRes.PairedSteps, pairedRes.SequentialSteps)
	}

	// Unguided step (guide_scale == 1) stays single-branch even when paired is ready.
	unguidedReq := guidedReq
	unguidedReq.GuideScale = 1.0
	unguidedRes := testcheck.Must(pairSession.Denoise(t.Context(), unguidedReq))(t)
	if unguidedRes.PairedSteps != 0 || unguidedRes.SequentialSteps != 2 {
		t.Fatalf("unguided run recorded PairedSteps=%d SequentialSteps=%d, want 0 and 2", unguidedRes.PairedSteps, unguidedRes.SequentialSteps)
	}
	testcheck.NoError(t, pairSession.Close())
	pairSession = nil

	// 2. Live VRAM fallback: measure exact single vs paired admission requirements
	// and hold a temporary device allocation leaving room for single-branch but not
	// paired, proving NewDenoiserCUDASession falls back to sequential execution cleanly.
	weights := testcheck.Must(openDenoiserWeights(ditPath, ditCfg))(t)
	probeProg := testcheck.Must(compileDenoiserProgram(
		ditCfg, weights, geom, precision, denoiserHistory{}, sampling.NormalizedAttention{},
	))(t)
	testcheck.NoError(t, weights.Close())
	probeWorker := testcheck.Must(device.New(0))(t)
	defer func() { testcheck.NoError(t, probeWorker.Close()) }()
	probeExec := testcheck.Must(executor.NewWithWorker(probeWorker))(t)
	defer func() { testcheck.NoError(t, probeExec.Close()) }()

	var freeBytes uint64
	testcheck.NoError(t, probeWorker.Do(t.Context(), func(state *device.State) error {
		free, _, memErr := state.Driver.MemInfo()
		freeBytes = free
		return memErr
	}))
	// Probe paired requirement vs single requirement via CheckRetainedMemory on an
	// artificially tightened reservation: for Wan 1.3B at 832x480x33, single pass
	// needs ~4.2 GiB total (2.6 GiB weights + ~1.6 GiB workspace) while paired
	// adds ~2.0 GiB more working set. Measure exact single and paired totals first.
	singleCompiled := testcheck.Must(executor.CompileIndexed(probeProg.Head))(t)
	pairCompiled := testcheck.Must(executor.CompileIndexed(probeProg.PairHead))(t)
	singleSlot, _ := singleCompiled.Graph.OutputSlot(probeProg.Head)
	pairSlot, _ := pairCompiled.Graph.OutputSlot(probeProg.PairHead)
	singleHeadBytes := testcheck.Must(probeProg.Head.Shape.Bytes(dtype.F32))(t)
	pairHeadBytes := testcheck.Must(probeProg.PairHead.Shape.Bytes(dtype.F32))(t)
	pairKeyBytes := testcheck.Must(probeProg.pairContextKeys[0].Shape.Bytes(dtype.F32))(t)
	pairContextBytes := uint64(2*len(probeProg.pairContextKeys)) * pairKeyBytes

	// Trigger MemoryCapacityError on huge capacity to read exact single & paired deltas?
	// Even simpler: compute exact free headroom to leave (singleNeeds + 256 MiB)
	// by checking CheckRetainedMemory with a binary-searched headroom or directly
	// checking with a 1-chunk reservation that admits single and refuses paired.
	// Query live required bytes by requesting freeBytes+1 to capture Available, or
	// measure using the known single vs paired working-set gap.
	measureRequired := func(compiled *executor.IndexedGraph, slot executor.OutputSlot, caps []uint64) uint64 {
		// Adding freeBytes guarantees MemoryCapacityError whose Required = actual + bucket(freeBytes).
		// Use a fresh check: reserve freeBytes/2 is not needed; instead use a small loop.
		var low, high uint64 = 0, freeBytes
		for high-low > 64<<20 {
			mid := (low + high) / 2
			err := probeExec.CheckRetainedMemory(t.Context(), compiled.Graph, compiled.Inputs, []executor.OutputSlot{slot}, append(append([]uint64(nil), caps...), mid))
			if err != nil {
				high = mid
			} else {
				low = mid
			}
		}
		return freeBytes - low
	}
	singleReq := measureRequired(singleCompiled, singleSlot, []uint64{singleHeadBytes})
	pairReq := measureRequired(pairCompiled, pairSlot, []uint64{pairHeadBytes, pairContextBytes})
	t.Logf("live VRAM admission: free=%.2f GiB, single=%.2f GiB, paired=%.2f GiB",
		float64(freeBytes)/(1<<30), float64(singleReq)/(1<<30), float64(pairReq)/(1<<30))
	if pairReq <= singleReq {
		t.Fatalf("expected paired VRAM requirement (%d) > single (%d)", pairReq, singleReq)
	}
	// Reserve enough VRAM so remaining free lies strictly between singleReq and pairReq.
	// Add ~600 MiB slack above singleReq for CUDA context + single head + weight upload,
	// while staying below pairReq's post-weight total.
	targetRemaining := (singleReq + pairReq) / 2
	if freeBytes <= targetRemaining {
		t.Skipf("card free %.2f GiB already below target fallback window %.2f GiB", float64(freeBytes)/(1<<30), float64(targetRemaining)/(1<<30))
	}
	reserveBytes := freeBytes - targetRemaining
	reservation := testcheck.Must(probeExec.AllocateDeviceBuffer(t.Context(), reserveBytes))(t)
	defer func() {
		if reservation != nil {
			testcheck.NoError(t, reservation.Release(t.Context()))
		}
	}()

	seqSession := openSession()
	defer func() { testcheck.NoError(t, seqSession.Close()) }()
	if seqSession.PairedReady() {
		t.Fatalf("expected PairedReady() == false under tightened free VRAM (reserved %.2f GiB, remaining ~%.2f GiB)",
			float64(reserveBytes)/(1<<30), float64(targetRemaining)/(1<<30))
	}
	// Release reservation before executing sequential pass so nothing else is pinned.
	testcheck.NoError(t, reservation.Release(t.Context()))
	reservation = nil

	beforeSeq := testcheck.Must(seqSession.ExecutionStats())(t)
	seqRes := testcheck.Must(seqSession.Denoise(t.Context(), guidedReq))(t)
	afterSeq := testcheck.Must(seqSession.ExecutionStats())(t)
	seqLaunches := afterSeq.KernelLaunches - beforeSeq.KernelLaunches
	if seqRes.PairedSteps != 0 || seqRes.SequentialSteps != 2 {
		t.Fatalf("sequential fallback recorded PairedSteps=%d SequentialSteps=%d, want 0 and 2", seqRes.PairedSteps, seqRes.SequentialSteps)
	}

	// 3. Verify paired output matches sequential output and uses fewer kernel launches.
	cond0DB := testcheck.Must(testutil.LatentDecibels(pairedRes.Steps[0].CondOutput, seqRes.Steps[0].CondOutput))(t)
	uncond0DB := testcheck.Must(testutil.LatentDecibels(pairedRes.Steps[0].UncondOutput, seqRes.Steps[0].UncondOutput))(t)
	db := testcheck.Must(testutil.LatentDecibels(pairedRes.Latent, seqRes.Latent))(t)
	var maxDiff float64
	for i := range pairedRes.Latent {
		if d := math.Abs(float64(pairedRes.Latent[i] - seqRes.Latent[i])); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("guidance-pair parity: step0 cond=%.2f dB uncond=%.2f dB, final PSNR=%.2f dB, maxDiff=%g, launches paired=%d vs sequential=%d",
		cond0DB, uncond0DB, db, maxDiff, pairedLaunches, seqLaunches)
	if pairedLaunches >= seqLaunches {
		t.Errorf("paired run used %d kernel launches >= sequential %d", pairedLaunches, seqLaunches)
	}
	if cond0DB < 55.0 || uncond0DB < 55.0 {
		t.Errorf("step-0 paired branch diverged from sequential: cond=%.2f dB uncond=%.2f dB, want >= 55 dB", cond0DB, uncond0DB)
	}
	if db < 35.0 {
		t.Errorf("2-step guided paired latent diverged from sequential: %.2f dB (maxDiff=%g), want >= 35 dB", db, maxDiff)
	}
}
