//overgo:runtime-inputs caller

package main

// Device mode: takes the RxBrain routed-LM terminal (final RMSNorm + lm_head
// vocab projection + argmax) onto the CUDA device through overgo's generic
// executor (OpRMSNorm + OpMultiply + OpMulMat + OpTopK, native-BF16 head
// residency), and asserts device == host-graph == routedlm-host == golden on
// the canonical bridgev2 case. This is the decode-critical vocab projection:
// the dominant per-token GEMM (hidden 2048 -> vocab 120818, BF16). The full
// 32-layer decode stack + vision tower remain host-only (see report).

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/executor"
	"overgo/internal/routedlm"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/vqaserve"
)

// vqaDevice: device terminal parity + measurement.
func vqaDevice(l *campaignContext) error {
	ctx := context.Background()
	l.Log("DEVICE terminal parity START")

	cfg, err := routedlm.LoadConfig(l.modelDir, vqaserve.Binding())
	if err != nil {
		return err
	}
	src, err := safetensors.OpenSource(l.modelDir)
	if err != nil {
		return err
	}
	defer src.Close()
	terminal, err := routedlm.LoadTerminalWeights(src, cfg, vqaserve.Binding())
	if err != nil {
		return err
	}
	H, vocab := cfg.HiddenSize, cfg.VocabSize
	eps := float32(cfg.RMSNormEps)

	// layer31 golden output -> last row (the decode-relevant terminal input).
	lg, err := loadGoldenJSON[motGolden](l.fixturesDir, "rxbrain_vqa_mot_layer31_output_golden.json")
	if err != nil {
		return err
	}
	layer31, err := loadTensorAsset(l.fixturesDir, lg.LayerOutputAsset, lg.MoTTensors["layer31_output"])
	if err != nil {
		return err
	}
	if len(layer31)%H != 0 {
		return fmt.Errorf("layer31 len %d not divisible by hidden %d", len(layer31), H)
	}
	rows := len(layer31) / H
	lastRow := append([]float32(nil), layer31[(rows-1)*H:rows*H]...)
	normWeight := terminal.FinalNorm[tensor.FirstOffset]

	tg, err := loadGoldenJSON[terminalGolden](l.fixturesDir, "rxbrain_vqa_terminal_golden.json")
	if err != nil {
		return err
	}
	dg, err := loadGoldenJSON[decodeStepsGolden](l.fixturesDir, "rxbrain_vqa_decode_steps_golden.json")
	if err != nil {
		return err
	}

	// Head: raw BF16 bytes (device residency) + F32 dequant (host reference).
	if terminal.Head.DType != "BF16" {
		return fmt.Errorf("device terminal: head dtype %s, want BF16", terminal.Head.DType)
	}
	headBytes := make([]byte, terminal.Head.Size())
	if _, err := terminal.Head.ReadAt(headBytes, tensor.FirstOffset); err != nil {
		return fmt.Errorf("device terminal: head read: %w", err)
	}
	headF32 := make([]float32, vocab*H)
	for i := range headF32 {
		headF32[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(headBytes[i*2:])) << 16)
	}

	headShape := tensor.MustShape(uint64(H), uint64(vocab)) // ggml [K=hidden, M=vocab]
	rowShape := tensor.MustShape(uint64(H), tensor.SingletonExtent)
	normShape := tensor.MustShape(uint64(H))

	// ---- host reference graph (F32 head) -----------------------------------
	rb := tensor.NewBuilder()
	rRow := rb.Input("hidden", dtype.F32, rowShape)
	rNorm := rb.Input("norm", dtype.F32, normShape)
	rHead := rb.Input("head", dtype.F32, headShape)
	rFinal := rb.WeightedRMSNorm(rRow, rNorm, eps)
	rLogits := rb.MulMat(rHead, rFinal)
	rTop := rb.TopK(rLogits, tensor.SingletonExtent)
	refOut, err := reference.Execute([]*tensor.Tensor{rLogits, rTop}, map[*tensor.Tensor]reference.Value{
		rRow:  {Shape: rowShape, Data: lastRow},
		rNorm: {Shape: normShape, Data: normWeight},
		rHead: {Shape: headShape, Data: headF32},
	})
	if err != nil {
		return fmt.Errorf("device terminal: reference execute: %w", err)
	}
	hostLogits := refOut[rLogits].Data
	if len(refOut[rTop].Data) != 1 {
		return fmt.Errorf("host terminal: expected a single top token")
	}
	hostTop := int(refOut[rTop].Data[0])

	// ---- device graph (native-BF16 head residency) -------------------------
	worker, err := device.New(device.DefaultOrdinal())
	if err != nil {
		return fmt.Errorf("device terminal: worker: %w", err)
	}
	defer worker.Close()
	exe, err := executor.NewWithWorker(worker)
	if err != nil {
		return fmt.Errorf("device terminal: executor: %w", err)
	}
	defer exe.Close()

	allocations := device.NewAllocationSet(worker)
	defer func() { _ = allocations.Close(ctx) }()

	db := tensor.NewBuilder()
	dRow := db.Input("hidden", dtype.F32, rowShape)
	dNorm := db.Input("norm", dtype.F32, normShape)
	dHead := db.Input("head", dtype.BF16, headShape)
	dFinal := db.WeightedRMSNorm(dRow, dNorm, eps)
	dLogits := db.MulMat(dHead, dFinal)
	dTop := db.TopK(dLogits, tensor.SingletonExtent)
	compiled, err := executor.Compile(dLogits, dTop)
	if err != nil {
		return fmt.Errorf("device terminal: compile: %w", err)
	}
	hostFeeds := map[*tensor.Tensor]reference.Value{
		dRow:  {Shape: rowShape, Data: lastRow},
		dNorm: {Shape: normShape, Data: normWeight},
	}
	devInputs := compiled.NewDeviceInputs()
	if err := vqaserve.BindFeed(ctx, &allocations, devInputs, dHead, headBytes); err != nil {
		return fmt.Errorf("device terminal: head upload: %w", err)
	}
	devOut, err := exe.ExecuteCompiled(ctx, compiled, hostFeeds, devInputs)
	if err != nil {
		return fmt.Errorf("device terminal: device execute: %w", err)
	}
	devLogits := devOut[dLogits].Data
	if len(devOut[dTop].Data) != 1 {
		return fmt.Errorf("device terminal: expected a single top token")
	}
	devTop := int(devOut[dTop].Data[0])
	// ---- exactness ---------------------------------------------------------
	worstDH, err := tg.LastLogits.compareTerminal(hostLogits, devLogits, vocab)
	if err != nil {
		return err
	}
	if devTop != hostTop || devTop != dg.FirstToken || devTop != tg.LastLogits.TopIndex[0] {
		return fmt.Errorf("device top token %d, host %d, golden first %d, terminal top %d", devTop, hostTop, dg.FirstToken, tg.LastLogits.TopIndex[0])
	}

	// ---- measurement -------------------------------------------------------
	budget := measurement(measureTerminal)
	perCall, err := measure(budget, func() error {
		_, err := exe.ExecuteCompiled(ctx, compiled, hostFeeds, devInputs)
		return err
	})
	if err != nil {
		return err
	}
	l.Log(fmt.Sprintf("DEVICE terminal EXACT top=%d (golden first=%d) dev-vs-host worst|d|=%.3e",
		devTop, dg.FirstToken, worstDH))
	l.Log(fmt.Sprintf("DEVICE terminal MEASURE proj=%.3fms/token head_resident=%.0fMiB",
		float64(perCall.Microseconds())/1000.0, float64(len(headBytes))/(1<<20)))
	l.Log("DEVICE terminal LANE GREEN")
	return nil
}

// compareTerminal checks the two implementations against the independent
// golden. Agreement with one another alone cannot establish parity.
func (g logitsGolden) compareTerminal(host, device []float32, vocab int) (float64, error) {
	if vocab <= 0 || len(host) != vocab || len(device) != vocab || len(g.Shape) != 1 || g.Shape[0] != vocab {
		return 0, fmt.Errorf("terminal: %d host and %d device logits for %d tokens, reference shape %v", len(host), len(device), vocab, g.Shape)
	}
	ids := g.indices()
	h, d := make([]float32, len(ids)), make([]float32, len(ids))
	for i, id := range ids {
		if id < 0 || id >= vocab {
			return 0, fmt.Errorf("terminal: logit index %d out of range", id)
		}
		h[i], d[i] = host[id], device[id]
	}
	if err := g.check("host last_logits", h, acceptTerminal); err != nil {
		return 0, err
	}
	if err := g.check("device last_logits", d, acceptTerminal); err != nil {
		return 0, err
	}
	return worstAbs(h, d), nil
}
