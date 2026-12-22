package oscillatorimage

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/pytorchzip"
)

// loadCIFAR implements the dense Euler recipe in build_cifar10_model,
// github.com/unconv-ai/Un-0@75243cab846c092527734925c2433b556f5e5ee7/un0/model.py (MIT).
// Unconventional, Inc. publishes the weights at huggingface.co/un-ai/Un-0
// revision 8b2f34a8d4ad2b0610ffe84835ae0d0855180d35 under CC BY-NC 4.0.
func loadCIFAR(path string) (*Model, error) {
	catalog, err := pytorchzip.ReadCatalog(path)
	if err != nil {
		return nil, fmt.Errorf("oscillatorimage: CIFAR-10 checkpoint: %w", err)
	}
	facts := catalog.Scalars
	n, _ := facts["n_oscillators"].(int64)
	nc, _ := facts["n_conditional_oscillators"].(int64)
	steps, _ := facts["num_steps"].(int64)
	relative, _ := facts["relativization"].(string)
	if facts["dataset"] != "uoft-cs/cifar10" || facts["parameterization"] != "standard" ||
		facts["resolved_main_coupling_backend"] != "dense" || facts["solver"] != "euler" ||
		n != 1024 || nc != 8 || steps != 10 || relative != "mean_relative" {
		return nil, fmt.Errorf("oscillatorimage: unsupported CIFAR-10 checkpoint configuration")
	}
	// The release leaves encoding and decoder_in_channels unset. The builder packs
	// both sine and cosine into a 4x4 plane and halves width to a floor of 32.
	cfg := Config{
		ModelType: "un0", N: int(n), NCond: int(nc), NClasses: 10, InH: 4, InW: 4, OutChannels: 3,
		NumSteps: int(steps), Dt: 1 / float64(steps), KScale: 1, KCondScale: 1, KDriveScale: 1,
		Relativization: relative, Encoding: "sin_cos", TanhOut: true,
	}
	cfg.InChannels = cfg.readoutWidth() / (cfg.InH * cfg.InW)
	if encoding := facts["encoding"]; encoding != nil && encoding != cfg.Encoding {
		return nil, fmt.Errorf("oscillatorimage: unsupported CIFAR-10 encoding %v", encoding)
	}
	if width := facts["decoder_in_channels"]; width != nil && width != int64(cfg.InChannels) {
		return nil, fmt.Errorf("oscillatorimage: CIFAR-10 decoder width %v disagrees with readout", width)
	}
	m := &Model{Namespace: cfg.ModelType, Slope: decoderNegativeSlope, torchPhases: true}
	const dynamics = "dynamics._orig_mod."
	const decoder = "decoder._orig_mod."
	// Optimizer state repeats step, exp_avg and exp_avg_sq for every parameter.
	// Only model tensors enter the unique-name binder.
	var weights []pytorchzip.TensorMeta
	for _, meta := range catalog.Tensors {
		if strings.HasPrefix(meta.Name, dynamics) || strings.HasPrefix(meta.Name, decoder) {
			weights = append(weights, meta)
		}
	}
	var names []string
	var shapes [][]int64
	var dest []*[]float32
	add := func(name string, dst *[]float32, shape ...int64) {
		names = append(names, name)
		shapes = append(shapes, shape)
		dest = append(dest, dst)
	}
	add(dynamics+"omega", &m.Omega, 1, n)
	add(dynamics+"K", &m.K, n, n)
	add(dynamics+"omega_cond", &m.OmegaCond, 1, nc)
	add(dynamics+"K_cond", &m.KCond, nc, nc)
	add(dynamics+"K_drive", &m.Drive, int64(cfg.NClasses), n, nc)
	conv := func(name string, w, b *[]float32, in, out int) {
		add(decoder+name+".weight", w, int64(out), int64(in), convKernel, convKernel)
		add(decoder+name+".bias", b, int64(out))
	}
	cin := cfg.InChannels
	m.Blocks = make([]DecoderBlock, 3)
	for i := range m.Blocks {
		block := &m.Blocks[i]
		block.Cout = max(cin/2, 32)
		cfg.BlockChannels = append(cfg.BlockChannels, block.Cout)
		net := fmt.Sprintf("cascade.%d.net.", i)
		conv(net+"1", &block.W1, &block.B1, cin, block.Cout)
		conv(net+"3", &block.W2, &block.B2, block.Cout, block.Cout)
		cin = block.Cout
	}
	conv("to_output", &m.ToOutW, &m.ToOutB, cin, cfg.OutChannels)
	bindings, err := pytorchzip.CompileBindings(weights, names)
	if err != nil {
		return nil, err
	}
	if len(weights) != len(names) {
		return nil, fmt.Errorf("oscillatorimage: unexpected CIFAR-10 model tensors")
	}
	reader, err := pytorchzip.Open(path)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	for i, binding := range bindings {
		meta := binding.Meta
		if meta.DType != pytorchzip.Float32StorageClass() || !slices.Equal(meta.Shape, shapes[i]) {
			return nil, fmt.Errorf("oscillatorimage: %s has %s %v, want float32 %v", meta.Name, meta.DType, meta.Shape, shapes[i])
		}
		if *dest[i], err = reader.ReadBinding(binding); err != nil {
			return nil, err
		}
	}
	m.Cfg = cfg
	return m, validate(cfg)
}
