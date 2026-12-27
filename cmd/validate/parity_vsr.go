package main

import (
	"context"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/hostmath"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
)

// The upstream 7bbb6024 GGUF loader ran five 24 fps frames on CUDA at
// seed 42. Diffusers 0.42.0 replayed its predictions on CPU, matching
// every second model input before saving the final BF16 samples.
func kandinskyVSRParity(flags *flag.FlagSet, args []string) (err error) {
	root := flags.String("model", "Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF", "bundle whose scheduler, transformer and VAE settings the captured predictions use")
	transformer := flags.Bool("transformer", false, "also compare seeded starting samples and both Q8_0 CUDA transformer evaluations")
	codec := flags.Bool("codec", false, "also run CUDA K-VAE encoding on source frames and decoding on captured PiFlow outputs")
	live := flags.Bool("latents", false, "also run the 2x and 4x latent upscalers on CUDA from recorded K-VAE means")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *root == "" {
		return errors.New("expected an optional -model directory for video SR replay")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	model := roots.ResolveModelPath(*root)
	var dit *latentvideo.VSRDenoiser
	var bank latentvideo.VSRUpscaler
	var vae latentvideo.VSRCodec
	defer func() { err = errors.Join(err, bank.Close(), vae.Close()) }()
	for _, component := range []struct {
		enabled      bool
		name, digest string
	}{
		{*transformer, "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf", "c89c35dfcf858cd72c494adad7561a456b1641681b628f7c85ebf1e9f180ea75"},
		{*live, "latent_upscaler/diffusion_pytorch_model.safetensors", "ee43faf02cda418cf368a9c391e27f90045b440d16088ad0c3d1a04b763dcd91"},
		{*codec, "vae/diffusion_pytorch_model.safetensors", "76460024619d6be1618bea3d676b0164f597106f0a518cae306f71b66433266e"},
	} {
		if !component.enabled {
			continue
		}
		path := dataroot.ReadPath(filepath.Join(model, component.name))
		id, err := artifact.IdentifyFile(artifact.KindFile, path)
		if err != nil || id.DigestHex() != component.digest {
			return errors.Join(err, fmt.Errorf("video SR requires the 5932d053 %s weights", component.name))
		}
	}
	for _, c := range []struct{ name, digest string }{
		{"scheduler/scheduler_config.json", "87ee87edb6683c2044bca8776d40fd8d3ee55f03e4b5a347f01b0f79d05fb99f"},
		{"transformer/config.json", "9771f94254e0772531d2dec4ce7eb5781a883733d0be79dc1f6e18ff2f8e9509"},
		{"vae/config.json", "48e9f4a5f8e911d6abf37126d46de0527e9b32c97df150b0eed046bbeb5d6f9c"},
	} {
		raw, err := artifact.ReadContentFile(dataroot.ReadPath(filepath.Join(model, c.name)))
		if err != nil || artifact.SHA256Hex(raw) != c.digest {
			return errors.Join(err, fmt.Errorf("video SR reference requires the 5932d053 version of %s", c.name))
		}
	}
	dir := roots.References("kandinsky-vsr", "7bbb6024f9a06b34d40103fc11df562a96e2c03f")
	load := func(name, digest string, rgb []byte) (values map[string][]float32, err error) {
		src, err := safetensors.OpenFile(dataroot.ReadPath(filepath.Join(dir, name+".safetensors")))
		if err != nil {
			return nil, err
		}
		defer func() { err = errors.Join(err, src.Close()) }()
		sums, err := src.ShardDigests()
		if err != nil || len(sums) != 1 || hex.EncodeToString(sums[0].Digest[:]) != digest {
			return nil, errors.Join(err, fmt.Errorf("changed video SR capture %s", name))
		}
		if len(rgb) > 0 {
			source := src.Tensors["source"]
			if source.Size() != int64(len(rgb)) {
				return nil, fmt.Errorf("unexpected video SR source length %d", source.Size())
			}
			if err := source.ReadPayload(rgb, 0); err != nil {
				return nil, err
			}
		}
		data, err := src.MaterializeF32(safetensors.F32Selection{Keep: func(key string) bool {
			return key != "source" && (*live || (*codec || key != "encoder_0") && (*transformer || !strings.HasPrefix(key, "upscaled_")))
		}})
		return data.Values, err
	}
	final, err := load("piflow", "c7f33017d91d05800588af9b4dd83757b394ade607434d4064bc5301ddc984c7", nil)
	if err != nil {
		return err
	}
	var fp16 map[string][]float32
	if *codec {
		// Same upstream decoder on the same six final samples, with FP16
		// arithmetic. Measure the precision spread independently per tile.
		fp16, err = load("decoder-fp16", "6e6304a534688aca81a9b784f0c88fc7c0b3fe6ea308caa4e305ccc32a8739a1", nil)
		if err != nil {
			return err
		}
	}
	for _, tc := range []struct {
		name, digest        string
		tiles, side, output int
		scale               float64
	}{
		{"x2", "03500366a08b7e7da405d2d448fa2447e48dfaf09599ae2aef7204249854ed1e", 1, 256, 512, 2},
		{"x2.25", "20cdd03649caf7717dcd32a124552ed9b5a4d63a690afcc9a6456bdb23a5f81a", 4, 256, 576, 2.25},
		{"x4", "9bc0b735d414ce5a1c511f154c6efbee82be5a31f25c40b637e9af5ee92cb4dc", 1, 128, 512, 4},
	} {
		shape := media.MP4Shape{Frames: 5, FPS: 24, Width: tc.side, Height: tc.side}
		var rgb []byte
		if *codec {
			rgb = make([]byte, shape.Frames*shape.Width*shape.Height*media.RGBChannels)
		}
		ref, err := load(tc.name, tc.digest, rgb)
		if err != nil {
			return err
		}
		ctx := context.Background()
		posterior := ref["encoder_0"]
		mean := posterior[:len(posterior)/2]
		if *codec {
			got, err := vae.Encode(ctx, model, shape, tc.scale, rgb)
			if err != nil {
				return err
			}
			rms, peak := vsrError(got, mean, 1)
			if !(rms <= roundoff.BF16Epsilon && peak <= roundoff.BF16Epsilon) {
				return fmt.Errorf("%s encoder relative RMS %g peak %g", tc.name, rms, peak)
			}
			fmt.Fprintf(flags.Output(), "video SR encoder %s: values=%d, relative RMS=%g, relative peak=%g\n", tc.name, len(got), rms, peak)
		}
		if *live {
			var worst, largest float64
			seen := 0
			err = bank.Upscale(ctx, model, shape, tc.scale, mean, func(got []float32) error {
				want := ref[fmt.Sprintf("upscaled_%d", seen)]
				const channels = 64
				rms, peak := vsrError(got, want, channels)
				worst, largest = max(worst, rms), max(largest, peak)
				if !(worst <= roundoff.BF16Epsilon && largest <= roundoff.BF16Epsilon) {
					return fmt.Errorf("%s tile %d latent relative RMS %g peak %g", tc.name, seen, worst, largest)
				}
				seen++
				return nil
			})
			if err != nil {
				return err
			}
			if seen != tc.tiles {
				return fmt.Errorf("%s upscaled %d tiles, expected %d", tc.name, seen, tc.tiles)
			}
			fmt.Fprintf(flags.Output(), "video SR CUDA %s: tiles=%d, worst relative RMS=%g, relative peak=%g\n", tc.name, seen, worst, largest)
		}
		if *transformer && dit == nil {
			dit, err = latentvideo.NewVSRDenoiser(ctx, model, shape, tc.scale)
			if err != nil {
				return err
			}
			defer func() { err = errors.Join(err, dit.Close()) }()
		}
		tile, n := 0, 0
		var peak float64
		err = latentvideo.BlendVSR(ctx, shape, tc.scale, func(rect image.Rectangle) ([]float32, error) {
			// The 288-square intermediate at 2.25x covers 256-square
			// inputs at the four corners in row-major order.
			if tile >= tc.tiles || rect.Min != image.Pt(tile%2*32, tile/2*32) || rect.Size() != image.Pt(tc.side, tc.side) {
				return nil, fmt.Errorf("unexpected tile %v on %s", rect, tc.name)
			}
			step := 0
			read := func(name string) []float32 { return ref[fmt.Sprintf("%s_%d", name, 2*tile+step)] }
			if *transformer {
				const channels = 64
				up := ref[fmt.Sprintf("upscaled_%d", tile)]
				initial, err := dit.Initial(hostmath.Transpose2D(up, channels, len(up)/channels), 42, tile)
				if err != nil {
					return nil, err
				}
				rms, peak := vsrError(initial, read("input"), 1)
				if !(rms <= roundoff.BF16Epsilon*roundoff.BF16Epsilon && peak <= roundoff.BF16Epsilon) {
					return nil, fmt.Errorf("%s tile %d seeded input relative RMS %g peak %g", tc.name, tile, rms, peak)
				}
				fmt.Fprintf(flags.Output(), "video SR noise %s tile %d: relative RMS=%g, relative peak=%g\n", tc.name, tile, rms, peak)
			}
			result, err := latentvideo.WalkVSR(ctx, read("input"), func(time float32, x []float32) ([]float32, error) {
				if step >= 2 || time != read("time")[0] || !slices.Equal(x, read("input")) {
					return nil, fmt.Errorf("%s tile %d changed the network input at step %d", tc.name, tile, step)
				}
				v := read("flow")
				if *transformer {
					// Keep the existing bitwise rollout independent of prediction
					// error. Compare every live velocity on the exact captured input.
					got, err := dit.Predict(ctx, time, x)
					if err != nil {
						return nil, err
					}
					rms, peak := vsrError(got, v, 1)
					if !(rms <= roundoff.BF16Epsilon && peak <= 2*roundoff.BF16Epsilon) {
						return nil, fmt.Errorf("%s tile %d step %d velocity relative RMS %g peak %g", tc.name, tile, step, rms, peak)
					}
					fmt.Fprintf(flags.Output(), "video SR velocity %s tile %d step %d: relative RMS=%g, relative peak=%g\n", tc.name, tile, step, rms, peak)
				}
				step++
				return v, nil
			})
			if err != nil {
				return nil, err
			}
			if step != 2 || !slices.Equal(result, final[fmt.Sprintf("%s_%d", tc.name, tile)]) {
				return nil, fmt.Errorf("%s tile %d changed the final sample after %d calls", tc.name, tile, step)
			}
			decoded := ref[fmt.Sprintf("decoder_%d", tile)]
			if *codec {
				got, err := vae.Decode(ctx, model, shape, tc.scale, result)
				if err != nil {
					return nil, err
				}
				key := fmt.Sprintf("%s_%d", tc.name, tile)
				rms, peak := vsrError(got, decoded, 1)
				controlRMS, controlPeak := vsrError(fp16[key], decoded, 1)
				if !(rms <= controlRMS && peak <= controlPeak && controlRMS < math.Inf(1) && controlPeak < math.Inf(1)) {
					return nil, fmt.Errorf("%s decoder relative RMS %g peak %g, FP16 spread %g %g", key, rms, peak, controlRMS, controlPeak)
				}
				fmt.Fprintf(flags.Output(), "video SR decoder %s: values=%d, relative RMS=%g, relative peak=%g, FP16 spread=%g %g\n", key, len(got), rms, peak, controlRMS, controlPeak)
			}
			// Keep the blend check independent of the codec's BF16 rounding.
			tile++
			return decoded, nil
		}, func(i int, frame []float32, h, w int) error {
			if i != n || h != tc.output || w != tc.output || len(frame) != h*w*media.RGBChannels || i >= shape.Frames {
				return fmt.Errorf("%s unexpected frame %d at %dx%d", tc.name, i, w, h)
			}
			expected := ref["result_0"][i*len(frame):]
			for j, value := range frame {
				peak = max(peak, math.Abs(float64(value-expected[j])))
			}
			n++
			return nil
		})
		if err != nil {
			return err
		}
		// Two weighted sums per tile plus window rounding and normalization.
		if n != shape.Frames || tile != tc.tiles || !(peak <= float64(4*tile+4)*roundoff.F32Epsilon) {
			return fmt.Errorf("%s reconstructed %d tiles, %d frames, peak RGB error %g", tc.name, tile, n, peak)
		}
		fmt.Fprintf(flags.Output(), "video SR replay %s: tiles=%d, exact BF16 updates=%d, frames=%d, peak RGB error=%g\n", tc.name, tile, 2*tile, n, peak)
	}
	return nil
}

// The latent upscaler returns channels last. For the channel-first
// encoder and decoder a single contiguous plane needs no permutation.
func vsrError(got, want []float32, channels int) (float64, float64) {
	if len(got) == 0 || len(got) != len(want) || len(got)%channels != 0 {
		return math.Inf(1), math.Inf(1)
	}
	var sum, energy, peak, magnitude float64
	for i, v := range got {
		target := float64(want[(i%channels)*(len(want)/channels)+i/channels])
		diff := float64(v) - target
		sum += diff * diff
		energy += target * target
		peak = max(peak, math.Abs(diff))
		magnitude = max(magnitude, math.Abs(target))
	}
	return math.Sqrt(sum / energy), peak / magnitude
}
