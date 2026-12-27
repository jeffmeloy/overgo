package latentimage

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
)

func verifyMOSSGeneration(ctx context.Context, root, name string, id artifact.ID, source *safetensors.Source, tolerances map[string]mossStageTolerance, output io.Writer) error {
	metadata := map[string]string{}
	for _, m := range source.Metadata {
		metadata = m
	}
	request := Request{Prompt: metadata["prompt"], NegativePrompt: metadata["negative_prompt"]}
	var err error
	for key, target := range map[string]*int{"width": &request.Width, "height": &request.Height, "steps": &request.Steps} {
		*target, err = strconv.Atoi(metadata[key])
		if err != nil {
			return err
		}
	}
	request.Seed, err = strconv.ParseInt(metadata["seed"], mossMetadataRadix, mossSeedBits)
	if err != nil {
		return err
	}
	return compareGeneration(ctx, root, name, "", request, id, source, tolerances, output)
}

func compareGeneration(ctx context.Context, root, name, prefix string, request Request, id artifact.ID, source *safetensors.Source, tolerances map[string]mossStageTolerance, output io.Writer) error {
	profile, err := ResolveProfile(root)
	if err != nil {
		return err
	}
	generator, err := LoadGenerator(ctx, root, profile, request)
	if err != nil {
		return err
	}
	defer generator.Close()
	check := mossGenerationCheck{
		name: name, prefix: prefix, id: id, source: source, tolerances: tolerances,
		report: json.NewEncoder(output), first: make(map[string]mossComparison),
	}
	var imageHash [sha256.Size]byte
	for pass := range tensor.PairedExtent {
		if pass != 0 {
			if err = generator.Reset(ctx, request); err != nil {
				return err
			}
		}
		check.pass = pass
		generator.observe = check.observe
		session, e := generator.prepare(ctx, request)
		if e != nil {
			return e
		}
		session, e = generator.integrate(ctx, session)
		if e != nil {
			return e
		}
		image, e := generator.decode(ctx, session)
		if e != nil {
			return e
		}
		if err = check.complete(); err != nil {
			return err
		}
		content, e := PNGContent(image)
		if e != nil {
			return e
		}
		hash := sha256.Sum256(content.Data)
		if pass != 0 && imageHash != hash {
			return fmt.Errorf("MOSS generation PNG repeat differs")
		}
		imageHash = hash
		if err = check.report.Encode(map[string]any{"stage": "generation-image", "case": name, "pass": pass, "image": content.Descriptor.ID, "repeat_equal": true, "failed": 0}); err != nil {
			return err
		}
	}
	return nil
}

type mossComparison struct {
	hash                    [sha256.Size]byte
	values, failed, unequal int
	worst                   float64
}

type mossGenerationCheck struct {
	name, prefix string
	id           artifact.ID
	source       *safetensors.Source
	tolerances   map[string]mossStageTolerance
	report       *json.Encoder
	pass         int
	first        map[string]mossComparison
}

func (c *mossGenerationCheck) observe(boundary string, actual []float32) error {
	item, ok := c.source.Tensors[c.prefix+boundary]
	if !ok {
		return fmt.Errorf("generation reference lacks %s", boundary)
	}
	result, seen := c.first[boundary]
	if seen != (c.pass != 0) {
		return fmt.Errorf("unexpected or duplicate MOSS boundary %s/%s on pass %d", c.name, boundary, c.pass)
	}
	// The reference is pinned for both draws. Only identical observations
	// can reuse its comparison. Recompute mismatches for the failure report.
	hash := sha256.Sum256(driver.Bytes(actual))
	repeat := c.pass == 0 || result.values == len(actual) && result.hash == hash
	if c.pass == 0 || !repeat {
		var want []float32
		tolerance, ok := c.tolerances[item.DType]
		if item.DType == "I64" {
			raw, e := io.ReadAll(item.Reader())
			if e != nil {
				return e
			}
			size := binary.Size(int64(0))
			if len(raw) != len(actual)*size {
				return fmt.Errorf("generation token extent differs")
			}
			want = make([]float32, len(actual))
			for i := range want {
				want[i] = float32(int64(binary.LittleEndian.Uint64(raw[i*size:])))
			}
			tolerance, ok = mossStageTolerance{}, true
		} else {
			var e error
			want, e = safetensors.ReadF32(item)
			if e != nil {
				return e
			}
		}
		if !ok {
			return fmt.Errorf("generation tolerance missing for %s", item.DType)
		}
		if mossExactBoundary(boundary) {
			tolerance = mossStageTolerance{}
		}
		result = mossComparison{hash: hash, values: len(want)}
		result.failed, result.unequal, result.worst = compareMOSSValues(actual, want, tolerance)
	}
	if err := c.report.Encode(map[string]any{
		"stage": "generation", "case": c.name, "boundary": boundary, "reference": c.id,
		"pass": c.pass, "values": result.values, "failed": result.failed, "unequal": result.unequal,
		"max_abs": result.worst, "repeat_checked": c.pass != 0, "repeat_equal": repeat,
	}); err != nil {
		return err
	}
	if !mossBoundaryAccepted(boundary, result.failed, result.unequal, repeat) {
		return fmt.Errorf("MOSS generation violates frozen comparison in %s/%s", c.name, boundary)
	}
	if c.pass == 0 {
		c.first[boundary] = result
	} else {
		delete(c.first, boundary)
	}
	return nil
}

func (c *mossGenerationCheck) complete() error {
	if c.pass != 0 {
		for boundary := range c.first {
			return fmt.Errorf("MOSS generation omitted repeat of %s/%s", c.name, boundary)
		}
		return nil
	}
	for key := range c.source.Tensors {
		boundary, ok := strings.CutPrefix(key, c.prefix)
		if !ok {
			continue
		}
		if strings.HasPrefix(boundary, "prediction.") || strings.HasPrefix(boundary, "velocity.") || strings.HasPrefix(boundary, "latents.") || strings.HasPrefix(boundary, "schedule.") || boundary == "pixels" || boundary == "initial_latents" || strings.HasPrefix(boundary, "conditioning.") && !strings.HasSuffix(boundary, ".mask") {
			if _, ok := c.first[boundary]; !ok {
				return fmt.Errorf("MOSS generation omitted %s", boundary)
			}
		}
	}
	return nil
}
