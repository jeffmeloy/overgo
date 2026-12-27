package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"overgo/internal/checked"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/tokenizer"
)

func (r xmemRecord) probe(ctx context.Context, out io.Writer, m liveMemory, dir string, data map[string][]float32, products map[string]liveProducts, policy recipe.ResidencyPolicy) (read map[string][]float32, err error) {
	expected := "3dba8ceaaa798a71952436e811224a81e9b91c361b8d262e855f626e19cfff93"
	label := "FP32 residency"
	if policy == recipe.ResidencyDeviceNative {
		label = "native weights with exact products"
		expected = "fbaa197a1b51ad89695e2ac86ea7dd3bbf2018a0ccbf2625a4752f2e75c710ef"
	}
	fmt.Fprintln(out, label)
	start := time.Now()
	c, err := modelintake.PrepareInferenceCandidate(ctx, nil, dir, modelintake.SessionOverride{}, policy)
	if err != nil {
		return nil, err
	}
	if c.Definition.Model.DigestHex() != "b44924885900973b4a02010c8193404695c1ada95860869d8abde67db4388ead" || c.Definition.ID.DigestHex() != expected {
		return nil, errors.New("xmemtransfer: changed backbone or residency recipe")
	}
	loaded, err := modelrecipe.ResolveCandidateGGUF(ctx, nil, dir, hfconvert.OpenDirectory, c.Definition, c.Resolved, c.Inventory.Claim)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, loaded.Close()) }()
	fmt.Fprintf(out, "host resolve %s\n", time.Since(start))
	start = time.Now()
	runner, err := inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{})
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, runner.Close()) }()
	if policy == recipe.ResidencyDeviceNative {
		path, err := runner.Projections()
		if err != nil || path != inference.NativeProjections {
			return nil, errors.Join(err, errors.New("xmemtransfer: changed native projection path"))
		}
		path.Products = inference.ExactProducts
		if err = runner.ServeProjections(ctx, path); err != nil {
			return nil, err
		}
	}
	fmt.Fprintf(out, "load %s\n", time.Since(start))
	spec := runner.Spec()
	width, cols := int(spec.EmbeddingLength), int(spec.VocabularySize)
	if width != len(data["hidden_norm"]) || cols != 248320 {
		return nil, errors.New("xmemtransfer: unexpected model shape")
	}
	read = map[string][]float32{}
	offset := 0
	start = time.Now()
	for i, row := range m.Rows {
		ids := make([]tokenizer.TokenID, len(row.Inputs))
		for j, id := range row.Inputs {
			ids[j] = tokenizer.TokenID(id)
		}
		k := len(row.Answers[0])
		var prior []float32
		for _, arm := range []string{"disabled", "matched", "wrong"} {
			calls := 0
			logits, err := runner.ProbeLayerLogits(ctx, ids, m.Site+1, k, func(h []float32) error {
				calls++
				if len(h) != len(ids)*width || !checked.AllFinite32(h) {
					return errors.New("xmemtransfer: invalid layer input")
				}
				if arm == "disabled" {
					read["hidden"] = append(read["hidden"], h...)
					prior = read["hidden"][offset*width:]
					return nil
				}
				for j, v := range h {
					if v != prior[j] {
						return fmt.Errorf("input changed before injection at %d", j)
					}
				}
				gate, delta := r.apply(products[arm], data, h, offset)
				read[arm+".gate"] = append(read[arm+".gate"], gate...)
				read[arm+".delta"] = append(read[arm+".delta"], delta...)
				for j, v := range delta {
					h[j] += v
				}
				read[arm+".after"] = append(read[arm+".after"], h...)
				return nil
			})
			if err != nil || calls != 1 || len(logits) != k*cols || !checked.AllFinite32(logits) {
				return nil, errors.Join(err, fmt.Errorf("incomplete case %d arm %s visits %d", i, arm, calls))
			}
			read[arm+".logits"] = append(read[arm+".logits"], logits...)
		}
		offset += len(ids)
	}
	stats, err := runner.DeviceMemoryStats()
	if err != nil {
		return nil, err
	}
	fmt.Fprintf(out, "1 load, %d calls, elapsed %s peak %d\n", 3*len(m.Rows), time.Since(start), stats.PeakBytes)
	return read, nil
}
