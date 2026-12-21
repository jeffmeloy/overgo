package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/gguf"
	"overgo/internal/inference"
	"overgo/internal/latentimage"
	"overgo/internal/model"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/tokenizer"
)

// prepareQwen4 reuses the MOSS renderer, checking the donor's own vocabulary
// on the rendered bytes, including the empty prompt and special tokens.
func prepareQwen4(ctx context.Context, roots dataroot.Roots, store *overgodb.Store, q pilot.QualifiedRelease, native *latentimage.ConditioningEncoder, build string, operation artifact.ID) (err error) {
	const name = "Qwen4-35B-A3B"
	pin, err := model.OpenPinnedRecipe(name, roots.ResolveModelPath(name))
	if err != nil {
		return err
	}
	path := pin.Paths()[0]
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, path, modelintake.SessionOverride{Set: true, Value: modelrecipe.DecodeSessionCapacity}, recipe.ResidencyHybridNative, discovery.LoadMemo(ctx, store).Claim)
	if err != nil {
		return err
	}
	if err = modelintake.RegisterCandidate(ctx, store, candidate); err != nil {
		return err
	}
	file, err := gguf.Open(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	vocab, err := tokenizer.Load(file)
	if err != nil {
		return err
	}
	render := native.NextBatch()
	tokenize := func(prompt string) (string, []int, []int, error) {
		text, _, _, err := render(prompt)
		if err != nil {
			return "", nil, nil, err
		}
		encoded, err := vocab.Encode(text, tokenizer.EncodeOptions{ParseSpecial: true})
		if err != nil {
			return "", nil, nil, err
		}
		ids, ends := make([]int, len(encoded)), make([]int, len(encoded))
		offset := 0
		for i, id := range encoded {
			piece, err := vocab.DecodePiece(id, true)
			if err != nil || offset+len(piece) > len(text) || text[offset:offset+len(piece)] != piece {
				return "", nil, nil, errors.Join(err, errors.New("evaluate: changed Qwen4 token bytes"))
			}
			offset += len(piece)
			ids[i], ends[i] = int(id), offset
		}
		return text, ids, ends, nil
	}
	ordinal := device.DefaultOrdinal()
	env, err := processReading().onCard(ordinal)
	if err != nil {
		return err
	}
	capture := func(ctx context.Context, sequences [][]int) (rows [][]float32, peak uint64, charge time.Duration, err error) {
		loaded, err := modelrecipe.ResolveCandidateGGUF(ctx, store, path, nil, candidate.Definition, candidate.Resolved, candidate.Inventory.Claim)
		if err != nil {
			return nil, 0, 0, err
		}
		defer func() { err = errors.Join(err, loaded.Close()) }()
		turn, err := driver.CardTurnOf(ordinal)
		if err != nil {
			return nil, 0, 0, err
		}
		give, err := processcontrol.TakeCard(turn, 0, processcontrol.CommandPurpose(), os.Stderr)
		if err != nil {
			return nil, 0, 0, err
		}
		started := time.Now()
		defer func() { charge = time.Since(started); err = errors.Join(err, give()) }()
		runner, err := inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{DeviceOrdinal: ordinal, HoldExperts: true})
		if err != nil {
			return nil, 0, 0, err
		}
		defer func() {
			memory, readErr := runner.DeviceMemoryStats()
			peak = memory.PeakBytes
			err = errors.Join(err, readErr, runner.Close())
		}()
		spec := runner.Spec()
		if spec.HyperConnectionCount != 4 || spec.BlockCount != 40 || spec.EmbeddingLength != 2048 {
			return nil, 0, 0, errors.New("evaluate: wrong Qwen4 encoder geometry")
		}
		_, err = runner.RunOnProjections(ctx, inference.ProjectionPath{Products: inference.NativeProducts, Cache: inference.F32Cache}, func() error {
			for _, seq := range sequences {
				ids := make([]tokenizer.TokenID, len(seq))
				for i, v := range seq {
					ids[i] = tokenizer.TokenID(v)
				}
				matrix, err := runner.ExtractLayerInputs(ctx, ids, []int32{int32(spec.BlockCount)})
				if err != nil {
					return err
				}
				rows = append(rows, matrix.Data)
			}
			return nil
		})
		return rows, peak, charge, err
	}
	out, err := q.PrepareTemplateCalibration(ctx, store, roots, build, env, operation, pilotReplayer(store), native.CheckRows, candidate.Definition.ID, tokenize, capture, nil)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}
