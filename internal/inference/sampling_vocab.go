package inference

import (
	"cmp"
	"context"
	"errors"
	"slices"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/modeldevice"
	"overgo/internal/sampling"
	"overgo/internal/tokenizer"
)

// DeviceMemoryStats is the runner's card's allocation ledger, an accounting read that takes no context
// (device.Worker.MemoryStats).
func (r *Runner) DeviceMemoryStats() (devicestats.MemoryStats, error) {
	return readWorkerStats(r, (*device.Worker).MemoryStats)
}

// readWorkerStats takes one of the device worker's own readings (stats) of the runner's card (readWorker).
func readWorkerStats[T any](r *Runner, stats func(*device.Worker) (T, error)) (T, error) {
	return readWorker(r, func(card cardReading) (T, error) { return stats(card.worker) })
}

// ExpertProfile ranks the file-backed experts by the decode runs that routed them since the load: the profile a
// later load given it fills the card from.
func (r *Runner) ExpertProfile(ctx context.Context) (modeldevice.ExpertProfile, error) {
	return readWorker(r, func(card cardReading) (profile modeldevice.ExpertProfile, err error) {
		err = card.worker.Do(ctx, func(state *device.State) (profileErr error) {
			profile, profileErr = card.rawWeights.ExpertProfile(state)
			return profileErr
		})
		return profile, err
	})
}

// DeviceMemory reports the device's memory with the runner's live bytes
// attributed to their owners; weights are the live bytes no executor owner
// holds.
func (r *Runner) DeviceMemory(ctx context.Context) (devicestats.DeviceMemory, error) {
	var memory devicestats.DeviceMemory
	var metrics executor.ExecutionMetrics
	var live uint64
	if _, err := readWorker(r, func(card cardReading) (struct{}, error) {
		if card.cuda == nil {
			return struct{}{}, errRunnerNil
		}
		var err error
		if metrics, err = card.cuda.Metrics(ctx); err != nil {
			return struct{}{}, err
		}
		return struct{}{}, card.worker.Do(ctx, func(state *device.State) error {
			live = state.Driver.MemoryStats().CurrentBytes
			free, total, infoErr := state.Driver.MemInfo()
			memory.FreeBytes, memory.TotalBytes = free, total
			if infoErr == nil && card.rawWeights.HasExpertResidency() {
				placement, placementErr := card.rawWeights.ExpertPlacement(state)
				memory.Experts, infoErr = &placement, placementErr
			}
			return infoErr
		})
	}); err != nil {
		return devicestats.DeviceMemory{}, err
	}
	owners := []devicestats.DeviceMemoryOwner{
		{Name: "KV cache and buffers", Bytes: metrics.PoolTotalBytes},
		{Name: "activations", Bytes: metrics.ArenaCommittedBytes},
		{Name: "prompt activations", Bytes: metrics.PromptArenaBytes},
		{Name: "matmul staging", Bytes: metrics.BLASStagingBytes},
		{Name: "attention scores", Bytes: metrics.BLASScoreBytes},
		{Name: "quantized input staging", Bytes: metrics.Q8StagingBytes},
	}
	attributed := uint64(0)
	for _, owner := range owners {
		attributed += owner.Bytes
	}
	memory.Owners = append(memory.Owners, devicestats.DeviceMemoryOwner{Name: "weights", Bytes: live - min(live, attributed)})
	for _, owner := range owners {
		if owner.Bytes > 0 {
			memory.Owners = append(memory.Owners, owner)
		}
	}
	slices.SortStableFunc(memory.Owners, func(a, b devicestats.DeviceMemoryOwner) int { return cmp.Compare(b.Bytes, a.Bytes) })
	return memory, nil
}

// CardReadings reads the served card's live load, each reading the card's
// management library answers. The reads run off the device worker, because
// one samples the card's link for milliseconds.
func (r *Runner) CardReadings(ctx context.Context) ([]devicestats.CardReading, error) {
	uuid, err := r.DeviceUUID(ctx)
	if err != nil {
		return nil, err
	}
	return driver.CardReadings(uuid)
}

// DeviceUUID is the identity of the card the runner serves on, as its driver names it.
func (r *Runner) DeviceUUID(ctx context.Context) (string, error) {
	return readWorker(r, func(card cardReading) (uuid string, err error) {
		err = card.worker.Do(ctx, func(state *device.State) (uuidErr error) {
			uuid, uuidErr = state.Driver.DeviceUUID(state.Device)
			return uuidErr
		})
		return uuid, err
	})
}

func (r *Runner) DeviceExecutionStats() (devicestats.ExecutionStats, error) {
	return readWorkerStats(r, (*device.Worker).ExecutionStats)
}

// TokenizeSamplingText: expands textual sampling parameter without adding
// BOS/EOS tokens
func (r *Runner) TokenizeSamplingText(text string) ([]tokenizer.TokenID, error) {
	if r == nil || r.vocab == nil {
		return nil, errRunnerNil
	}
	return r.vocab.Encode(text, tokenizer.EncodeOptions{})
}

// SamplingEOGTokens: returns vocabulary's recognized end-of-generation IDs
func (r *Runner) SamplingEOGTokens() []tokenizer.TokenID {
	if r == nil || r.vocab == nil {
		return nil
	}
	return r.vocab.EOGTokens()
}

func (r *Runner) SamplingVocabularySize() int {
	if r == nil || r.vocab == nil {
		return 0
	}
	return len(r.vocab.Tokens)
}

// SamplingInfillVocabulary: returns token pieces and terminal metadata used
// by llama.cpp's infill sampler; Special/control pieces are intentionally
// decoded as empty because llama_sampler_infill requests token pieces with
// render_special disabled
func (r *Runner) SamplingInfillVocabulary() (*sampling.InfillVocabulary, error) {
	if r == nil || r.vocab == nil {
		return nil, errRunnerNil
	}
	pieces := make([]string, len(r.vocab.Tokens))
	eog := make([]bool, len(r.vocab.Tokens))
	for index := range pieces {
		id := tokenizer.TokenID(index)
		piece, err := r.vocab.DecodePiece(id, false)
		if err != nil {
			return nil, err
		}
		pieces[index] = piece
		eog[index] = r.vocab.IsEOG(id)
	}
	return &sampling.InfillVocabulary{
		Pieces: pieces,
		EOG:    eog,
		EOT:    samplingTokenID(r.vocab.EOT),
		EOS:    samplingTokenID(r.vocab.EOS),
	}, nil
}

func samplingTokenID(id tokenizer.TokenID) int {
	if id == tokenizer.NullToken {
		return -1
	}
	return int(id)
}

func (r *Runner) TokenizeText(
	text string,
	addSpecial, parseSpecial bool,
) ([]tokenizer.TokenID, error) {
	if r == nil || r.vocab == nil {
		return nil, errRunnerNil
	}
	return r.vocab.Encode(text, tokenizer.EncodeOptions{
		AddSpecial:   addSpecial,
		ParseSpecial: parseSpecial,
	})
}

// TokenizeTextRuns inserts verified media-token runs without re-encoding
// repeated placeholder spellings.
func (r *Runner) TokenizeTextRuns(
	text, placeholder string,
	counts []int,
	addSpecial bool,
) ([]tokenizer.TokenID, []int, error) {
	return r.tokenizePlaceholderRuns(text, placeholder, counts, addSpecial, true)
}

// TokenizeTextMarkers expands compact media-token run markers.
func (r *Runner) TokenizeTextMarkers(
	text, placeholder string,
	counts []int,
	addSpecial bool,
) ([]tokenizer.TokenID, []int, error) {
	return r.tokenizePlaceholderRuns(text, placeholder, counts, addSpecial, false)
}

func (r *Runner) tokenizePlaceholderRuns(
	text, placeholder string,
	counts []int,
	addSpecial, allowEmpty bool,
) ([]tokenizer.TokenID, []int, error) {
	if r == nil || r.vocab == nil {
		return nil, nil, errRunnerNil
	}
	return tokenizer.EncodePlaceholderRuns(
		r.vocab.Encode, text, placeholder, counts,
		tokenizer.EncodeOptions{AddSpecial: addSpecial, ParseSpecial: true}, allowEmpty,
	)
}

func (r *Runner) Detokenize(tokens []tokenizer.TokenID, mode modelapi.TokenRenderMode) (string, error) {
	if r == nil || r.vocab == nil {
		return "", errRunnerNil
	}
	switch mode {
	case modelapi.RenderText:
		return r.vocab.Decode(tokens, false)
	case modelapi.RenderPrompt:
		return r.vocab.Decode(tokens, true)
	default:
		return "", errors.New("inference: invalid token render mode")
	}
}

// TokenPiece: renders one vocabulary token exactly as llama.cpp's tokenizer
// endpoints do, including control-token spellings and raw byte tokens
func (r *Runner) TokenPiece(token tokenizer.TokenID) (string, error) {
	if r == nil || r.vocab == nil {
		return "", errRunnerNil
	}
	return r.vocab.DecodePiece(token, true)
}
