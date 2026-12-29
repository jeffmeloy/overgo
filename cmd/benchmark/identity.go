package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash"
	"os"
	"runtime/debug"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/dataroot"
	"overgo/internal/tokenizer"
)

const tokenDigestDomain = "overgo/benchmark/token-ids/v1\x00"

type tokenDigest struct {
	hash  hash.Hash
	count int
}

func newTokenDigest() *tokenDigest {
	digest := &tokenDigest{hash: sha256.New()}
	_, _ = digest.hash.Write([]byte(tokenDigestDomain))
	return digest
}

func (digest *tokenDigest) add(id tokenizer.TokenID) {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], uint32(id))
	_, _ = digest.hash.Write(encoded[:])
	digest.count++
}

func (digest *tokenDigest) sum() string {
	return hex.EncodeToString(digest.hash.Sum(nil))
}

// JSON framing prevents ambiguity between adjacent prompt strings.
func benchmarkWorkloadDigest(prompts []string) string {
	id, _ := artifact.JSONID(artifact.KindEvidence, prompts)
	return id.DigestHex()
}

func benchmarkPromptDigest(prompt string) string {
	id, _ := artifact.IdentifyBytes(artifact.KindEvidence, []byte(prompt))
	return id.DigestHex()
}

// The Go module/build settings bind the binary image; the source commit is
// recorded separately because development binaries can have different flags.
func benchmarkModuleDigest() (string, error) {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "", errors.New("benchmark: executable build identity is unavailable")
	}
	sum := sha256.Sum256([]byte(info.String()))
	return hex.EncodeToString(sum[:]), nil
}

// benchmarkAdapterIDs identifies the LoRA files a run applies. A run with none
// holds nil, which is what its published record reads back as, so the options
// digest it binds is the digest its reader rebuilds.
func benchmarkAdapterIDs(paths []string) ([]artifact.ID, error) {
	var ids []artifact.ID
	for _, path := range paths {
		// An adapter under the data root is a read of it (SQA-928).
		file, err := os.Open(dataroot.ReadPath(path))
		if err != nil {
			return nil, err
		}
		id, _, err := artifact.Identify(artifact.KindAdapter, file)
		closeErr := file.Close()
		if err != nil || closeErr != nil {
			return nil, errors.Join(err, closeErr)
		}
		ids = append(ids, id)
	}
	return ids, nil
}

func benchmarkConfiguration(options options, adapters []artifact.ID) benchmarkrecord.BenchmarkConfiguration {
	return benchmarkrecord.BenchmarkConfiguration{
		Tokens: options.Tokens, Runs: options.Runs, Warmup: options.Warmup,
		CachePrompt: options.CachePrompt, BatchSequences: options.BatchSequences,
		ContextShift: options.ContextShift, Speculative: options.Speculative,
		Temperature: options.Temperature, TopK: options.TopK, DeviceTopK: options.DeviceTopK,
		Adapters: adapters,
	}
}

// The paired record's configuration has no draft identity. Keep its digest
// unchanged for ordinary runs and bind the pack and window for served runs.
func benchmarkOptionsDigest(config benchmarkrecord.BenchmarkConfiguration, round *strataControl) (string, error) {
	if round == nil {
		return config.Digest()
	}
	id, err := artifact.JSONID(artifact.KindEvidence, struct {
		benchmarkrecord.BenchmarkConfiguration
		StrataRound *strataControl `json:"strata_round"`
	}{config, round})
	return id.DigestHex(), err
}

func validHex(value string) bool {
	_, err := hex.DecodeString(value)
	return err == nil
}
