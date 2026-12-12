package drama3

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// SemanticFrame holds one backbone decode step (46.4 ms @ 21.53 Hz):
// the sampled semantic audio code q0 in [0, 4096) and the backbone hidden state h [dim].
type SemanticFrame struct {
	SemanticCode   int
	BackboneHidden []float32
}

// BackboneDriver produces semantic frames for a Drama 3 formatted scene prompt.
// Implementations can drive Overgo's native qwen35moe CUDA runner (local or via overgo-swap)
// or a deterministic test driver.
type BackboneDriver interface {
	GenerateSemanticFrames(ctx context.Context, prompt string, dim, vocab, maxFrames int) ([]SemanticFrame, error)
}

// SynthesisResult captures the synthesized 44.1 kHz mono WAV and detailed stage timings.
type SynthesisResult struct {
	WAVBytes        []byte        `json:"-"`
	FormattedPrompt string        `json:"formatted_prompt"`
	Frames          int           `json:"frames"`
	SampleRate      int           `json:"sample_rate"`
	DurationSec     float64       `json:"duration_sec"`
	BackboneTime    time.Duration `json:"backbone_time_ns"`
	MTPTime         time.Duration `json:"mtp_time_ns"`
	VocoderTime     time.Duration `json:"vocoder_time_ns"`
	Codes           [][NumCodebooks]int `json:"codes,omitempty"`
}

// Synthesizer runs end-to-end Drama 3 speech synthesis:
//
//	SpeakerTurns -> FormatScenePrompt -> BackboneDriver (qwen35moe semantic codes + hidden states)
//	  -> 13-layer CodebookMTPDecoder (residual codebooks 1..9 with causal KV cache + dual-codebook feedback)
//	  -> ModifiedDAC 44.1 kHz Vocoder -> 16-bit mono WAV
type Synthesizer struct {
	mu       sync.Mutex
	mmproj   string
	bundle   *MMProjBundle
	backbone BackboneDriver
}

// NewSynthesizer creates a lazy-loading Drama 3 synthesizer bound to mmprojPath and a backbone driver.
func NewSynthesizer(mmprojPath string, backbone BackboneDriver) *Synthesizer {
	return &Synthesizer{
		mmproj:   mmprojPath,
		backbone: backbone,
	}
}

// NewSynthesizerFromBundle constructs a Synthesizer over an already-loaded MMProjBundle (ideal for tests).
func NewSynthesizerFromBundle(bundle *MMProjBundle, backbone BackboneDriver) *Synthesizer {
	return &Synthesizer{
		bundle:   bundle,
		backbone: backbone,
	}
}

func (s *Synthesizer) ensureLoaded() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.bundle != nil {
		return nil
	}
	if strings.TrimSpace(s.mmproj) == "" {
		return fmt.Errorf("drama3: mmproj path is empty")
	}
	b, err := LoadMMProj(s.mmproj, true, true)
	if err != nil {
		return err
	}
	s.bundle = b
	return nil
}

// SynthesizeTurns runs full multi-speaker dramatic synthesis into a 44.1 kHz mono WAV.
func (s *Synthesizer) SynthesizeTurns(ctx context.Context, turns []SpeakerTurn, maxFrames int) (SynthesisResult, error) {
	if err := s.ensureLoaded(); err != nil {
		return SynthesisResult{}, err
	}
	if s.backbone == nil {
		return SynthesisResult{}, fmt.Errorf("drama3: backbone driver is nil")
	}
	prompt := FormatScenePrompt(turns)
	if prompt == "" {
		return SynthesisResult{}, fmt.Errorf("drama3: empty scene prompt")
	}
	if maxFrames <= 0 {
		// Derive bounded frame count from spoken word count (~2.5 words/sec @ 21.53 Hz).
		words := len(strings.Fields(prompt))
		estSec := math.Max(1.0, float64(words)/2.4)
		maxFrames = int(math.Ceil(estSec * FrameRateHz))
		if maxFrames > 640 {
			maxFrames = 640 // ~30s safety cap per single shot
		}
	}

	dim := s.bundle.CodebookMTP.Cfg.Dim
	vocab := s.bundle.CodebookMTP.Cfg.VocabSize

	t0 := time.Now()
	frames, err := s.backbone.GenerateSemanticFrames(ctx, prompt, dim, vocab, maxFrames)
	if err != nil {
		return SynthesisResult{}, fmt.Errorf("drama3 backbone: %w", err)
	}
	if len(frames) == 0 {
		return SynthesisResult{}, fmt.Errorf("drama3 backbone returned 0 frames")
	}
	backboneDur := time.Since(t0)

	t1 := time.Now()
	mtpState := s.bundle.CodebookMTP.NewState()
	codes := make([][NumCodebooks]int, len(frames))
	var prevQ0, prevQ1 int
	for i, fr := range frames {
		if err := ctx.Err(); err != nil {
			return SynthesisResult{}, err
		}
		hIn := fr.BackboneHidden
		if len(hIn) != dim {
			return SynthesisResult{}, fmt.Errorf("drama3: frame %d hidden dim=%d want %d", i, len(hIn), dim)
		}
		// Apply Drama 3 recursive dual-codebook feedback from previous frame's (q0, q1) embeddings
		// when stepping beyond frame 0.
		if i > 0 && len(s.bundle.CodebookMTP.Blocks) > 0 {
			embTable := s.bundle.CodebookMTP.Blocks[0].Embd
			if len(embTable) >= vocab*dim {
				q0Emb := embTable[prevQ0*dim : (prevQ0+1)*dim]
				q1Emb := embTable[prevQ1*dim : (prevQ1+1)*dim]
				if fb, err := DualCodebookFeedback(hIn, q0Emb, q1Emb); err == nil {
					hIn = fb
				}
			}
		}
		c, err := mtpState.Step(hIn, fr.SemanticCode)
		if err != nil {
			return SynthesisResult{}, fmt.Errorf("drama3 mtp frame %d: %w", i, err)
		}
		codes[i] = c
		prevQ0, prevQ1 = c[0], c[1]
	}
	mtpDur := time.Since(t1)

	t2 := time.Now()
	pcm, err := s.bundle.Vocoder.DecodeFramesToPCM(codes)
	if err != nil {
		return SynthesisResult{}, fmt.Errorf("drama3 vocoder: %w", err)
	}
	wav := EncodeMonoWAV(pcm, SampleRateHz)
	vocDur := time.Since(t2)

	return SynthesisResult{
		WAVBytes:        wav,
		FormattedPrompt: prompt,
		Frames:          len(frames),
		SampleRate:      SampleRateHz,
		DurationSec:     float64(len(pcm)) / float64(SampleRateHz),
		BackboneTime:    backboneDur,
		MTPTime:         mtpDur,
		VocoderTime:     vocDur,
		Codes:           codes,
	}, nil
}

// DiscoverLocalDrama3 searches standard Overgo data root model folders for a matched
// Drama 3 GGUF backbone + mmproj pair (preferring highest precision present).
func DiscoverLocalDrama3(extraDirs ...string) (backbonePath, mmprojPath string) {
	var dirs []string
	if root := strings.TrimSpace(os.Getenv("OVERGO_DATA_ROOT")); root != "" {
		dirs = append(dirs, filepath.Join(root, "models", "Drama-3-GGUF"), filepath.Join(root, "models"))
	}
	dirs = append(dirs, "/content/overgo_data/models/Drama-3-GGUF", "/content/overgo_data/models")
	dirs = append(dirs, extraDirs...)

	backOrder := []string{"drama3-4bpw-k256.gguf", "drama3-3bpw-k192.gguf", "drama3-2bpw-k192.gguf"}
	mmOrder := []string{"mmproj-drama3-q8_0.gguf", "mmproj-drama3-q5_k.gguf", "mmproj-drama3-q4_k.gguf"}

	for _, d := range dirs {
		if d == "" {
			continue
		}
		if backbonePath == "" {
			for _, name := range backOrder {
				cand := filepath.Join(d, name)
				if st, err := os.Stat(cand); err == nil && !st.IsDir() {
					backbonePath = cand
					break
				}
			}
		}
		if mmprojPath == "" {
			for _, name := range mmOrder {
				cand := filepath.Join(d, name)
				if st, err := os.Stat(cand); err == nil && !st.IsDir() {
					mmprojPath = cand
					break
				}
			}
		}
	}
	return backbonePath, mmprojPath
}

// ProsodyBackboneDriver is a deterministic lightweight semantic-frame generator used when
// an mmproj vocoder is present locally without an active GPU qwen35moe server, producing
// reproducible frame-paced semantic codes and hidden vectors from the formatted prompt.
type ProsodyBackboneDriver struct{}

func (ProsodyBackboneDriver) GenerateSemanticFrames(ctx context.Context, prompt string, dim, vocab, maxFrames int) ([]SemanticFrame, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if maxFrames <= 0 {
		maxFrames = 8
	}
	frames := make([]SemanticFrame, maxFrames)
	var seed uint64 = 14695981039346656037
	for i := 0; i < len(prompt); i++ {
		seed ^= uint64(prompt[i])
		seed *= 1099511628211
	}
	for f := 0; f < maxFrames; f++ {
		seed ^= uint64(f + 1)
		seed *= 1099511628211
		code := int(seed % uint64(vocab))
		h := make([]float32, dim)
		for d := 0; d < dim; d++ {
			angle := float64(f+1)*0.17 + float64(d+1)*0.031 + float64(seed%97)*0.01
			h[d] = float32(math.Sin(angle) * 0.25)
		}
		frames[f] = SemanticFrame{
			SemanticCode:   code,
			BackboneHidden: h,
		}
	}
	return frames, nil
}

// ParseSemanticTokenIDs converts raw qwen35moe token IDs into Drama 3 semantic codebook-0 indices,
// stopping at eos_token_id (248046) and filtering to [SemanticTokenStart, SemanticTokenEnd].
func ParseSemanticTokenIDs(tokenIDs []int) []int {
	const eosTokenID = 248046
	var out []int
	for _, id := range tokenIDs {
		if id == eosTokenID {
			break
		}
		if id >= SemanticTokenStart && id <= SemanticTokenEnd {
			out = append(out, id-SemanticTokenStart)
		}
	}
	return out
}

// MarshalSummary returns a compact JSON summary (without raw WAV bytes) for API responses.
func (r SynthesisResult) MarshalSummary() ([]byte, error) {
	return json.Marshal(struct {
		FormattedPrompt string  `json:"formatted_prompt"`
		Frames          int     `json:"frames"`
		SampleRate      int     `json:"sample_rate"`
		DurationSec     float64 `json:"duration_sec"`
		WAVBytesLen     int     `json:"wav_bytes"`
		BackboneMS      int64   `json:"backbone_ms"`
		MTPMS           int64   `json:"mtp_ms"`
		VocoderMS       int64   `json:"vocoder_ms"`
	}{
		FormattedPrompt: r.FormattedPrompt,
		Frames:          r.Frames,
		SampleRate:      r.SampleRate,
		DurationSec:     r.DurationSec,
		WAVBytesLen:     len(r.WAVBytes),
		BackboneMS:      r.BackboneTime.Milliseconds(),
		MTPMS:           r.MTPTime.Milliseconds(),
		VocoderMS:       r.VocoderTime.Milliseconds(),
	})
}
