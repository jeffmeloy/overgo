package bookstudio

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unicode"

	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechsynth"
)

const (
	localASRMemoryBytes   = 4 << 30
	resampleHalfWidthTaps = 16
)

// LocalSpeechResult captures one native Overgo Pocket-TTS synthesis paired with
// optional Nemotron-3.5-ASR round-trip verification against the target script text.
type LocalSpeechResult struct {
	WAVBytes       []byte  `json:"-"`
	SampleRate     int     `json:"sample_rate"`
	DurationSec    float64 `json:"duration_sec"`
	Voice          string  `json:"voice"`
	TargetText     string  `json:"target_text"`
	ASRTranscript  string  `json:"asr_transcript,omitempty"`
	ASRWordMatch   float64 `json:"asr_word_match,omitempty"`
	ASRVerified    bool    `json:"asr_verified"`
	Attempts       int     `json:"attempts"`
}

// LocalSpeechEngine runs Overgo's native CPU speech synthesis (pocket-tts) and
// native CPU speech recognition (nemotron-3.5-asr-streaming-0.6b / granite-speech)
// in-process with zero GPU lock contention.
type LocalSpeechEngine struct {
	mu      sync.Mutex
	ttsDir  string
	asrDir  string
	synth   *speechsynth.Synthesizer
	recog   *speechrecognition.Recognizer
	asrOnce bool
}

// NewLocalSpeechEngine constructs a lazy-loading local Overgo TTS+ASR engine.
func NewLocalSpeechEngine(ttsDir, asrDir string) *LocalSpeechEngine {
	return &LocalSpeechEngine{ttsDir: ttsDir, asrDir: asrDir}
}

// DiscoverLocalPocketTTS locates a local Overgo pocket-tts directory containing
// pockettts_config.json and tokenizer.model.
func DiscoverLocalPocketTTS() string {
	var roots []string
	if env := strings.TrimSpace(os.Getenv("OVERGO_DATA_ROOT")); env != "" {
		roots = append(roots, filepath.Join(env, "models", "pocket-tts"))
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		roots = append(roots,
			filepath.Join(home, "overgo_data", "models", "pocket-tts"),
			filepath.Join(home, "Projects", "overgo_data", "models", "pocket-tts"),
		)
	}
	roots = append(roots, "/content/overgo_data/models/pocket-tts")
	for _, dir := range roots {
		if _, err := os.Stat(filepath.Join(dir, "pockettts_config.json")); err == nil {
			if _, err2 := os.Stat(filepath.Join(dir, "tokenizer.model")); err2 == nil {
				return dir
			}
		}
	}
	return ""
}

// DiscoverLocalASR locates a local Overgo ASR directory (nemotron-3.5-asr-streaming-0.6b
// or granite-speech-5.0-470m-turboctc).
func DiscoverLocalASR(preferred string) string {
	names := []string{}
	if p := strings.TrimSpace(preferred); p != "" {
		names = append(names, p)
	}
	names = append(names, "nemotron-3.5-asr-streaming-0.6b", "granite-speech-5.0-470m-turboctc")

	var modelDirs []string
	if env := strings.TrimSpace(os.Getenv("OVERGO_DATA_ROOT")); env != "" {
		modelDirs = append(modelDirs, filepath.Join(env, "models"))
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		modelDirs = append(modelDirs,
			filepath.Join(home, "overgo_data", "models"),
			filepath.Join(home, "Projects", "overgo_data", "models"),
		)
	}
	modelDirs = append(modelDirs, "/content/overgo_data/models")

	for _, base := range modelDirs {
		for _, name := range names {
			dir := filepath.Join(base, name)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err == nil {
				return dir
			}
		}
	}
	return ""
}

func (e *LocalSpeechEngine) ensureLoaded(ctx context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.synth == nil {
		if strings.TrimSpace(e.ttsDir) == "" {
			return fmt.Errorf("bookstudio: local pocket-tts directory not configured")
		}
		s, err := speechsynth.LoadSynthesizer(e.ttsDir)
		if err != nil {
			return fmt.Errorf("load pocket-tts (%s): %w", e.ttsDir, err)
		}
		e.synth = s
	}
	if !e.asrOnce && strings.TrimSpace(e.asrDir) != "" {
		e.asrOnce = true
		if r, err := mediacapability.OpenRecognizer(ctx, e.asrDir, localASRMemoryBytes); err == nil {
			e.recog = r
		}
	}
	return nil
}

// SpeakAndVerify synthesizes spoken English WAV audio for text in the mapped voice via
// Overgo's native pocket-tts, then (when an ASR model is present) resamples and transcribes
// the audio via Overgo's native ASR recognizer to verify script intelligibility.
// If the first take's word-match score is below 0.65, one automatic retry with a shifted seed
// is attempted and the higher-scoring take is returned.
func (e *LocalSpeechEngine) SpeakAndVerify(ctx context.Context, text, voiceProfile string, seed int64) (LocalSpeechResult, error) {
	if err := e.ensureLoaded(ctx); err != nil {
		return LocalSpeechResult{}, err
	}
	cleanText := cleanSpokenScript(text)
	if cleanText == "" {
		return LocalSpeechResult{}, fmt.Errorf("speech: empty spoken text")
	}
	voice := mapPocketTTSVoice(voiceProfile)
	if seed <= 0 {
		seed = 7
	}

	runOnce := func(runSeed int64) (LocalSpeechResult, error) {
		audio, err := e.synth.Speak(ctx, speechsynth.DocumentRequest{
			Text:  cleanText,
			Voice: voice,
			Seed:  runSeed,
		})
		if err != nil {
			return LocalSpeechResult{}, err
		}
		wavBytes, err := media.EncodeWAVPCM16(audio.PCM, audio.SampleRate)
		if err != nil {
			return LocalSpeechResult{}, err
		}
		dur := 0.0
		if audio.SampleRate > 0 {
			dur = float64(len(audio.PCM)) / float64(audio.SampleRate)
		}
		res := LocalSpeechResult{
			WAVBytes:    wavBytes,
			SampleRate:  audio.SampleRate,
			DurationSec: round2(dur),
			Voice:       voice,
			TargetText:  cleanText,
			Attempts:    1,
		}
		if e.recog != nil {
			heard, err := resamplePCM(ctx, audio.PCM, audio.SampleRate, e.recog.SampleRate())
			if err == nil {
				recWAV, err := media.EncodeWAVPCM16(heard, e.recog.SampleRate())
				if err == nil {
					if transcript, tErr := e.recog.Transcribe(ctx, speechrecognition.TranscriptionRequest{
						Audio:          recWAV,
						MaximumSamples: uint64(len(heard)),
						MemoryBytes:    localASRMemoryBytes,
					}); tErr == nil {
						res.ASRTranscript = strings.TrimSpace(transcript)
						res.ASRWordMatch = round2(WordMatchScore(cleanText, res.ASRTranscript))
						res.ASRVerified = true
					}
				}
			}
		}
		return res, nil
	}

	best, err := runOnce(seed)
	if err != nil {
		return LocalSpeechResult{}, err
	}
	if best.ASRVerified && best.ASRWordMatch < 0.65 {
		if retry, rErr := runOnce(seed + 17); rErr == nil {
			retry.Attempts = 2
			if retry.ASRWordMatch > best.ASRWordMatch {
				best = retry
			} else {
				best.Attempts = 2
			}
		}
		// If a very short line still failed ASR on this voice, try one alternate cast voice.
		if best.ASRWordMatch < 0.50 {
			origVoice := voice
			if voice == "alba" {
				voice = "george"
			} else {
				voice = "alba"
			}
			if retry3, rErr := runOnce(seed + 43); rErr == nil {
				retry3.Attempts = 3
				if retry3.ASRWordMatch > best.ASRWordMatch {
					best = retry3
				} else {
					best.Attempts = 3
				}
			}
			voice = origVoice
		}
	}
	return best, nil
}

// CleanSpokenScript strips markdown underscores/extra quotes so TTS pronounces natural English.
func CleanSpokenScript(s string) string {
	return cleanSpokenScript(s)
}

// CondenseSpokenLine trims overly long raw prose blocks (>40 words) to their opening quoted
// dialogue or first two complete dramatic sentences so each film shot has natural pacing.
func CondenseSpokenLine(s string) string {
	cleaned := cleanSpokenScript(s)
	words := strings.Fields(cleaned)
	if len(words) <= 40 {
		return cleaned
	}
	// First try extracting an embedded spoken quote.
	if q := extractDialogOrNarration(s); q != "" && len(strings.Fields(q)) >= 4 && len(strings.Fields(q)) <= 36 {
		return cleanSpokenScript(q)
	}
	// Otherwise take the first 2 complete sentences (up to ~35 words).
	var out []string
	wc := 0
	for _, sent := range strings.Split(cleaned, ". ") {
		sent = strings.TrimSpace(sent)
		if sent == "" {
			continue
		}
		sw := len(strings.Fields(sent))
		if len(out) > 0 && wc+sw > 36 {
			break
		}
		out = append(out, strings.TrimRight(sent, "."))
		wc += sw
		if len(out) >= 2 {
			break
		}
	}
	if len(out) > 0 {
		return cleanSpokenScript(strings.Join(out, ". "))
	}
	return cleanSpokenScript(strings.Join(words[:32], " "))
}

// cleanSpokenScript strips markdown underscores/extra quotes and trims truncated ellipses
// back to the last complete sentence so TTS never speaks a cut-off half-word.
func cleanSpokenScript(s string) string {
	s = strings.ReplaceAll(s, "_", "")
	s = strings.ReplaceAll(s, "\u2018", "'")
	s = strings.ReplaceAll(s, "\u2019", "'")
	s = strings.ReplaceAll(s, "\u201c", "\"")
	s = strings.ReplaceAll(s, "\u201d", "\"")
	s = strings.TrimSpace(strings.Trim(s, "\"'"))
	s = strings.Join(strings.Fields(s), " ")
	if strings.HasSuffix(s, "...") {
		trimmed := strings.TrimSpace(strings.TrimSuffix(s, "..."))
		// Cut back to last complete sentence if present.
		lastEnd := -1
		for _, ch := range []byte{'.', '!', '?'} {
			if idx := strings.LastIndexByte(trimmed, ch); idx > lastEnd {
				lastEnd = idx
			}
		}
		if lastEnd > 12 {
			s = strings.TrimSpace(trimmed[:lastEnd+1])
		} else if idx := strings.LastIndexByte(trimmed, ' '); idx > 8 {
			s = strings.TrimSpace(trimmed[:idx])
		} else {
			s = trimmed
		}
	}
	if s != "" && !strings.HasSuffix(s, ".") && !strings.HasSuffix(s, "!") && !strings.HasSuffix(s, "?") {
		s = strings.TrimRight(s, ",;:") + "."
	}
	return s
}

// WordMatchScore computes normalized word-level recall/accuracy in [0, 1] between target
// screenplay text and ASR transcript using Levenshtein edit distance on normalized words.
func WordMatchScore(target, heard string) float64 {
	tw := normalizeWords(target)
	hw := normalizeWords(heard)
	if len(tw) == 0 {
		return 1.0
	}
	if len(hw) == 0 {
		return 0.0
	}
	dist := wordEditDistance(tw, hw)
	wer := float64(dist) / float64(len(tw))
	score := 1.0 - wer
	if score < 0 {
		score = 0
	}
	return score
}

func normalizeWords(s string) []string {
	var cleaned strings.Builder
	for _, r := range strings.ToLower(s) {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'':
			cleaned.WriteRune(r)
		default:
			cleaned.WriteByte(' ')
		}
	}
	raw := strings.Fields(cleaned.String())
	out := make([]string, 0, len(raw))
	for _, w := range raw {
		w = strings.Trim(w, "'")
		if w != "" {
			out = append(out, w)
		}
	}
	return out
}

func wordEditDistance(a, b []string) int {
	dp := make([]int, len(b)+1)
	for j := range dp {
		dp[j] = j
	}
	for i := 1; i <= len(a); i++ {
		prev := dp[0]
		dp[0] = i
		for j := 1; j <= len(b); j++ {
			cur := dp[j]
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			ins := dp[j] + 1
			del := dp[j-1] + 1
			sub := prev + cost
			best := ins
			if del < best {
				best = del
			}
			if sub < best {
				best = sub
			}
			dp[j] = best
			prev = cur
		}
	}
	return dp[len(b)]
}

func resamplePCM(ctx context.Context, samples []float32, from, to int) ([]float32, error) {
	if from <= 0 || to <= 0 {
		return nil, fmt.Errorf("resample: invalid rates %d -> %d", from, to)
	}
	if from == to {
		return samples, nil
	}
	div, rem := from, to
	for rem != 0 {
		div, rem = rem, div%rem
	}
	up, down := to/div, from/div
	half := resampleHalfWidthTaps * maxInt(up, down)
	taps := make([]float64, 2*half+1)
	cutoff := 0.5 / float64(maxInt(up, down))
	span := float64(2*half + 2)
	for i := range taps {
		off := float64(i - half)
		sinc := 2.0 * cutoff
		if off != 0 {
			sinc = math.Sin(2.0*math.Pi*cutoff*off) / (math.Pi * off)
		}
		cos := math.Cos(math.Pi * off / span)
		taps[i] = float64(up) * sinc * cos * cos
	}
	return media.ResamplePoly(ctx, nil, samples, up, down, taps)
}
