package drama3

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/sampling"
	"overgo/internal/speechsynth"
	"overgo/internal/tensor"
	"overgo/internal/tokenizer"
	"overgo/internal/workflowruntime"
)

// How a take is drawn (mtmd-helper-gen.cpp at llama.cpp b13584): the main code from the likeliest that hold drawnShare
// of the chance, and once more, narrower, where it repeats one of the last repeatWindow; the other codes narrower always.
const (
	drawnShare    = 0.9
	narrowDraws   = 30
	narrowShare   = 0.95
	repeatWindow  = 16
	endOfSpeech   = "<|im_end|>"
	firstMainCode = "<|semantic:0|>"
)

// tagged reports whether a text begins by saying who speaks, as "<|speaker:0|>" does.
func tagged(text string) bool {
	rest, opened := strings.CutPrefix(text, "<|speaker:")
	speaker, _, closed := strings.Cut(rest, "|>")
	_, err := strconv.ParseUint(speaker, 10, 32)
	return opened && closed && err == nil
}

// Request is a text to read aloud. A line may say how it is read, as in "[whispering] Nobody is home.".
type Request struct {
	Text string `json:"text"`
	// MaxFrames stops a preview after that many frames of 46 ms; zero reads the whole text.
	MaxFrames int   `json:"max_frames,omitzero"`
	Seed      int64 `json:"seed"`
}

// SessionKey says that one session reads any text.
func (Request) SessionKey() (string, error) { return "speaker", nil }

// Validate refuses a request that holds no text or a limit below zero.
func (r Request) Validate() error {
	if strings.TrimSpace(r.Text) == "" || r.MaxFrames < 0 {
		return errors.New("drama3: speech needs a text, and a frame limit that is not negative")
	}
	return nil
}

// Take is what the text model and the tower drew: ten codes a frame, and whether the speech ended by itself.
type Take struct {
	Codes    []int32 `json:"codes"`
	Complete bool    `json:"complete"`
}

// Files are the text model and the sound file (the tower and the codec) of a directory that holds Drama 3, both empty
// where it holds no GGUF.
func Files(directory string) (text, sound string, err error) {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return "", "", err
	}
	var texts, sounds []string
	for _, entry := range entries {
		switch name := entry.Name(); {
		case filepath.Ext(name) != ".gguf":
		case strings.HasPrefix(name, "mmproj"):
			sounds = append(sounds, filepath.Join(directory, name))
		default:
			texts = append(texts, filepath.Join(directory, name))
		}
	}
	if len(texts)+len(sounds) == 0 {
		return "", "", nil
	}
	if len(texts) != 1 || len(sounds) != 1 {
		return "", "", fmt.Errorf("drama3: %s holds %d text models and %d mmproj files; speech reads one of each", directory, len(texts), len(sounds))
	}
	return texts[0], sounds[0], nil
}

// Speaker reads texts aloud: a text model draws each frame's main code, the tower its other nine, and the codec sounds
// them.
type Speaker struct {
	text  *inference.Runner
	file  *gguf.File
	tower *Tower
	wave  *Wave
	// end is the token that ends a take and first the one of main code 0, which the other main codes follow.
	end, first tokenizer.TokenID
}

// Open loads the sound file beside an open text model, which the speaker then owns and closes.
func Open(ctx context.Context, text *inference.Runner, sound string) (_ *Speaker, err error) {
	s := &Speaker{text: text}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.Close())
		}
	}()
	var ends, speaks bool
	s.end, ends = text.Vocab().ID(endOfSpeech)
	s.first, speaks = text.Vocab().ID(firstMainCode)
	if !ends || !speaks {
		return nil, errors.New("drama3: the text model has no speech tokens")
	}
	if s.file, err = gguf.Open(sound); err != nil {
		return nil, err
	}
	if s.wave, err = ReadWave(ctx, s.file); err != nil {
		return nil, err
	}
	s.tower, err = OpenTower(ctx, s.file)
	return s, err
}

// Close gives back what the speaker holds.
func (s *Speaker) Close() error {
	var errs []error
	if s.tower != nil {
		errs = append(errs, s.tower.Close())
	}
	if s.file != nil {
		errs = append(errs, s.file.Close())
	}
	return errors.Join(append(errs, s.text.Close())...)
}

// prompt is the text model's request to read text, each part tokenized by itself.
func (s *Speaker) prompt(text string) ([]tokenizer.TokenID, error) {
	text = strings.TrimSpace(text)
	if !tagged(text) {
		text = "<|speaker:0|> " + text
	}
	var tokens []tokenizer.TokenID
	for _, part := range []string{
		"<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n",
		"<|im_start|>user\n", text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>",
	} {
		ids, err := s.text.TokenizeText(part, false, true)
		if err != nil {
			return nil, err
		}
		tokens = append(tokens, ids...)
	}
	return tokens, nil
}

// Speak draws the codes of the text read aloud, until the text model ends the speech or the request's limit does.
func (s *Speaker) Speak(ctx context.Context, request Request) (take Take, err error) {
	if err := request.Validate(); err != nil {
		return take, err
	}
	prompt, err := s.prompt(request.Text)
	if err != nil {
		return take, err
	}
	// Each sampler has a stream of its own, all from the request's seed.
	seeds := rand.New(rand.NewSource(request.Seed))
	sampler := func(topK int, topP float32) *sampling.Sampler {
		made, refused := sampling.New(sampling.Config{Temperature: 1, TopK: topK, TopP: topP, Seed: seeds.Int63()})
		err = errors.Join(err, refused)
		return made
	}
	main, again, others := sampler(0, drawnShare), sampler(narrowDraws, narrowShare), sampler(narrowDraws, drawnShare)
	if err != nil {
		return take, err
	}
	batch, err := s.text.NewContinuousBatch(inference.ContinuousBatchOptions{MaxSequences: tensor.SingletonExtent, Device: true})
	if err != nil {
		return take, err
	}
	defer func() { err = errors.Join(err, batch.Close()) }()
	step, err := batch.StepHidden(ctx, inference.SequenceBatchInput{Tokens: prompt})
	if err != nil {
		return take, err
	}
	rows := make([]Row, len(prompt))
	width := len(step.Hidden.Data) / len(prompt)
	for at := range rows {
		rows[at].Hidden = step.Hidden.Data[at*width:][:width]
	}
	s.tower.Begin()
	last := rows[len(rows)-1]
	if err := s.tower.Read(ctx, rows[:len(rows)-1]); err != nil {
		return take, err
	}
	var spoken []int
	for {
		// Main code 0 is never drawn: the end of the speech is, in its place.
		logits := slices.Clone(step.Logits[s.first:][:s.tower.bookSize])
		logits[0] = step.Logits[s.end]
		code, err := main.Sample(logits)
		if err == nil && code != 0 && slices.Contains(spoken[max(0, len(spoken)-repeatWindow):], code) {
			code, err = again.Sample(logits)
		}
		if err != nil {
			return take, err
		}
		if code == 0 {
			take.Complete = true
			if len(take.Codes) == 0 {
				return take, errors.New("drama3: the model ended the speech before its first frame; change the seed or the text")
			}
			return take, nil
		}
		spoken = append(spoken, code)
		frame, err := s.tower.Draw(ctx, last, int32(code), others.Sample)
		if err != nil {
			return take, err
		}
		take.Codes = append(take.Codes, frame...)
		if len(spoken) == request.MaxFrames {
			return take, nil
		}
		heard, err := s.tower.Embedding(frame)
		if err != nil {
			return take, err
		}
		step, err = batch.StepHidden(ctx, inference.SequenceBatchInput{Tokens: []tokenizer.TokenID{s.first + tokenizer.TokenID(code)},
			Embeddings: []modelapi.EmbeddingOverride{{Embedding: heard}}})
		if err != nil {
			return take, err
		}
		last = Row{Hidden: step.Hidden.Data, Given: frame}
	}
}

// Sound decodes a take.
func (s *Speaker) Sound(ctx context.Context, take Take) (speechsynth.Audio, error) {
	samples, err := s.wave.Decode(ctx, take.Codes)
	return speechsynth.Audio{PCM: samples, SampleRate: SampleRate, Channels: tensor.SingletonExtent, Complete: take.Complete}, err
}

// RegisterRuntime binds the speaker to its recipe's stages: the codes are kept as drawn, and the sound as a WAV.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, speaker *Speaker) error {
	if err := workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleCodecSpeechSpeak, modelID, speaker.Speak,
		func(take Take) (artifact.Content, error) {
			return artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo.speech-codes.v1"), take)
		}); err != nil {
		return err
	}
	return workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleCodecSpeechDecode, modelID, speaker.Sound, speechsynth.WAVContent)
}
