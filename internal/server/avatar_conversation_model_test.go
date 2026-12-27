//go:build modeltest

package server

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/heldfile"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
	"overgo/internal/scorecard/publication"
	"overgo/internal/servingtest"
	"overgo/internal/servingtest/activated"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechsynth"
	"overgo/internal/testcheck"
)

// Observe delivery without changing when the renderer may reuse its buffers.
// The first seven-latent Realita decoder window releases 17 display frames.
// Compare playback with the last frame, excluding teardown and publication.
type avatarDraw struct {
	start, last, end time.Time
	first, window    time.Duration
	frames, unique   int
	uploaded         uint64
	prefilled        bool
}

func observeAvatarDraw(t *testing.T, renderer *media.AvatarRenderer) <-chan avatarDraw {
	draws := make(chan avatarDraw, 1)
	stream := renderer.Stream
	renderer.Stream = func(ctx context.Context, root string, r media.AvatarRequest, send func(media.AvatarFrame) error) error {
		ctx, stages := processmeasure.WithDeviceStages(ctx, driver.StagePeakBytes, driver.ResetStagePeakBytes)
		before, _ := driver.ProcessTransferBytes()
		d := avatarDraw{start: time.Now()}
		seen := make(map[string]bool)
		rgb := make([]byte, r.Width*r.Height*media.RGBChannels)
		err := stream(ctx, root, r, func(f media.AvatarFrame) error {
			d.last = time.Now()
			if err := media.EncodePlanarRGB8Into(rgb, f.RGB, r.Height, r.Width, media.SignedUnitF32ToU8); err != nil {
				return err
			}
			seen[artifact.SHA256Hex(rgb)] = true
			if err := send(f); err != nil {
				return err
			}
			d.frames++
			switch d.frames {
			case 1:
				d.first = time.Since(d.start)
			case 17:
				d.window = time.Since(d.start)
			}
			return nil
		})
		d.end = time.Now()
		d.unique = len(seen)
		after, _ := driver.ProcessTransferBytes()
		d.uploaded = after - before
		parts, traceErr := stages.Parts()
		if traceErr != nil {
			t.Error(traceErr)
		}
		for _, part := range parts {
			if part.Name == "Realita refiner compiled" {
				d.prefilled = true
			}
		}
		t.Logf("Realita frames=%d first=%s first window=%s whole=%s err=%v stages=%+v",
			d.frames, d.first, d.window, d.end.Sub(d.start), err, parts)
		draws <- d
		return err
	}
	return draws
}

// TestLocalAvatarConversation uses Ines and her original line from
// TestCausalAvatarWindows. Later input utterances are synthesized locally
// before their speech ends. Keep the recognizer, 4B chat model, voice,
// portrait, browser session and fileset resident across the three replies.
// Cold includes the first model loads, after fixture registration and page
// setup. Headless playback measures Web Audio output and canvas presentation.
func TestLocalAvatarConversation(t *testing.T) {
	// Serial: process peaks cover all four models on card zero.
	checkAvatarConversation(t, false, 0)
}

// TestLocalAvatarPreview measures throughput with a completed waveform.
// Speech-to-picture latency includes the entire synthesis and is reported separately.
func TestLocalAvatarPreview(t *testing.T) {
	// Serial: process peaks cover all four models on card zero.
	checkAvatarConversation(t, true, 0)
}

func TestLocalAvatarLiveSpeech(t *testing.T) {
	// Serial: process peaks cover all four models on card zero.
	// SQA-1040 requires visible output within the three-second read-ahead budget.
	checkAvatarConversation(t, true, 3*time.Second)
}

func checkAvatarConversation(t *testing.T, preview bool, liveDeadline time.Duration) {
	live := liveDeadline > 0
	ctx := t.Context()
	lib := testcheck.Must(driver.Open())(t)
	defer lib.Close()
	testcheck.NoError(t, lib.Init())
	card := testcheck.Must(lib.DeviceInfo(0))(t)
	t.Logf("device %+v, machine hold %q", card, os.Getenv(quietmachine.HeldEnvironment))
	// CUDA excludes the driver reservation (581 MiB on this 48 GiB board).
	if !strings.Contains(card.Name, "RTX 4090 D") || math.Ceil(float64(card.TotalMemoryBytes)/(1<<30)) != 48 {
		t.Fatal("conversation requires the 48 GiB RTX 4090 D")
	}
	defer func() {
		t.Logf("server process peak VRAM=%d bytes peak RSS=%d bytes", driver.ProcessPeakBytes(), testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
	}()
	roots := testcheck.Must(dataroot.Resolve())(t)
	release := testcheck.Must(heldfile.Session.Own(roots.References("bookstudio")))(t)
	defer func() { testcheck.NoError(t, release()) }()
	h, experiments, _ := servedShotHandler(t)
	ws := h.config.Workflows.(*storeGenerationWorkspace)
	draws := observeAvatarDraw(t, &ws.catalog.Avatar)
	listed := testcheck.Must(ws.WorkflowCapabilities(ctx, workflowGeneration))(t)
	if len(listed) != 1 || listed[0].avatar.Stream == nil {
		t.Fatal("expected one native streaming video recipe")
	}
	read := func(name, digest string) []byte {
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(experiments, "h3-video", "avatar-ines", name)))(t)
		if artifact.SHA256Hex(data) != digest {
			t.Fatalf("changed fictional input %s", name)
		}
		return data
	}
	portrait := shotAttachment(t, h, media.PNGMediaType, read("ines.png", "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c"))
	raw := read("early.wav", "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85")
	input, _, err := media.DecodeAudio(ctx, raw, uint64(len(raw)))
	testcheck.NoError(t, err)
	var speech artifact.ID
	if live {
		speech = activated.Capability(t, h.repository, filepath.Join(roots.Models, "pocket-tts"), recipe.TaskSpeech).ID
	}
	play := openAvatarPlayback(t, h, listed[0].Recipe, portrait, preview, "")
	trial := publication.AvatarPlayback{
		Test: t.Name(), Device: card.Name, Recipe: listed[0].Recipe, Hold: os.Getenv(quietmachine.HeldEnvironment),
		Machine: testcheck.Must(runrecord.ThisMachine())(t),
	}
	commit, clean, err := gitauthority.CleanHead(ctx, testcheck.RepoRoot(t))
	testcheck.NoError(t, err)
	if clean {
		trial.Commit = commit
	}
	t.Cleanup(func() {
		if len(trial.Turns) != 0 {
			trial.Ended, trial.Failed = time.Now(), t.Failed()
			t.Attr("avatar-playback", string(testcheck.Must(json.Marshal(trial))(t)))
		}
	})
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(
		t, modeltest.Directory(t, "Qwen3.5-4B-f16.gguf"), recipe.PlacementHybrid,
		modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative,
	))(t)
	const listenBytes = 4 << 30 // Same recognizer budget as TestServedDrama3Speech.
	history := []modelapi.ChatMessage{{Role: "system", Content: "You are Ines, a fictional lighthouse keeper. Reply to each visitor in one plain English sentence of eight to twelve words."}}
	start := time.Now()
	synth := testcheck.Must(speechsynth.LoadSynthesizer(filepath.Join(roots.Models, "pocket-tts")))(t)
	recognizer := testcheck.Must(mediacapability.OpenRecognizer(ctx, filepath.Join(roots.Models, "nemotron-3.5-asr-streaming-0.6b"), listenBytes))(t)
	defer func() { testcheck.NoError(t, recognizer.Close()) }()
	testcheck.NoError(t, recognizer.BindDevice(ctx, 0))
	chat := testcheck.Must(inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{DeviceOrdinal: 0}))(t)
	defer func() { testcheck.NoError(t, chat.Close()) }()
	t.Logf("cold load=%s resident device bytes=%d", time.Since(start), driver.ProcessCurrentBytes())
	speak := func(text, voice string) speechsynth.Audio {
		t.Helper()
		audio := testcheck.Must(synth.Speak(ctx, speechsynth.DocumentRequest{Text: text, Voice: voice, Seed: 7, Temperature: 0.5}))(t)
		if !audio.Complete || audio.Channels != 1 {
			t.Fatalf("incomplete speech for %q", text)
		}
		return audio
	}
	var drift time.Duration
	var interruptedUpload uint64
	for _, turn := range []struct {
		name, question string
		interrupt      bool
	}{
		{"cold", "", false},
		{"interrupt", "What can you see from the tower?", true},
		{"warm", "Tell me how you light the lamp.", false},
		{"long", "Describe your whole night when a storm reaches the lighthouse.", false},
	} {
		if turn.name == "long" {
			if !preview {
				break
			}
			history[0].Content = "You are Ines, a fictional lighthouse keeper. Give a detailed account in three complete sentences of twelve to fifteen words each."
		}
		samples, rate := input.Samples, int(input.Format.SampleRate)
		if turn.question != "" {
			visitor := speak(turn.question, "marius")
			samples, rate = visitor.PCM, visitor.SampleRate
			start = time.Now()
		}
		asrStart := time.Now()
		heard := testcheck.Must(media.ResampleTo(ctx, samples, rate, recognizer.SampleRate()))(t)
		transcript := testcheck.Must(recognizer.Transcribe(ctx, speechrecognition.TranscriptionRequest{
			Audio: testcheck.Must(media.EncodeWAVPCM16(heard, recognizer.SampleRate()))(t), MaximumSamples: uint64(len(heard)), MemoryBytes: listenBytes,
		}))(t)
		if strings.TrimSpace(transcript) == "" {
			t.Fatal("empty ASR result")
		}
		chatStart := time.Now()
		history = append(history, modelapi.ChatMessage{Role: "user", Content: transcript})
		prompt := testcheck.Must(chat.FormatChatWithOptions(history, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
		var text strings.Builder
		var firstToken time.Time
		_, _, err := chat.Generate(ctx, prompt, modelapi.GenerateOptions{
			MaxNewTokens: 64, ParseSpecial: true, DeviceGreedy: true, PlainDecode: true, CachePrompt: true, Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t),
			OnToken: func(event modelapi.TokenEvent) error {
				if firstToken.IsZero() {
					firstToken = time.Now()
				}
				text.WriteString(event.Piece)
				return nil
			},
		})
		testcheck.NoError(t, err)
		reply := testcheck.Must(chat.ParseChatOutput(text.String(), nil))(t)
		if strings.TrimSpace(reply.Content) == "" {
			t.Fatalf("empty chat reply for %q: %q", transcript, text.String())
		}
		history = append(history, reply)
		speechStart := time.Now()
		var p playedAvatar
		var wave artifact.Content
		if live {
			data := testcheck.Must(json.Marshal(map[string]any{"text": reply.Content, "voice": "alba", "seed": 7, "temperature": 0.5}))(t)
			t.Logf("%s ASR=%s %q chat first token=%s whole=%s %q", turn.name, chatStart.Sub(asrStart), transcript, firstToken.Sub(chatStart), speechStart.Sub(chatStart), reply.Content)
			p = play(avatarSpeechInput{Recipe: speech, Input: data}, turn.interrupt)
		} else {
			voice := speak(reply.Content, "alba")
			wave = testcheck.Must(speechsynth.WAVContent(voice))(t)
			sound := shotAttachment(t, h, media.WAVMediaType, wave.Data)
			t.Logf("%s ASR=%s %q chat first token=%s whole=%s %q speech=%s (%d samples at %d Hz)",
				turn.name, chatStart.Sub(asrStart), transcript, firstToken.Sub(chatStart), speechStart.Sub(chatStart),
				reply.Content, time.Since(speechStart), len(voice.PCM), voice.SampleRate)
			p = play(sound, turn.interrupt)
		}
		draw := <-draws
		if turn.name == "cold" && !draw.prefilled {
			t.Fatal("missing cold transformer prefill")
		}
		whole := time.Since(start)
		if live {
			// Independently synthesize the comparison only after playback.
			wave = testcheck.Must(speechsynth.WAVContent(speak(reply.Content, "alba")))(t)
		}
		line, _, err := media.DecodeAudio(ctx, wave.Data, uint64(len(wave.Data)))
		testcheck.NoError(t, err)
		stats, err := p.measure(line, turn.interrupt)
		trial.Browser = p.Browser
		if stats.Span > 0 {
			trial.Turns = append(trial.Turns, publication.AvatarTurn{
				Name: turn.name, Audio: wave.Descriptor.ID, Width: p.Width, Height: p.Height,
				Samples: len(line.Samples), Rate: int(line.Format.SampleRate), Frames: len(p.Pictures),
				Unique: stats.Unique, Gaps: stats.Gaps, Span: stats.Span, FPS: stats.FPS,
				EffectiveFPS: stats.EffectiveFPS, Target: liveFPS, Late: stats.Late,
				Missed: stats.Missed, WorstSync: stats.WorstSync, Drift: stats.Drift,
			})
		}
		if err != nil {
			t.Errorf("%s: %v", turn.name, err)
		}
		if len(p.Pictures) == 0 || len(p.Audio) == 0 || p.Origin == 0 {
			t.Fatal("missing audio output clock or displayed pictures")
		}
		audio := p.audible(line)
		if audio.IsZero() {
			t.Fatal("silent reply")
		}
		t.Logf("%s first received to scheduled=%s read ahead=%d peak unscheduled=%d", turn.name, time.Duration(p.First-p.Received)*time.Microsecond, p.Preload, p.Backlog)
		if p.Backlog > 3*liveFPS || p.Preload <= 0 || p.Received > p.First {
			t.Errorf("invalid read ahead for %s", turn.name)
		}
		visible := time.UnixMicro(p.Pictures[0].Wall)
		t.Logf("%s speech end to scheduled=%s audio output=%s visible=%s whole turn=%s playback=%+v peak VRAM=%d bytes peak RSS=%d bytes",
			turn.name, time.UnixMicro(p.First).Sub(start), audio.Sub(start), visible.Sub(start), whole, stats,
			driver.ProcessPeakBytes(), testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
		if turn.interrupt {
			if draw.prefilled {
				t.Error("interrupt turn reloaded the video model")
			}
			interruptedUpload = draw.uploaded
			cut := time.UnixMicro(p.Cut)
			t.Logf("interrupt to sources disconnected and canvas cleared=%s player closed=%s renderer stopped=%s",
				time.UnixMicro(p.Silent).Sub(cut), time.UnixMicro(p.Done).Sub(cut), draw.end.Sub(cut))
			if audio.After(cut) || !cut.Before(draw.end) || draw.frames >= p.Timeline.Frames {
				t.Error("interruption did not stop the live render")
			}
			continue
		}
		if live && turn.name != "cold" {
			if p.Opened <= 0 || p.Opened >= p.Received {
				t.Errorf("%s: warm audio device was not opened during synthesis", turn.name)
			}
			if visible.Sub(start) > liveDeadline {
				t.Errorf("%s first visible after %s, over %s", turn.name, visible.Sub(start), liveDeadline)
			}
		}
		if turn.name == "warm" {
			t.Logf("uploads before interruption %d, after restart %d", interruptedUpload, draw.uploaded)
			// Only a fresh transformer refines the two fixed prompts.
			if draw.prefilled || draw.uploaded == 0 || interruptedUpload == 0 {
				t.Error("an interrupted conversation reloaded the video model")
			}
		}
		if draw.window == 0 || !audio.Before(draw.last) || !visible.Before(draw.last) || audio.Before(draw.start) || visible.Before(draw.start) {
			t.Errorf("%s: first playback must be inside rendering", turn.name)
		}
		if turn.name == "long" {
			// The first decoder window arrives as a burst. It cannot
			// subsidize a slower steady rate during the rest of the reply.
			span := draw.last.Sub(draw.start) - draw.window
			rate := float64(draw.unique-17) / span.Seconds()
			t.Logf("produced %d unique frames of %d, %.2f fps after the first window, displayed %.2f fps", draw.unique, draw.frames, rate, stats.FPS)
			if span <= 0 || draw.unique < 200 || draw.unique != draw.frames || draw.frames != p.Timeline.Frames || rate < liveFPS {
				t.Error("insufficient sustained live production")
			}
		}
		elapsed := time.Duration(p.Pictures[len(p.Pictures)-1].Wall-p.Pictures[0].Wall) * time.Microsecond
		drift += max(0, elapsed-time.Duration(len(p.Pictures)-1)*time.Second/liveFPS)
		t.Logf("%s cumulative playback delay=%s", turn.name, drift)
		if drift > time.Second/liveFPS {
			t.Errorf("%s: cumulative playback delay %s exceeds one frame", turn.name, drift)
		}
	}
}
