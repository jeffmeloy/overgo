// Command bookstudio-bench benchmarks real CUDA pinned-memory double-buffered
// block streaming across consumer/Colab L4 VRAM budgets (8 / 12 / 16 / 24 GB)
// and verifies real Drama 3 GGUF inspection + Codebook-MTP / ModifiedDAC 44.1 kHz vocoding.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"overgo/internal/bookstudio"
	"overgo/internal/bookstudio/cudastream"
	"overgo/internal/bookstudio/drama3"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
)

func main() {
	dev := flag.Int("device", 0, "CUDA device index")
	blocks := flag.Int("blocks", 40, "Total transformer blocks to stream (MiniMax H3 pruned DiT = 40)")
	blockMiB := flag.Int("block-mib", 128, "Size of each block in MiB (e.g. 128 MiB = 5 GiB smoke, 300 MiB = 12 GiB Q4 H3)")
	budgetsStr := flag.String("budgets", "2,4,6,8", "Comma-separated weight VRAM budgets in GiB to benchmark")
	dramaBackbone := flag.String("drama3-backbone", "", "Optional path to drama3-*.gguf to inspect")
	dramaMMProj := flag.String("drama3-mmproj", "", "Optional path to mmproj-drama3-*.gguf to inspect / smoke-vocode")
	dramaWavOut := flag.String("drama3-wav-out", "", "If set with -drama3-mmproj, runs real Codebook-MTP + ModifiedDAC 44.1 kHz synthesis and writes a smoke WAV")
	dramaFrames := flag.Int("drama3-frames", 4, "Number of 21.53 Hz frames (~46.4 ms each) to synthesize in Drama 3 vocoder smoke")
	seedStore := flag.Bool("seed-overgodb", false, "Publish Overgo's built-in architecture profiles into OVERGO_DATA_ROOT/overgodb-store")
	voiceWorkspace := flag.String("voice-workspace", "", "Re-voice an exported BookStudio workspace using native Overgo pocket-tts + Nemotron ASR verification, then re-composite & 2x upscale")
	asJSON := flag.Bool("json", false, "Output JSON report")
	flag.Parse()

	if *seedStore {
		seedOvergoDBProfiles()
		return
	}

	if *voiceWorkspace != "" {
		runVoiceWorkspace(*voiceWorkspace)
		return
	}

	if *dramaBackbone != "" || *dramaMMProj != "" {
		runDrama3Check(*dramaBackbone, *dramaMMProj, *dramaWavOut, *dramaFrames)
		return
	}

	var budgets []float64
	for _, tok := range strings.Split(*budgetsStr, ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil || v <= 0 {
			log.Fatalf("invalid budget %q", tok)
		}
		budgets = append(budgets, v)
	}

	results, err := cudastream.RunBenchmark(context.Background(), *dev, *blocks, *blockMiB, budgets)
	if err != nil {
		log.Fatalf("bookstudio-bench: %v", err)
	}
	if *asJSON {
		b, _ := json.MarshalIndent(results, "", "  ")
		fmt.Println(string(b))
		return
	}
	for _, r := range results {
		fmt.Printf("GPU=%s | budget=%.1f GiB | resident=%d/%d | streamed=%.2f GiB | peak=%.2f GiB | prep=%.1f ms | pass=%.1f ms | H2D=%.2f GB/s\n",
			r.GPUName, r.BudgetGB, r.Plan.ResidentBlocks, r.Plan.TotalBlocks,
			r.StreamedGB, float64(r.PeakDeviceBytes)/float64(1<<30),
			r.PrepareMS, r.PassMS, r.EffectiveH2DGBs)
	}
}

func runDrama3Check(backbonePath, mmprojPath, wavOut string, frames int) {
	t0 := time.Now()
	rep, err := drama3.InspectGGUF(backbonePath, mmprojPath)
	if err != nil {
		log.Fatalf("drama3 inspect: %v", err)
	}
	b, _ := json.MarshalIndent(rep, "", "  ")
	fmt.Printf("Drama 3 GGUF Inspection (%s):\n%s\n", time.Since(t0).Round(time.Millisecond), string(b))
	if !rep.ReadyForOvergo {
		log.Fatalf("drama3 GGUF failed readiness check: %v", rep.Notes)
	}
	if wavOut == "" || mmprojPath == "" {
		return
	}
	if frames <= 0 {
		frames = 4
	}
	tLoad := time.Now()
	bundle, err := drama3.LoadMMProj(mmprojPath, true, true)
	if err != nil {
		log.Fatalf("drama3 LoadMMProj: %v", err)
	}
	fmt.Printf("Loaded real Drama 3 MMProj (%d MTP layers, %d pre-tfm, %d up, %d DAC stages) in %s\n",
		len(bundle.CodebookMTP.Blocks), len(bundle.Vocoder.PreTfmBlocks), len(bundle.Vocoder.UpBlocks), len(bundle.Vocoder.Stages),
		time.Since(tLoad).Round(time.Millisecond))

	tMTP := time.Now()
	st := bundle.CodebookMTP.NewState()
	hidden := make([]float32, bundle.CodebookMTP.Cfg.Dim)
	for i := range hidden {
		hidden[i] = float32((i%17)-8) * 0.02
	}
	codes := make([][drama3.NumCodebooks]int, frames)
	for f := 0; f < frames; f++ {
		c, err := st.Step(hidden, (128+f*37)%bundle.CodebookMTP.Cfg.VocabSize)
		if err != nil {
			log.Fatalf("drama3 MTP frame %d: %v", f, err)
		}
		codes[f] = c
	}
	fmt.Printf("Codebook-MTP predicted %d frames in %s (frame0=%v)\n", frames, time.Since(tMTP).Round(time.Millisecond), codes[0])

	tVoc := time.Now()
	pcm, err := bundle.Vocoder.DecodeFramesToPCM(codes)
	if err != nil {
		log.Fatalf("drama3 DAC vocode: %v", err)
	}
	wav := drama3.EncodeMonoWAV(pcm, drama3.SampleRateHz)
	if err := os.WriteFile(wavOut, wav, 0o644); err != nil {
		log.Fatalf("write wav: %v", err)
	}
	fmt.Printf("ModifiedDAC decoded %d frames -> %d samples (%.3fs @ 44.1 kHz) in %s -> %s (%d bytes)\n",
		frames, len(pcm), float64(len(pcm))/float64(drama3.SampleRateHz), time.Since(tVoc).Round(time.Millisecond), wavOut, len(wav))
}

func seedOvergoDBProfiles() {
	roots, err := dataroot.Resolve()
	if err != nil {
		log.Fatalf("seed-overgodb: %v", err)
	}
	store, err := overgodb.Create(roots.Store)
	if err != nil {
		log.Fatalf("seed-overgodb: open store %s: %v", roots.Store, err)
	}
	defer store.Close()
	pub, err := modelrecipetest.PublishArchitectureProfileCatalog(context.Background(), store)
	if err != nil {
		log.Fatalf("seed-overgodb: publish architecture profiles: %v", err)
	}
	fmt.Printf("OvergoDB architecture profiles ready in %s: %d/%d published (changed=%v)\n",
		roots.Store, pub.Coverage.Published, pub.Coverage.Registered, pub.Changed)
}

func runVoiceWorkspace(workspaceDir string) {
	ctx := context.Background()
	ttsDir := bookstudio.DiscoverLocalPocketTTS()
	if ttsDir == "" {
		log.Fatalf("voice-workspace: no local pocket-tts directory found")
	}
	asrDir := bookstudio.DiscoverLocalASR("nemotron-3.5-asr-streaming-0.6b")
	fmt.Printf("Native Overgo Speech Engine:\n  TTS: %s\n  ASR: %s\n", ttsDir, asrDir)

	projPath := filepath.Join(workspaceDir, "final_output", "monkeys_paw_complete_screenplay_and_review.json")
	raw, err := os.ReadFile(projPath)
	if err != nil {
		log.Fatalf("read project json %s: %v", projPath, err)
	}
	var p bookstudio.Project
	if err := json.Unmarshal(raw, &p); err != nil {
		log.Fatalf("parse project json: %v", err)
	}

	eng := bookstudio.NewLocalSpeechEngine(ttsDir, asrDir)
	voices := map[string]string{}
	names := map[string]string{}
	for _, c := range p.Characters {
		voices[c.ID] = c.VoiceProfile
		names[c.ID] = c.Name
	}

	type shotASRRow struct {
		ShotID     string  `json:"shot_id"`
		Speaker    string  `json:"speaker"`
		Voice      string  `json:"voice"`
		Duration   float64 `json:"duration_sec"`
		Script     string  `json:"script"`
		ASRHeard   string  `json:"asr_heard"`
		WordMatch  float64 `json:"word_match"`
		Attempts   int     `json:"attempts"`
	}
	var report []shotASRRow
	var timeline []bookstudio.ShotTimelineItem

	clipsDir := filepath.Join(workspaceDir, "assets", "clips")
	audioDir := filepath.Join(workspaceDir, "assets", "audio")
	_ = os.MkdirAll(audioDir, 0o755)

	tStart := time.Now()
	totalMatch := 0.0
	asrCount := 0

	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			for hi := range p.Chapters[ci].Scenes[si].Shots {
				sh := &p.Chapters[ci].Scenes[si].Shots[hi]
				spoken := bookstudio.CondenseSpokenLine(sh.DialogText)
				if spoken == "" {
					spoken = bookstudio.CondenseSpokenLine(sh.VisualPrompt)
				}
				sh.DialogText = spoken

				voiceProf := voices[sh.SpeakerID]
				res, err := eng.SpeakAndVerify(ctx, spoken, voiceProf, sh.Seed)
				if err != nil {
					log.Fatalf("SpeakAndVerify %s: %v", sh.ID, err)
				}

				wavPath := filepath.Join(audioDir, sh.ID+".wav")
				if err := os.WriteFile(wavPath, res.WAVBytes, 0o644); err != nil {
					log.Fatalf("write wav %s: %v", wavPath, err)
				}
				sh.MeasuredAudioSec = res.DurationSec
				sh.AudioTranscript = res.ASRTranscript

				if res.ASRVerified {
					totalMatch += res.ASRWordMatch
					asrCount++
				}
				report = append(report, shotASRRow{
					ShotID:    sh.ID,
					Speaker:   names[sh.SpeakerID],
					Voice:     res.Voice,
					Duration:  res.DurationSec,
					Script:    res.TargetText,
					ASRHeard:  res.ASRTranscript,
					WordMatch: res.ASRWordMatch,
					Attempts:  res.Attempts,
				})
				fmt.Printf("  %-12s | %-21s (%-6s) | %5.2fs | match=%5.1f%% (try %d)\n    script: %s\n    heard : %s\n",
					sh.ID, names[sh.SpeakerID], res.Voice, res.DurationSec, res.ASRWordMatch*100, res.Attempts, res.TargetText, res.ASRTranscript)

				// Locate the selected (edited if edited, else rendered) GPU MP4 clip in assets/clips/.
				var videoAbs string
				selID := sh.SelectedAttemptID
				for _, att := range sh.Attempts {
					if att.ID == selID || (selID == "" && att.VideoPath != "") {
						cand := filepath.Join(clipsDir, fmt.Sprintf("%s_%s", sh.ID, filepath.Base(att.VideoPath)))
						if _, err := os.Stat(cand); err == nil {
							videoAbs = cand
							break
						}
					}
				}
				if videoAbs == "" {
					// Fallback glob in assets/clips/
					if matches, _ := filepath.Glob(filepath.Join(clipsDir, sh.ID+"_*.mp4")); len(matches) > 0 {
						videoAbs = matches[len(matches)-1]
					}
				}
				if videoAbs == "" {
					log.Fatalf("missing rendered GPU MP4 clip for %s in %s", sh.ID, clipsDir)
				}
				// Ensure shot duration is at least the full spoken audio + 0.35s breath margin (and >= 3.0s).
				dur := res.DurationSec + 0.35
				if dur < 3.0 {
					dur = 3.0
				}
				timeline = append(timeline, bookstudio.ShotTimelineItem{
					ShotID:      sh.ID,
					VideoAbs:    videoAbs,
					AudioAbs:    wavPath,
					DialogText:  res.TargetText,
					DurationSec: dur,
				})
			}
		}
	}

	avgMatch := 0.0
	if asrCount > 0 {
		avgMatch = totalMatch / float64(asrCount)
	}
	fmt.Printf("\nSynthesized & ASR-verified %d shots in %s (avg Nemotron ASR word match: %.1f%%)\n",
		len(report), time.Since(tStart).Round(time.Millisecond), avgMatch*100)

	// Persist updated screenplay + ASR verification report.
	asrReportPath := filepath.Join(workspaceDir, "final_output", "monkeys_paw_asr_verification.json")
	repJSON, _ := json.MarshalIndent(map[string]any{
		"tts_model":      filepath.Base(ttsDir),
		"asr_model":      filepath.Base(asrDir),
		"shots_verified": asrCount,
		"avg_word_match": avgMatch,
		"shots":          report,
	}, "", "  ")
	_ = os.WriteFile(asrReportPath, repJSON, 0o644)
	projUpdated, _ := json.MarshalIndent(&p, "", "  ")
	_ = os.WriteFile(projPath, projUpdated, 0o644)

	ffmpegPath, err := exec.LookPath("ffmpeg")
	if err != nil {
		log.Fatalf("ffmpeg not found: %v", err)
	}
	workDir := filepath.Join(os.TempDir(), fmt.Sprintf("bookstudio_recomp_%d", time.Now().UnixNano()))
	defer os.RemoveAll(workDir)

	masterOut := filepath.Join(workspaceDir, "final_output", "the_monkeys_paw_complete_film_master_cut.mp4")
	srtOut := filepath.Join(workspaceDir, "final_output", "the_monkeys_paw_complete_film_subtitles.srt")
	final2xOut := filepath.Join(workspaceDir, "final_output", "the_monkeys_paw_complete_film_final_2x.mp4")

	w := p.Config.Width
	h := p.Config.Height
	fps := p.Config.FPS
	if w <= 0 {
		w = 480
	}
	if h <= 0 {
		h = 320
	}
	if fps <= 0 {
		fps = 12
	}
	fmt.Printf("Re-compositing %d GPU clips + 24 kHz spoken English WAVs + loudnorm + burned SRT...\n", len(timeline))
	if err := bookstudio.CompositeWithFFmpeg(ctx, ffmpegPath, workDir, w, h, fps, timeline, bookstudio.CompositeOptions{
		NormalizeAudio: true,
		BurnSubtitles:  true,
	}, masterOut, srtOut); err != nil {
		log.Fatalf("CompositeWithFFmpeg: %v", err)
	}
	fmt.Printf("Upscaling 2x HD -> %s (%dx%d)...\n", final2xOut, w*2, h*2)
	if err := bookstudio.UpscaleWithFFmpeg(ctx, ffmpegPath, masterOut, final2xOut, w*2, h*2); err != nil {
		log.Fatalf("UpscaleWithFFmpeg: %v", err)
	}
	fmt.Printf("DONE! Voiced & ASR-verified film saved:\n  %s\n  %s\n  %s\n  %s\n", final2xOut, masterOut, srtOut, asrReportPath)
}
