package bookstudio

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/fsatomic"
)

// ShotTimelineItem represents one approved shot ready for FFmpeg assembly.
type ShotTimelineItem struct {
	ShotID             string
	VideoAbs           string
	AudioAbs           string
	DialogText         string
	DialogueTurns      []DialogueTurn // optional ordered multi-speaker turns for timed per-turn SRT subtitles
	SpeakerNames       map[string]string
	DurationSec        float64
	TransitionIn       string         // "continuous_latent", "match_cut", "dissolve", "j_cut", "l_cut"
	PreserveVideoAudio bool           // true for MiniMax H3 native lip-synced joint AV clips
	TrimStartSec       float64        // non-destructive head trim (from ShotNLE.TrimInFrames or overlap dedupe)
	TrimEndSec         float64        // non-destructive tail trim (from ShotNLE.TrimOutFrames)
	OverlapFadeSec     float64        // optional multi-lane centered crossfade duration (from ShotNLE.OverlapSwitch)
	IntertitleCard     *TitleCardSpec // optional zero-GPU Act/Chapter intertitle inserted immediately before this shot
}

// WriteSubtitlesSRT writes a standard SubRip (.srt) file aligned to cumulative shot durations.
func WriteSubtitlesSRT(outPath string, items []ShotTimelineItem) error {
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	var b strings.Builder
	cursor := 0.0
	idx := 1
	for i, it := range items {
		dur := it.DurationSec
		if dur <= 0 {
			dur = 4.0
		}
		if i > 0 && it.OverlapFadeSec > 0 && it.IntertitleCard == nil {
			cursor = math.Max(0, cursor-it.OverlapFadeSec)
		}
		if len(it.DialogueTurns) > 0 {
			// Emit one cleanly timed SRT cue per speaker turn proportional to word count.
			totalWords := 0
			var nonEmptyTurns []DialogueTurn
			for _, t := range it.DialogueTurns {
				if strings.TrimSpace(t.Line) != "" {
					nonEmptyTurns = append(nonEmptyTurns, t)
					totalWords += maxInt(1, len(strings.Fields(t.Line)))
				}
			}
			tCursor := cursor + 0.25
			avail := dur - 0.50
			if avail < 0.8 {
				tCursor = cursor
				avail = dur
			}
			for _, t := range nonEmptyTurns {
				w := maxInt(1, len(strings.Fields(t.Line)))
				span := avail * (float64(w) / float64(maxInt(1, totalWords)))
				endSec := tCursor + span - 0.12
				if endSec <= tCursor+0.25 {
					endSec = tCursor + span
				}
				label := strings.TrimSpace(t.Line)
				if len(nonEmptyTurns) > 1 && it.SpeakerNames != nil {
					if name := strings.TrimSpace(it.SpeakerNames[t.SpeakerID]); name != "" {
						label = name + ": " + label
					}
				}
				fmt.Fprintf(&b, "%d\n%s --> %s\n%s\n\n", idx, formatSRTTime(tCursor), formatSRTTime(endSec), label)
				idx++
				tCursor += span
			}
		} else if text := strings.TrimSpace(it.DialogText); text != "" {
			start := formatSRTTime(cursor)
			end := formatSRTTime(cursor + dur - 0.15)
			if cursor+dur-0.15 <= cursor {
				end = formatSRTTime(cursor + dur)
			}
			fmt.Fprintf(&b, "%d\n%s --> %s\n%s\n\n", idx, start, end, text)
			idx++
		}
		cursor += dur
	}
	return os.WriteFile(outPath, []byte(b.String()), 0o644)
}

func formatSRTTime(sec float64) string {
	if sec < 0 {
		sec = 0
	}
	totalMs := int(math.Round(sec * 1000))
	h := totalMs / 3600000
	m := (totalMs % 3600000) / 60000
	s := (totalMs % 60000) / 1000
	ms := totalMs % 1000
	return fmt.Sprintf("%02d:%02d:%02d,%03d", h, m, s, ms)
}

// CompositeOptions configures optional audio normalization, background music ducking,
// smooth audio crossfade transitions, subtitle burn-in, zero-GPU title/credit cards,
// unified encode profile, segment fingerprint caching, and post-mux ffprobe parity checks.
type CompositeOptions struct {
	MusicTrackPath string
	NormalizeAudio bool
	BurnSubtitles  bool
	CrossfadeSec   float64
	Profile        EncodeProfile
	OpeningCard    *TitleCardSpec
	CreditsCard    *TitleCardSpec
	DisableCache   bool
	VerifyParity   bool
}

// CompositeWithFFmpeg normalizes each shot (MP4 or GIF) to uniform WxH@FPS, muxes each shot's
// WAV dialog track (with optional loudnorm), optionally mixes an audio-ducked background
// music track underneath dialog, optionally burns SRT subtitles, concatenates all shots into
// one master MP4, and writes a synchronized .srt subtitle file alongside it.
func CompositeWithFFmpeg(ctx context.Context, ffmpegPath string, workDir string, width, height, fps int, items []ShotTimelineItem, opts CompositeOptions, outMP4, outSRT string) error {
	if len(items) == 0 {
		return fmt.Errorf("no clips to composite")
	}
	prof := normalizeEncodeProfile(opts.Profile)
	resolveFadeSec := func(it ShotTimelineItem, prevDur, curDur float64) float64 {
		tr := strings.TrimSpace(strings.ToLower(it.TransitionIn))
		fade := it.OverlapFadeSec
		if fade <= 0 && (tr == "dissolve" || tr == "fade" || tr == "fade_black") {
			if tr == "fade" || tr == "fade_black" {
				// Deliberate fade-through-black conveying passage of time.
				fade = 1.20
			} else if opts.CrossfadeSec >= 0.40 {
				fade = opts.CrossfadeSec
			} else {
				fade = 0.55
			}
		}
		if fade <= 0 {
			return 0
		}
		limit := math.Min(prevDur, curDur) * 0.25
		if limit < 0.08 {
			return 0
		}
		if fade > limit {
			fade = limit
		}
		return round2(fade)
	}

	srtItems := make([]ShotTimelineItem, 0, len(items)+4)
	if opts.OpeningCard != nil {
		openDur := opts.OpeningCard.Duration
		if openDur <= 0 {
			openDur = 3.2
		}
		srtItems = append(srtItems, ShotTimelineItem{ShotID: "opening-card", DurationSec: openDur})
	}
	prevItemDur := 0.0
	for i, it := range items {
		if it.IntertitleCard != nil {
			cardDur := it.IntertitleCard.Duration
			if cardDur <= 0 {
				cardDur = 2.6
			}
			srtItems = append(srtItems, ShotTimelineItem{ShotID: it.ShotID + "-intertitle", DurationSec: cardDur})
			prevItemDur = cardDur
		}
		srtIt := it
		if i > 0 && it.IntertitleCard == nil {
			srtIt.OverlapFadeSec = resolveFadeSec(it, prevItemDur, it.DurationSec)
		} else {
			srtIt.OverlapFadeSec = 0
		}
		srtItems = append(srtItems, srtIt)
		prevItemDur = it.DurationSec
	}
	if err := WriteSubtitlesSRT(outSRT, srtItems); err != nil {
		return err
	}
	segDir := filepath.Join(workDir, "segments")
	cacheDir := filepath.Join(segDir, "cache")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return err
	}

	type assembledSeg struct {
		path    string
		dur     float64
		transIn string
		fadeSec float64
	}
	var assembled []assembledSeg
	var listLines strings.Builder
	if opts.OpeningCard != nil {
		cardSpec := *opts.OpeningCard
		if cardSpec.Width <= 0 {
			cardSpec.Width = width
		}
		if cardSpec.Height <= 0 {
			cardSpec.Height = height
		}
		openMP4 := filepath.Join(segDir, "opening_card.mp4")
		if _, err := RenderTitleCardClip(ctx, ffmpegPath, cardSpec, fps, prof, openMP4); err != nil {
			return fmt.Errorf("opening title card: %w", err)
		}
		listLines.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(openMP4, "'", "'\\''")))
		openDur := cardSpec.Duration
		if openDur <= 0 {
			openDur = 3.2
		}
		assembled = append(assembled, assembledSeg{path: openMP4, dur: openDur})
	}

	for i, it := range items {
		if it.IntertitleCard != nil {
			cardSpec := *it.IntertitleCard
			if cardSpec.Width <= 0 {
				cardSpec.Width = width
			}
			if cardSpec.Height <= 0 {
				cardSpec.Height = height
			}
			cardMP4 := filepath.Join(segDir, fmt.Sprintf("intertitle_%03d.mp4", i+1))
			if _, err := RenderTitleCardClip(ctx, ffmpegPath, cardSpec, fps, prof, cardMP4); err != nil {
				return fmt.Errorf("intertitle card before %s: %w", it.ShotID, err)
			}
			listLines.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(cardMP4, "'", "'\\''")))
			cardDur := cardSpec.Duration
			if cardDur <= 0 {
				cardDur = 2.6
			}
			assembled = append(assembled, assembledSeg{path: cardMP4, dur: cardDur})
		}
		var nextPtr *ShotTimelineItem
		if i+1 < len(items) {
			nextPtr = &items[i+1]
		}
		segDur := it.DurationSec
		if segDur <= 0 {
			segDur = 4.0
		}
		if it.TrimEndSec > 0 && segDur-it.TrimEndSec >= 0.5 {
			segDur = segDur - it.TrimEndSec
		}
		fadeIn := 0.0
		if i > 0 && it.IntertitleCard == nil && len(assembled) > 0 {
			fadeIn = resolveFadeSec(it, assembled[len(assembled)-1].dur, segDur)
		}
		fp := ComputeSegmentFingerprint(width, height, fps, it, nextPtr, prof)
		segOut := filepath.Join(cacheDir, fmt.Sprintf("seg_%03d_%s.mp4", i+1, fp))
		if !opts.DisableCache {
			if st, err := os.Stat(segOut); err == nil && st.Size() > 0 {
				if _, vErr := VerifyMuxedMedia(ctx, segOut, width, height, 0.5); vErr == nil {
					listLines.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(segOut, "'", "'\\''")))
					assembled = append(assembled, assembledSeg{path: segOut, dur: segDur, transIn: it.TransitionIn, fadeSec: fadeIn})
					continue
				}
			}
		}
		segTmp := segOut + ".tmp.mp4"
		dur := it.DurationSec
		if dur <= 0 {
			dur = 4.0
		}
		if it.TrimEndSec > 0 && dur-it.TrimEndSec >= 0.5 {
			dur = dur - it.TrimEndSec
		}
		// Pad trailing video frames via clone hold if clip < dur, and pad trailing audio with silence (apad)
		// instead of -shortest so rendered GPU video frames are never truncated by shorter audio clips.
		vf := fmt.Sprintf("scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2,fps=%d,tpad=stop_mode=clone:stop_duration=%.3f,format=yuv420p", width, height, width, height, fps, dur)

		var args []string
		// Loop GIF or short clip cleanly to match exact spoken dialog duration;
		// if the clip is a dry-run/hybrid descriptor (.json), synthesize a dark slate stream
		// so FFmpeg always produces a real playable MP4 with the shot's WAV audio & SRT.
		ext := strings.ToLower(filepath.Ext(it.VideoAbs))
		if ext == ".gif" {
			args = append(args, "-y", "-stream_loop", "-1", "-i", it.VideoAbs)
		} else if ext == ".mp4" || ext == ".mov" || ext == ".webm" || ext == ".mkv" {
			args = append(args, "-y")
			if it.TrimStartSec > 0 {
				args = append(args, "-ss", fmt.Sprintf("%.3f", it.TrimStartSec))
			}
			args = append(args, "-i", it.VideoAbs)
		} else if ext == ".png" || ext == ".jpg" || ext == ".jpeg" {
			args = append(args, "-y", "-loop", "1", "-i", it.VideoAbs)
		} else {
			args = append(args, "-y", "-f", "lavfi", "-i", fmt.Sprintf("color=c=#0f172a:s=%dx%d:r=%d", width, height, fps))
		}
		commonV := []string{
			"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF),
			"-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
		}
		commonA := []string{
			"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate,
			"-movflags", "+faststart",
		}
		if it.PreserveVideoAudio && (ext == ".mp4" || ext == ".mov" || ext == ".webm" || ext == ".mkv") {
			// Preserve MiniMax H3's native lip-synced audio track directly from input 0.
			// Use short 18ms micro-fades to eliminate click seams without pumping room tone;
			// loudness normalization is applied globally across the stitched master track below.
			fadeOutStart := math.Max(0.1, dur-0.022)
			af := fmt.Sprintf("apad,afade=t=in:st=0:d=0.018,afade=t=out:st=%.3f:d=0.022", fadeOutStart)
			args = append(args,
				"-map", "0:v:0", "-map", "0:a:0?",
				"-vf", vf,
				"-af", af,
				"-t", fmt.Sprintf("%.3f", dur),
			)
			args = append(args, commonV...)
			args = append(args, commonA...)
			args = append(args, segTmp)
		} else if it.AudioAbs != "" {
			fadeOutStart := math.Max(0.1, dur-0.025)
			af := fmt.Sprintf("apad,afade=t=in:st=0:d=0.020,afade=t=out:st=%.3f:d=0.025", fadeOutStart)
			args = append(args, "-i", it.AudioAbs,
				"-map", "0:v:0", "-map", "1:a:0",
				"-vf", vf,
				"-af", af,
				"-t", fmt.Sprintf("%.3f", dur),
			)
			args = append(args, commonV...)
			args = append(args, commonA...)
			args = append(args, segTmp)
		} else {
			args = append(args, "-f", "lavfi", "-i", fmt.Sprintf("anullsrc=channel_layout=stereo:sample_rate=%d", prof.AudioSampleRate),
				"-map", "0:v:0", "-map", "1:a:0",
				"-vf", vf,
				"-t", fmt.Sprintf("%.3f", dur),
			)
			args = append(args, commonV...)
			args = append(args, commonA...)
			args = append(args, segTmp)
		}
		if out, err := runToolCombined(ctx, ffmpegPath, args...); err != nil {
			_ = os.Remove(segTmp)
			return fmt.Errorf("ffmpeg normalize shot %s: %v (%s)", it.ShotID, err, truncateText(string(out), 280))
		}
		if err := fsatomic.Replace(segTmp, segOut); err != nil {
			return fmt.Errorf("publish segment %s: %w", it.ShotID, err)
		}
		listLines.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(segOut, "'", "'\\''")))
		assembled = append(assembled, assembledSeg{path: segOut, dur: dur, transIn: it.TransitionIn, fadeSec: fadeIn})
	}

	if opts.CreditsCard != nil {
		cardSpec := *opts.CreditsCard
		if cardSpec.Width <= 0 {
			cardSpec.Width = width
		}
		if cardSpec.Height <= 0 {
			cardSpec.Height = height
		}
		creditsMP4 := filepath.Join(segDir, "credits_card.mp4")
		if _, err := RenderTitleCardClip(ctx, ffmpegPath, cardSpec, fps, prof, creditsMP4); err != nil {
			return fmt.Errorf("credits title card: %w", err)
		}
		listLines.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(creditsMP4, "'", "'\\''")))
		credDur := cardSpec.Duration
		if credDur <= 0 {
			credDur = 3.6
		}
		assembled = append(assembled, assembledSeg{path: creditsMP4, dur: credDur})
	}

	concatList := filepath.Join(segDir, "concat.txt")
	if err := os.WriteFile(concatList, []byte(listLines.String()), 0o644); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return err
	}
	concatTarget := outMP4
	hasMusic := strings.TrimSpace(opts.MusicTrackPath) != ""
	if hasMusic {
		if _, err := os.Stat(opts.MusicTrackPath); err != nil {
			hasMusic = false
		}
	}
	if opts.NormalizeAudio || hasMusic || opts.BurnSubtitles {
		concatTarget = filepath.Join(segDir, "pre_post.mp4")
	}
	hasXfade := false
	for k := 1; k < len(assembled); k++ {
		if assembled[k].fadeSec > 0 {
			hasXfade = true
			break
		}
	}
	if !hasXfade || len(assembled) < 2 {
		if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-f", "concat", "-safe", "0", "-i", concatList, "-c", "copy", "-movflags", "+faststart", concatTarget); err != nil {
			return fmt.Errorf("ffmpeg concat: %v (%s)", err, truncateText(string(out), 280))
		}
	} else {
		// Honor scene-change dissolve/fade transitions via frame-exact FFmpeg xfade + acrossfade
		// while keeping non-dissolve boundaries as crisp cuts/seamless continues in one filtergraph.
		var xArgs []string
		xArgs = append(xArgs, "-y")
		actualDurs := make([]float64, len(assembled))
		for k, seg := range assembled {
			xArgs = append(xArgs, "-i", seg.path)
			d := probeMediaDuration(ctx, seg.path)
			if d <= 0.1 {
				d = seg.dur
			}
			actualDurs[k] = d
		}
		var fc []string
		for k := range assembled {
			fc = append(fc,
				fmt.Sprintf("[%d:v]fps=%d,settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[vin%d]", k, fps, k),
				fmt.Sprintf("[%d:a]aresample=%d,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[ain%d]", k, prof.AudioSampleRate, k),
			)
		}
		vCur := "vin0"
		aCur := "ain0"
		cumDur := actualDurs[0]
		for k := 1; k < len(assembled); k++ {
			vNext := fmt.Sprintf("vx%d", k)
			aNext := fmt.Sprintf("ax%d", k)
			curDur := actualDurs[k]
			if assembled[k].fadeSec > 0 {
				d := assembled[k].fadeSec
				maxD := math.Min(cumDur, curDur) * 0.30
				if d > maxD {
					d = maxD
				}
				if d >= 0.08 {
					offset := math.Max(0.05, cumDur-d)
					xtype := "fade"
					trLow := strings.ToLower(strings.TrimSpace(assembled[k].transIn))
					if trLow == "fade" || trLow == "fade_black" {
						xtype = "fadeblack"
					}
					fc = append(fc,
						fmt.Sprintf("[%s][vin%d]xfade=transition=%s:duration=%.3f:offset=%.3f,settb=AVTB[%s]", vCur, k, xtype, d, offset, vNext),
						fmt.Sprintf("[%s][ain%d]acrossfade=d=%.3f:c1=tri:c2=tri[%s]", aCur, k, d, aNext),
					)
					cumDur = offset + curDur
					vCur = vNext
					aCur = aNext
					continue
				}
			}
			fc = append(fc,
				fmt.Sprintf("[%s][%s][vin%d][ain%d]concat=n=2:v=1:a=1[vc%d][%s];[vc%d]settb=AVTB[%s]", vCur, aCur, k, k, k, aNext, k, vNext),
			)
			cumDur += curDur
			vCur = vNext
			aCur = aNext
		}
		xArgs = append(xArgs,
			"-filter_complex", strings.Join(fc, ";"),
			"-map", "["+vCur+"]", "-map", "["+aCur+"]",
			"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF),
			"-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
			"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate,
			"-movflags", "+faststart",
			concatTarget,
		)
		if out, err := runToolCombined(ctx, ffmpegPath, xArgs...); err != nil {
			msg := strings.TrimSpace(string(out))
			if len(msg) > 500 {
				msg = "..." + msg[len(msg)-500:]
			}
			return fmt.Errorf("ffmpeg dissolve assembly: %v (%s)", err, msg)
		}
	}
	curInput := concatTarget
	if opts.NormalizeAudio {
		normOut := outMP4
		if hasMusic || opts.BurnSubtitles {
			normOut = filepath.Join(segDir, "global_loudnorm.mp4")
		}
		// Global loudness pass keeps room-tone/ambience consistent across cuts while copying video losslessly.
		if out, err := runToolCombined(ctx, ffmpegPath, "-y",
			"-i", curInput,
			"-map", "0:v:0", "-map", "0:a:0",
			"-c:v", "copy",
			"-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
			"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate,
			"-movflags", "+faststart",
			normOut,
		); err != nil {
			return fmt.Errorf("ffmpeg global loudnorm: %v (%s)", err, truncateText(string(out), 280))
		}
		curInput = normOut
	}
	if hasMusic {
		musicOut := outMP4
		if opts.BurnSubtitles {
			musicOut = filepath.Join(segDir, "with_music.mp4")
		}
		// Mix background music ducked gently (-16 dB) under spoken dialog, stopping at video end.
		if out, err := runToolCombined(ctx, ffmpegPath, "-y",
			"-i", curInput,
			"-stream_loop", "-1", "-i", opts.MusicTrackPath,
			"-filter_complex", "[1:a]volume=0.16[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
			"-map", "0:v:0", "-map", "[aout]",
			"-c:v", "copy", "-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate,
			"-movflags", "+faststart", "-shortest",
			musicOut,
		); err != nil {
			return fmt.Errorf("ffmpeg music ducking mix: %v (%s)", err, truncateText(string(out), 280))
		}
		curInput = musicOut
	}
	if opts.BurnSubtitles {
		escapedSRT := strings.ReplaceAll(filepath.ToSlash(outSRT), ":", "\\:")
		if out, err := runToolCombined(ctx, ffmpegPath, "-y",
			"-i", curInput,
			"-vf", fmt.Sprintf("subtitles='%s':force_style='FontSize=20,Outline=1'", escapedSRT),
			"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF),
			"-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
			"-c:a", "copy", "-movflags", "+faststart",
			outMP4,
		); err != nil {
			// Fall back cleanly to copying curInput if host ffmpeg lacks libass.
			if copyErr := copyFileAtomic(curInput, outMP4); copyErr != nil {
				return fmt.Errorf("ffmpeg subtitle burn: %v (%s)", err, truncateText(string(out), 200))
			}
		}
	}
	if opts.VerifyParity {
		if _, err := VerifyMuxedMedia(ctx, outMP4, width, height, 0.45); err != nil {
			return err
		}
	}
	return nil
}

// UpscaleWithFFmpeg scales an MP4 using Lanczos + light sharpening while preserving audio.
func UpscaleWithFFmpeg(ctx context.Context, ffmpegPath, inMP4, outMP4 string, targetW, targetH int) error {
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return err
	}
	vf := fmt.Sprintf("scale=%d:%d:flags=lanczos,unsharp=3:3:0.4:3:3:0.0", targetW, targetH)
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-i", inMP4, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", outMP4); err != nil {
		return fmt.Errorf("ffmpeg upscale: %v (%s)", err, truncateText(string(out), 280))
	}
	return nil
}

// ExtractKeyframePNG extracts one representative PNG frame from a rendered MP4 or GIF clip
// so the batched VLM shot-QA pass can inspect rendered clips against character cards.
func ExtractKeyframePNG(ctx context.Context, videoPath, outPNG string) error {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outPNG), 0o755); err != nil {
		return err
	}
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-i", videoPath, "-vframes", "1", outPNG); err != nil {
		return fmt.Errorf("ffmpeg keyframe extract: %v (%s)", err, truncateText(string(out), 200))
	}
	return nil
}

// probeMediaDuration returns the exact duration in seconds of an MP4/WAV via ffprobe.
func probeMediaDuration(ctx context.Context, mediaPath string) float64 {
	ffprobePath, err := LookTool("ffprobe")
	if err != nil {
		return 0
	}
	out, err := runToolStdout(ctx, ffprobePath, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", mediaPath)
	if err != nil {
		return 0
	}
	v, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	if err != nil || v <= 0 {
		return 0
	}
	return v
}

// ExtractTailClipVideo extracts the exact trailing overlapFrames (snapped onto MiniMax H3's
// 17*k + 5 temporal latent grid, e.g. the last half of a clip: 90, 141, or 175 frames) with
// synchronized 32 kHz stereo audio into one high-quality MP4 so ComfyUI's LoadVideo ->
// GetVideoComponents -> MiniMaxH3AddGuide(frame_idx=0) seeds the next clip's latent prefix
// with full multi-second motion velocity, room geometry, and voice continuity.
func ExtractTailClipVideo(ctx context.Context, videoPath, outDir, prefix string, overlapFrames, fps int) (string, int) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return "", 0
	}
	if fps <= 0 {
		fps = 24
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", 0
	}
	dur := probeMediaDuration(ctx, videoPath)
	if dur <= 0.25 {
		return "", 0
	}
	totalFrames := int(math.Round(dur * float64(fps)))
	if overlapFrames <= 0 {
		overlapFrames = DeriveHalfClipOverlapFrames(totalFrames, 0.50, totalFrames/2)
	}
	// Snap overlap onto valid H3 17*k + 5 grid and keep strictly shorter than source clip.
	if overlapFrames >= totalFrames {
		overlapFrames = AlignH3FramesDown(maxInt(5, totalFrames-5))
	} else {
		overlapFrames = AlignH3FramesDown(overlapFrames)
	}
	if overlapFrames < 5 {
		overlapFrames = 5
	}
	tailDur := float64(overlapFrames) / float64(fps)
	startSec := dur - tailDur
	if startSec < 0 {
		startSec = 0
	}
	outMP4 := filepath.Join(outDir, fmt.Sprintf("%s_tail_clip_%df.mp4", prefix, overlapFrames))
	if _, err := runToolCombined(ctx, ffmpegPath,
		"-y", "-v", "error",
		"-ss", fmt.Sprintf("%.4f", startSec),
		"-i", videoPath,
		"-r", fmt.Sprintf("%d", fps),
		"-frames:v", fmt.Sprintf("%d", overlapFrames),
		"-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p",
		"-ar", "32000", "-ac", "2", "-c:a", "aac", "-b:a", "192k",
		"-t", fmt.Sprintf("%.4f", tailDur+0.02),
		outMP4,
	); err != nil {
		return "", 0
	}
	// Verify actual encoded frame count and snap down to 17*k + 5 (MiniMaxH3AddGuide crops to 17*k + 5).
	actualFrames := overlapFrames
	if ffprobePath, pErr := LookTool("ffprobe"); pErr == nil {
		out, pErr := runToolStdout(ctx, ffprobePath,
			"-v", "error", "-count_frames", "-select_streams", "v:0",
			"-show_entries", "stream=nb_read_frames",
			"-of", "default=noprint_wrappers=1:nokey=1", outMP4,
		)
		if pErr == nil {
			if n, nErr := strconv.Atoi(strings.TrimSpace(string(out))); nErr == nil && n >= 5 {
				actualFrames = AlignH3FramesDown(n)
			}
		}
	}
	return outMP4, actualFrames
}

// ExtractTailClip5Frames extracts the final 5 frames (valid MiniMax H3 17*0+5 guide length)
// and final 0.21s 32 kHz stereo WAV audio tail of a rendered clip so the next continuous_latent
// shot can anchor BOTH motion velocity and room acoustics at frame_idx=0 via MiniMaxH3AddGuide.
func ExtractTailClip5Frames(ctx context.Context, videoPath, outDir, prefix string) ([]string, string) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return nil, ""
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, ""
	}
	dur := probeMediaDuration(ctx, videoPath)
	seekSec := dur - 0.25
	if seekSec < 0 {
		seekSec = 0
	}
	pattern := filepath.Join(outDir, prefix+"_tail_%02d.png")
	if _, err := runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", seekSec), "-i", videoPath, "-vsync", "0", pattern); err != nil {
		return nil, ""
	}
	matches, _ := filepath.Glob(filepath.Join(outDir, prefix+"_tail_*.png"))
	if len(matches) < 5 {
		return nil, ""
	}
	// Keep the exact final 5 frames in chronological order and remove any extra leading frame.
	extra := matches[:len(matches)-5]
	for _, old := range extra {
		_ = os.Remove(old)
	}
	tail5 := matches[len(matches)-5:]
	wavOut := filepath.Join(outDir, prefix+"_tail_audio.wav")
	audStart := dur - 0.22
	if audStart < 0 {
		audStart = 0
	}
	if _, err := runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", audStart), "-i", videoPath, "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", wavOut); err != nil {
		wavOut = ""
	}
	return tail5, wavOut
}

// ExtractLastFramePNG extracts the final frame of a rendered clip for explicit last_frame_handoff
// visual continuity into the next continuation shot.
func ExtractLastFramePNG(ctx context.Context, videoPath, outPNG string) error {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outPNG), 0o755); err != nil {
		return err
	}
	// -sseof -0.15 seeks near the end of MP4/GIF; fallback to first frame if clip is very short.
	if _, err := runToolCombined(ctx, ffmpegPath, "-y", "-sseof", "-0.15", "-i", videoPath, "-update", "1", "-frames:v", "1", outPNG); err != nil {
		return ExtractKeyframePNG(ctx, videoPath, outPNG)
	}
	return nil
}

// ExtractFrameAtPNG extracts the exact video frame at timeSec for M6 keyframe-first Fix Frame repair.
func ExtractFrameAtPNG(ctx context.Context, videoPath string, timeSec float64, outPNG string) error {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outPNG), 0o755); err != nil {
		return err
	}
	if timeSec < 0 {
		timeSec = 0
	}
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", timeSec), "-i", videoPath, "-frames:v", "1", "-update", "1", outPNG); err != nil {
		return fmt.Errorf("ffmpeg extract frame at %.2fs: %v (%s)", timeSec, err, truncateText(string(out), 200))
	}
	return nil
}

// ExtractRangeAnchorFrames extracts up to 5 prefix frames right before inSec, up to 5 suffix frames
// right after outSec, and a 0.21s 32 kHz stereo audio prefix right before inSec for M6 in-place range edits.
func ExtractRangeAnchorFrames(ctx context.Context, videoPath string, inSec, outSec float64, outDir, prefix string) (prefixFrames []string, suffixFrames []string, prefixAudioWAV string) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return nil, nil, ""
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, nil, ""
	}
	preStart := math.Max(0, inSec-0.25)
	if inSec > 0.05 {
		prePat := filepath.Join(outDir, prefix+"_pre_%02d.png")
		_, _ = runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", preStart), "-to", fmt.Sprintf("%.3f", inSec), "-i", videoPath, "-vsync", "0", prePat)
		if matches, _ := filepath.Glob(filepath.Join(outDir, prefix+"_pre_*.png")); len(matches) > 0 {
			if len(matches) > 5 {
				matches = matches[len(matches)-5:]
			}
			prefixFrames = matches
		}
		audOut := filepath.Join(outDir, prefix+"_pre_audio.wav")
		audStart := math.Max(0, inSec-0.22)
		if _, err := runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", audStart), "-to", fmt.Sprintf("%.3f", inSec), "-i", videoPath, "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", audOut); err == nil {
			prefixAudioWAV = audOut
		}
	}
	dur := probeMediaDuration(ctx, videoPath)
	if dur > outSec+0.05 {
		sufEnd := math.Min(dur, outSec+0.25)
		sufPat := filepath.Join(outDir, prefix+"_suf_%02d.png")
		_, _ = runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", outSec), "-to", fmt.Sprintf("%.3f", sufEnd), "-i", videoPath, "-vsync", "0", sufPat)
		if matches, _ := filepath.Glob(filepath.Join(outDir, prefix+"_suf_*.png")); len(matches) > 0 {
			if len(matches) > 5 {
				matches = matches[:5]
			}
			suffixFrames = matches
		}
	}
	return prefixFrames, suffixFrames, prefixAudioWAV
}

// SpliceRangeWithFFmpeg replaces [inSec, outSec] inside origMP4 with patchMP4 while preserving
// the untouched prefix [0, inSec] and suffix [outSec, end] at unified master profile.
func SpliceRangeWithFFmpeg(ctx context.Context, origMP4, patchMP4 string, inSec, outSec float64, outMP4 string) error {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return err
	}
	dur := probeMediaDuration(ctx, origMP4)
	tmpDir, err := os.MkdirTemp(filepath.Dir(outMP4), "splice-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	prof := DefaultMasterEncodeProfile()
	var parts []string
	if inSec > 0.05 {
		head := filepath.Join(tmpDir, "head.mp4")
		if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-i", origMP4, "-t", fmt.Sprintf("%.3f", inSec),
			"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF), "-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
			"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate, head); err != nil {
			return fmt.Errorf("splice head: %v (%s)", err, truncateText(string(out), 200))
		}
		parts = append(parts, head)
	}
	mid := filepath.Join(tmpDir, "mid.mp4")
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-i", patchMP4,
		"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF), "-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
		"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate, mid); err != nil {
		return fmt.Errorf("splice patch: %v (%s)", err, truncateText(string(out), 200))
	}
	parts = append(parts, mid)

	if dur > outSec+0.05 {
		tail := filepath.Join(tmpDir, "tail.mp4")
		if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-ss", fmt.Sprintf("%.3f", outSec), "-i", origMP4,
			"-c:v", "libx264", "-preset", prof.VideoPreset, "-crf", fmt.Sprintf("%d", prof.VideoCRF), "-profile:v", prof.VideoProfile, "-pix_fmt", "yuv420p",
			"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate, tail); err != nil {
			return fmt.Errorf("splice tail: %v (%s)", err, truncateText(string(out), 200))
		}
		parts = append(parts, tail)
	}

	var list strings.Builder
	for _, p := range parts {
		list.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(p, "'", "'\\''")))
	}
	listPath := filepath.Join(tmpDir, "concat.txt")
	if err := os.WriteFile(listPath, []byte(list.String()), 0o644); err != nil {
		return err
	}
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", "-movflags", "+faststart", outMP4); err != nil {
		return fmt.Errorf("splice concat: %v (%s)", err, truncateText(string(out), 200))
	}
	return nil
}

// ApplyCPUAudioRangePatch mutes or ducks (gainDB in [-60, +12], <= -60 = full mute)
// an [inSec, outSec] range instantaneously on CPU with smooth cosine ramps (default 20ms)
// and zero video re-encoding (-c:v copy).
func ApplyCPUAudioRangePatch(ctx context.Context, inMP4, outMP4 string, inSec, outSec, gainDB float64, rampMs int) error {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return err
	}
	if inSec < 0 {
		inSec = 0
	}
	if outSec <= inSec {
		return fmt.Errorf("invalid audio patch range [%.3f, %.3f]", inSec, outSec)
	}
	if gainDB < -60 {
		gainDB = -60
	}
	if gainDB > 12 {
		gainDB = 12
	}
	if rampMs <= 0 {
		rampMs = 20
	}
	rampSec := float64(rampMs) / 1000.0
	if rampSec*2 > (outSec - inSec) {
		rampSec = (outSec - inSec) / 2.0
	}
	targetGain := math.Pow(10.0, gainDB/20.0)
	if gainDB <= -60 {
		targetGain = 0.0
	}
	// Piecewise smooth cosine ramp into targetGain at [inSec, inSec+ramp], hold on [inSec+ramp, outSec-ramp],
	// and cosine ramp back to 1.0 on [outSec-ramp, outSec].
	rInEnd := inSec + rampSec
	rOutStart := outSec - rampSec
	volExpr := fmt.Sprintf(
		"if(between(t,%.4f,%.4f), 1.0+(%.6f-1.0)*0.5*(1-cos(PI*(t-%.4f)/%.4f)), "+
			"if(between(t,%.4f,%.4f), %.6f, "+
			"if(between(t,%.4f,%.4f), %.6f+(1.0-%.6f)*0.5*(1-cos(PI*(t-%.4f)/%.4f)), 1.0)))",
		inSec, rInEnd, targetGain, inSec, math.Max(0.001, rampSec),
		rInEnd, rOutStart, targetGain,
		rOutStart, outSec, targetGain, targetGain, rOutStart, math.Max(0.001, rampSec),
	)
	prof := DefaultMasterEncodeProfile()
	if out, err := runToolCombined(ctx, ffmpegPath, "-y",
		"-i", inMP4,
		"-map", "0:v:0", "-map", "0:a:0?",
		"-c:v", "copy",
		"-af", fmt.Sprintf("volume='%s':eval=frame", volExpr),
		"-c:a", "aac", "-ar", fmt.Sprintf("%d", prof.AudioSampleRate), "-ac", "2", "-b:a", prof.AudioBitrate,
		"-movflags", "+faststart",
		outMP4,
	); err != nil {
		return fmt.Errorf("ffmpeg cpu audio range patch: %v (%s)", err, truncateText(string(out), 280))
	}
	return nil
}

// CompositeDraftPacketCopy builds an instant on-demand Draft MP4 using stream-copy concat
// (zero video re-encoding stall after renders or edits). Falls back cleanly if clips are non-MP4.
func CompositeDraftPacketCopy(ctx context.Context, ffmpegPath string, workDir string, items []ShotTimelineItem, outMP4, outSRT string) error {
	if len(items) == 0 {
		return fmt.Errorf("no clips for draft export")
	}
	if err := WriteSubtitlesSRT(outSRT, items); err != nil {
		return err
	}
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return err
	}
	var list strings.Builder
	mp4Count := 0
	for _, it := range items {
		ext := strings.ToLower(filepath.Ext(it.VideoAbs))
		if ext != ".mp4" && ext != ".mov" && ext != ".mkv" {
			continue
		}
		if _, err := os.Stat(it.VideoAbs); err != nil {
			continue
		}
		list.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(it.VideoAbs, "'", "'\\''")))
		if it.TrimStartSec > 0 {
			list.WriteString(fmt.Sprintf("inpoint %.3f\n", it.TrimStartSec))
		}
		if it.DurationSec > 0 && it.TrimEndSec > 0 && it.DurationSec-it.TrimEndSec >= 0.5 {
			list.WriteString(fmt.Sprintf("outpoint %.3f\n", it.TrimStartSec+it.DurationSec-it.TrimEndSec))
		}
		mp4Count++
	}
	if mp4Count == 0 {
		return fmt.Errorf("no rendered MP4 clips available for packet-copy draft")
	}
	listPath := filepath.Join(workDir, "draft_concat.txt")
	if err := os.WriteFile(listPath, []byte(list.String()), 0o644); err != nil {
		return err
	}
	if out, err := runToolCombined(ctx, ffmpegPath, "-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", "-movflags", "+faststart", outMP4); err != nil {
		return fmt.Errorf("ffmpeg draft packet-copy concat: %v (%s)", err, truncateText(string(out), 280))
	}
	return nil
}
