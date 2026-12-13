package bookstudio

import (
	"fmt"
	"math"
	"strings"
)

// Canonical cinema pacing constants with explicit provenance.
// Every stage (director prompt, screenplay fallback, continuity audit, table read,
// beat splitting, and auto-repair) derives durations from these single values so
// audit, table read, and split can never disagree on any shot.
const (
	// DramaticSpeechWordsPerSecond is the pre-TTS fallback speaking rate (3.0 w/s = 180 WPM
	// active speech, which yields ~140-156 WPM overall once ActionBeatPadSeconds is added).
	// Whenever TTS audio has been measured (Shot.MeasuredAudioSec > 0), measured audio
	// duration supersedes this estimator.
	DramaticSpeechWordsPerSecond = 3.0

	// ActionBeatPadSeconds reserves breathing room around spoken dialogue (0.35s head intake
	// + 0.65s tail hold/reaction) so cuts never clip the first or last syllable.
	ActionBeatPadSeconds = 1.0

	// MinShotDurationSeconds is the minimum readable beat length for silent or short shots.
	MinShotDurationSeconds = 3.5

	// PacingToleranceSeconds allows minor rounding variance between authored shot duration
	// and the derived comfortable minimum before flagging rushed pacing.
	PacingToleranceSeconds = 0.15
)

// ShotPacing captures the single authoritative pacing & render-limit calculation for one shot.
type ShotPacing struct {
	WordCount          int     `json:"word_count"`
	MeasuredSpeech     bool    `json:"measured_speech"`
	SpeechSec          float64 `json:"speech_sec"`
	MinComfortableSec  float64 `json:"min_comfortable_sec"`
	EffectiveSec       float64 `json:"effective_sec"`
	EffectiveWPM       float64 `json:"effective_wpm"`
	MaxSegmentFrames   int     `json:"max_segment_frames"`
	MaxSegmentSec      float64 `json:"max_segment_sec"`
	IsRushed           bool    `json:"is_rushed"`
	ExceedsRenderLimit bool    `json:"exceeds_render_limit"`
}

// AlignH3Frames snaps frames UP onto MiniMax H3's 17*k + 5 temporal latent grid (min 5).
func AlignH3Frames(frames int) int {
	if frames <= 5 {
		return 5
	}
	rem := (frames - 5) % 17
	if rem == 0 {
		return frames
	}
	return frames + (17 - rem)
}

// AlignH3FramesDown snaps frames DOWN onto MiniMax H3's 17*k + 5 temporal latent grid (min 5).
func AlignH3FramesDown(frames int) int {
	if frames <= 5 {
		return 5
	}
	return 5 + ((frames-5)/17)*17
}

// DeriveHalfClipOverlapFrames computes the multi-second overlap frame count from a previous
// clip's length so the next continuous_latent clip seeds its latent prefix from the last half
// (default ratio=0.50) of the previous clip, snapped onto MiniMax H3's 17*k + 5 grid.
func DeriveHalfClipOverlapFrames(prevFrames int, ratio float64, maxOverlap int) int {
	if prevFrames <= 5 {
		return 5
	}
	if ratio <= 0 {
		ratio = 0.50
	}
	if ratio < 0.10 {
		ratio = 0.10
	}
	if ratio > 0.65 {
		ratio = 0.65
	}
	target := int(math.Round(float64(prevFrames) * ratio))
	if maxOverlap > 0 && target > maxOverlap {
		target = maxOverlap
	}
	// Always keep overlap strictly shorter than the source clip so we carry the trailing half.
	if target >= prevFrames {
		target = prevFrames - 1
	}
	return AlignH3FramesDown(target)
}

// DeriveSegmentLimitSeconds derives the single authoritative per-segment frame and second
// limit from the project's VRAMPlan snapped onto MiniMax H3's 17*k + 5 temporal latent grid.
func DeriveSegmentLimitSeconds(cfg ProjectConfig, plan VRAMPlan) (int, float64) {
	fps := cfg.FPS
	if fps <= 0 {
		fps = 24
	}
	maxFrames := plan.MaxFramesPerSegment
	if maxFrames <= 0 {
		maxFrames = DeriveVRAMPlan(cfg).MaxFramesPerSegment
	}
	if maxFrames < 22 {
		maxFrames = 22
	}
	// Snap down to the largest 17*k + 5 <= maxFrames so the limit matches H3's exact latent grid.
	k := (maxFrames - 5) / 17
	if k < 1 {
		k = 1
	}
	gridFrames := 17*k + 5
	maxSec := round2(float64(gridFrames) / float64(fps))
	return gridFrames, maxSec
}

// DeriveShotPacing computes one authoritative pacing evaluation for sh under cfg/plan.
// Measured TTS duration (sh.MeasuredAudioSec > 0) always supersedes the pre-TTS word-count estimator.
func DeriveShotPacing(sh Shot, cfg ProjectConfig, plan VRAMPlan) ShotPacing {
	maxFrames, maxSec := DeriveSegmentLimitSeconds(cfg, plan)
	words := len(strings.Fields(sh.DialogText))

	var speechSec float64
	measured := false
	if sh.MeasuredAudioSec > 0 {
		speechSec = sh.MeasuredAudioSec
		measured = true
	} else if words > 0 {
		speechSec = float64(words) / DramaticSpeechWordsPerSecond
	}

	minComf := round2(math.Max(MinShotDurationSeconds, speechSec+ActionBeatPadSeconds))

	eff := sh.TargetSeconds
	if sh.MeasuredAudioSec > eff {
		eff = sh.MeasuredAudioSec
	}
	if eff <= 0 {
		eff = minComf
	}
	eff = round2(eff)

	wpm := 0.0
	if words > 0 && eff > 0 {
		wpm = round2(float64(words) / (eff / 60.0))
	}

	// Only flag rushed when the shot has dialogue (or measured speech) shorter than comfortable minimum.
	rushed := (words > 0 || measured) && (eff+PacingToleranceSeconds < minComf)
	exceeds := eff > maxSec+0.08 || minComf > maxSec+0.08

	return ShotPacing{
		WordCount:          words,
		MeasuredSpeech:     measured,
		SpeechSec:          round2(speechSec),
		MinComfortableSec:  minComf,
		EffectiveSec:       eff,
		EffectiveWPM:       wpm,
		MaxSegmentFrames:   maxFrames,
		MaxSegmentSec:      maxSec,
		IsRushed:           rushed,
		ExceedsRenderLimit: exceeds,
	}
}

// PacingPromptRule returns the exact pacing instruction for the director LLM prompt,
// generated directly from the same constants and VRAMPlan limit used by Go checks.
func PacingPromptRule(cfg ProjectConfig, plan VRAMPlan) string {
	maxFrames, maxSec := DeriveSegmentLimitSeconds(cfg, plan)
	return fmt.Sprintf(
		`Set "target_seconds" to at least max(%.1f, word_count/%.2f + %.2f) and split any dialogue beat exceeding %.2fs (%d frames on H3's 17k+5 grid at %dfps) into two continuous_latent shots rather than compressing speech.`,
		MinShotDurationSeconds, DramaticSpeechWordsPerSecond, ActionBeatPadSeconds,
		maxSec, maxFrames, maxInt(1, cfg.FPS),
	)
}
