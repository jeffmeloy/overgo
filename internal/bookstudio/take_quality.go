package bookstudio

import (
	"context"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

// CutawayPoint marks an unexpected hard cut detected inside a single-shot H3 take.
type CutawayPoint struct {
	Frame   int     `json:"frame"`
	TimeSec float64 `json:"time_sec"`
	Score   float64 `json:"score"`
}

// CleanStretch identifies the longest uninterrupted cut-free span of a take and its
// MiniMax H3 17n+5 frame-grid length for clean trimming or Continue handoff.
type CleanStretch struct {
	StartFrame      int     `json:"start_frame"`
	EndFrame        int     `json:"end_frame"`
	FromSec         float64 `json:"from_sec"`
	ToSec           float64 `json:"to_sec"`
	DurationSec     float64 `json:"duration_sec"`
	H3SnappedFrames int     `json:"h3_snapped_frames"`
}

// TakeVideoMetrics holds raw CPU-only FFmpeg telemetry for one rendered take.
type TakeVideoMetrics struct {
	TotalFrames int            `json:"total_frames"`
	FPS         int            `json:"fps"`
	Cutaways    []CutawayPoint `json:"cutaways,omitempty"`
	Clean       CleanStretch   `json:"clean_stretch"`
	FreezeSec   float64        `json:"freeze_sec"`
	FreezeRatio float64        `json:"freeze_ratio"`
	MeanBlur    float64        `json:"mean_blur"`
}

// TakeQualityReport summarizes deterministic zero-GPU take scoring (cutaways, motion freeze,
// sharpness, and squared dialogue word-match) for automated multi-take ranking.
type TakeQualityReport struct {
	AttemptID string           `json:"attempt_id"`
	VideoPath string           `json:"video_path"`
	Seed      int64            `json:"seed,omitempty"`
	Score     float64          `json:"score"` // 0..1 weighted composite
	WordMatch float64          `json:"word_match"`
	CutScore  float64          `json:"cut_score"`
	Motion    float64          `json:"motion_score"`
	Sharpness float64          `json:"sharpness_score"`
	Metrics   TakeVideoMetrics `json:"metrics"`
	Reasons   []string         `json:"reasons"`
}

// ShotTakeRanking holds ranked attempts for a single shot sorted best-first.
type ShotTakeRanking struct {
	ProjectID     string              `json:"project_id"`
	ShotID        string              `json:"shot_id"`
	BestAttemptID string              `json:"best_attempt_id,omitempty"`
	Takes         []TakeQualityReport `json:"takes"`
}

// SnapToH3FrameGrid snaps a frame count down to MiniMax H3's 17n+5 frame cadence
// (minimum 22 frames, returning 0 if fewer than 22 frames are available).
func SnapToH3FrameGrid(frames int) int {
	if frames < 22 {
		return 0
	}
	n := (frames - 5) / 17
	if n < 1 {
		return 0
	}
	return 17*n + 5
}

// DetectHardCutaways identifies isolated hard scene cuts inside a continuous take from
// per-frame FFmpeg scdet scores (0..100) and optional MAFD values, rejecting single-frame
// flickers and gradual dissolves.
func DetectHardCutaways(scores, mafd []float64, fps int) []CutawayPoint {
	const (
		minScore = 6.0
		ratio    = 5.0
		floorVal = 1.2
		edge     = 3
		minGap   = 6
		isolate  = 2.5
	)
	if fps <= 0 {
		fps = 24
	}
	if len(scores) <= edge*2 {
		return nil
	}
	var out []CutawayPoint
	for i := edge; i < len(scores)-edge; i++ {
		s := scores[i]
		if s < minScore {
			continue
		}
		if len(mafd) > i+1 && mafd[i] > 0 && mafd[i+1] >= 0.5*mafd[i] {
			continue
		}
		lo := i - 6
		if lo < 0 {
			lo = 0
		}
		hi := i + 7
		if hi > len(scores) {
			hi = len(scores)
		}
		near := make([]float64, 0, hi-lo-1)
		for j := lo; j < hi; j++ {
			if j == i {
				continue
			}
			near = append(near, scores[j])
		}
		sort.Float64s(near)
		median := 0.0
		if len(near) > 0 {
			median = near[len(near)/2]
		}
		base := median
		if base < floorVal {
			base = floorVal
		}
		if s < ratio*base {
			continue
		}
		if len(near) > 0 && near[len(near)-1]*isolate > s {
			continue
		}
		pt := CutawayPoint{
			Frame:   i,
			TimeSec: round2(float64(i) / float64(fps)),
			Score:   math.Round(s*10) / 10,
		}
		if len(out) > 0 && i-out[len(out)-1].Frame < minGap {
			if pt.Score > out[len(out)-1].Score {
				out[len(out)-1] = pt
			}
			continue
		}
		out = append(out, pt)
	}
	return out
}

// LongestCleanStretch returns the longest uninterrupted frame span containing no detected
// hard cutaways, along with its MiniMax H3 17n+5 snapped length.
func LongestCleanStretch(cuts []CutawayPoint, totalFrames, fps int) CleanStretch {
	if fps <= 0 {
		fps = 24
	}
	if totalFrames <= 0 {
		return CleanStretch{}
	}
	edges := make([]int, 0, len(cuts)+2)
	edges = append(edges, 0)
	for _, c := range cuts {
		if c.Frame > 0 && c.Frame < totalFrames {
			edges = append(edges, c.Frame)
		}
	}
	edges = append(edges, totalFrames)
	bestStart, bestEnd := 0, totalFrames
	if len(cuts) > 0 {
		bestStart, bestEnd = 0, 0
		for i := 0; i < len(edges)-1; i++ {
			if edges[i+1]-edges[i] > bestEnd-bestStart {
				bestStart, bestEnd = edges[i], edges[i+1]
			}
		}
	}
	spanFrames := bestEnd - bestStart
	return CleanStretch{
		StartFrame:      bestStart,
		EndFrame:        bestEnd,
		FromSec:         round2(float64(bestStart) / float64(fps)),
		ToSec:           round2(float64(bestEnd) / float64(fps)),
		DurationSec:     round2(float64(spanFrames) / float64(fps)),
		H3SnappedFrames: SnapToH3FrameGrid(spanFrames),
	}
}

// ComputeWordMatchRecall computes case-insensitive word recall between expected dialogue
// and a heard ASR transcript in [0..1]. Returns 1.0 when expected dialogue is empty.
func ComputeWordMatchRecall(expected, heard string) float64 {
	want := normalizeWordList(expected)
	if len(want) == 0 {
		return 1.0
	}
	got := normalizeWordList(heard)
	if len(got) == 0 {
		return 0.0
	}
	counts := make(map[string]int, len(got))
	for _, w := range got {
		counts[w]++
	}
	matched := 0
	for _, w := range want {
		if counts[w] > 0 {
			counts[w]--
			matched++
		}
	}
	return float64(matched) / float64(len(want))
}

func normalizeWordList(s string) []string {
	var out []string
	var cur strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			cur.WriteRune(r)
		} else if cur.Len() > 0 {
			out = append(out, cur.String())
			cur.Reset()
		}
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

// ProbeTakeVideoMetrics runs CPU-only FFmpeg scdet + freezedetect (+ optional blurdetect)
// telemetry over videoPath and extracts hard cutaways, clean stretch, freeze ratio, and blur.
func ProbeTakeVideoMetrics(ctx context.Context, ffmpegPath, videoPath string, fps int) (TakeVideoMetrics, error) {
	if fps <= 0 {
		fps = 24
	}
	out, err := runToolCombined(ctx, ffmpegPath,
		"-v", "info",
		"-i", videoPath,
		"-vf", "scale=480:-2,scdet=threshold=100,freezedetect=n=-60dB:d=0.4,blurdetect=block_pct=80,metadata=mode=print:file=-",
		"-an", "-f", "null", "-",
	)
	if err != nil {
		// Retry without blurdetect on older FFmpeg builds lacking that filter.
		out, err = runToolCombined(ctx, ffmpegPath,
			"-v", "info",
			"-i", videoPath,
			"-vf", "scale=480:-2,scdet=threshold=100,freezedetect=n=-60dB:d=0.4,metadata=mode=print:file=-",
			"-an", "-f", "null", "-",
		)
		if err != nil {
			return TakeVideoMetrics{}, fmt.Errorf("ffmpeg take quality probe: %w", err)
		}
	}
	return parseFFmpegTakeTelemetry(string(out), fps), nil
}

func parseFFmpegTakeTelemetry(logText string, fps int) TakeVideoMetrics {
	if fps <= 0 {
		fps = 24
	}
	var scores []float64
	var mafd []float64
	var blurSum float64
	var blurN int
	var freezeSec float64
	for _, line := range strings.Split(logText, "\n") {
		ln := strings.TrimSpace(line)
		if idx := strings.Index(ln, "lavfi.scd.score="); idx >= 0 {
			if v, err := strconv.ParseFloat(strings.TrimSpace(ln[idx+len("lavfi.scd.score="):]), 64); err == nil {
				scores = append(scores, v)
			}
			continue
		}
		if idx := strings.Index(ln, "lavfi.scd.mafd="); idx >= 0 {
			if v, err := strconv.ParseFloat(strings.TrimSpace(ln[idx+len("lavfi.scd.mafd="):]), 64); err == nil {
				mafd = append(mafd, v)
			}
			continue
		}
		if idx := strings.Index(ln, "lavfi.blur="); idx >= 0 {
			if v, err := strconv.ParseFloat(strings.TrimSpace(ln[idx+len("lavfi.blur="):]), 64); err == nil && v >= 0 {
				blurSum += v
				blurN++
			}
			continue
		}
		if idx := strings.Index(ln, "freeze_duration:"); idx >= 0 {
			rest := strings.Fields(ln[idx+len("freeze_duration:"):])
			if len(rest) > 0 {
				if v, err := strconv.ParseFloat(rest[0], 64); err == nil && v > 0 {
					freezeSec += v
				}
			}
		}
	}
	totalFrames := len(scores)
	cuts := DetectHardCutaways(scores, mafd, fps)
	clean := LongestCleanStretch(cuts, totalFrames, fps)
	durSec := float64(totalFrames) / float64(fps)
	freezeRatio := 0.0
	if durSec > 0 {
		freezeRatio = math.Min(1.0, freezeSec/durSec)
	}
	meanBlur := 0.0
	if blurN > 0 {
		meanBlur = blurSum / float64(blurN)
	}
	return TakeVideoMetrics{
		TotalFrames: totalFrames,
		FPS:         fps,
		Cutaways:    cuts,
		Clean:       clean,
		FreezeSec:   round2(freezeSec),
		FreezeRatio: round2(freezeRatio),
		MeanBlur:    round2(meanBlur),
	}
}

// ScoreTakeFromMetrics computes the deterministic weighted zero-GPU take score from
// telemetry and optional dialogue verification (words weight 4 squared, cuts 2, motion 1.5, sharpness 1).
func ScoreTakeFromMetrics(att ShotAttempt, metrics TakeVideoMetrics, expectedDialog, heardTranscript string) TakeQualityReport {
	hasDialog := strings.TrimSpace(expectedDialog) != ""
	wordRecall := ComputeWordMatchRecall(expectedDialog, heardTranscript)
	wordScore := wordRecall * wordRecall // squared: dropped spoken lines tank score sharply

	cutScore := 1.0
	if len(metrics.Cutaways) == 1 {
		cutScore = 0.35
	} else if len(metrics.Cutaways) >= 2 {
		cutScore = 0.1
	}

	motionScore := math.Max(0.0, 1.0-metrics.FreezeRatio)
	sharpScore := 1.0
	if metrics.MeanBlur > 0 {
		// Lower blur values mean sharper video; map typical 0..25 range smoothly into 1..0.2.
		sharpScore = math.Max(0.2, 1.0-math.Min(0.8, metrics.MeanBlur/30.0))
	}

	var wSum, total float64
	if hasDialog && strings.TrimSpace(heardTranscript) != "" {
		total += 4.0 * wordScore
		wSum += 4.0
	}
	total += 2.0*cutScore + 1.5*motionScore + 1.0*sharpScore
	wSum += 4.5
	composite := round2(total / wSum)

	var reasons []string
	if len(metrics.Cutaways) == 0 {
		reasons = append(reasons, "continuous single shot (0 unintended cutaways)")
	} else {
		reasons = append(reasons, fmt.Sprintf("cuts away at %.2fs (%d hard cut(s); longest clean stretch %.2fs / %d H3 frames)",
			metrics.Cutaways[0].TimeSec, len(metrics.Cutaways), metrics.Clean.DurationSec, metrics.Clean.H3SnappedFrames))
	}
	if metrics.FreezeRatio > 0.10 {
		reasons = append(reasons, fmt.Sprintf("frozen frames %.0f%% (%.2fs)", metrics.FreezeRatio*100, metrics.FreezeSec))
	}
	if hasDialog && strings.TrimSpace(heardTranscript) != "" {
		reasons = append(reasons, fmt.Sprintf("spoken dialogue recall %.0f%%", wordRecall*100))
	}
	if metrics.MeanBlur > 0 {
		reasons = append(reasons, fmt.Sprintf("mean blur %.2f", metrics.MeanBlur))
	}

	return TakeQualityReport{
		AttemptID: att.ID,
		VideoPath: att.VideoPath,
		Seed:      att.Seed,
		Score:     composite,
		WordMatch: round2(wordRecall),
		CutScore:  round2(cutScore),
		Motion:    round2(motionScore),
		Sharpness: round2(sharpScore),
		Metrics:   metrics,
		Reasons:   reasons,
	}
}

// RankShotTakes evaluates all rendered MP4 attempts for shotID on CPU via FFmpeg telemetry,
// ranks them best-first, records QAScore/QANotes on each attempt, and saves the project.
func RankShotTakes(ctx context.Context, store *Store, projectID, shotID string) (ShotTakeRanking, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return ShotTakeRanking{}, err
	}
	sh, _ := findShotAndScene(p, shotID)
	if sh == nil {
		return ShotTakeRanking{}, fmt.Errorf("shot %q not found", shotID)
	}
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return ShotTakeRanking{}, fmt.Errorf("ffmpeg not found: %w", err)
	}
	fps := maxInt(1, p.Config.FPS)
	ranking := ShotTakeRanking{ProjectID: p.ID, ShotID: sh.ID}

	for i := range sh.Attempts {
		att := &sh.Attempts[i]
		if strings.TrimSpace(att.VideoPath) == "" {
			continue
		}
		abs, _, err := store.ArtifactPath(p.ID, att.VideoPath)
		if err != nil {
			continue
		}
		if _, err := os.Stat(abs); err != nil {
			continue
		}
		metrics, err := ProbeTakeVideoMetrics(ctx, ffmpegPath, abs, fps)
		if err != nil {
			continue
		}
		heard := sh.AudioTranscript
		rep := ScoreTakeFromMetrics(*att, metrics, sh.DialogText, heard)
		att.QAScore = rep.Score
		att.QANotes = strings.Join(rep.Reasons, "; ")
		ranking.Takes = append(ranking.Takes, rep)
	}
	sort.Slice(ranking.Takes, func(i, j int) bool {
		return ranking.Takes[i].Score > ranking.Takes[j].Score
	})
	if len(ranking.Takes) > 0 {
		ranking.BestAttemptID = ranking.Takes[0].AttemptID
	}
	_ = store.Save(p)
	return ranking, nil
}
