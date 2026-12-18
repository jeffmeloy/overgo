package bookstudio

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// AuditClipSummary captures per-clip full-span visual, audio, and A/V parity diagnostics.
type AuditClipSummary struct {
	ShotID          string   `json:"shot_id"`
	SceneID         string   `json:"scene_id"`
	Mode            string   `json:"mode"`
	TransitionIn    string   `json:"transition_in"`
	VideoPath       string   `json:"video_path"`
	Width           int      `json:"width"`
	Height          int      `json:"height"`
	Frames          int      `json:"frames"`
	StartFrame      int      `json:"start_frame"`
	EndFrame        int      `json:"end_frame"`
	DurationSec     float64  `json:"duration_sec"`
	AudioDuration   float64  `json:"audio_duration_sec"`
	AVDriftSec      float64  `json:"av_drift_sec"`
	AudioSampleHz   int      `json:"audio_sample_hz"`
	HasDialogue     bool     `json:"has_dialogue"`
	MeanVolumeDB    float64  `json:"mean_volume_db"`
	MaxVolumeDB     float64  `json:"max_volume_db"`
	ContactGridPath string   `json:"contact_grid_path,omitempty"`
	FullAudioPath   string   `json:"full_audio_path,omitempty"`
	Warnings        []string `json:"warnings,omitempty"`
}

// AuditProjectReport summarizes a full-clip + seam-pair visual/audio audit for a BookStudio project.
type AuditProjectReport struct {
	ProjectID    string             `json:"project_id"`
	OutDir       string             `json:"out_dir"`
	Pass         bool               `json:"pass"`
	TotalShots   int                `json:"total_shots"`
	AuditedClips int                `json:"audited_clips"`
	MissingClips []string           `json:"missing_clips,omitempty"`
	SeamSheets   []string           `json:"seam_sheets,omitempty"`
	ReportJSON   string             `json:"report_json"`
	Warnings     []string           `json:"warnings,omitempty"`
	Clips        []AuditClipSummary `json:"clips"`
}

var (
	reMeanVol = regexp.MustCompile(`mean_volume:\s*([-\d.]+)\s*dB`)
	reMaxVol  = regexp.MustCompile(`max_volume:\s*([-\d.]+)\s*dB`)
)

// BuildProjectAuditSheets extracts per-clip 6-frame full-span contact grids, full-clip audio WAVs,
// automated volumedetect & ffprobe A/V parity checks, and side-by-side seam-pair sheets across
// every transition in the project (accounting for guide_overlap_frames and NLE.trim_in_frames).
func BuildProjectAuditSheets(ctx context.Context, store *Store, projectID, outDir string) (AuditProjectReport, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return AuditProjectReport{}, err
	}
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return AuditProjectReport{}, err
	}
	if strings.TrimSpace(outDir) == "" {
		outDir = filepath.Join(store.ProjectDir(p.ID), "audit")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return AuditProjectReport{}, err
	}
	tmpDir := filepath.Join(outDir, ".tmp_seams")
	if err := os.MkdirAll(tmpDir, 0o755); err != nil {
		return AuditProjectReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	expW := p.Config.RefineWidth
	expH := p.Config.RefineHeight
	if expW <= 0 {
		expW = p.Config.Width
	}
	if expH <= 0 {
		expH = p.Config.Height
	}

	rep := AuditProjectReport{
		ProjectID: p.ID,
		OutDir:    outDir,
		Pass:      true,
	}

	type auditedRef struct {
		summary AuditClipSummary
		absPath string
	}
	var audited []auditedRef

	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				rep.TotalShots++
				att := selectedAttempt(sh)
				if att == nil || strings.TrimSpace(att.VideoPath) == "" {
					rep.MissingClips = append(rep.MissingClips, sh.ID)
					rep.Pass = false
					continue
				}
				srcAbs, _, err := store.ArtifactPath(p.ID, att.VideoPath)
				if err != nil {
					rep.MissingClips = append(rep.MissingClips, sh.ID)
					rep.Pass = false
					continue
				}
				if _, err := os.Stat(srcAbs); err != nil {
					rep.MissingClips = append(rep.MissingClips, sh.ID)
					rep.Pass = false
					continue
				}

				parity, pErr := VerifyMuxedMedia(ctx, srcAbs, expW, expH, 0.35)
				isCont := sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent")
				startFrame := 0
				if isCont && att.GuideOverlapFrames > 0 {
					startFrame += att.GuideOverlapFrames
				}
				if sh.NLE != nil && sh.NLE.TrimInFrames > 0 {
					startFrame += sh.NLE.TrimInFrames
				}
				nbf := parity.VideoFrames
				if nbf <= 0 {
					nbf = maxInt(6, int(math.Round(parity.VideoDuration*float64(maxInt(1, p.Config.FPS)))))
				}
				if startFrame >= nbf {
					startFrame = 0
				}
				endFrame := maxInt(startFrame, nbf-2)

				// 1. 6-frame full-span contact grid spanning 5%..95% of clip frames.
				gridPath := filepath.Join(outDir, fmt.Sprintf("audit_%s_grid.png", sh.ID))
				fIdxs := evenlySpacedFrames(nbf, 6)
				var selParts []string
				for _, fi := range fIdxs {
					selParts = append(selParts, fmt.Sprintf("eq(n,%d)", fi))
				}
				vfGrid := fmt.Sprintf("select='%s',scale=672:384:force_original_aspect_ratio=decrease,pad=672:384:(ow-iw)/2:(oh-ih)/2,tile=3x2", strings.Join(selParts, "+"))
				if _, gErr := runToolCombined(ctx, ffmpegPath, "-y", "-v", "error", "-i", srcAbs, "-vf", vfGrid, "-frames:v", "1", gridPath); gErr != nil {
					gridPath = ""
				}

				// 2. Full-clip audio WAV + volumedetect check.
				wavPath := filepath.Join(outDir, fmt.Sprintf("audit_%s_full.wav", sh.ID))
				if _, wErr := runToolCombined(ctx, ffmpegPath, "-y", "-v", "error", "-i", srcAbs, "-vn", "-acodec", "pcm_s16le", "-ar", "32000", wavPath); wErr != nil {
					wavPath = ""
				}
				meanDB, maxDB := probeVolumeDB(ctx, ffmpegPath, srcAbs)

				hasDlg := strings.TrimSpace(sh.DialogText) != "" || len(sh.DialogueTurns) > 0
				var clipWarns []string
				if pErr != nil {
					clipWarns = append(clipWarns, fmt.Sprintf("parity: %v", pErr))
				}
				if hasDlg && meanDB <= -55.0 {
					clipWarns = append(clipWarns, fmt.Sprintf("speaking clip appears near-silent (mean_volume=%.1fdB)", meanDB))
				}
				for _, w := range clipWarns {
					rep.Warnings = append(rep.Warnings, fmt.Sprintf("%s: %s", sh.ID, w))
				}

				sum := AuditClipSummary{
					ShotID:          sh.ID,
					SceneID:         sc.ID,
					Mode:            sh.Mode,
					TransitionIn:    sh.TransitionIn,
					VideoPath:       att.VideoPath,
					Width:           parity.Width,
					Height:          parity.Height,
					Frames:          nbf,
					StartFrame:      startFrame,
					EndFrame:        endFrame,
					DurationSec:     round2(parity.VideoDuration),
					AudioDuration:   round2(parity.AudioDuration),
					AVDriftSec:      round2(parity.AVDriftSec),
					AudioSampleHz:   parity.AudioSampleHz,
					HasDialogue:     hasDlg,
					MeanVolumeDB:    round2(meanDB),
					MaxVolumeDB:     round2(maxDB),
					ContactGridPath: gridPath,
					FullAudioPath:   wavPath,
					Warnings:        clipWarns,
				}
				rep.Clips = append(rep.Clips, sum)
				audited = append(audited, auditedRef{summary: sum, absPath: srcAbs})
			}
		}
	}
	rep.AuditedClips = len(audited)

	// 3. Build side-by-side seam-pair sheets (up to 7 transitions per vertical sheet).
	var pairFiles []string
	for i := 0; i+1 < len(audited); i++ {
		a, b := audited[i], audited[i+1]
		fa := filepath.Join(tmpDir, fmt.Sprintf("pair_%02d_a.png", i))
		fb := filepath.Join(tmpDir, fmt.Sprintf("pair_%02d_b.png", i))
		if err := extractAuditFrame(ctx, ffmpegPath, a.absPath, a.summary.EndFrame, fa); err != nil {
			continue
		}
		if err := extractAuditFrame(ctx, ffmpegPath, b.absPath, b.summary.StartFrame, fb); err != nil {
			continue
		}
		pairPNG := filepath.Join(tmpDir, fmt.Sprintf("pair_%02d.png", i))
		if _, err := runToolCombined(ctx, ffmpegPath, "-y", "-v", "error", "-i", fa, "-i", fb, "-filter_complex", "hstack=inputs=2", pairPNG); err == nil {
			pairFiles = append(pairFiles, pairPNG)
		}
	}
	const rowsPerSheet = 7
	for start := 0; start < len(pairFiles); start += rowsPerSheet {
		end := start + rowsPerSheet
		if end > len(pairFiles) {
			end = len(pairFiles)
		}
		batch := pairFiles[start:end]
		sheetPath := filepath.Join(outDir, fmt.Sprintf("seam_pairs_%02d.png", (start/rowsPerSheet)+1))
		if len(batch) == 1 {
			if raw, rErr := os.ReadFile(batch[0]); rErr == nil {
				if os.WriteFile(sheetPath, raw, 0o644) == nil {
					rep.SeamSheets = append(rep.SeamSheets, sheetPath)
				}
			}
			continue
		}
		args := []string{"-y", "-v", "error"}
		for _, pf := range batch {
			args = append(args, "-i", pf)
		}
		args = append(args, "-filter_complex", fmt.Sprintf("vstack=inputs=%d", len(batch)), sheetPath)
		if _, err := runToolCombined(ctx, ffmpegPath, args...); err == nil {
			rep.SeamSheets = append(rep.SeamSheets, sheetPath)
		}
	}

	if len(rep.Warnings) > 0 {
		rep.Pass = false
	}
	reportPath := filepath.Join(outDir, "audit_report.json")
	rep.ReportJSON = reportPath
	if raw, err := json.MarshalIndent(rep, "", "  "); err == nil {
		_ = os.WriteFile(reportPath, raw, 0o644)
	}
	return rep, nil
}

func evenlySpacedFrames(total, count int) []int {
	if total <= 1 || count <= 1 {
		return []int{0}
	}
	out := make([]int, 0, count)
	seen := map[int]bool{}
	start := maxInt(0, int(math.Round(float64(total)*0.05)))
	end := maxInt(start, int(math.Round(float64(total)*0.95)))
	if end >= total {
		end = total - 1
	}
	for i := 0; i < count; i++ {
		frac := float64(i) / float64(count-1)
		f := start + int(math.Round(float64(end-start)*frac))
		if f >= total {
			f = total - 1
		}
		if !seen[f] {
			seen[f] = true
			out = append(out, f)
		}
	}
	return out
}

func extractAuditFrame(ctx context.Context, ffmpegPath, videoAbs string, frameIdx int, outPNG string) error {
	vf := fmt.Sprintf("select='eq(n,%d)',scale=672:384:force_original_aspect_ratio=decrease,pad=672:384:(ow-iw)/2:(oh-ih)/2", maxInt(0, frameIdx))
	_, err := runToolCombined(ctx, ffmpegPath, "-y", "-v", "error", "-i", videoAbs, "-vf", vf, "-frames:v", "1", outPNG)
	return err
}

func probeVolumeDB(ctx context.Context, ffmpegPath, mediaPath string) (float64, float64) {
	out, _ := runToolCombined(ctx, ffmpegPath, "-v", "info", "-i", mediaPath, "-af", "volumedetect", "-f", "null", "-")
	s := string(out)
	meanDB := -91.0
	maxDB := -91.0
	if m := reMeanVol.FindStringSubmatch(s); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			meanDB = v
		}
	}
	if m := reMaxVol.FindStringSubmatch(s); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			maxDB = v
		}
	}
	return meanDB, maxDB
}
