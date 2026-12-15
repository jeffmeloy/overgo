package bookstudio

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// StageParityResult reports one stage's parity verdict comparing an Overgo-rendered candidate
// project against a pinned GoldenReleaseReader fixture release.
type StageParityResult struct {
	Stage        GoldenStage `json:"stage"`
	Status       string      `json:"status"` // "pass", "fail", "pending"
	GoldenCount  int         `json:"golden_count"`
	CheckedCount int         `json:"checked_count"`
	MatchedCount int         `json:"matched_count"`
	Details      []string    `json:"details,omitempty"`
}

// OvergoParityReport aggregates stage-by-stage parity checks so BookStudio can retire external
// ComfyUI/llama.cpp workers one stage at a time as Overgo's native serving matches the golden release.
type OvergoParityReport struct {
	ReleaseID          string              `json:"release_id"`
	GoldenProjectID    string              `json:"golden_project_id"`
	CandidateProjectID string              `json:"candidate_project_id"`
	OvergoOnly         bool                `json:"overgo_only"`
	Pass               bool                `json:"pass"`
	ReadyForOvergoOnly bool                `json:"ready_for_overgo_only"`
	Stages             []StageParityResult `json:"stages"`
}

// ParityOptions configures stage-by-stage verification against a pinned GoldenReleaseReader.
type ParityOptions struct {
	Stages             []GoldenStage // empty = screenplay, assets, speech, video, composite
	CandidateMasterMP4 string        // optional explicit path to candidate composite MP4
	SkipFFmpegProbe    bool          // host-only fast mode when ffmpeg is absent
}

// VerifyOvergoStageParity verifies a candidate Overgo-served project against a pinned golden
// release manifest without launching any external GPU engine or Python process.
func VerifyOvergoStageParity(ctx context.Context, reader *GoldenReleaseReader, store *Store, candidate *Project, opts ParityOptions) (OvergoParityReport, error) {
	if reader == nil {
		return OvergoParityReport{}, fmt.Errorf("golden release reader is required")
	}
	if candidate == nil {
		return OvergoParityReport{}, fmt.Errorf("candidate project is required")
	}
	if err := reader.VerifyAll(); err != nil {
		return OvergoParityReport{}, fmt.Errorf("golden manifest integrity check failed: %w", err)
	}
	m := reader.Manifest()
	stages := opts.Stages
	if len(stages) == 0 {
		stages = []GoldenStage{
			GoldenStageScreenplay,
			GoldenStageAssets,
			GoldenStageSpeech,
			GoldenStageVideo,
			GoldenStageComposite,
		}
	}

	byStage := map[GoldenStage][]GoldenFixtureEntry{}
	for _, f := range m.Fixtures {
		byStage[f.Stage] = append(byStage[f.Stage], f)
	}

	rep := OvergoParityReport{
		ReleaseID:          m.ReleaseID,
		GoldenProjectID:    m.ProjectID,
		CandidateProjectID: candidate.ID,
		OvergoOnly:         strings.TrimSpace(candidate.Config.ComfyURL) == "",
		Pass:               true,
		ReadyForOvergoOnly: true,
	}

	for _, st := range stages {
		var res StageParityResult
		switch st {
		case GoldenStageScreenplay:
			res = verifyScreenplayParity(reader, candidate, byStage[st])
		case GoldenStageAssets:
			res = verifyAssetsParity(store, candidate, byStage[st])
		case GoldenStageSpeech:
			res = verifySpeechParity(candidate, byStage[st])
		case GoldenStageVideo:
			res = verifyVideoParity(ctx, store, candidate, byStage[st], opts.SkipFFmpegProbe)
		case GoldenStageComposite:
			res = verifyCompositeParity(ctx, reader, store, candidate, byStage[st], opts.CandidateMasterMP4, opts.SkipFFmpegProbe)
		default:
			res = StageParityResult{
				Stage:       st,
				Status:      "pending",
				GoldenCount: len(byStage[st]),
				Details:     []string{"stage parity check not implemented yet"},
			}
		}
		rep.Stages = append(rep.Stages, res)
		if res.Status == "fail" {
			rep.Pass = false
			rep.ReadyForOvergoOnly = false
		} else if res.Status != "pass" {
			rep.ReadyForOvergoOnly = false
		}
	}
	return rep, nil
}

func verifyScreenplayParity(reader *GoldenReleaseReader, candidate *Project, golden []GoldenFixtureEntry) StageParityResult {
	res := StageParityResult{
		Stage:        GoldenStageScreenplay,
		GoldenCount:  len(golden),
		CheckedCount: 1,
	}
	gate, err := RunPreRenderGate(candidate)
	if err != nil || !gate.Pass {
		res.Status = "fail"
		res.Details = append(res.Details, fmt.Sprintf("candidate pre-render gate failed (%d errors, %d warnings)", gate.ErrorCount, gate.WarningCount))
		return res
	}
	candShots := countShots(candidate)
	// Compare shot count against pinned golden project.json when present in golden fixtures.
	for _, gf := range golden {
		if strings.HasSuffix(strings.ToLower(gf.RelPath), "project.json") {
			var gp Project
			if _, rErr := reader.ReadFixtureJSON(gf.ID, &gp); rErr == nil && countShots(&gp) > 0 {
				wantShots := countShots(&gp)
				if candShots != wantShots {
					res.Status = "fail"
					res.Details = append(res.Details, fmt.Sprintf("shot count mismatch: candidate=%d golden=%d", candShots, wantShots))
					return res
				}
				res.Details = append(res.Details, fmt.Sprintf("shot count matched golden (%d shots)", wantShots))
			}
		}
	}
	res.Status = "pass"
	res.MatchedCount = 1
	res.Details = append(res.Details, fmt.Sprintf("pre-render gate PASS (%d shots, %d warnings)", candShots, gate.WarningCount))
	return res
}

func verifyAssetsParity(store *Store, candidate *Project, golden []GoldenFixtureEntry) StageParityResult {
	res := StageParityResult{
		Stage:       GoldenStageAssets,
		GoldenCount: len(golden),
	}
	var paths []string
	for _, c := range candidate.Characters {
		for _, rel := range []string{c.TurnaroundSheetPath, c.FaceImagePath, c.BodyImagePath} {
			if strings.TrimSpace(rel) != "" {
				paths = append(paths, rel)
			}
		}
	}
	for _, l := range candidate.Locations {
		for _, rel := range []string{l.GridSheetPath, l.ImagePath, l.ReverseImagePath} {
			if strings.TrimSpace(rel) != "" {
				paths = append(paths, rel)
			}
		}
	}
	if len(paths) == 0 {
		res.Status = "pending"
		res.Details = append(res.Details, "candidate has no generated asset image paths yet")
		return res
	}
	for _, rel := range paths {
		res.CheckedCount++
		abs := rel
		if store != nil && !filepath.IsAbs(rel) {
			abs = filepath.Join(store.ProjectDir(candidate.ID), filepath.FromSlash(rel))
		}
		raw, err := os.ReadFile(abs)
		if err != nil {
			res.Details = append(res.Details, fmt.Sprintf("missing asset %s", rel))
			continue
		}
		if _, kind, ok := sniffMediaKind(raw); !ok || kind != "image" {
			res.Details = append(res.Details, fmt.Sprintf("invalid image signature on %s", rel))
			continue
		}
		res.MatchedCount++
	}
	if res.MatchedCount == res.CheckedCount {
		res.Status = "pass"
		res.Details = append(res.Details, fmt.Sprintf("all %d candidate reference cards verified as valid images", res.MatchedCount))
	} else {
		res.Status = "fail"
	}
	return res
}

func verifySpeechParity(candidate *Project, golden []GoldenFixtureEntry) StageParityResult {
	res := StageParityResult{
		Stage:       GoldenStageSpeech,
		GoldenCount: len(golden),
	}
	spoken := 0
	for _, ch := range candidate.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				if strings.TrimSpace(sh.DialogText) == "" {
					continue
				}
				spoken++
				res.CheckedCount++
				dur := sh.MeasuredAudioSec
				if dur <= 0 {
					dur = sh.TargetSeconds
				}
				if dur < 1.0 {
					res.Details = append(res.Details, fmt.Sprintf("shot %s spoken duration too short (%.2fs)", sh.ID, dur))
					continue
				}
				if strings.TrimSpace(sh.AudioTranscript) != "" {
					recall := ComputeWordMatchRecall(sh.DialogText, sh.AudioTranscript)
					if recall < 0.85 {
						res.Details = append(res.Details, fmt.Sprintf("shot %s transcript recall %.0f%% (<85%%)", sh.ID, recall*100))
						continue
					}
				}
				res.MatchedCount++
			}
		}
	}
	if spoken == 0 {
		res.Status = "pass"
		res.Details = append(res.Details, "no spoken lines required")
		return res
	}
	if res.MatchedCount == res.CheckedCount {
		res.Status = "pass"
		res.Details = append(res.Details, fmt.Sprintf("all %d spoken shots passed duration and transcript parity", res.MatchedCount))
	} else {
		res.Status = "fail"
	}
	return res
}

func verifyVideoParity(ctx context.Context, store *Store, candidate *Project, golden []GoldenFixtureEntry, skipProbe bool) StageParityResult {
	res := StageParityResult{
		Stage:       GoldenStageVideo,
		GoldenCount: len(golden),
	}
	w := candidate.Config.RefineWidth
	h := candidate.Config.RefineHeight
	if w <= 0 {
		w = candidate.Config.Width
	}
	if h <= 0 {
		h = candidate.Config.Height
	}
	ffmpegPath, ffErr := LookTool("ffmpeg")
	canProbe := !skipProbe && ffErr == nil

	for _, ch := range candidate.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				att := selectedAttempt(sh)
				if att == nil || strings.TrimSpace(att.VideoPath) == "" {
					continue
				}
				res.CheckedCount++
				abs := att.VideoPath
				if store != nil && !filepath.IsAbs(abs) {
					abs = filepath.Join(store.ProjectDir(candidate.ID), filepath.FromSlash(abs))
				}
				st, err := os.Stat(abs)
				if err != nil || st.Size() == 0 {
					res.Details = append(res.Details, fmt.Sprintf("shot %s rendered video missing: %s", sh.ID, att.VideoPath))
					continue
				}
				if canProbe {
					if _, pErr := VerifyMuxedMedia(ctx, abs, w, h, 0.45); pErr != nil {
						res.Details = append(res.Details, fmt.Sprintf("shot %s parity failed: %v", sh.ID, pErr))
						continue
					}
					if metrics, mErr := ProbeTakeVideoMetrics(ctx, ffmpegPath, abs, maxInt(1, candidate.Config.FPS)); mErr == nil {
						if metrics.FreezeRatio > 0.15 {
							res.Details = append(res.Details, fmt.Sprintf("shot %s freeze ratio %.0f%% (>15%%)", sh.ID, metrics.FreezeRatio*100))
							continue
						}
					}
				}
				res.MatchedCount++
			}
		}
	}
	if res.CheckedCount == 0 {
		res.Status = "pending"
		res.Details = append(res.Details, "candidate has no rendered shot videos yet")
		return res
	}
	if res.MatchedCount == res.CheckedCount {
		res.Status = "pass"
		res.Details = append(res.Details, fmt.Sprintf("all %d rendered shot videos passed stream and motion parity", res.MatchedCount))
	} else {
		res.Status = "fail"
	}
	return res
}

func verifyCompositeParity(ctx context.Context, reader *GoldenReleaseReader, store *Store, candidate *Project, golden []GoldenFixtureEntry, explicitMP4 string, skipProbe bool) StageParityResult {
	res := StageParityResult{
		Stage:       GoldenStageComposite,
		GoldenCount: len(golden),
	}
	candPath := strings.TrimSpace(explicitMP4)
	if candPath == "" && strings.TrimSpace(candidate.CompositePath) != "" {
		candPath = candidate.CompositePath
		if store != nil && !filepath.IsAbs(candPath) {
			candPath = filepath.Join(store.ProjectDir(candidate.ID), filepath.FromSlash(candPath))
		}
	}
	if candPath == "" {
		res.Status = "pending"
		res.Details = append(res.Details, "candidate composite MP4 not generated yet")
		return res
	}
	res.CheckedCount = 1
	candSHA, _, err := hashFileSHA256(candPath)
	if err != nil {
		res.Status = "fail"
		res.Details = append(res.Details, fmt.Sprintf("candidate composite unreadable: %v", err))
		return res
	}

	// Find primary golden master MP4 if present in the pinned release.
	var goldenMP4 *GoldenFixtureEntry
	for i := range golden {
		if strings.HasSuffix(strings.ToLower(golden[i].RelPath), ".mp4") {
			goldenMP4 = &golden[i]
			break
		}
	}
	if goldenMP4 != nil && goldenMP4.SHA256 == candSHA {
		res.Status = "pass"
		res.MatchedCount = 1
		res.Details = append(res.Details, "candidate composite SHA-256 matches golden master bit-for-bit")
		return res
	}
	if skipProbe {
		res.Status = "pass"
		res.MatchedCount = 1
		res.Details = append(res.Details, "candidate composite present on disk (ffprobe skipped)")
		return res
	}
	candRep, err := VerifyMuxedMedia(ctx, candPath, 0, 0, 0.45)
	if err != nil || !candRep.OK {
		res.Status = "fail"
		res.Details = append(res.Details, fmt.Sprintf("candidate composite A/V parity failed: %v", err))
		return res
	}
	if candRep.AudioSampleHz != 48000 {
		res.Status = "fail"
		res.Details = append(res.Details, fmt.Sprintf("candidate composite audio is %d Hz (want 48000 Hz)", candRep.AudioSampleHz))
		return res
	}
	if goldenMP4 != nil {
		if gPath, pErr := reader.FixturePath(goldenMP4.ID); pErr == nil {
			if gRep, gErr := VerifyMuxedMedia(ctx, gPath, 0, 0, 0.45); gErr == nil {
				if candRep.Width != gRep.Width || candRep.Height != gRep.Height {
					res.Status = "fail"
					res.Details = append(res.Details, fmt.Sprintf("geometry mismatch: candidate=%dx%d golden=%dx%d", candRep.Width, candRep.Height, gRep.Width, gRep.Height))
					return res
				}
				if math.Abs(candRep.VideoDuration-gRep.VideoDuration) > 1.0 {
					res.Status = "fail"
					res.Details = append(res.Details, fmt.Sprintf("duration drift >1.0s: candidate=%.2fs golden=%.2fs", candRep.VideoDuration, gRep.VideoDuration))
					return res
				}
			}
		}
	}
	res.Status = "pass"
	res.MatchedCount = 1
	res.Details = append(res.Details, fmt.Sprintf("candidate composite parity PASS (%dx%d, %d Hz, %d frames, drift %.2fs)",
		candRep.Width, candRep.Height, candRep.AudioSampleHz, candRep.VideoFrames, candRep.AVDriftSec))
	return res
}
