package bookstudio

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"overgo/internal/fsatomic"
)

// DailiesOptions configures batch dailies review reel assembly and notes.md generation.
type DailiesOptions struct {
	OutMP4          string
	OutNotesMD      string
	TitlePreset     string // default "victorian_gothic"
	MaxTakesPerShot int    // 0 = include all rendered takes per shot (best first)
	Profile         EncodeProfile
}

// DailiesTakeEntry summarizes one scored take included in a dailies review reel.
type DailiesTakeEntry struct {
	ShotID       string            `json:"shot_id"`
	AttemptID    string            `json:"attempt_id"`
	Selected     bool              `json:"selected"`
	Stale        bool              `json:"stale"`
	StaleReason  string            `json:"stale_reason,omitempty"`
	ReelStartSec float64           `json:"reel_start_sec"`
	Quality      TakeQualityReport `json:"quality"`
	NeedsReview  bool              `json:"needs_review"`
}

// DailiesReport summarizes a generated dailies review reel and prioritized notes.md.
type DailiesReport struct {
	ProjectID     string             `json:"project_id"`
	ShotsReviewed int                `json:"shots_reviewed"`
	TakesIncluded int                `json:"takes_included"`
	FlaggedShots  int                `json:"flagged_shots"`
	OutMP4        string             `json:"out_mp4"`
	OutNotesMD    string             `json:"out_notes_md"`
	Parity        MuxParityReport    `json:"parity"`
	Entries       []DailiesTakeEntry `json:"entries"`
}

// FormatDailiesNotesMarkdown renders a prioritized review checklist (Flagged Takes First,
// then Clean Passes) with exact dailies reel timecodes, seeds, cutaways, and scores.
func FormatDailiesNotesMarkdown(p *Project, entries []DailiesTakeEntry, outMP4 string) string {
	var flagged, clean []DailiesTakeEntry
	for _, e := range entries {
		if e.NeedsReview || e.Stale || len(e.Quality.Metrics.Cutaways) > 0 || e.Quality.Score < 0.80 {
			flagged = append(flagged, e)
		} else {
			clean = append(clean, e)
		}
	}
	sort.Slice(flagged, func(i, j int) bool {
		return flagged[i].Quality.Score < flagged[j].Quality.Score
	})

	var b strings.Builder
	fmt.Fprintf(&b, "# Dailies Review Notes — %s\n\n", nonEmpty(CleanDisplayTitle(p.Title), p.ID))
	fmt.Fprintf(&b, "- **Project ID:** `%s`\n", p.ID)
	fmt.Fprintf(&b, "- **Dailies Reel:** `%s`\n", filepath.Base(outMP4))
	fmt.Fprintf(&b, "- **Takes Included:** %d (%d flagged for attention, %d clean)\n\n", len(entries), len(flagged), len(clean))

	b.WriteString("## 1. Look Here First (Flagged Takes)\n\n")
	if len(flagged) == 0 {
		b.WriteString("_All included takes passed zero-GPU cutaway, freeze, and dialogue checks._\n\n")
	} else {
		for _, e := range flagged {
			tc := FormatSMPTE(secToFrames(e.ReelStartSec, maxInt(1, p.Config.FPS)), maxInt(1, p.Config.FPS))
			sel := ""
			if e.Selected {
				sel = " [ACTIVE]"
			}
			staleTag := ""
			if e.Stale {
				staleTag = " [STALE: " + nonEmpty(e.StaleReason, "upstream changed") + "]"
			}
			fmt.Fprintf(&b, "- **`%s` / `%s`**%s%s @ `%s` — score **%.2f** (seed `%d`): %s\n",
				e.ShotID, e.AttemptID, sel, staleTag, tc, e.Quality.Score, e.Quality.Seed, strings.Join(e.Quality.Reasons, "; "))
		}
		b.WriteByte('\n')
	}

	b.WriteString("## 2. Clean Passes\n\n")
	if len(clean) == 0 {
		b.WriteString("_None yet._\n")
	} else {
		for _, e := range clean {
			tc := FormatSMPTE(secToFrames(e.ReelStartSec, maxInt(1, p.Config.FPS)), maxInt(1, p.Config.FPS))
			sel := ""
			if e.Selected {
				sel = " [ACTIVE]"
			}
			fmt.Fprintf(&b, "- **`%s` / `%s`**%s @ `%s` — score **%.2f** (seed `%d`): %s\n",
				e.ShotID, e.AttemptID, sel, tc, e.Quality.Score, e.Quality.Seed, strings.Join(e.Quality.Reasons, "; "))
		}
	}
	return b.String()
}

// BuildDailiesReel evaluates rendered takes on CPU, orders each shot's takes best-first,
// prefixes each take with a deterministic zero-GPU slate card (shot/seed/score/cutaways),
// stitches a single unified 48 kHz +faststart review MP4, verifies A/V parity, and writes notes.md.
func BuildDailiesReel(ctx context.Context, store *Store, projectID string, opts DailiesOptions) (DailiesReport, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return DailiesReport{}, err
	}
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		return DailiesReport{}, fmt.Errorf("ffmpeg not found: %w", err)
	}
	w := p.Config.RefineWidth
	h := p.Config.RefineHeight
	if w <= 0 {
		w = p.Config.Width
	}
	if h <= 0 {
		h = p.Config.Height
	}
	if w <= 0 || h <= 0 {
		w, h = 1344, 768
	}
	fps := maxInt(1, p.Config.FPS)
	preset := nonEmpty(opts.TitlePreset, "editorial")
	outMP4 := strings.TrimSpace(opts.OutMP4)
	if outMP4 == "" {
		outMP4 = filepath.Join(store.ProjectDir(p.ID), "dailies", "dailies_reel.mp4")
	}
	outNotes := strings.TrimSpace(opts.OutNotesMD)
	if outNotes == "" {
		outNotes = filepath.Join(filepath.Dir(outMP4), "notes.md")
	}
	if err := os.MkdirAll(filepath.Dir(outMP4), 0o755); err != nil {
		return DailiesReport{}, err
	}

	var items []ShotTimelineItem
	var entries []DailiesTakeEntry
	shotsReviewed := 0
	flaggedShots := 0
	reelCursor := 2.4 // opening slate duration

	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				var shotTakes []struct {
					att ShotAttempt
					abs string
					rep TakeQualityReport
				}
				for _, att := range sh.Attempts {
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
					metrics, mErr := ProbeTakeVideoMetrics(ctx, ffmpegPath, abs, fps)
					if mErr != nil {
						continue
					}
					q := ScoreTakeFromMetrics(att, metrics, sh.DialogText, sh.AudioTranscript)
					shotTakes = append(shotTakes, struct {
						att ShotAttempt
						abs string
						rep TakeQualityReport
					}{att: att, abs: abs, rep: q})
				}
				if len(shotTakes) == 0 {
					continue
				}
				shotsReviewed++
				sort.Slice(shotTakes, func(i, j int) bool {
					return shotTakes[i].rep.Score > shotTakes[j].rep.Score
				})
				limit := len(shotTakes)
				if opts.MaxTakesPerShot > 0 && opts.MaxTakesPerShot < limit {
					limit = opts.MaxTakesPerShot
				}
				shotFlagged := false
				for _, tk := range shotTakes[:limit] {
					dur := probeMediaDuration(ctx, tk.abs)
					if dur < 0.5 {
						dur = maxFloat(0.5, sh.TargetSeconds)
					}
					slateDur := 1.6
					needsRev := sh.Stale || len(tk.rep.Metrics.Cutaways) > 0 || tk.rep.Metrics.FreezeRatio > 0.15 || tk.rep.Score < 0.80
					if needsRev {
						shotFlagged = true
					}
					statusTag := "PASS"
					if needsRev {
						statusTag = "CHECK"
					}
					subLine := fmt.Sprintf("TAKE %s · SEED %d · SCORE %.2f · %s", tk.att.ID, tk.att.Seed, tk.rep.Score, statusTag)
					items = append(items, ShotTimelineItem{
						ShotID:             sh.ID + "_" + tk.att.ID,
						VideoAbs:           tk.abs,
						DialogText:         strings.TrimSpace(sh.DialogText),
						DurationSec:        dur,
						PreserveVideoAudio: true,
						IntertitleCard: &TitleCardSpec{
							Kind:         "act",
							PresetID:     preset,
							Kicker:       fmt.Sprintf("DAILIES · %s", sh.ID),
							Title:        subLine,
							Subtitle:     strings.Join(tk.rep.Reasons, " | "),
							Width:        w,
							Height:       h,
							Duration:     slateDur,
							UseSerifFont: true,
						},
					})
					entries = append(entries, DailiesTakeEntry{
						ShotID:       sh.ID,
						AttemptID:    tk.att.ID,
						Selected:     sh.SelectedAttemptID == tk.att.ID,
						Stale:        sh.Stale,
						StaleReason:  sh.StaleReason,
						ReelStartSec: round2(reelCursor + slateDur),
						Quality:      tk.rep,
						NeedsReview:  needsRev,
					})
					reelCursor += slateDur + dur
				}
				if shotFlagged {
					flaggedShots++
				}
			}
		}
	}
	if len(items) == 0 {
		return DailiesReport{}, fmt.Errorf("project %s has no rendered takes on disk for dailies", p.ID)
	}

	outSRT := strings.TrimSuffix(outMP4, filepath.Ext(outMP4)) + ".srt"
	compOpts := CompositeOptions{
		NormalizeAudio: true,
		Profile:        normalizeEncodeProfile(opts.Profile),
		VerifyParity:   true,
		OpeningCard: &TitleCardSpec{
			Kind:         "opening",
			PresetID:     preset,
			Kicker:       "OVERGO BOOKSTUDIO DAILIES",
			Title:        nonEmpty(CleanDisplayTitle(p.Title), p.ID),
			Subtitle:     fmt.Sprintf("%d SHOTS · %d TAKES · %d FLAGGED", shotsReviewed, len(entries), flaggedShots),
			Width:        w,
			Height:       h,
			Duration:     2.4,
			UseSerifFont: true,
		},
	}
	workDir := filepath.Join(filepath.Dir(outMP4), "dailies_work")
	if err := CompositeWithFFmpeg(ctx, ffmpegPath, workDir, w, h, fps, items, compOpts, outMP4, outSRT); err != nil {
		return DailiesReport{}, err
	}
	parity, err := VerifyMuxedMedia(ctx, outMP4, w, h, 0.45)
	if err != nil {
		return DailiesReport{}, err
	}

	notes := FormatDailiesNotesMarkdown(p, entries, outMP4)
	tmpNotes := outNotes + ".tmp"
	if err := os.WriteFile(tmpNotes, []byte(notes), 0o644); err != nil {
		return DailiesReport{}, err
	}
	if err := fsatomic.Replace(tmpNotes, outNotes); err != nil {
		_ = os.Remove(tmpNotes)
		return DailiesReport{}, err
	}
	return DailiesReport{
		ProjectID:     p.ID,
		ShotsReviewed: shotsReviewed,
		TakesIncluded: len(entries),
		FlaggedShots:  flaggedShots,
		OutMP4:        outMP4,
		OutNotesMD:    outNotes,
		Parity:        parity,
		Entries:       entries,
	}, nil
}

func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
