package bookstudio

import (
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/fsatomic"
)

// InterchangeClip describes one resolved timeline clip for pro NLE interchange export.
type InterchangeClip struct {
	ShotID       string  `json:"shot_id"`
	ChapterTitle string  `json:"chapter_title,omitempty"`
	SceneTitle   string  `json:"scene_title,omitempty"`
	MediaPath    string  `json:"media_path"`
	MediaName    string  `json:"media_name"`
	SourceInSec  float64 `json:"source_in_sec"`
	DurationSec  float64 `json:"duration_sec"`
	RecordInSec  float64 `json:"record_in_sec"`
	DialogText   string  `json:"dialog_text,omitempty"`
}

// InterchangeMarker marks an act boundary or editorial note on the NLE timeline.
type InterchangeMarker struct {
	TimeSec float64 `json:"time_sec"`
	Label   string  `json:"label"`
	Note    string  `json:"note,omitempty"`
}

// InterchangeTimeline is the normalized timeline passed to CMX3600 EDL, FCPXML 1.10, and FCP 7 XML writers.
type InterchangeTimeline struct {
	Title   string              `json:"title"`
	Width   int                 `json:"width"`
	Height  int                 `json:"height"`
	FPS     int                 `json:"fps"`
	Clips   []InterchangeClip   `json:"clips"`
	Markers []InterchangeMarker `json:"markers,omitempty"`
}

// InterchangeExportReport reports generated pro-NLE files written to disk.
type InterchangeExportReport struct {
	ProjectID   string   `json:"project_id"`
	ClipCount   int      `json:"clip_count"`
	MarkerCount int      `json:"marker_count"`
	TotalSec    float64  `json:"total_sec"`
	Files       []string `json:"files"`
}

// BuildInterchangeTimeline collects every selected shot of project p into a normalized timeline
// honoring H3 continuation overlap trims, NLE TrimIn/TrimOut frames, and Act boundary markers.
func BuildInterchangeTimeline(store *Store, p *Project) InterchangeTimeline {
	fps := maxInt(1, p.Config.FPS)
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
	tl := InterchangeTimeline{
		Title:  nonEmpty(CleanDisplayTitle(p.Title), p.ID),
		Width:  w,
		Height: h,
		FPS:    fps,
	}
	recSec := 0.0
	for _, ch := range p.Chapters {
		firstInChapter := true
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				att := selectedAttempt(sh)
				mediaPath := ""
				if att != nil && strings.TrimSpace(att.VideoPath) != "" {
					if store != nil {
						if abs, _, err := store.ArtifactPath(p.ID, att.VideoPath); err == nil {
							mediaPath = abs
						}
					}
					if mediaPath == "" {
						mediaPath = att.VideoPath
					}
				}
				if mediaPath == "" {
					continue
				}
				trimIn := 0.0
				isCont := sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent")
				if isCont && att != nil && att.GuideOverlapFrames > 0 {
					trimIn += float64(att.GuideOverlapFrames) / float64(fps)
				}
				if sh.NLE != nil && sh.NLE.TrimInFrames > 0 {
					trimIn += float64(sh.NLE.TrimInFrames) / float64(fps)
				}
				dur := sh.MeasuredAudioSec
				if dur <= 0 {
					dur = sh.TargetSeconds
				}
				if dur <= 0 {
					dur = 4.0
				}
				if sh.NLE != nil && sh.NLE.TrimOutFrames > 0 {
					cutOut := float64(sh.NLE.TrimOutFrames) / float64(fps)
					if dur-cutOut >= 0.5 {
						dur -= cutOut
					}
				}
				if firstInChapter {
					tl.Markers = append(tl.Markers, InterchangeMarker{
						TimeSec: round2(recSec),
						Label:   nonEmpty(CleanDisplayTitle(ch.Title), fmt.Sprintf("Act %d", maxInt(1, ch.Index))),
						Note:    "Chapter boundary",
					})
					firstInChapter = false
				}
				tl.Clips = append(tl.Clips, InterchangeClip{
					ShotID:       sh.ID,
					ChapterTitle: ch.Title,
					SceneTitle:   sc.Title,
					MediaPath:    mediaPath,
					MediaName:    filepath.Base(mediaPath),
					SourceInSec:  round2(trimIn),
					DurationSec:  round2(dur),
					RecordInSec:  round2(recSec),
					DialogText:   strings.TrimSpace(sh.DialogText),
				})
				recSec += dur
			}
		}
	}
	return tl
}

// FormatSMPTE formats a non-drop-frame HH:MM:SS:FF timecode string.
func FormatSMPTE(frames, fps int) string {
	if fps <= 0 {
		fps = 24
	}
	if frames < 0 {
		frames = 0
	}
	f := frames % fps
	totalSec := frames / fps
	s := totalSec % 60
	m := (totalSec / 60) % 60
	h := totalSec / 3600
	return fmt.Sprintf("%02d:%02d:%02d:%02d", h, m, s, f)
}

func secToFrames(sec float64, fps int) int {
	if sec <= 0 || fps <= 0 {
		return 0
	}
	return int(math.Round(sec * float64(fps)))
}

func xmlEsc(s string) string {
	r := strings.NewReplacer(
		"&", "&amp;",
		"<", "&lt;",
		">", "&gt;",
		"\"", "&quot;",
		"'", "&apos;",
	)
	return r.Replace(s)
}

func fileURLForPath(p string) string {
	slashed := filepath.ToSlash(p)
	if !strings.HasPrefix(slashed, "/") {
		slashed = "/" + slashed
	}
	u := url.URL{Scheme: "file", Path: slashed}
	return u.String()
}

// FormatCMX3600EDL renders a standard CMX3600 V1 EDL compatible with DaVinci Resolve,
// Adobe Premiere Pro, and Avid Media Composer.
func FormatCMX3600EDL(tl InterchangeTimeline) string {
	fps := maxInt(1, tl.FPS)
	title := asciiSanitize(nonEmpty(tl.Title, "BookStudio Edit"), 60)
	var b strings.Builder
	fmt.Fprintf(&b, "TITLE: %s\n", title)
	b.WriteString("FCM: NON-DROP FRAME\n\n")
	for i, c := range tl.Clips {
		srcIn := secToFrames(c.SourceInSec, fps)
		durF := maxInt(1, secToFrames(c.DurationSec, fps))
		recIn := secToFrames(c.RecordInSec, fps)
		fmt.Fprintf(&b, "%03d  AX       V     C        %s %s %s %s\n",
			i+1,
			FormatSMPTE(srcIn, fps),
			FormatSMPTE(srcIn+durF, fps),
			FormatSMPTE(recIn, fps),
			FormatSMPTE(recIn+durF, fps),
		)
		fmt.Fprintf(&b, "* FROM CLIP NAME: %s\n", c.MediaName)
		fmt.Fprintf(&b, "* SOURCE FILE: %s\n", filepath.ToSlash(c.MediaPath))
		if c.ShotID != "" {
			fmt.Fprintf(&b, "* SHOT ID: %s\n", c.ShotID)
		}
		b.WriteByte('\n')
	}
	for _, mk := range tl.Markers {
		fmt.Fprintf(&b, "* MARKER %s %s\n", FormatSMPTE(secToFrames(mk.TimeSec, fps), fps), asciiSanitize(mk.Label, 80))
	}
	return b.String()
}

// FormatFCPXML110 renders Final Cut Pro XML v1.10 (imported cleanly by DaVinci Resolve and Final Cut Pro).
func FormatFCPXML110(tl InterchangeTimeline) string {
	fps := maxInt(1, tl.FPS)
	totalFrames := 0
	for _, c := range tl.Clips {
		endF := secToFrames(c.RecordInSec+c.DurationSec, fps)
		if endF > totalFrames {
			totalFrames = endF
		}
	}
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>` + "\n")
	b.WriteString("<!DOCTYPE fcpxml>\n")
	b.WriteString(`<fcpxml version="1.10">` + "\n")
	b.WriteString("  <resources>\n")
	fmt.Fprintf(&b, `    <format id="r1" name="FFVideoFormat%dp%d" frameDuration="1/%ds" width="%d" height="%d"/>`+"\n",
		tl.Height, fps, fps, tl.Width, tl.Height)
	for i, c := range tl.Clips {
		srcEndF := secToFrames(c.SourceInSec+c.DurationSec, fps)
		fmt.Fprintf(&b, `    <asset id="a%d" name="%s" start="0/%ds" duration="%d/%ds" hasVideo="1" hasAudio="1" format="r1" audioSources="1" audioChannels="2" audioRate="48000">`+"\n",
			i+1, xmlEsc(c.ShotID), fps, maxInt(1, srcEndF), fps)
		fmt.Fprintf(&b, `      <media-rep kind="original-media" src="%s"/>`+"\n", xmlEsc(fileURLForPath(c.MediaPath)))
		b.WriteString("    </asset>\n")
	}
	b.WriteString("  </resources>\n")
	b.WriteString("  <library>\n")
	fmt.Fprintf(&b, `    <event name="%s">`+"\n", xmlEsc(nonEmpty(tl.Title, "BookStudio")))
	fmt.Fprintf(&b, `      <project name="%s">`+"\n", xmlEsc(nonEmpty(tl.Title, "BookStudio Cut")))
	fmt.Fprintf(&b, `        <sequence format="r1" duration="%d/%ds" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">`+"\n",
		maxInt(1, totalFrames), fps)
	b.WriteString("          <spine>\n")
	for i, c := range tl.Clips {
		startF := secToFrames(c.SourceInSec, fps)
		durF := maxInt(1, secToFrames(c.DurationSec, fps))
		offF := secToFrames(c.RecordInSec, fps)
		fmt.Fprintf(&b, `            <asset-clip ref="a%d" name="%s" offset="%d/%ds" start="%d/%ds" duration="%d/%ds" format="r1" tcFormat="NDF">`,
			i+1, xmlEsc(c.ShotID), offF, fps, startF, fps, durF, fps)
		if c.DialogText != "" {
			fmt.Fprintf(&b, "\n"+`              <marker start="%d/%ds" duration="1/%ds" value="%s"/>`+"\n            ",
				startF, fps, fps, xmlEsc(truncateText(c.DialogText, 120)))
		}
		b.WriteString("</asset-clip>\n")
	}
	b.WriteString("          </spine>\n")
	for _, mk := range tl.Markers {
		fmt.Fprintf(&b, `          <chapter-marker start="%d/%ds" duration="1/%ds" value="%s"/>`+"\n",
			secToFrames(mk.TimeSec, fps), fps, fps, xmlEsc(mk.Label))
	}
	b.WriteString("        </sequence>\n")
	b.WriteString("      </project>\n")
	b.WriteString("    </event>\n")
	b.WriteString("  </library>\n")
	b.WriteString("</fcpxml>\n")
	return b.String()
}

// FormatFCP7XML renders Final Cut Pro 7 xmeml v5 (imported natively by Premiere Pro and DaVinci Resolve).
func FormatFCP7XML(tl InterchangeTimeline) string {
	fps := maxInt(1, tl.FPS)
	totalFrames := 0
	for _, c := range tl.Clips {
		endF := secToFrames(c.RecordInSec+c.DurationSec, fps)
		if endF > totalFrames {
			totalFrames = endF
		}
	}
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>` + "\n")
	b.WriteString("<!DOCTYPE xmeml>\n")
	b.WriteString(`<xmeml version="5">` + "\n")
	b.WriteString("  <sequence>\n")
	fmt.Fprintf(&b, "    <name>%s</name>\n", xmlEsc(nonEmpty(tl.Title, "BookStudio Cut")))
	fmt.Fprintf(&b, "    <duration>%d</duration>\n", maxInt(1, totalFrames))
	fmt.Fprintf(&b, "    <rate><timebase>%d</timebase><ntsc>FALSE</ntsc></rate>\n", fps)
	b.WriteString("    <media>\n")
	b.WriteString("      <video>\n")
	fmt.Fprintf(&b, "        <format><samplecharacteristics><width>%d</width><height>%d</height><rate><timebase>%d</timebase><ntsc>FALSE</ntsc></rate></samplecharacteristics></format>\n",
		tl.Width, tl.Height, fps)
	b.WriteString("        <track>\n")
	for i, c := range tl.Clips {
		inF := secToFrames(c.SourceInSec, fps)
		durF := maxInt(1, secToFrames(c.DurationSec, fps))
		startF := secToFrames(c.RecordInSec, fps)
		endF := startF + durF
		fmt.Fprintf(&b, "          <clipitem id=\"vclip-%d\">\n", i+1)
		fmt.Fprintf(&b, "            <name>%s</name>\n", xmlEsc(c.ShotID))
		fmt.Fprintf(&b, "            <duration>%d</duration>\n", inF+durF)
		fmt.Fprintf(&b, "            <rate><timebase>%d</timebase><ntsc>FALSE</ntsc></rate>\n", fps)
		fmt.Fprintf(&b, "            <start>%d</start><end>%d</end><in>%d</in><out>%d</out>\n", startF, endF, inF, inF+durF)
		fmt.Fprintf(&b, "            <file id=\"file-%d\"><name>%s</name><pathurl>%s</pathurl><rate><timebase>%d</timebase><ntsc>FALSE</ntsc></rate></file>\n",
			i+1, xmlEsc(c.MediaName), xmlEsc(fileURLForPath(c.MediaPath)), fps)
		b.WriteString("          </clipitem>\n")
	}
	b.WriteString("        </track>\n")
	b.WriteString("      </video>\n")
	b.WriteString("      <audio>\n")
	b.WriteString("        <format><samplecharacteristics><depth>16</depth><samplerate>48000</samplerate></samplecharacteristics></format>\n")
	b.WriteString("        <track>\n")
	for i, c := range tl.Clips {
		inF := secToFrames(c.SourceInSec, fps)
		durF := maxInt(1, secToFrames(c.DurationSec, fps))
		startF := secToFrames(c.RecordInSec, fps)
		endF := startF + durF
		fmt.Fprintf(&b, "          <clipitem id=\"aclip-%d\">\n", i+1)
		fmt.Fprintf(&b, "            <name>%s</name>\n", xmlEsc(c.ShotID))
		fmt.Fprintf(&b, "            <start>%d</start><end>%d</end><in>%d</in><out>%d</out>\n", startF, endF, inF, inF+durF)
		fmt.Fprintf(&b, "            <file id=\"file-%d\"/>\n", i+1)
		b.WriteString("          </clipitem>\n")
	}
	b.WriteString("        </track>\n")
	b.WriteString("      </audio>\n")
	b.WriteString("    </media>\n")
	for _, mk := range tl.Markers {
		f := secToFrames(mk.TimeSec, fps)
		fmt.Fprintf(&b, "    <marker><name>%s</name><in>%d</in><out>%d</out></marker>\n", xmlEsc(mk.Label), f, f)
	}
	b.WriteString("  </sequence>\n")
	b.WriteString("</xmeml>\n")
	return b.String()
}

// ExportProjectInterchange writes CMX3600 EDL, FCPXML 1.10, and/or FCP 7 XML into outDir.
func ExportProjectInterchange(store *Store, projectID, outDir, format string) (InterchangeExportReport, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return InterchangeExportReport{}, err
	}
	tl := BuildInterchangeTimeline(store, p)
	if len(tl.Clips) == 0 {
		return InterchangeExportReport{}, fmt.Errorf("project %s has no rendered clips to export", p.ID)
	}
	if strings.TrimSpace(outDir) == "" {
		outDir = filepath.Join(store.ProjectDir(p.ID), "interchange")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return InterchangeExportReport{}, err
	}
	fmtLow := strings.ToLower(strings.TrimSpace(format))
	if fmtLow == "" {
		fmtLow = "all"
	}
	writeAtom := func(name, content string) (string, error) {
		dst := filepath.Join(outDir, name)
		tmp := dst + ".tmp"
		if err := os.WriteFile(tmp, []byte(content), 0o644); err != nil {
			return "", err
		}
		if err := fsatomic.Replace(tmp, dst); err != nil {
			_ = os.Remove(tmp)
			return "", err
		}
		return dst, nil
	}
	var files []string
	base := sanitizeID(nonEmpty(CleanDisplayTitle(p.Title), p.ID))
	if base == "" {
		base = p.ID
	}
	switch fmtLow {
	case "edl":
		f, err := writeAtom(base+".edl", FormatCMX3600EDL(tl))
		if err != nil {
			return InterchangeExportReport{}, err
		}
		files = append(files, f)
	case "fcpxml":
		f, err := writeAtom(base+".fcpxml", FormatFCPXML110(tl))
		if err != nil {
			return InterchangeExportReport{}, err
		}
		files = append(files, f)
	case "fcp7xml", "xml":
		f, err := writeAtom(base+"_fcp7.xml", FormatFCP7XML(tl))
		if err != nil {
			return InterchangeExportReport{}, err
		}
		files = append(files, f)
	case "all":
		for _, pair := range []struct{ name, body string }{
			{base + ".edl", FormatCMX3600EDL(tl)},
			{base + ".fcpxml", FormatFCPXML110(tl)},
			{base + "_fcp7.xml", FormatFCP7XML(tl)},
		} {
			f, err := writeAtom(pair.name, pair.body)
			if err != nil {
				return InterchangeExportReport{}, err
			}
			files = append(files, f)
		}
	default:
		return InterchangeExportReport{}, fmt.Errorf("unsupported NLE export format %q (use edl, fcpxml, fcp7xml, or all)", format)
	}
	totalSec := 0.0
	for _, c := range tl.Clips {
		totalSec += c.DurationSec
	}
	return InterchangeExportReport{
		ProjectID:   p.ID,
		ClipCount:   len(tl.Clips),
		MarkerCount: len(tl.Markers),
		TotalSec:    round2(totalSec),
		Files:       files,
	}, nil
}

func asciiSanitize(s string, maxLen int) string {
	var b strings.Builder
	for _, r := range s {
		if r >= 0x20 && r <= 0x7e {
			b.WriteRune(r)
		} else if r == '—' || r == '–' {
			b.WriteByte('-')
		}
		if maxLen > 0 && b.Len() >= maxLen {
			break
		}
	}
	return strings.TrimSpace(b.String())
}
