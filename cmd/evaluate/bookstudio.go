package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/workflowruntime"
)

// Read the golden_release.v1, project and audit fields written by BookStudio
// e0f7f5d2d. The old six-picture grids and the audit's pass bit confer no approval.
type bookFixture struct {
	VideoTimescale                   int `json:"video_timescale"`
	VideoStartPTS                    int `json:"video_start_pts"`
	ID, Stage, Engine, Model, SHA256 string
	Path                             string `json:"rel_path"`
	Size                             int64  `json:"size_bytes"`
	Seed                             *int64
}

type bookProject struct {
	Characters []struct{ ID, Name string }
	ID         string
	Config     struct {
		Crossfade float64 `json:"crossfade_sec"`
		FPS       int
		Width     int    `json:"refine_width"`
		Height    int    `json:"refine_height"`
		Engine    string `json:"video_engine"`
		Model     string `json:"video_model"`
	}
	Chapters []struct {
		ID     string
		Scenes []struct {
			ID    string
			Shots []struct {
				ID, Mode string
				Cast     []string `json:"character_ids,omitempty"`
				bookDialogue
				Parent     string `json:"parent_shot_id"`
				Lighting   string `json:"lighting_state"`
				Transition string `json:"transition_in"`
				Selected   string `json:"selected_attempt_id"`
				NLE        struct {
					In  int `json:"trim_in_frames"`
					Out int `json:"trim_out_frames"`
				}
				Attempts []struct {
					ID, Engine, Prompt string
					Seed               *int64
					Path               string `json:"video_path"`
					Overlap            int    `json:"guide_overlap_frames"`
				}
			}
		}
	}
}

// v14's QA scores and render notes are not evidence of a look, frame
// or word check. Free-text camera directions and asset names cannot
// identify opening size or the pictures actually passed to the worker.
func legacyTakeReport(ctx context.Context, data []byte, directory string) (bookstudio.TakeReport, error) {
	var p bookProject
	if err := json.Unmarshal(data, &p); err != nil {
		return bookstudio.TakeReport{}, err
	}
	if p.ID == "" || len(p.Chapters) == 0 {
		return bookstudio.TakeReport{}, errors.New("expected a BookStudio project with chapters")
	}
	var root *os.Root
	if directory != "" {
		var err error
		root, err = os.OpenRoot(dataroot.ReadPath(directory))
		if err != nil {
			return bookstudio.TakeReport{}, err
		}
		defer root.Close()
	}
	rows := []bookstudio.TakeObservation{}
	replayed := map[string]bool{}
	for _, chapter := range p.Chapters {
		var pictures bookstudio.ChapterPictures
		previous := ""
		for _, scene := range chapter.Scenes {
			for _, shot := range scene.Shots {
				if replayed[shot.ID] {
					return bookstudio.TakeReport{}, fmt.Errorf("%s: repeated shot", shot.ID)
				}
				transition := shot.Transition
				if shot.Mode == "continue" || transition == "continuous_latent" {
					transition = "continuation"
				}
				cast := ""
				if shot.Cast != nil {
					cast = strconv.Itoa(len(shot.Cast))
				}
				for _, attempt := range shot.Attempts {
					if shot.ID == "" || attempt.ID == "" {
						return bookstudio.TakeReport{}, errors.New("missing shot or attempt identity")
					}
					row := bookstudio.TakeObservation{Shot: shot.ID, Take: attempt.ID, Transition: transition, Cast: cast}
					if root != nil && attempt.ID == shot.Selected {
						// A previous draft's warning can stay on a superseded take.
						// Only the selected sequence determines which edges we read.
						if replayed[shot.ID] || attempt.Overlap < 0 || shot.NLE.In < 0 ||
							transition == "continuation" && (shot.Mode != "continue" || shot.Transition != "continuous_latent" || previous == "" || shot.Parent != previous) ||
							transition == "cut" && shot.Parent != "" && shot.Parent != previous {
							return bookstudio.TakeReport{}, fmt.Errorf("%s: conflicting selected take or transition", shot.ID)
						}
						raw, err := root.ReadFile(attempt.Path)
						if err != nil {
							return bookstudio.TakeReport{}, err
						}
						start := shot.NLE.In
						if transition == "continuation" {
							start += attempt.Overlap
						}
						row.Replay, err = pictures.ReadShot(ctx, raw, start, shot.NLE.Out, transition)
						if err != nil {
							return bookstudio.TakeReport{}, fmt.Errorf("%s: %w", shot.ID, err)
						}
						row.Replay.ScriptLighting = shot.Lighting
						replayed[shot.ID] = true
						previous = shot.ID
					}
					rows = append(rows, row)
				}
				if root != nil && shot.Selected != "" && !replayed[shot.ID] {
					return bookstudio.TakeReport{}, fmt.Errorf("%s: missing selected take", shot.ID)
				}
				if shot.Selected == "" {
					pictures = bookstudio.ChapterPictures{}
					previous = ""
				}
			}
		}
	}
	if root != nil && len(replayed) == 0 {
		return bookstudio.TakeReport{}, errors.New("no selected BookStudio shots to replay")
	}
	return bookstudio.SummarizeTakes(p.ID, 0, rows), nil
}

type bookAudit struct {
	Project string `json:"project_id"`
	Clips   []struct {
		Shot                  string `json:"shot_id"`
		Scene                 string `json:"scene_id"`
		Path                  string `json:"video_path"`
		Start                 int    `json:"start_frame"`
		Rate                  int    `json:"audio_sample_hz"`
		Transition            string `json:"transition_in"`
		Mode                  string
		Frames, Width, Height int
	}
}

type bookAlignment struct {
	Shot  string `json:"shot_id"`
	Video string `json:"video_sha256"`
	Start int    `json:"master_frame_start"`
	End   int    `json:"master_frame_end_exclusive"`
	Gap   int    `json:"gap_before"`
	First string `json:"master_first_sha256"`
	Last  string `json:"master_last_sha256"`
}

type bookReplay struct {
	alignment                                    []bookAlignment
	manifest, project                            []byte
	Release, Project, Provenance, ManifestSHA256 string
	Decoder                                      artifact.ID
	Fixtures, Width, Height, FPS                 int
	Clips                                        []bookClip
	Subtitles                                    []bookSubtitles `json:",omitempty"`
}

// A blank Shot marks the start of an intervening card or unassigned range.
// Sample is on the decoded master clock, not an offset into packed PCM.
type masterCut struct {
	Shot, FrameSHA256               string
	Frame, Sample, Missing, Overlap int
}

type bookClip struct {
	Cuts                                                             []masterCut `json:",omitempty"`
	VideoHolds                                                       []bookHold  `json:",omitempty"`
	Tail                                                             *bookCut    `json:",omitempty"`
	VideoTimescale                                                   int         `json:",omitempty"`
	VideoStartPTS                                                    int         `json:",omitempty"`
	Fixture, Chapter, Scene, Take, PromptSHA256                      string
	Seed                                                             int64
	StartFrame, StartSample, Frames, VideoTicks, SampleRate, Samples int
	FrameSHA256, LastFrameSHA256, SplicePCMSHA256                    string
	Video2FPS                                                        []string
	PCMHalfSeconds                                                   []bookPCM
	PCMDiscontinuities                                               []struct{ PTS, Delta int } `json:",omitempty"`
	AVDriftSamples                                                   int
	VideoSHA256                                                      string // SHA-256 of each decoded frame’s hex digest in display order.
}

// NextSample is the PCM timestamp of the following display boundary.
// Audio gaps and overlaps make it different from a decoded sample index.
type bookHold struct {
	Frame, PTS, Duration, NextSample int
	FrameSHA256                      string
}

type bookCut struct {
	Frame, Sample, Samples int
	FrameSHA256, PCMSHA256 string
}

type bookPCM struct {
	PTS    int
	SHA256 string
}

type bookManifest struct {
	Schema, Provenance string
	Release            string `json:"release_id"`
	Project            string `json:"project_id"`
	Fixtures           []bookFixture
}

// A stored replay answers only for the recorded bytes. Follow the two
// dependency edges and verify each digest before exposing its screenplay.
func storedBookStudio(ctx context.Context, ref string) (report *bookReplay, err error) {
	id, err := artifact.ParseID(ref)
	if err != nil {
		return nil, err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return nil, err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	replay, err := artifact.RequireJSON[bookReplay](ctx, db, artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "bookstudio.replay.v1"}, id)
	if err != nil {
		return nil, err
	}
	parent := func(contract artifact.DocumentContract, digest string) (json.RawMessage, error) {
		edges, err := db.Parents(ctx, id)
		if err != nil {
			return nil, err
		}
		if len(edges) != 1 || edges[0].Relation != artifact.RelationDependsOn || edges[0].Parent.DigestHex() != digest {
			return nil, fmt.Errorf("wrong BookStudio parent of %s", id)
		}
		id = edges[0].Parent
		return artifact.RequireJSON[json.RawMessage](ctx, db, contract, id)
	}
	raw, err := parent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "bookstudio.golden_release.v1"}, replay.ManifestSHA256)
	if err != nil {
		return nil, err
	}
	var manifest bookManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return nil, err
	}
	if manifest.Project != replay.Project || manifest.Release != replay.Release {
		return nil, errors.New("BookStudio release and replay disagree")
	}
	for _, f := range manifest.Fixtures {
		if f.ID == "screenplay:project" {
			replay.project, err = parent(artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "bookstudio.project_snapshot.v1"}, f.SHA256)
			if err != nil {
				return nil, err
			}
			return &replay, nil
		}
	}
	return nil, errors.New("missing recorded BookStudio project")
}

// When serving subtitles only, read the two source documents and check
// the output against the pinned digest. Never issue a partial replay.
func readBookStudio(ctx context.Context, directory, pin string, subtitles io.Writer) (*bookReplay, error) {
	if directory == "" || !artifact.ValidHexDigest(pin) {
		return nil, errors.New("expected a BookStudio release directory and manifest SHA-256")
	}
	root, err := os.OpenRoot(dataroot.ReadPath(directory))
	if err != nil {
		return nil, err
	}
	defer root.Close()
	raw, err := root.ReadFile("manifest.json")
	if err != nil {
		return nil, err
	}
	if artifact.SHA256Hex(raw) != pin {
		return nil, errors.New("BookStudio manifest digest differs")
	}
	var manifest bookManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return nil, err
	}
	if manifest.Schema != "bookstudio.golden_release.v1" || manifest.Project == "" || manifest.Release == "" || manifest.Provenance == "" {
		return nil, errors.New("incomplete BookStudio golden release identity")
	}
	report := &bookReplay{manifest: raw, Release: manifest.Release, Project: manifest.Project, Provenance: manifest.Provenance, ManifestSHA256: pin, Fixtures: len(manifest.Fixtures)}
	var project bookProject
	var audit bookAudit
	files := map[string]bookFixture{}
	paths := map[string]bool{}
	videos := 0
	for _, f := range manifest.Fixtures {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if f.Stage == "" || !strings.HasPrefix(f.ID, f.Stage+":") || files[f.ID].ID != "" || paths[f.Path] ||
			!filepath.IsLocal(f.Path) || filepath.ToSlash(filepath.Clean(f.Path)) != f.Path || strings.Contains(f.Path, "\\") ||
			f.Size <= 0 || !artifact.ValidHexDigest(f.SHA256) {
			return nil, fmt.Errorf("invalid or repeated fixture %q (%q)", f.ID, f.Path)
		}
		files[f.ID] = f
		paths[f.Path] = true
		if f.Stage == "video" {
			videos++
			continue
		}
		if f.ID == "composite:master_mp4" {
			continue
		}
		var doc bytes.Buffer
		var dst io.Writer = io.Discard
		if f.ID == "screenplay:project" || f.ID == "review:audit_report.json" || subtitles == nil && f.ID == "review:alignment.json" {
			dst = &doc
		} else if subtitles != nil {
			continue
		}
		if err := f.copy(root, dst); err != nil {
			return nil, err
		}
		switch f.ID {
		case "screenplay:project":
			report.project = doc.Bytes()
			err = json.Unmarshal(report.project, &project)
		case "review:audit_report.json":
			err = json.Unmarshal(doc.Bytes(), &audit)
		case "review:alignment.json":
			err = json.Unmarshal(doc.Bytes(), &report.alignment)
			if err == nil && len(report.alignment) == 0 {
				return nil, errors.New("empty BookStudio master alignment")
			}
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f.ID, err)
		}
	}
	if project.ID != manifest.Project || audit.Project != project.ID || videos == 0 || len(audit.Clips) != videos {
		return nil, errors.New("BookStudio release, screenplay, audit or take count disagree")
	}
	if err := report.timeline(project, audit, files); err != nil {
		return nil, err
	}
	if srt, ok := files["composite:master_srt"]; ok {
		// The v1 release doesn't identify the editor's title-card option.
		// Report both layouts against the same verified subtitle file.
		var timing subtitleTiming
		if err := json.Unmarshal(subtitleProfile, &timing); err != nil {
			return nil, err
		}
		for _, cards := range []bool{false, true} {
			layout, text := report.subtitles(project, cards, srt.SHA256, timing)
			if subtitles != nil && layout.Match {
				_, err := io.WriteString(subtitles, text)
				return nil, err
			}
			report.Subtitles = append(report.Subtitles, layout)
		}
	}
	if subtitles != nil {
		return nil, errors.New("no subtitle layout matches the pinned BookStudio SRT")
	}
	tool, err := media.FFmpeg()
	if err != nil {
		return nil, err
	}
	report.Decoder, err = artifact.IdentifyFile(artifact.KindFile, tool)
	if err != nil {
		return nil, err
	}
	for i := range report.Clips {
		clip := &report.Clips[i]
		if err := report.decode(ctx, tool, root, files[clip.Fixture], clip); err != nil {
			return nil, fmt.Errorf("%s: %w", clip.Fixture, err)
		}
	}
	return report, nil
}

// Record the host replay, never an editorial verdict. Both documents come
// from the exact buffers verified before decoding the referenced movies.
func (r *bookReplay) record(ctx context.Context) (err error) {
	batch, err := r.records()
	if err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	if _, err = artifact.Publish(ctx, store, batch); err != nil {
		return err
	}
	return clioptions.WriteJSON(os.Stdout, struct {
		Replay         artifact.ID
		ManifestSHA256 string
	}{batch.Contents[len(batch.Contents)-1].Descriptor.ID, r.ManifestSHA256})
}

func (r *bookReplay) records() (artifact.Batch, error) {
	for _, c := range r.Clips {
		scale := c.VideoTimescale
		if scale == 0 {
			scale = r.FPS
		}
		if len(c.Video2FPS) != (2*c.VideoTicks+scale-1)/scale || len(c.PCMHalfSeconds) != (2*c.Samples+c.SampleRate-1)/c.SampleRate {
			return artifact.Batch{}, fmt.Errorf("%s: incomplete half-second audit", c.Fixture)
		}
	}
	replay, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "bookstudio.replay.v1"}, r)
	if err != nil {
		return artifact.Batch{}, err
	}
	return workflowruntime.BookStudioRecords(r.project, r.manifest, replay)
}

func (f bookFixture) copy(root *os.Root, dst io.Writer) error {
	file, err := root.Open(f.Path)
	if err != nil {
		return err
	}
	defer file.Close()
	sum := sha256.New()
	n, err := io.Copy(io.MultiWriter(dst, sum), file)
	if err != nil {
		return err
	}
	if n != f.Size || fmt.Sprintf("%x", sum.Sum(nil)) != f.SHA256 {
		return fmt.Errorf("%s: size or digest differs", f.ID)
	}
	return nil
}

func (r *bookReplay) timeline(p bookProject, a bookAudit, files map[string]bookFixture) error {
	cfg := p.Config
	r.Width, r.Height, r.FPS = cfg.Width, cfg.Height, cfg.FPS
	if cfg.Width <= 0 || cfg.Height <= 0 || cfg.FPS <= 0 || cfg.FPS%2 != 0 || cfg.Engine == "" || cfg.Model == "" {
		return errors.New("expected refined BookStudio geometry, even frame rate and video engine")
	}
	seen := map[string]bool{}
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				if ch.ID == "" || sc.ID == "" || sh.ID == "" || seen[sh.ID] || sh.Selected == "" || len(r.Clips) >= len(a.Clips) {
					return fmt.Errorf("invalid or repeated shot %q", sh.ID)
				}
				seen[sh.ID] = true
				audit := a.Clips[len(r.Clips)]
				f := files["video:"+sh.ID]
				var clip bookClip
				for _, take := range sh.Attempts {
					if take.ID != sh.Selected {
						continue
					}
					if clip.Take != "" || take.Prompt == "" || take.Seed == nil || f.Seed == nil || *take.Seed != *f.Seed ||
						take.Engine != cfg.Engine || f.Engine != take.Engine || f.Model != cfg.Model || f.Path != take.Path {
						return fmt.Errorf("%s: selected take differs from fixture", sh.ID)
					}
					start := sh.NLE.In
					if sh.Mode == "continue" && (sh.Transition == "" || sh.Transition == "continuous_latent") {
						start += take.Overlap
					}
					if sh.NLE.Out < 0 || sh.NLE.In < 0 || take.Overlap < 0 || start < 0 || start >= audit.Frames || start != audit.Start ||
						audit.Shot != sh.ID || audit.Scene != sc.ID || audit.Path != f.Path || audit.Mode != sh.Mode || audit.Transition != sh.Transition ||
						audit.Width != cfg.Width || audit.Height != cfg.Height || audit.Rate <= 0 || audit.Rate%2 != 0 {
						return fmt.Errorf("%s: unsupported trim or audit disagrees with screenplay", sh.ID)
					}
					clip = bookClip{
						Fixture: f.ID, Chapter: ch.ID, Scene: sc.ID, Take: take.ID,
						Seed: *take.Seed, PromptSHA256: artifact.SHA256Hex([]byte(take.Prompt)),
						StartFrame: start, SampleRate: audit.Rate, Frames: audit.Frames,
					}
					if sh.NLE.Out > 0 {
						// BookStudio's compositor ignores a tail trim that
						// would leave less than half a second on screen.
						if audit.Frames-start-sh.NLE.Out < r.FPS/2 {
							return fmt.Errorf("%s: tail trim leaves less than half a second", sh.ID)
						}
						clip.Tail = &bookCut{Frame: audit.Frames - sh.NLE.Out - 1}
					}
				}
				if clip.Take == "" {
					return fmt.Errorf("%s: missing selected take %q", sh.ID, sh.Selected)
				}
				r.Clips = append(r.Clips, clip)
			}
		}
	}
	master := files["composite:master_mp4"]
	if len(r.Clips) != len(a.Clips) || master.ID == "" {
		return errors.New("incomplete timeline or missing cinema master")
	}
	m := bookClip{Fixture: master.ID, VideoTimescale: master.VideoTimescale, VideoStartPTS: master.VideoStartPTS}
	switch master.Model {
	case "libx264+aac48k":
		m.SampleRate = 48000
	case "libx264+aac96k":
		m.SampleRate = 96000
	default:
		return errors.New("unsupported cinema master")
	}
	if m.VideoTimescale == 0 {
		if m.VideoStartPTS != 0 {
			return errors.New("video start requires a timescale")
		}
	} else if m.VideoTimescale < cfg.FPS || m.VideoTimescale%cfg.FPS != 0 || m.VideoStartPTS < 0 || m.VideoStartPTS >= m.VideoTimescale/cfg.FPS {
		return errors.New("invalid master time base or offset")
	}
	r.Clips = append(r.Clips, m)
	return nil
}

// Decode the verified snapshot through EOF on the host. The source cadence
// checks all frames, even between the half-second samples. A second PCM map
// isolates exactly the first retained frame's audio after the editor cut.
func (r *bookReplay) decode(ctx context.Context, tool string, root *os.Root, f bookFixture, c *bookClip) error {
	tmp, err := os.CreateTemp("", "bookstudio-*.mp4")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := errors.Join(f.copy(root, tmp), tmp.Close()); err != nil {
		return err
	}
	sample := func(frame int) int { return (frame*c.SampleRate + r.FPS/2) / r.FPS }
	window := func(start, end int) string {
		return fmt.Sprintf("atrim=start_sample=%d:end_sample=%d,asetnsamples=n=%d:p=0", start, end, end-start)
	}
	c.StartSample = sample(c.StartFrame)
	end := sample(c.StartFrame + 1)
	if c.VideoTimescale != 0 {
		c.StartSample = (c.VideoStartPTS*c.SampleRate + c.VideoTimescale/2) / c.VideoTimescale
		end += c.StartSample
	}
	args := []string{
		"-nostdin", "-v", "error", "-xerror", "-threads", "1", "-protocol_whitelist", "file", "-f", "mov", "-i", tmp.Name(),
		"-map", "0:v:0", "-map", "0:a:0", "-map", "0:a:0",
		"-filter:a:0", fmt.Sprintf("asetnsamples=n=%d:p=0", c.SampleRate/2),
		"-filter:a:1", window(c.StartSample, end),
		"-fps_mode", "passthrough",
	}
	if c.Take == "" {
		// Grouping samples for hashes hides timestamp changes inside a
		// window. Read the original master clock in the same decode.
		args = append(args, "-map", "0:a:0")
	} else if cut := c.Tail; cut != nil {
		cut.Sample = sample(cut.Frame)
		stop := sample(cut.Frame + 1)
		cut.Samples = stop - cut.Sample
		args = append(args, "-map", "0:a:0", "-filter:a:2", window(cut.Sample, stop))
	}
	if c.VideoTimescale != 0 {
		// Rounding the display PTS and duration independently to whole
		// frames invents gaps and overlaps at fractional-frame edits.
		args = append(args, "-enc_time_base:v", "demux")
	}
	args = append(args, "-threads", "1", "-f", "framehash", "-hash", "sha256", "pipe:1")
	data, err := processcontrol.Output(ctx, processcontrol.Command{Path: tool, Args: args})
	if err != nil {
		return err
	}
	return r.checkFrames(c, data, end-c.StartSample)
}

type masterFrame struct {
	pts, duration int
	hash          string
}

// Check both ends of each supplied range against the pictures decoded
// during replay. Use the actual display clock, including held frames.
// PCM packets can straddle a boundary. Count only the part of each jump
// inside this first displayed frame and keep gaps separate from overlaps.
func (r *bookReplay) checkCuts(c *bookClip, frames []masterFrame, scale, audioEnd int) error {
	if len(r.alignment)+1 != len(r.Clips) {
		return errors.New("master alignment does not cover every shot")
	}
	sample := func(pts int) int { return (pts*c.SampleRate + scale/2) / scale }
	add := func(shot string, index int) {
		frame := frames[index]
		start, end := sample(frame.pts), sample(frame.pts+frame.duration)
		cut := masterCut{Shot: shot, Frame: index, FrameSHA256: frame.hash, Sample: start, Missing: max(0, end-max(start, audioEnd))}
		for _, jump := range c.PCMDiscontinuities {
			a, b := jump.PTS-jump.Delta, jump.PTS
			n := max(0, min(end, max(a, b))-max(start, min(a, b)))
			if a > b {
				cut.Overlap += n
			} else {
				cut.Missing += n
			}
		}
		c.Cuts = append(c.Cuts, cut)
	}
	prev := 0
	for i, a := range r.alignment {
		clip := &r.Clips[i]
		end := clip.Frames
		if clip.Tail != nil {
			end = clip.Tail.Frame + 1
		}
		if clip.Fixture != "video:"+a.Shot || clip.VideoSHA256 != a.Video || a.Start < prev || a.End <= a.Start || a.End > len(frames) || a.Start-prev != a.Gap || a.End-a.Start != end-clip.StartFrame ||
			frames[a.Start].hash != a.First || frames[a.End-1].hash != a.Last {
			return fmt.Errorf("master alignment differs at %s", clip.Fixture)
		}
		if prev < a.Start {
			add("", prev)
		}
		add(a.Shot, a.Start)
		prev = a.End
	}
	if prev < len(frames) {
		add("", prev)
	}
	return nil
}

func (r *bookReplay) checkFrames(c *bookClip, data []byte, splice int) error {
	var displayed []masterFrame
	header := map[string]string{}
	frames, audioEnd, rawSamples := 0, 0, 0
	video := sha256.New()
	scale := c.VideoTimescale
	if scale == 0 {
		scale = r.FPS
	}
	for row := range strings.Lines(string(data)) {
		if strings.HasPrefix(row, "#") {
			key, value, _ := strings.Cut(row, ":")
			header[key] = strings.TrimSpace(value)
			continue
		}
		var stream, dts, pts, duration, size int
		var digest string
		if _, err := fmt.Sscanf(row, "%d, %d, %d, %d, %d, %s", &stream, &dts, &pts, &duration, &size, &digest); err != nil ||
			!artifact.ValidHexDigest(digest) || pts != dts || duration <= 0 || size <= 0 {
			return errors.Join(err, errors.New("invalid decoded frame checksum"))
		}
		switch stream {
		case 0:
			if pts != c.VideoStartPTS+c.VideoTicks || (c.Take != "" && duration != 1) || (c.VideoTimescale != 0 && duration < scale/r.FPS) {
				return fmt.Errorf("non-contiguous video at frame %d (tick %d, expected %d, duration %d)", frames, pts, c.VideoStartPTS+c.VideoTicks, duration)
			}
			if c.Take == "" && len(r.alignment) > 0 {
				displayed = append(displayed, masterFrame{pts, duration, digest})
			}
			io.WriteString(video, digest)
			if duration > scale/r.FPS {
				next := ((pts+duration)*c.SampleRate + scale/2) / scale
				c.VideoHolds = append(c.VideoHolds, bookHold{frames, pts, duration, next, digest})
			}
			// A master can hold a frame through more than one tick. Sample the
			// displayed frame at each half second, preserving its recorded duration.
			c.VideoTicks += duration
			for len(c.Video2FPS)*(scale/2) < c.VideoTicks {
				c.Video2FPS = append(c.Video2FPS, digest)
			}
			if pts == c.VideoStartPTS+c.StartFrame {
				c.FrameSHA256 = digest
			}
			c.LastFrameSHA256 = digest
			if cut := c.Tail; cut != nil && frames == cut.Frame {
				cut.FrameSHA256 = digest
			}
			frames++
		case 1:
			// A muxed master can have AAC timestamps offset from the decoded sample count.
			// Preserve those timestamps. A source take must be contiguous for a sample-indexed trim.
			if (c.Take != "" || c.Samples == 0) && pts != c.Samples ||
				(c.Samples > 0 && pts <= c.PCMHalfSeconds[len(c.PCMHalfSeconds)-1].PTS) ||
				c.Samples%(c.SampleRate/2) != 0 || duration > c.SampleRate/2 || size != duration*4 {
				return fmt.Errorf("non-contiguous stereo audio at sample %d", c.Samples)
			}
			c.PCMHalfSeconds = append(c.PCMHalfSeconds, bookPCM{pts, digest})
			if c.Take != "" {
				audioEnd = pts + duration
			}
			c.Samples += duration
		case 2:
			if c.SplicePCMSHA256 != "" || pts != c.StartSample || duration != splice || size != duration*4 {
				return errors.New("misaligned PCM splice")
			}
			c.SplicePCMSHA256 = digest
		case 3:
			if cut := c.Tail; cut != nil {
				if cut.PCMSHA256 != "" || pts != cut.Sample || duration != cut.Samples || size != duration*4 {
					return errors.New("misaligned tail PCM splice")
				}
				cut.PCMSHA256 = digest
				continue
			}
			if c.Take != "" || size != duration*4 {
				return errors.New("invalid master PCM frame")
			}
			if delta := pts - audioEnd; delta != 0 {
				c.PCMDiscontinuities = append(c.PCMDiscontinuities, struct{ PTS, Delta int }{pts, delta})
			}
			audioEnd = pts + duration
			rawSamples += duration
		default:
			return errors.New("unexpected frame stream")
		}
	}
	if cut := c.Tail; cut != nil && (cut.FrameSHA256 == "" || cut.PCMSHA256 == "") {
		return errors.New("incomplete tail splice")
	}
	if c.Take == "" && rawSamples != c.Samples {
		return errors.New("PCM clock and grouped stereo samples disagree")
	}
	stereo := func(stream string) bool {
		return header["#tb "+stream] == fmt.Sprintf("1/%d", c.SampleRate) &&
			header["#codec_id "+stream] == "pcm_s16le" && header["#channel_layout_name "+stream] == "stereo"
	}
	if header["#hash"] != "SHA256" ||
		header["#dimensions 0"] != fmt.Sprintf("%dx%d", r.Width, r.Height) || header["#tb 0"] != fmt.Sprintf("1/%d", scale) ||
		header["#codec_id 0"] != "rawvideo" || !stereo("1") || !stereo("2") || (c.Take == "" || c.Tail != nil) && !stereo("3") {
		return errors.New("decoded dimensions, cadence or stereo PCM format disagree")
	}
	if c.FrameSHA256 == "" || c.SplicePCMSHA256 == "" || c.Samples == 0 || c.Frames != 0 && frames != c.Frames {
		return fmt.Errorf("incomplete MP4: %d frames, expected %d, %d samples", frames, c.Frames, c.Samples)
	}
	if len(displayed) > 0 {
		if err := r.checkCuts(c, displayed, scale, audioEnd); err != nil {
			return err
		}
	}
	c.Frames = frames
	c.VideoSHA256 = fmt.Sprintf("%x", video.Sum(nil))
	c.AVDriftSamples = audioEnd - ((c.VideoStartPTS+c.VideoTicks)*c.SampleRate+scale/2)/scale
	// BookStudio BuildProjectAuditSheets calls VerifyMuxedMedia with a 350 ms drift limit.
	limit := c.SampleRate * 350 / 1000
	if c.AVDriftSamples < -limit || c.AVDriftSamples > limit {
		return fmt.Errorf("A/V end drift of %d samples exceeds 350 ms", c.AVDriftSamples)
	}
	return nil
}
