package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// A Presenter links a cast picture, an uploaded portrait or a drawing to an
// independent synthesis voice. Following a recording never uses the voice.
type Presenter struct {
	ID              string      `json:"id"`
	Character       string      `json:"character,omitzero"`
	Outfit          string      `json:"outfit,omitzero"`
	Portrait        artifact.ID `json:"portrait,omitzero"`
	LikenessConsent bool        `json:"likeness_consent,omitzero"`
	Description     string      `json:"description,omitzero"`
	Draw            string      `json:"draw,omitzero"`
	Preset          string      `json:"preset,omitzero"`
	Sample          artifact.ID `json:"sample,omitzero"`
	VoiceConsent    bool        `json:"voice_consent,omitzero"`
	Transcript      string      `json:"transcript,omitzero"`
	Framing         string      `json:"framing" says:"headshot or bust"`
	Layout          string      `json:"layout" says:"full or pip"`
	Background      artifact.ID `json:"background,omitzero"`
}

type PresenterOverride struct {
	Scene     string `json:"scene"`
	Presenter string `json:"presenter"`
}

type PreviewSelection struct {
	Scene string  `json:"scene,omitzero"`
	Line  int     `json:"line,omitzero" says:"Line of the reading, starting at 1."`
	From  float64 `json:"from,omitzero" says:"Start in seconds in the original recording."`
	To    float64 `json:"to,omitzero" says:"Exclusive end in seconds, or the end of the recording."`
}

func (p Production) presenter(id string) *Presenter {
	return find(p.Presenters, func(each *Presenter) bool { return each.ID == id })
}

func (p Production) PresenterFor(scene string) *Presenter {
	for _, override := range p.Overrides {
		if override.Scene == scene {
			return p.presenter(override.Presenter)
		}
	}
	return p.presenter(p.Presenter)
}

func (st *Studio) checkPresenters(ctx context.Context, p, before Production) error {
	ids := map[string]bool{}
	for _, each := range p.Presenters {
		if strings.TrimSpace(each.ID) == "" || ids[each.ID] {
			return errors.New("give each presenter a distinct ID")
		}
		ids[each.ID] = true
		if old := before.presenter(each.ID); old != nil && each == *old {
			continue
		}
		if each.Framing != "headshot" && each.Framing != "bust" || each.Layout != "full" && each.Layout != "pip" {
			return errors.New("choose headshot or bust and full screen or picture-in-picture")
		}
		if each.Portrait.Valid() && !each.LikenessConsent {
			return errors.New("confirm permission to use this portrait")
		}
		if each.Sample.Valid() && (!each.VoiceConsent || each.Preset != "") {
			return errors.New("choose a preset or a voice sample you have permission to use")
		}
		if each.Character != "" && each.Portrait.Valid() {
			return errors.New("choose a cast card or upload a portrait")
		}
		for _, file := range []struct {
			name string
			id   artifact.ID
			kind string
		}{
			{"portrait", each.Portrait, "image/"}, {"background", each.Background, "image/"}, {"voice sample", each.Sample, "audio/"},
		} {
			if !file.id.Valid() {
				continue
			}
			if file.id.Kind() != artifact.KindFile && !(file.name == "portrait" && file.id.Kind() == artifact.KindOutput) {
				return fmt.Errorf("choose a stored %s file", file.name)
			}
			info, found, err := st.Store.Artifact(ctx, file.id)
			if err != nil {
				return err
			}
			if !found || !strings.HasPrefix(info.MediaType, file.kind) && !(file.name == "background" && info.MediaType == media.MP4MediaType) {
				return fmt.Errorf("invalid %s file", file.name)
			}
		}
	}
	if p.Presenter != "" && !ids[p.Presenter] {
		return errors.New("choose a saved presenter")
	}
	scenes := map[string]bool{}
	for _, o := range p.Overrides {
		if o.Scene == "" || scenes[o.Scene] || !ids[o.Presenter] {
			return errors.New("choose one saved presenter per scene")
		}
		scenes[o.Scene] = true
	}
	return nil
}

func (f *Film) presenterSpeech(p *Presenter, text string) speechRequest {
	return speechRequest{Model: f.Production.Speech, Text: text, Voice: p.Preset, As: p.Sample, Said: p.Transcript, Seed: f.seed("presenter/" + p.ID)}
}

// The recording is sliced on its own sample clock. Neither a voice-sample
// duration limit nor speech synthesis applies to this performance.
func (f *Film) previewBounds() (int, int) {
	sel, track := f.Production.Preview, f.Soundtrack
	from, to := int(math.Round(sel.From*float64(track.Rate))), track.Samples
	if sel.To != 0 {
		to = int(math.Round(sel.To * float64(track.Rate)))
	}
	return from, to
}

func (st *Studio) previewRange(ctx context.Context, f *Film, speaker string) (Made, error) {
	from, to := f.previewBounds()
	track := f.Soundtrack.forSpeaker(speaker)
	return st.selection(ctx, &track, from, to, speaker != "")
}

// A preview only exposes files that still match the selected inputs. Each
// audition is kept by request, so visual edits and undo can reuse exact audio.
type PresenterPreview struct {
	Guide                artifact.ID `json:"guide,omitzero"`
	HasGuide             bool        `json:"has_guide,omitzero"`
	guideKey             string
	Portrait             artifact.ID `json:"portrait,omitzero"`
	Audio                artifact.ID `json:"audio,omitzero"`
	RawClip              artifact.ID `json:"raw_clip,omitzero"`
	Clip                 artifact.ID `json:"clip,omitzero"`
	Waits                string      `json:"waits,omitzero"`
	draw                 pictureRequest
	speech               speechRequest
	pictureKey, audioKey string
	raw, asked           string
	request              shotRequest
	performance          Performance
	other                *Presenter
}

const previewShot = "presenter/preview"

func (f *Film) presenterPicture(p *Presenter) (artifact.ID, pictureRequest, string, error) {
	if p.Portrait.Valid() {
		return p.Portrait, pictureRequest{}, "", nil
	}
	description := p.Description
	if p.Character != "" {
		if cast := f.Made[Picture{Of: p.Character, Outfit: p.Outfit}.key()]; cast.File.Valid() {
			return cast.File, pictureRequest{}, "", nil
		}
		person := f.Script.character(p.Character)
		if person == nil {
			return artifact.ID{}, pictureRequest{}, "", fmt.Errorf("no cast card %q", p.Character)
		}
		var err error
		description, err = person.in(p.Outfit)
		if err != nil {
			return artifact.ID{}, pictureRequest{}, "", err
		}
	}
	draw := pictureRequest{Model: p.Draw, Width: limitsNow().Height.count(), Height: limitsNow().Height.count(), Seed: f.seed("portrait/" + p.ID)}
	if strings.TrimSpace(description) != "" {
		draw.Prompt = "Front-facing portrait of one person, " + p.Framing + ", " + backdrop + ". " + description
	}
	hash, err := digest(draw)
	key := pictureKey + "presenter/" + hash
	return f.Made[key].File, draw, key, err
}

func (f *Film) presenterPreview() (*PresenterPreview, error) {
	prod := f.Production
	sel := prod.Preview
	p := prod.PresenterFor(sel.Scene)
	out := &PresenterPreview{}
	if p == nil {
		out.Waits = "Save a presenter to audition a passage."
		return out, nil
	}
	var err error
	out.Portrait, out.draw, out.pictureKey, err = f.presenterPicture(p)
	if err != nil {
		out.Waits = err.Error()
		return out, nil
	}
	var hash string
	if prod.Mode == readScript {
		lines := strings.Split(prod.Reading, "\n")
		if sel.Line < 1 || sel.Line > len(lines) || strings.TrimSpace(lines[sel.Line-1]) == "" {
			out.Waits = "Select a line to audition."
			return out, nil
		}
		out.speech = f.presenterSpeech(p, strings.TrimSuffix(lines[sel.Line-1], "\r"))
		hash, err = digest(out.speech)
	} else {
		hash, err = digest(prod.Recording, prod.Sources, sel.From, sel.To)
	}
	if err != nil {
		return nil, err
	}
	out.audioKey = "audition/" + hash
	made := f.Made[out.audioKey]
	out.Audio = made.File
	if prod.Mode == followAudio && out.Audio.Valid() {
		track := f.Soundtrack.forSpeaker(p.ID)
		if len(track.Guide) > 0 {
			from, to := f.previewBounds()
			key, err := track.selectionKey(from, to, true, track.Rate)
			if err != nil {
				return nil, err
			}
			out.guideKey = "guide/" + key
			out.HasGuide = true
			out.Guide = f.Made[out.guideKey].File
		}
	}
	return out, f.planTake(p, out, made, previewShot, Performance{})
}

func (f *Film) planTake(p *Presenter, out *PresenterPreview, made Made, shot string, performance Performance) error {
	var err error
	switch {
	case !out.Portrait.Valid():
		out.Waits = "Choose a portrait or generate one from a description."
	case !out.Audio.Valid():
		out.Waits = "Audition the selection first."
	case shot == previewShot && made.Seconds > limitsNow().room(false):
		out.Waits = "Shorten the passage to fit one take."
	case f.Production.Avatar == "":
		out.Waits = "Choose an avatar video recipe in Project Settings."
	default:
		from, to, rate := 0, int(math.Round(made.Seconds*mixRate)), mixRate
		if shot == previewShot && f.Production.Mode == followAudio {
			// A selection inside one turn should audition that speaker's
			// directions on the recording clock, just like the final shot.
			start, end := f.previewBounds()
			ranges := f.Production.Ranges
			i := sort.Search(len(ranges), func(i int) bool { return ranges[i].To > start })
			if i < len(ranges) {
				r := ranges[i]
				if r.Speaker == p.ID && r.From <= start && end <= r.To {
					performance = r.Performance
					from, to, rate = start-r.From, end-r.From, f.Soundtrack.Rate
				}
			}
		}
		out.other, err = f.listener(p, performance.Listener)
		if err != nil {
			out.Waits = err.Error()
			return nil
		}
		out.request = f.presenterRequest(p, out.Portrait, out.Audio)
		out.performance = performance
		out.request.Prompt = performance.Prompt(p.Framing, from, to, rate)
		if shot == previewShot && f.Production.Mode == followAudio && len(f.Soundtrack.Guides[p.ID]) > 0 {
			out.raw, err = digest(out.request, f.Soundtrack.Guides[p.ID], f.Production.Preview.From)
		} else if shot == previewShot && f.Production.Mode == followAudio && len(f.Production.Stem) > 0 {
			out.raw, err = digest(out.request, f.Production.Stem, f.Production.GuideOffset, f.Production.Preview.From)
		} else {
			out.raw, err = digest(out.request)
		}
		if err == nil {
			out.asked, err = p.placement(out.raw, out.other)
		}
		if take := f.previewTake(shot, out.raw); take != nil {
			out.RawClip = take.Clip
		}
		if take := f.previewTake(shot, out.asked); take != nil {
			out.Clip = take.Clip
		}
	}
	return err
}

func (p *Presenter) placement(raw string, other *Presenter) (string, error) {
	if other != nil {
		return digest(raw, other.Portrait, other.ID < p.ID, p.Background.String())
	}
	if p.Layout == "pip" || p.Background.Valid() {
		return digest(raw, p.Layout, p.Background.String())
	}
	return raw, nil
}

func (f *Film) previewTake(shot, asked string) *Take {
	return find(f.Takes[shot], func(t *Take) bool { return t.Asked == asked })
}

func (f *Film) presenterRequest(p *Presenter, portrait, audio artifact.ID) shotRequest {
	request := videoRequest(f.Production.Avatar)
	request.DrivingAudio = audio
	request.Seed = f.seed(previewShot)
	request.setPortrait(p.ID, portrait)
	return request
}

func (request *shotRequest) setPortrait(label string, portrait artifact.ID) {
	// Digest-only references resolve to uploaded files. Keep a generated portrait in its original output slot.
	if portrait.Kind() == artifact.KindOutput {
		request.Portrait = portrait
	} else {
		request.Pictures = []reference{{Role: "character", Label: label, SHA256: portrait.DigestHex()}}
	}
}

// PlacePresenter frames one drawn take beside an optional listener. The
// take sets the duration and is the sole audio source. A still or the
// final frame of shorter footage holds through the end of the performance.
func (st *Studio) PlacePresenter(ctx context.Context, take Take, p *Presenter, other *Presenter) (Take, error) {
	return st.placePresenter(ctx, take, p, other, artifact.ID{}, artifact.ID{})
}

// A duet replaces the still listener with a second moving picture. Map
// only the original mix into the composed take, never either isolated voice.
func (st *Studio) placePresenter(ctx context.Context, take Take, p, other *Presenter, partner, mix artifact.ID) (Take, error) {
	files := []artifact.ID{take.Clip}
	if p.Background.Valid() {
		files = append(files, p.Background)
	}
	otherIndex := len(files)
	movement := "trim=end_frame=1"
	if partner.Valid() {
		files = append(files, partner)
		movement = "setpts=PTS-STARTPTS"
	} else if other != nil {
		files = append(files, other.Portrait)
	}
	sound := []string{"-map", "0:a:0", "-c:a", "copy"}
	if mix.Valid() {
		sound = []string{"-map", fmt.Sprintf("%d:a:0", len(files)), "-c:a", "aac"}
		files = append(files, mix)
	}
	err := st.stored(ctx, files, func(folder string) error {
		l := limitsNow()
		w, h := l.Width.count(), l.Height.count()
		size := fmt.Sprintf("%d:%d", w, h)
		var args []string
		for _, file := range files {
			args = append(args, "-i", file.DigestHex())
		}
		base := fmt.Sprintf("color=black:s=%dx%d:r=%d", w, h, l.FramesPerSecond.count())
		if p.Background.Valid() {
			base = fmt.Sprintf("[1:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=-1,fps=%d,scale=%s:force_original_aspect_ratio=increase,crop=%s,setsar=1", l.FramesPerSecond.count(), size, size)
		}
		position := "(W-w)/2:(H-h)/2"
		if other != nil {
			size = fmt.Sprintf("%d:%d", w/2, h)
			held := "(3*W/2-w)/2:(H-h)/2"
			position = "(W/2-w)/2:(H-h)/2"
			if other.ID < p.ID {
				position, held = held, position
			}
			base += fmt.Sprintf("[scene];[%d:v]%s,scale=%s:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1[other];[scene][other]overlay=%s", otherIndex, movement, size, held)
		} else if p.Layout == "pip" {
			size = fmt.Sprintf("%d:%d", w/3, h/3)
			position = "W-w:H-h"
		} else {
			size = fmt.Sprintf("%d:%d", h, h)
		}
		filter := base + "[base];[0:v]scale=" + size + ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1[reader];[base][reader]overlay=" + position + ":shortest=1[v]"
		args = append(args, "-filter_complex", filter, "-map", "[v]")
		args = append(args, sound...)
		args = append(args, strings.Fields(encode)...)
		if _, err := ffmpeg(ctx, folder, append(args, "preview.mp4")...); err != nil {
			return err
		}
		data, err := os.ReadFile(filepath.Join(folder, "preview.mp4"))
		if err != nil {
			return err
		}
		shape, err := media.DecodeMP4Shape(data)
		if err != nil {
			return err
		}
		if shape.Frames != take.Frames {
			return fmt.Errorf("background changed the take from %d to %d frames", take.Frames, shape.Frames)
		}
		take.Clip, err = st.keepFile(ctx, data, media.MP4MediaType)
		return err
	})
	return take, err
}

// Approving a preview is for the exact revision the browser played. Never
// synthesize a different line on the way to rendering an approved audition.
func (st *Studio) startPreview(ctx context.Context, ask askMake) error {
	f, err := st.Film(ctx, ask.Film)
	if err != nil {
		return err
	}
	if f.Revision != ask.Preview {
		return ErrChanged
	}
	if f.Production.Mode == readScript && ask.Shot != "" {
		line := find(f.Production.scriptLines(), func(line *ReadingLine) bool { return line.ID == ask.Shot })
		if line == nil || line.Kind == "stage" || ask.Until == Drawing || ask.Until == Filming && line.Kind == "narration" {
			return errors.New("select a spoken line for audio or an on-camera line for video")
		}
		if err := f.prepareLine(line); err != nil {
			return err
		}
		return st.startPerformance(ctx, ask, f, line.presenter, &line.PresenterPreview)
	}
	if f.Production.Mode == movie || ask.Shot != "" {
		return errors.New("select an avatar project for a preview")
	}
	p := f.Production.PresenterFor(f.Production.Preview.Scene)
	if p == nil {
		return errors.New("save a presenter first")
	}
	out, err := f.presenterPreview()
	if err != nil {
		return err
	}
	ask.Shot = previewShot
	return st.startPerformance(ctx, ask, f, p, out)
}

func (st *Studio) startPerformance(ctx context.Context, ask askMake, f *Film, p *Presenter, out *PresenterPreview) error {
	key := out.audioKey
	switch ask.Until {
	case Drawing:
		if out.Portrait.Valid() || out.draw.Prompt == "" || out.draw.Model == "" {
			return errors.New("choose an image recipe and describe a new portrait")
		}
		key = out.pictureKey
	case Reading:
		if key == "" || f.Production.Mode == readScript && out.speech.Model == "" {
			return errors.New("select a passage and a speech recipe")
		}
	case Filming:
		if out.Waits != "" {
			return errors.New(out.Waits)
		}
	default:
		return errors.New("preview pictures, lines or shots")
	}
	return st.start(ctx, ask, f.Revision, func(ctx context.Context, say func(string)) error {
		var work RenderWork
		if ask.Until == Drawing {
			work = out.draw.work()
		}
		if err := st.prepareRender(ctx, work); err != nil {
			return err
		}
		say(ask.Until + ": " + p.ID)
		var made Made
		var takes []Take
		var err error
		switch ask.Until {
		case Drawing:
			made, err = st.draw(ctx, out.draw)
		case Reading:
			if out.Audio.Valid() {
				if !out.HasGuide || out.Guide.Valid() {
					return nil
				}
				key = out.guideKey
				made, err = st.previewRange(ctx, f, p.ID)
			} else if f.Production.Mode == readScript {
				made, err = st.speak(ctx, out.speech)
			} else {
				made, err = st.previewRange(ctx, f, "")
			}
		case Filming:
			if out.Clip.Valid() {
				return nil
			}
			raw := f.previewTake(ask.Shot, out.raw)
			if raw == nil {
				var take Take
				if ask.Shot != previewShot && f.Made[out.audioKey].Seconds > limitsNow().room(false) {
					take, err = st.longLine(ctx, f, *p, out.Audio, out.performance, say)
				} else {
					if out.Guide.Valid() {
						out.request.DrivingAudio = out.Guide
					} else if out.HasGuide {
						guide, e := st.previewRange(ctx, f, p.ID)
						if e != nil {
							return e
						}
						out.request.DrivingAudio = guide.File
					}
					take, err = st.film(ctx, out.request)
					if err == nil && out.request.DrivingAudio != out.Audio {
						err = st.restoreMix(ctx, &take, out.Audio)
					}
				}
				if err != nil {
					return err
				}
				take.Asked = out.raw
				raw = &take
				takes = append(takes, take)
			}
			if out.raw != out.asked {
				placed, err := st.PlacePresenter(ctx, *raw, p, out.other)
				if err != nil {
					return err
				}
				placed.Asked = out.asked
				takes = append(takes, placed)
			}
		}
		if err != nil {
			return err
		}
		return st.record(ctx, f.ID, func(now *Film) error {
			if now.Revision != f.Revision {
				return ErrChanged
			}
			if ask.Until == Filming {
				now.Takes[ask.Shot] = append(now.Takes[ask.Shot], takes...)
			} else {
				made.Asked = filepath.Base(key)
				now.Made[key] = made
			}
			return nil
		})
	})
}

// Keep generated frames intact. Only the auditioned mix may be heard,
// even when the video generator returned its driving guide as audio.
func (st *Studio) restoreMix(ctx context.Context, take *Take, mix artifact.ID) error {
	return st.stored(ctx, []artifact.ID{take.Clip, mix}, func(dir string) error {
		if _, err := ffmpeg(ctx, dir, "-i", take.Clip.DigestHex(), "-i", mix.DigestHex(),
			"-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "preview.mp4"); err != nil {
			return err
		}
		data, err := artifact.ReadContentFile(filepath.Join(dir, "preview.mp4"))
		if err != nil {
			return err
		}
		take.Clip, err = st.keepFile(ctx, data, media.MP4MediaType)
		return err
	})
}
