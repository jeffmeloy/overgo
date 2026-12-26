package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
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
			if file.id.Kind() != artifact.KindFile {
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
func (st *Studio) previewRange(ctx context.Context, p Production) (Made, error) {
	data, _, err := st.file(ctx, p.Recording)
	if err != nil {
		return Made{}, err
	}
	sound, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
	if err != nil {
		return Made{}, err
	}
	rate, channels := int(sound.Format.SampleRate), int(sound.Format.Channels)
	length := len(sound.Samples) / channels
	start, end := int(math.Round(p.Preview.From*float64(rate))), length
	if p.Preview.To != 0 {
		end = int(math.Round(p.Preview.To * float64(rate)))
	}
	if start < 0 || end <= start || end > length || float64(end-start) > limitsNow().room(false)*float64(rate) {
		return Made{}, fmt.Errorf("select a range within the recording up to %.2f seconds", limitsNow().room(false))
	}
	made := Made{File: p.Recording, Seconds: float64(end-start) / float64(rate)}
	if start == 0 && end == length {
		return made, nil
	}
	part := sound.Samples[start*channels : end*channels]
	if channels > 1 {
		for i := range end - start {
			var sum float32
			for _, v := range part[i*channels : (i+1)*channels] {
				sum += v
			}
			part[i] = sum / float32(channels)
		}
		part = part[:end-start]
	}
	wav, err := media.EncodeWAVPCM16(part, rate)
	if err != nil {
		return Made{}, err
	}
	made.File, err = st.keepFile(ctx, wav, media.WAVMediaType)
	return made, err
}

// A preview only exposes files that still match the selected inputs. Each
// audition is kept by request, so visual edits and undo can reuse exact audio.
type PresenterPreview struct {
	Portrait             artifact.ID `json:"portrait,omitzero"`
	Audio                artifact.ID `json:"audio,omitzero"`
	RawClip              artifact.ID `json:"raw_clip,omitzero"`
	Clip                 artifact.ID `json:"clip,omitzero"`
	Waits                string      `json:"waits,omitzero"`
	draw                 pictureRequest
	speech               speechRequest
	pictureKey, audioKey string
	raw, asked           string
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
		hash, err = digest(prod.Recording, sel.From, sel.To)
	}
	if err != nil {
		return nil, err
	}
	out.audioKey = "audition/" + hash
	made := f.Made[out.audioKey]
	out.Audio = made.File
	return out, f.planTake(p, out, made, previewShot)
}

func (f *Film) planTake(p *Presenter, out *PresenterPreview, made Made, shot string) error {
	var err error
	switch {
	case !out.Portrait.Valid():
		out.Waits = "Choose a portrait or generate one from a description."
	case !out.Audio.Valid():
		out.Waits = "Audition the selection first."
	case made.Seconds > limitsNow().room(false):
		out.Waits = "Shorten the passage to fit one take."
	case f.Production.Avatar == "":
		out.Waits = "Choose an avatar video recipe in Project Settings."
	default:
		out.raw, err = digest(f.presenterRequest(p, out.Portrait, out.Audio))
		out.asked = out.raw
		if err == nil && (p.Layout == "pip" || p.Background.Valid()) {
			out.asked, err = digest(out.raw, p.Layout, p.Background.String())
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

func (f *Film) previewTake(shot, asked string) *Take {
	return find(f.Takes[shot], func(t *Take) bool { return t.Asked == asked })
}

func (f *Film) presenterRequest(p *Presenter, portrait, audio artifact.ID) shotRequest {
	request := videoRequest(f.Production.Avatar)
	request.DrivingAudio = audio
	request.Seed = f.seed(previewShot)
	request.Prompt = "Steady front-facing " + p.Framing + " of the person in <Picture 1> speaking directly to camera."
	request.Pictures = []reference{{Role: "character", Label: p.ID, SHA256: portrait.DigestHex()}}
	return request
}

// presenterTake renders the performance alone. Keep it before placement so
// changing backgrounds or switching layout does not run the model again.
func (st *Studio) presenterTake(ctx context.Context, f *Film, p *Presenter, audio artifact.ID) (Take, error) {
	portrait, _, _, err := f.presenterPicture(p)
	if err != nil {
		return Take{}, err
	}
	if !portrait.Valid() || !audio.Valid() || f.Production.Avatar == "" {
		return Take{}, errors.New("choose a portrait, audio and an avatar recipe")
	}
	return st.film(ctx, f.presenterRequest(p, portrait, audio))
}

// The take sets the duration and is the sole audio source. A still or the
// final frame of shorter footage holds through the end of the performance.
func (st *Studio) placePresenter(ctx context.Context, take Take, p *Presenter) (Take, error) {
	files := []artifact.ID{take.Clip}
	if p.Background.Valid() {
		files = append(files, p.Background)
	}
	err := st.stored(ctx, files, func(folder string) error {
		l := limitsNow()
		w, h := l.Width.count(), l.Height.count()
		size := fmt.Sprintf("%d:%d", w, h)
		args := []string{"-i", take.Clip.DigestHex()}
		base := fmt.Sprintf("color=black:s=%dx%d:r=%d", w, h, l.FramesPerSecond.count())
		if p.Background.Valid() {
			args = append(args, "-i", p.Background.DigestHex())
			base = fmt.Sprintf("[1:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=-1,fps=%d,scale=%s:force_original_aspect_ratio=increase,crop=%s,setsar=1", l.FramesPerSecond.count(), size, size)
		}
		position := "(W-w)/2:(H-h)/2"
		if p.Layout == "pip" {
			size = fmt.Sprintf("%d:%d", w/3, h/3)
			position = "W-w:H-h"
		} else {
			size = fmt.Sprintf("%d:%d", h, h)
		}
		filter := base + "[base];[0:v]scale=" + size + ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1[reader];[base][reader]overlay=" + position + ":shortest=1[v]"
		args = append(args, "-filter_complex", filter, "-map", "[v]", "-map", "0:a:0", "-c:a", "copy")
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
	return st.start(ctx, f.ID, func(ctx context.Context, say func(string)) error {
		say(ask.Until + ": " + p.ID)
		var made Made
		var takes []Take
		var err error
		switch ask.Until {
		case Drawing:
			made, err = st.draw(ctx, out.draw)
		case Reading:
			if out.Audio.Valid() {
				return nil
			}
			if f.Production.Mode == readScript {
				made, err = st.speak(ctx, out.speech)
			} else {
				made, err = st.previewRange(ctx, f.Production)
			}
		case Filming:
			if out.Clip.Valid() {
				return nil
			}
			raw := f.previewTake(ask.Shot, out.raw)
			if raw == nil {
				take, err := st.presenterTake(ctx, f, p, out.Audio)
				if err != nil {
					return err
				}
				take.Asked = out.raw
				raw = &take
				takes = append(takes, take)
			}
			if out.raw != out.asked {
				placed, err := st.placePresenter(ctx, *raw, p)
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
