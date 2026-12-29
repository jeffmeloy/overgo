package bookstudio

import (
	"cmp"
	"errors"
	"fmt"

	"overgo/internal/artifact"
)

const pictureKey = "picture/"

// key names a picture among the things made for a film.
func (p Picture) key() string {
	if p.Outfit == "" {
		return pictureKey + p.Of
	}
	return pictureKey + p.Of + "/" + p.Outfit
}

const backdrop = "on a completely blank solid uniform flat mid-grey background with smooth even illumination"

// pictureRequest is how a reference picture is drawn. H3 copies everything in one into the shot: so a person is alone, in
// one pose and in front of nothing, a place is empty, and the light of the film falls on places only: a person drawn "in
// lamplight" gets a lamp beside them.
func (f *Film) pictureRequest(p Picture) (pictureRequest, error) {
	s, now := &f.Script, limitsNow()
	request := pictureRequest{Model: f.Models.Draw, Width: now.Width.count(), Height: now.Height.count(), Seed: f.seed(p.key())}
	if place := s.place(p.Of); place != nil {
		empty := s.Look
		empty.People = ""
		kind := "architectural establishing plate"
		if place.Outdoors {
			kind = "establishing plate"
		}
		look := place.Look
		for _, l := range place.Landmarks {
			look = phrase(". ", look, l.says())
		}
		request.Prompt = phrase(". ", empty.Style(), "Single full-frame 16:9 wide-angle "+kind+" of ONE unified empty unoccupied environment: "+look) + "."
		return request, nil
	}
	alone := s.Look
	alone.Light = ""
	if prop := s.prop(p.Of); prop != nil {
		alone.People = ""
		request.Prompt = phrase(". ", alone.Style(), "Single object, whole and centered, "+backdrop+": "+prop.Look) + "."
		return request, nil
	}
	c := s.character(p.Of)
	if c == nil {
		return request, fmt.Errorf("the script does not have %q", p.Of)
	}
	look, err := c.in(p.Outfit)
	if err != nil {
		return request, err
	}
	look = s.withoutProps(look, nil)
	if look == "" {
		return request, fmt.Errorf("describe %s without a story prop before drawing the portrait", c.Name)
	}
	who := "Single centered full-body head-to-toe standing character render of ONE solitary person with realistic human body proportions " + backdrop + ", expressive face clearly visible, strictly one solitary figure centered in frame"
	if c.Animal {
		who = "Single centered full-body side-three-quarter character render of ONE solitary animal resting naturally " + backdrop + ", face and eyes clearly visible, strictly one solitary animal centered in frame"
	}
	if from := f.redrawnFrom(p); from != (Picture{}) {
		first, err := f.picture(from)
		if err != nil {
			return request, err
		}
		request.Model = f.Models.Redraw
		request.From = []reference{{Role: "identity_ref", Label: c.Name, SHA256: first.File.DigestHex()}}
		who = "Keep the exact same character, identical face, hair, build and proportions from the reference picture, now in other clothes. " + who
	}
	request.Prompt = phrase(". ", alone.Style(), who+": "+look) + "."
	return request, nil
}

// redrawnFrom is the picture of someone in their first outfit, which carries their face over to the picture of another.
// Nothing for a picture that is drawn from words alone.
func (f *Film) redrawnFrom(p Picture) Picture {
	c := f.Script.character(p.Of)
	if f.Models.Redraw == "" || c == nil || p.Outfit == "" || p.Outfit == c.Outfits[0].Name {
		return Picture{}
	}
	return Picture{Of: c.ID, Outfit: c.Outfits[0].Name}
}

// pictureName is what a picture shows, for a person to read.
func (s *Script) pictureName(p Picture) string { return phrase(", ", s.name(p.Of), p.Outfit) }

// ready is what was made for a key, when it was made from this request or a person gave it.
func (f *Film) ready(key, name string, request any) (Made, error) {
	made := f.Made[key]
	if made.given() {
		return made, nil
	}
	asked, err := digest(request)
	if err != nil {
		return Made{}, err
	}
	if made.Asked != asked {
		return Made{}, fmt.Errorf("it waits for %s", name)
	}
	return made, nil
}

func (f *Film) picture(p Picture) (Made, error) {
	// A supplied portrait needs neither a drawing prompt nor a first outfit to redraw.
	if made := f.Made[p.key()]; made.given() {
		if c := f.Script.character(p.Of); c != nil {
			if _, err := c.in(p.Outfit); err != nil {
				return Made{}, err
			}
			return made, nil
		}
	}
	request, err := f.pictureRequest(p)
	if err != nil {
		return Made{}, err
	}
	return f.ready(p.key(), "the picture of "+f.Script.pictureName(p), request)
}

func voiceKey(voice string) string { return "voice/" + voice }

func (f *Film) voice(v *Voice) (Made, error) {
	if made := f.Made[voiceKey(v.ID)]; made.given() {
		return made, nil
	}
	request, err := f.voiceRequest(v)
	if err != nil {
		return Made{}, err
	}
	return f.ready(voiceKey(v.ID), "the voice of "+v.Name, request)
}

// voiceRequest is how a voice's recording is made, which everything it says is spoken after.
func (f *Film) voiceRequest(v *Voice) (speechRequest, error) {
	if v.Sample == "" {
		return speechRequest{}, fmt.Errorf("it waits for words that %s says in the recording", v.Name)
	}
	return speechRequest{Model: f.Models.Speak, Text: f.directed(phrase(", ", v.Profile, v.Tone), v.Sample), Voice: v.Preset, Seed: f.seed(voiceKey(v.ID))}, nil
}

// directed puts how to speak before a text, for a model that reads it there.
func (f *Film) directed(how, text string) string {
	if how == "" || !f.Models.Directed {
		return text
	}
	return "[" + how + "] " + text
}

// narratedLine is a line that is recorded and mixed under its shot.
type narratedLine struct {
	key   string
	beat  *Beat
	voice *Voice
}

// narration lists the lines of a shot that are heard while nobody on screen says them.
func (f *Film) narration(shot *Shot) ([]narratedLine, error) {
	var lines []narratedLine
	for i := range shot.Beats {
		beat := &shot.Beats[i]
		if !beat.narrated() {
			continue
		}
		voice := f.Script.voice(beat.Voice)
		if voice == nil {
			return nil, fmt.Errorf("the script has no voice %q", beat.Voice)
		}
		lines = append(lines, narratedLine{key: fmt.Sprintf("line/%s/%d", shot.ID, i+1), beat: beat, voice: voice})
	}
	return lines, nil
}

// lineRequest is how a narrated line is recorded: in one of the model's own voices as it is, in any other after its
// recording. A model that reads directions, as Drama 3 does, follows a recording more closely when it is told what is said
// in it, which nobody knows of a recording that a person gave.
func (f *Film) lineRequest(line narratedLine) (speechRequest, error) {
	request := speechRequest{Model: f.Models.Speak, Text: f.directed(cmp.Or(line.beat.Tone, line.voice.Tone), line.beat.Line), Seed: f.seed(line.key)}
	if line.voice.Preset != "" && !f.Made[voiceKey(line.voice.ID)].given() {
		request.Voice = line.voice.Preset
		return request, nil
	}
	voice, err := f.voice(line.voice)
	request.As = voice.File
	if f.Models.Directed && !voice.given() {
		request.Said = line.voice.Sample
	}
	return request, err
}

func (f *Film) line(line narratedLine) (Made, error) {
	request, err := f.lineRequest(line)
	if err != nil {
		return Made{}, err
	}
	return f.ready(line.key, fmt.Sprintf("the recording of %q", line.beat.Line), request)
}

// clipFrames is how long the clip of shot n of a scene has to be: as planned, or as long as its recorded lines take, and
// longer by what it repeats of the shot it goes on from.
func (f *Film) clipFrames(scene *Scene, n int) (int, error) {
	now, shot, repeated := limitsNow(), &scene.Shots[n], 0.0
	if scene.continues(n) {
		repeated = now.held()
	}
	lines, err := f.narration(shot)
	if err != nil {
		return 0, err
	}
	needed, _, _ := f.Script.timeLines(shot)
	if len(lines) > 0 {
		heard := now.SecondsAfterLines.Value
		for _, line := range lines {
			made, err := f.line(line)
			if err != nil {
				return 0, err
			}
			heard += now.SecondsBeforeLine.Value + made.Seconds
		}
		needed = max(needed, heard)
	}
	frames := now.frames(needed + repeated)
	if frames > now.LongestClipFrames.count() {
		return 0, fmt.Errorf("it runs %.1f seconds with its recorded lines, and H3 draws %.1f at most: shorten them", needed, now.room(scene.continues(n)))
	}
	return frames, nil
}

// shotEngine is the server's name for H3 with reference pictures.
const shotEngine = "minimax-h3-ref2va"

// goesOn is why a shot waits that goes on from another: what the one waits for that all after it in the take wait on.
type goesOn struct {
	from string
	error
}

func (w goesOn) Error() string { return "it goes on from " + w.from + ": " + w.error.Error() }

func videoRequest(model string) shotRequest {
	now := limitsNow()
	return shotRequest{
		Model: model, Engine: shotEngine, Mode: "t2v", Format: "mp4", FPS: now.FramesPerSecond.count(),
		Width: now.FirstWidth.count(), Height: now.FirstHeight.count(), RefineWidth: now.Width.count(), RefineHeight: now.Height.count(),
		PlatosKey: true,
	}
}

// locationReference is the last clip shown on the previous visit to this place.
// A return can be drawn even when that scene has no usable take yet.
func (f *Film) locationReference(sc *Scene) (artifact.ID, error) {
	var previous *Scene
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		if scene == sc || sc.ID != "" && scene.ID == sc.ID {
			break
		}
		if scene.Place == sc.Place {
			previous = scene
		}
	}
	if previous == nil {
		return artifact.ID{}, nil
	}
	last := len(previous.Shots) - 1
	if last < 0 || len(f.Takes[previous.Shots[last].ID]) == 0 {
		return artifact.ID{}, nil
	}
	// Only the final shot is marked as the source, even if it has no take yet.
	defer f.listing()()
	take, err := f.shows(previous, last)
	if errors.Is(err, errNotDrawn) {
		return artifact.ID{}, nil
	}
	if err != nil {
		return artifact.ID{}, err
	}
	return take.Clip, nil
}

// shotRequest is how shot n of a scene is drawn. One that goes on from the shot before it is drawn from the end of the take
// that the film shows of that shot, so another take of that one has this one drawn again.
func (f *Film) shotRequest(sc *Scene, n int) (shotRequest, error) {
	if sc.Shots[n].FromClip != nil {
		return f.directRequest(sc, n)
	}
	s, now := &f.Script, limitsNow()
	request := videoRequest(f.Models.Film)
	request.SaveTail = sc.leads(n)
	if sc.continues(n) {
		before, err := f.shows(sc, n-1)
		if err == nil && (!before.Tail.Valid() || before.Drift == nil) {
			err = errors.New("the take that was chosen of it kept no end to go on from: choose another, or open this shot with a cut")
		}
		if _, further := errors.AsType[goesOn](err); further {
			return request, err
		}
		if err != nil {
			return request, goesOn{sc.Shots[n-1].ID, err}
		}
		request.continueFrom(before)
	}
	brief, err := s.Brief(sc, n)
	if err != nil {
		return request, err
	}
	request.Prompt = brief.Prompt
	for _, picture := range brief.Pictures {
		made, err := f.picture(picture)
		if err != nil {
			return request, err
		}
		if brief.performance != nil {
			request.setPortrait(s.name(picture.Of), made.File)
			continue
		}
		role, place, prop := "character", s.place(picture.Of), s.prop(picture.Of)
		switch {
		case place != nil:
			role = "location"
		case prop != nil:
			role = "prop"
		}
		request.Pictures = append(request.Pictures, reference{Role: role, Label: s.name(picture.Of), SHA256: made.File.DigestHex()})
	}
	for _, id := range brief.Voices {
		voice := s.voice(id)
		made, err := f.voice(voice)
		if err != nil {
			return request, err
		}
		request.Voices = append(request.Voices, reference{Role: "reference_audio", Label: voice.Name, SHA256: made.File.DigestHex()})
	}
	if n == 0 && sc.Place != "" {
		request.LocationReference, err = f.locationReference(sc)
		if err != nil {
			return request, err
		}
	}
	if line := brief.performance; line != nil {
		made := f.Made[line.key]
		if !made.given() {
			made, err = f.line(*line)
			if err != nil {
				return request, err
			}
		}
		if made.Seconds > now.room(false) {
			return request, errors.New("split the spoken line at a pause before drawing this shot")
		}
		request.DrivingAudio = made.File
		return request, nil
	}
	request.Frames, err = f.clipFrames(sc, n)
	return request, err
}
