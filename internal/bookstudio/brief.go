package bookstudio

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/bookstudio/director"
)

// Picture names a reference picture: of a character in an outfit, of a place or of a prop.
type Picture struct {
	Of     string `json:"of"`
	Outfit string `json:"outfit,omitzero"`
}

// Brief is what one shot is drawn from.
type Brief struct {
	performance *narratedLine // recorded once and heard in the clip itself
	Prompt      string
	Pictures    []Picture // in the order the prompt numbers them
	Voices      []string  // whose recordings are sent, in the order the prompt numbers them
}

// castOrder is a scene's characters by when they first appear. Every shot sends their pictures in this order, so that a
// number means the same person throughout.
func (sc *Scene) castOrder(shot *Shot) []Cast {
	var order []string
	for _, each := range sc.Shots {
		for _, member := range each.Cast {
			if !slices.Contains(order, member.Who) {
				order = append(order, member.Who)
			}
		}
	}
	cast := slices.Clone(shot.Cast)
	slices.SortStableFunc(cast, func(a, b Cast) int {
		return slices.Index(order, a.Who) - slices.Index(order, b.Who)
	})
	return cast
}

// Brief gathers what shot n of a scene is drawn from.
func (s *Script) Brief(sc *Scene, n int) (Brief, error) {
	shot := &sc.Shots[n]
	if shot.FromClip != nil {
		return Brief{Prompt: shot.Prompt}, nil
	}
	fail := func(format string, args ...any) (Brief, error) {
		return Brief{}, fmt.Errorf("%s: "+format, append([]any{shot.ID}, args...)...)
	}
	light := cmp.Or(shot.Light, s.Look.Light)
	style := s.Look
	style.Light = "" // The shot resolves this separately, including the fallback above.
	told := director.Shot{
		// Style and light already have their own sections.
		Action: strings.TrimSpace(shot.Action),
		Style:  style.Style(), Light: light, Camera: shot.Camera, Layout: shot.Layout, Sound: shot.Sound,
		Closing: shot.Closes, Leads: sc.leads(n),
	}
	if told.Leads {
		// The next take starts from this view. Any other shot that was told it went there in its last second: past a man at
		// a table to a second one of him, seen from the front.
		told.ClosingIn = s.framing(shot.Closing, sc.Place)
	}
	var brief Brief
	send := func(picture Picture, role director.Role, name, look string) {
		brief.Pictures = append(brief.Pictures, picture)
		told.References = append(told.References, director.Reference{Role: role, Name: name, Look: look})
	}
	numbers := map[string]int{}
	for _, member := range sc.castOrder(shot) {
		who := s.character(member.Who)
		if who == nil {
			return fail("nobody in the script is %q", member.Who)
		}
		if _, err := who.in(member.Outfit); err != nil {
			return fail("%w", err)
		}
		send(Picture{Of: who.ID, Outfit: member.Outfit}, director.Character, who.Name, "")
		numbers[who.ID] = len(brief.Pictures)
		if slices.ContainsFunc(shot.Beats, func(b Beat) bool { return b.spoken() && b.Who == who.ID }) {
			voice := s.voiceOf(who.ID)
			if voice == nil {
				return fail("%s speaks and has no voice", who.Name)
			}
			brief.Voices = append(brief.Voices, voice.ID)
			told.References[len(told.References)-1].Voice = len(brief.Voices)
		}
	}
	if shot.DriveSpeech {
		if sc.continues(n) || sc.continues(n+1) || len(shot.Cast) != 1 || len(brief.Voices) != 1 || len(shot.Props) != 0 || len(shot.says()) != 1 || slices.ContainsFunc(shot.Beats, Beat.narrated) {
			return fail("driven speech needs a separate cut with one speaker and one line, without props or narration")
		}
		beat := find(shot.Beats, func(b *Beat) bool { return b.spoken() })
		brief.performance = &narratedLine{key: "performance/" + shot.ID, beat: beat, voice: s.voice(brief.Voices[0])}
		brief.Voices = nil
		brief.Prompt = cmp.Or(shot.Prompt, phrase(". ", told.Style, told.Light, told.Action, shot.Camera, "The person in <Picture 1> speaks to camera, following the recording", beat.Does, beat.Feels))
		return brief, nil
	}
	place := s.place(sc.Place)
	if place == nil {
		return fail("the script has no place %q", sc.Place)
	}
	told.Outdoors = place.Outdoors
	// An idea starts with just an action and the director's setting.
	// Until it has staging of its own, that setting is the scene layout.
	if shot.Source == "" && shot.Layout == "" && shot.Light == "" {
		told.Layout = place.Look
	}
	send(Picture{Of: place.ID}, director.Environment, place.Name, "")
	for _, id := range shot.Props {
		prop := s.prop(id)
		if prop == nil {
			return fail("the script has no prop %q", id)
		}
		send(Picture{Of: prop.ID}, director.Object, prop.Name, prop.Look)
	}
	continues := sc.continues(n)
	if continues {
		before := &sc.Shots[n-1]
		told.Continues = &director.Continuation{From: before.Closes, Framing: s.framing(before.Closing, sc.Place), Held: limitsNow().held()}
	}
	for _, at := range shot.Places {
		if continues && sc.Shots[n-1].has(at.Who) {
			// The tail already places the returning actors.
			continue
		}
		if number := numbers[at.Who]; number > 0 {
			told.Positions = append(told.Positions, director.Position{Subject: number, Place: at.Place, Posture: at.Posture})
		}
	}
	told.Beats = s.beats(shot, numbers)
	brief.Prompt = strings.TrimSpace(shot.Prompt)
	if brief.Prompt != "" {
		if err := director.Check(brief.Prompt, len(brief.Pictures), len(brief.Voices)); err != nil {
			return fail("%w", err)
		}
	} else {
		if len(brief.Voices) == 0 && !strings.Contains(strings.ToLower(told.Sound), "ambient") {
			// Without this H3 makes speech up for a silent shot.
			told.Sound = phrase(". ", told.Sound, "Pure ambient environmental foley only") + "."
		}
		prompt, err := director.Compose(told)
		if err != nil {
			return fail("%w", err)
		}
		brief.Prompt = prompt
	}
	return brief, nil
}

// beats are what H3 is told of a shot's beats. A narrated line is recorded and mixed under the clip, so H3 is told only
// what is seen while it is heard.
func (s *Script) beats(shot *Shot, numbers map[string]int) []director.Beat {
	var told []director.Beat
	for _, beat := range shot.Beats {
		seen := director.Beat{Subject: numbers[beat.Who], Name: s.name(beat.Who), Action: beat.Does, Emotion: beat.Feels}
		if beat.spoken() {
			seen.Line, seen.Tone = beat.Line, beat.Tone
		} else if seen.Action == "" && seen.Emotion == "" {
			continue
		}
		// An action that is told twice in a row is played twice.
		if last := len(told) - 1; seen.Line == "" && last >= 0 && told[last].Line == "" && strings.EqualFold(seen.Action, told[last].Action) {
			continue
		}
		told = append(told, seen)
	}
	return told
}

// Reference portraits persist across the whole film. Keep story props
// off them even when a particular shot uses the prop.
func (s *Script) withoutProps(look string) string {
	for _, prop := range s.Props {
		name := onlyWords(prop.Name)
		if name == "" || nameAt(look, name) < 0 {
			continue
		}
		parts := strings.FieldsFunc(look, func(r rune) bool { return r == ',' || r == ';' })
		kept := parts[:0]
		for _, part := range parts {
			if nameAt(part, name) < 0 {
				kept = append(kept, strings.TrimSpace(part))
			}
		}
		look = strings.Join(kept, ", ")
	}
	return look
}
