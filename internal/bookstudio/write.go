package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/bookstudio/director"
)

// clipAnswer is a shot as the language model writes it.
type clipAnswer struct {
	Action string           `json:"action" max:"1100"`
	Beats  []beatAnswer     `json:"beats" max:"5"`
	People []positionAnswer `json:"people" max:"6"`
	Sound  string           `json:"sound" max:"200"`
	Closes string           `json:"closes" max:"240"`
}

type beatAnswer struct {
	Who   string `json:"who" one:"cast"`
	Does  string `json:"does" max:"200"`
	Feels string `json:"feels" max:"60"`
	Line  string `json:"line" max:"260"`
	Voice string `json:"voice" one:"voices"`
	Tone  string `json:"tone" max:"80"`
}

type positionAnswer struct {
	Who     string `json:"who" one:"cast"`
	Place   string `json:"place" max:"140"`
	Posture string `json:"posture" max:"100"`
}

// Rewrite changes one shot as a person asks for it, and leaves the rest of it as it is.
func (s *Script) Rewrite(ctx context.Context, ask Ask, id, wish string) error {
	if strings.TrimSpace(wish) == "" {
		return errors.New("say what has to change")
	}
	scene, n, err := s.Shot(id)
	if err != nil {
		return err
	}
	return s.write(ctx, ask, nil, scene, n, wish)
}

// write asks for shot n of a scene, and asks again while the review finds something in it. Of answers that all have
// something, the one with the least is kept.
func (s *Script) write(ctx context.Context, ask Ask, say func(string), scene *Scene, n int, wish string) error {
	shot := &scene.Shots[n]
	planned := *shot
	cast, voices := []string{""}, []string{""}
	for _, c := range s.Characters {
		cast = append(cast, c.ID)
	}
	for _, v := range s.Voices {
		if v.Of == "" || v.Tells {
			voices = append(voices, v.ID)
		}
	}
	q := question[clipAnswer]{
		rules:   clipRules,
		about:   s.notes() + s.assignment(scene, n),
		choices: map[string][]string{"cast": cast, "voices": voices},
		wrong:   wish,
		say:     say,
	}
	if wish != "" {
		was := asAnswer(shot)
		q.last = &was
	}
	var best *Shot
	least := 0
	q.check = func(answer *clipAnswer) error {
		if strings.TrimSpace(answer.Action) == "" {
			return errors.New("the action is empty")
		}
		written := s.apply(planned, answer, wish != "" && !scene.continues(n))
		*shot = written
		found := s.reviewWriting(scene, n)
		*shot = planned
		if best == nil || len(found) < least {
			best, least = &written, len(found)
		}
		if len(found) == 0 {
			return nil
		}
		wrong := make([]error, 0, len(found)+1)
		if wish != "" {
			wrong = append(wrong, errors.New(wish))
		}
		for _, f := range found {
			wrong = append(wrong, errors.New(f.String()))
		}
		return better{errors.Join(wrong...)}
	}
	if _, err := q.put(ctx, ask); err != nil {
		return fmt.Errorf("%s: %w", shot.ID, err)
	}
	*shot = *best
	return nil
}

// assignment is what the writer of a shot is told about it.
func (s *Script) assignment(scene *Scene, n int) string {
	shot := &scene.Shots[n]
	var out strings.Builder
	say := func(format string, args ...any) { fmt.Fprintf(&out, format+"\n", args...) }
	place := scene.Place
	if at := s.place(scene.Place); at != nil {
		place = at.Name + ": " + at.Look
	}
	say("PLACE: %s", place)
	say("PLAN\ncamera: %s\nlight: %s\nlayout: %s", shot.Camera, shot.Light, shot.Layout)
	if opening := s.framing(scene.opening(n), scene.Place); opening != "" {
		say("opens on: %s", opening)
	}
	if scene.continues(n + 1) {
		say("closes on: %s", s.framing(shot.Closing, scene.Place))
	}
	say("events: %s", strings.Join(shot.Events, "; "))
	say("CAST, and what they wear")
	for _, member := range shot.Cast {
		who := s.character(member.Who)
		if who == nil {
			continue
		}
		clothes := cmp.Or(strings.Join(who.garments(member.Outfit), ", "), who.Look)
		where := ""
		if at := find(shot.Places, func(at *Position) bool { return at.Who == member.Who }); at != nil {
			where = ". At the first frame: " + at.Place
		}
		say("- %s: %s: %s%s", who.ID, who.Name, clothes, where)
	}
	say("VOICES that are heard while nobody's lips move")
	for _, v := range s.Voices {
		if v.Tells {
			say("- %s: %s, who tells the story", v.ID, v.Name)
		} else if v.Of == "" {
			say("- %s: %s: %s", v.ID, v.Name, v.Profile)
		}
	}
	if scene.continues(n) {
		say("CONTINUES the take before it, whose last frame shows: %s", scene.Shots[n-1].Closes)
	}
	if scene.continues(n + 1) {
		say("ENDS where the next shot starts:")
		for _, at := range scene.Shots[n+1].Places {
			say("- %s: %s", at.Who, at.Place)
		}
	}
	say("POINTS")
	for _, id := range shot.Points {
		if point := find(s.Points, func(p *StoryPoint) bool { return p.ID == id }); point != nil {
			say("- %s: %s", point.Told, point.Summary)
		}
	}
	say("SAID BEFORE")
	for _, line := range s.lastLines(shot) {
		say("- %s", line)
	}
	source := strings.Split(shot.Source, "\n\n")
	paragraphs := make([]Paragraph, len(source))
	for i, text := range source {
		paragraphs[i] = Paragraph{Number: i + 1, Text: text}
	}
	say("\nPARAGRAPHS:\n%s", numbered(paragraphs))
	// The numbers stand at the end, beside the lines they are for: from the rules a model often forgets them.
	now := limitsNow()
	seconds := now.WordsAskedFor.Value * (now.room(scene.continues(n)) - now.SecondsBeforeLine.Value - now.SecondsAfterLines.Value)
	say("LINES: at most %d words when they are said on screen, or %d when they are not", int(seconds*now.SpokenWordsPerSecond.Value), int(seconds*now.NarratedWordsPerSecond.Value))
	return out.String()
}

// lastLines are the lines heard in the scene of a shot and the one before it, up to that shot.
func (s *Script) lastLines(shot *Shot) []string {
	var before, here []string
	for i := range s.Scenes {
		before, here = here, nil
		for _, earlier := range s.Scenes[i].Shots {
			if earlier.ID == shot.ID {
				return append(before, here...)
			}
			for _, beat := range earlier.Beats {
				if beat.Line != "" {
					here = append(here, beat.Line)
				}
			}
		}
	}
	return nil
}

// apply puts an answer into a planned shot. Where people are stays as it was planned, unless the answer moves them.
func (s *Script) apply(shot Shot, answer *clipAnswer, moves bool) Shot {
	shot.Action, shot.Sound, shot.Closes, shot.Prompt = s.steady(answer.Action), director.SteadyLight(answer.Sound), s.steady(answer.Closes), ""
	shot.Beats, shot.Cast, shot.Places = nil, slices.Clone(shot.Cast), slices.Clone(shot.Places)
	for _, b := range answer.Beats {
		beat := Beat{Who: b.Who, Does: s.steady(b.Does), Feels: director.Steady(b.Feels), Line: spokenLine(b.Line)}
		if beat.Line != "" {
			beat.Voice, beat.Tone = b.Voice, b.Tone
		}
		if beat.Who != "" && !shot.has(beat.Who) {
			shot.Cast = append(shot.Cast, Cast{Who: beat.Who, Outfit: s.worn(shot.ID, beat.Who)})
		}
		shot.Beats = append(shot.Beats, beat)
	}
	for _, p := range answer.People {
		p.Place, p.Posture = s.steady(p.Place), s.steady(p.Posture)
		if at := find(shot.Places, func(at *Position) bool { return at.Who == p.Who }); at != nil {
			at.Posture = p.Posture
			if moves && p.Place != "" {
				at.Place = p.Place
			}
		} else if p.Place != "" && shot.has(p.Who) {
			shot.Places = append(shot.Places, Position(p))
		}
	}
	spoken, narrated := shot.words()
	if narrated > 0 && !mouth.MatchString(shot.Action) && len(shot.Cast) > 0 {
		shot.Action += " Everyone's lips stay closed."
	}
	if shot.Seconds == 0 {
		shot.Seconds = limitsNow().planned(len(shot.Events), spoken, narrated, shot.Opens == InTake)
	}
	return shot
}

// steady is a text of a model without the wording that Steady cures, and with the names of those whose IDs it has: a model
// that is told of "mr-gray" writes that he "shakes hands with mr-gray".
func (s *Script) steady(text string) string {
	return director.Steady(hyphened.ReplaceAllStringFunc(text, s.name))
}

// worn is what someone wears in the last shot up to this one that has them.
func (s *Script) worn(shot, who string) string {
	outfit := ""
	if c := s.character(who); c != nil && len(c.Outfits) > 0 {
		outfit = c.Outfits[0].Name
	}
	for i := range s.Scenes {
		for _, each := range s.Scenes[i].Shots {
			if member := find(each.Cast, func(c *Cast) bool { return c.Who == who }); member != nil {
				outfit = member.Outfit
			}
			if each.ID == shot {
				return outfit
			}
		}
	}
	return outfit
}

// asAnswer is a written shot as the language model would have answered it.
func asAnswer(shot *Shot) clipAnswer {
	answer := clipAnswer{Action: shot.Action, Sound: shot.Sound, Closes: shot.Closes}
	for _, b := range shot.Beats {
		answer.Beats = append(answer.Beats, beatAnswer(b))
	}
	for _, at := range shot.Places {
		answer.People = append(answer.People, positionAnswer(at))
	}
	return answer
}
