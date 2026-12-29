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
	Beats  []beatAnswer     `json:"beats" max:"8"`
	People []positionAnswer `json:"people" max:"6"`
	Sound  string           `json:"sound" max:"400"`
	Closes string           `json:"closes" max:"400"`
}

type beatAnswer struct {
	Who   string `json:"who" one:"cast"`
	Does  string `json:"does" max:"350"`
	Feels string `json:"feels" max:"100"`
	Line  string `json:"line" max:"500" one:"lines"`
	Voice string `json:"voice" one:"voices"`
	Tone  string `json:"tone" max:"120"`
}

type positionAnswer struct {
	Who     string `json:"who" one:"cast"`
	Place   string `json:"place" max:"300"`
	Posture string `json:"posture" max:"200"`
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

// deliveryCue keeps how a line is said. The prompt already identifies
// the speaker, and a neutral tag like "replied the son" gives no direction.
func (s *Script) deliveryCue(paragraph string) string {
	tag := strings.Trim(quoted.ReplaceAllString(paragraph, ""), " \t\n,;:.!?—")
	parts := s.speechParts(tag)
	if parts == nil {
		return ""
	}
	verb := cmp.Or(parts[1], parts[2])
	switch verb {
	case "said", "replied", "answered", "continued", "added", "repeated":
		return parts[3]
	}
	return phrase(" ", verb, parts[3])
}

// write asks for shot n of a scene, and asks again while the review finds something in it. Of answers that all have
// something, the one with the least is kept.
func (s *Script) write(ctx context.Context, ask Ask, say func(string), scene *Scene, n int, wish string) error {
	shot := &scene.Shots[n]
	planned := *shot
	// A fully staged exchange needs only its original lines. Asking
	// for another action paragraph here can invent gestures and props.
	// Leave requested rewrites and incomplete staging to the writer.
	if wish == "" && len(shot.Events) == 0 && len(shot.Leaves) == 0 && s.speechAlone(shot.Source, shot.Talk) {
		answer := clipAnswer{Action: "The speakers hold their positions as they speak.", Closes: "Everyone remains in place."}
		*shot = s.apply(planned, &answer, false, scene.continues(n))
		// Keep delivery cues with their line when each paragraph
		// supplies one turn. A split speech can span several shots.
		if paragraphs := strings.Split(shot.Source, "\n\n"); len(paragraphs) == len(shot.Beats) {
			for i, paragraph := range paragraphs {
				shot.Beats[i].Tone = s.deliveryCue(paragraph)
			}
		}
		if len(s.reviewWriting(scene, n)) == 0 {
			return nil
		}
		*shot = planned
	}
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
	// The lines that the book has here are said as they are, unless a person asks for something else.
	if wish == "" && len(shot.Talk) > 0 {
		q.choices["lines"] = []string{""}
		for _, t := range shot.Talk {
			q.choices["lines"] = append(q.choices["lines"], t.Line)
		}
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
		written := s.apply(planned, answer, wish != "", scene.continues(n))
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
	s.shotHistory(scene, n, say)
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
		say("CONTINUES the take from the previous closing frame.")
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
	source := strings.Split(shot.Source, "\n\n")
	paragraphs := make([]Paragraph, len(source))
	for i, text := range source {
		paragraphs[i] = Paragraph{Number: i + 1, Text: text}
	}
	say("\nPARAGRAPHS:\n%s", numbered(paragraphs))
	// The lines stand at the end: from the rules a model often forgets how many words there is time for.
	if len(shot.Talk) > 0 {
		say("LINES, in the order in which they are said:\n%s", strings.Join(s.told(shot.Talk), "\n"))
		return out.String()
	}
	now := limitsNow()
	rate := now.NarratedWordsPerSecond.Value
	if teller := s.teller(); teller != nil {
		rate = s.speakingRate(teller.ID)
	}
	say("LINES: nobody speaks aloud. What the voice that tells the story tells here has at most %d words", int(now.WordsAskedFor.Value*now.talkSeconds()*rate))
	return out.String()
}

// Keep the preceding scene and the part of this scene already written.
// A rewrite must not see later shots as things that have already happened.
func (s *Script) shotHistory(scene *Scene, n int, say func(string, ...any)) {
	var previous *Scene
	for i := range s.Scenes {
		if &s.Scenes[i] == scene || scene.ID != "" && s.Scenes[i].ID == scene.ID {
			if i > 0 {
				previous = &s.Scenes[i-1]
			}
			break
		}
	}
	if previous == nil && n == 0 {
		return
	}
	say("EARLIER SHOTS for continuity only. Use these to identify people and follow the action. Do not replay them.")
	show := func(sc *Scene, end int) {
		for i := range end {
			shot := &sc.Shots[i]
			say("Chapter %d, %s, %s", sc.Chapter, s.name(sc.Place), shot.ID)
			// A long speech split across shots shares its source paragraph.
			// Leave that paragraph with the shot that finishes it.
			next := &scene.Shots[0]
			if i+1 < len(sc.Shots) {
				next = &sc.Shots[i+1]
			}
			first, _, _ := strings.Cut(next.Source, "\n\n")
			source := strings.TrimSuffix("\n\n"+shot.Source, "\n\n"+first)
			if prose := strings.TrimSpace(source); prose != "" {
				say("Book: %s", prose)
			}
			for _, at := range shot.Places {
				say("Opening position of %s: %s", at.Who, at.Place)
			}
			if shot.Action != "" {
				say("Action: %s", shot.Action)
			}
			for _, beat := range shot.Beats {
				if beat.Line != "" {
					say("- %s: %s", cmp.Or(beat.Voice, beat.Who), beat.Line)
				}
			}
			if shot.Closes != "" {
				say("Closing frame: %s", shot.Closes)
			}
		}
	}
	if previous != nil {
		show(previous, len(previous.Shots))
	}
	show(scene, n)
	say("\nCURRENT SHOT. Write only this plan, its PARAGRAPHS and LINES.")
}

// apply puts an answer into a planned shot. What the book has people say, and where they are at the first frame, stays as
// it was planned, unless a person asked for the answer; in a take, they are where the shot before it left them all the same.
func (s *Script) apply(shot Shot, answer *clipAnswer, wished, continues bool) Shot {
	shot.Action, shot.Sound, shot.Closes, shot.Prompt = s.steady(answer.Action), director.SteadyLight(answer.Sound), s.steady(answer.Closes), ""
	shot.Beats, shot.Cast, shot.Places = nil, slices.Clone(shot.Cast), slices.Clone(shot.Places)
	for _, b := range answer.Beats {
		beat := Beat{Who: b.Who, Does: s.steady(b.Does), Feels: director.Steady(b.Feels), Line: spokenLine(b.Line)}
		// A report that someone spoke gives no words to put in their mouth.
		// Keep their action and allow narration over it.
		if !wished && shot.Source != "" && len(shot.Talk) == 0 && b.Voice == "" {
			beat.Line = ""
		} else if beat.Line != "" {
			beat.Voice, beat.Tone = b.Voice, b.Tone
		}
		shot.Beats = append(shot.Beats, beat)
	}
	if !wished && len(shot.Talk) > 0 {
		shot.Beats = shot.speak(shot.Beats)
	}
	for _, beat := range shot.Beats {
		if beat.Who != "" && !shot.has(beat.Who) {
			shot.Cast = append(shot.Cast, Cast{Who: beat.Who, Outfit: s.worn(shot.ID, beat.Who)})
		}
	}
	for _, p := range answer.People {
		p.Place, p.Posture = s.steady(p.Place), s.steady(p.Posture)
		if at := find(shot.Places, func(at *Position) bool { return at.Who == p.Who }); at != nil {
			at.Posture = p.Posture
			if wished && !continues && p.Place != "" {
				at.Place = p.Place
			}
		} else if p.Place != "" && shot.has(p.Who) {
			shot.Places = append(shot.Places, Position(p))
		}
	}
	lines, _, narrated := s.timeLines(&shot)
	if narrated > 0 && !mouth.MatchString(shot.Action) && len(shot.Cast) > 0 {
		shot.Action += " Everyone's lips stay closed."
	}
	if shot.Seconds == 0 {
		shot.Seconds = limitsNow().planned(len(shot.Events), lines, shot.Opens == InTake)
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
