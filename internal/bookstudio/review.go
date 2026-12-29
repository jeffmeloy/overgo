package bookstudio

import (
	"cmp"
	"fmt"
	"iter"
	"slices"
	"strings"

	"overgo/internal/bookstudio/director"
)

// Finding is something in a script or in a take that shows or is heard in the film.
type Finding struct {
	Shot   string `json:"shot,omitzero"` // of a script's finding, empty for one about the whole script
	Code   string `json:"code"`
	Stops  bool   `json:"stops"` // whether nothing can be rendered until it is changed
	Detail string `json:"detail"`
	Fix    string `json:"fix"`
}

func (f Finding) String() string { return strings.TrimSuffix(f.Detail, ".") + ". " + f.Fix }

// Review checks a whole script before anything is made from it.
func (s *Script) Review() []Finding {
	var found []Finding
	report := func(code string, stops bool, fix, detail string, args ...any) {
		found = append(found, Finding{Code: code, Stops: stops, Detail: fmt.Sprintf(detail, args...), Fix: fix})
	}
	for _, c := range s.Characters {
		looks := []string{c.Look}
		for _, outfit := range c.Outfits {
			looks = append(looks, outfit.Look)
		}
		for _, look := range looks {
			found = append(found, s.reviewLook(c.Name, look)...)
		}
	}
	for _, p := range s.Places {
		found = append(found, s.reviewPlace(p.Name, p.Look)...)
	}
	for _, v := range s.Voices {
		if v.Of != "" && s.character(v.Of) == nil {
			report("voice_of_nobody", true, "Give the voice to a character, or to nobody.", "The voice %q is of %q, who is not in the script", v.Name, v.Of)
		}
	}
	told := map[string]bool{}
	for i := range s.Scenes {
		sc := &s.Scenes[i]
		for n := range sc.Shots {
			found = append(found, s.reviewShot(sc, n)...)
			for _, point := range sc.Shots[n].Points {
				told[point] = true
			}
		}
	}
	for _, point := range s.Points {
		if !told[point.ID] {
			report("point_left_out", false, "Give the point to a shot, or take it off the list.", "No shot tells %s: %s", point.ID, point.Summary)
		}
	}
	return found
}

// reviewLook checks what a character looks like, which is told with every shot they are in.
func (s *Script) reviewLook(name, look string) []Finding {
	about := "The look of " + name
	found := s.reviewWording(about, look)
	if words := busy.FindString(look); words != "" {
		found = append(found, Finding{Code: "picture_of_more_than_a_person", Detail: fmt.Sprintf("%s: it says %q, which every shot would repeat", about, strings.ToLower(words)),
			Fix: "Describe the body, the face and the clothes of someone who stands with empty hands."})
	}
	for _, prop := range s.Props {
		if propName := onlyWords(prop.Name); propName != "" && nameAt(look, propName) >= 0 {
			found = append(found, Finding{Code: "spoiler_prop_in_look", Detail: fmt.Sprintf("%s names the story prop %q, which every shot would repeat before it enters the story", about, prop.Name),
				Fix: "Describe only the character and clothes; keep story props out of the reusable character look."})
		}
	}
	return found
}

// reviewPlace checks what a place looks like, which its picture is drawn from: with "a bed where Ines sleeps" in it, she is
// in the picture and in every shot there.
func (s *Script) reviewPlace(name, look string) []Finding {
	found := s.reviewWording("The look of "+name, look)
	if words := refersBack.FindString(look); words != "" {
		found = append(found, Finding{Code: "look_of_another_place", Detail: fmt.Sprintf("The look of %s says %q, and its picture is drawn from these words alone", name, words), Fix: "Describe all of the place."})
	}
	for i := range s.Characters {
		if who := &s.Characters[i]; slices.ContainsFunc(s.calls(who), func(called string) bool { return nameAt(look, called) >= 0 }) {
			found = append(found, Finding{Code: "picture_of_more_than_a_place", Detail: fmt.Sprintf("The look of %s names %s, who would be drawn there in every shot", name, who.Name), Fix: "Describe the place with nobody in it."})
		}
	}
	return found
}

// reviewWording reports what is wrong in a text that belongs to no shot.
func (s *Script) reviewWording(about, text string) []Finding {
	found := s.wording(text)
	for i := range found {
		found[i].Detail = about + ": " + found[i].Detail
	}
	return found
}

// Stops are the findings that stop a render.
func Stops(found []Finding) []Finding {
	return slices.DeleteFunc(slices.Clone(found), func(f Finding) bool { return !f.Stops })
}

// wording finds what H3 draws or says wrongly in a text.
func (s *Script) wording(text string) []Finding {
	var found []Finding
	for _, f := range director.Review(text) {
		found = append(found, Finding{Code: f.Code, Detail: "it says " + f.Detail, Fix: f.Fix})
	}
	for _, each := range wordings {
		if words := each.words.FindString(text); words != "" {
			found = append(found, Finding{Code: each.code, Detail: fmt.Sprintf("it says %q, and %s", words, each.reason), Fix: each.fix})
		}
	}
	return found
}

// reviewShot checks shot n of a scene, by itself and against the shots around it.
func (s *Script) reviewShot(sc *Scene, n int) []Finding {
	shot, now := &sc.Shots[n], limitsNow()
	found := append(s.reviewPlan(sc, n), s.reviewWriting(sc, n)...)
	// Compare the finished performance here, outside the writer's retry
	// loop. A director can deliberately replace the dialogue.
	if len(shot.Talk) > 0 {
		s.reviewDialogue(shot, shot.reporter(&found))
	}
	if shot.Opens == InTake && n == 0 {
		shot.reporter(&found)("continues_nothing", true, "Open it with a cut or a dissolve.", "It continues a take and is the first shot of its scene")
	}
	if runs, _, _ := s.timeLines(shot); float64(len(shot.Events))*now.SecondsPerEvent.Value > runs {
		found = append(found, Finding{Shot: shot.ID, Code: "too_much_happens", Fix: "Divide it: a shot has one main action.",
			Detail: fmt.Sprintf("%d things happen in %.1f seconds, and each needs about %.0f", len(shot.Events), runs, now.SecondsPerEvent.Value)})
	}
	if place := s.place(sc.Place); place != nil && !place.Outdoors {
		const fix = "Move the scene to a place outdoors, or say where in the room it is."
		if at := find(shot.Places, func(at *Position) bool { return outdoors(at.Place) }); at != nil {
			found = append(found, Finding{Shot: shot.ID, Code: "outdoors_in_a_room", Fix: fix,
				Detail: fmt.Sprintf("%s is %q, and the shot is drawn with the picture of %s", s.name(at.Who), at.Place, place.Name)})
		} else if at := camOut.FindStringIndex(shot.Camera); at != nil && !inRoom.MatchString(shot.Camera[at[1]:]) && !(strings.EqualFold(shot.Camera[at[0]:at[0]+2], "on") && looksOut.MatchString(shot.Camera[:at[0]])) {
			found = append(found, Finding{Shot: shot.ID, Code: "outdoors_in_a_room", Fix: fix,
				Detail: fmt.Sprintf("The camera is %q, and the shot is drawn with the picture of %s", shot.Camera[at[0]:at[1]], place.Name)})
		}
	}
	// A scene that a person moved to the street still had the bed and the radiator of the room in every prompt.
	if place := s.place(sc.Place); place != nil {
		for _, other := range s.Places {
			l := find(other.Landmarks, func(l *Landmark) bool {
				return strings.Contains(". "+shot.Layout, ". "+strings.ReplaceAll(l.ID, "_", " ")+": ") && !slices.ContainsFunc(place.Landmarks, func(own Landmark) bool { return sameLandmark(own.ID, l.ID) })
			})
			if other.ID != place.ID && l != nil && other.unlit() != place.unlit() {
				found = append(found, Finding{Shot: shot.ID, Code: "layout_of_another_place", Fix: "Write what is where for the place the scene is in.",
					Detail: fmt.Sprintf("What is where names %q, which is in %s, and the scene is in %s", l.ID, other.Name, place.Name)})
				break
			}
		}
	}
	return found
}

type reporter func(code string, stops bool, fix, detail string, args ...any)

// reporter adds what is found in a shot to a list.
func (shot *Shot) reporter(found *[]Finding) reporter {
	return func(code string, stops bool, fix, detail string, args ...any) {
		*found = append(*found, Finding{Shot: shot.ID, Code: code, Stops: stops, Detail: fmt.Sprintf(detail, args...), Fix: fix})
	}
}

// reviewWords reports what H3 draws or says wrongly in texts of a shot. A prompt that a person wrote takes their place.
func (s *Script) reviewWords(shot *Shot, report reporter, texts ...string) {
	if shot.Prompt != "" {
		return
	}
	for _, f := range s.wording(strings.Join(texts, ".\n")) {
		report(f.Code, false, f.Fix, "%s", f.Detail)
	}
}

// reviewPlan checks what the plan of its scene decides about a shot, which whoever writes the shot cannot change.
func (s *Script) reviewPlan(sc *Scene, n int) []Finding {
	shot := &sc.Shots[n]
	var found []Finding
	report := shot.reporter(&found)
	s.reviewTake(sc, n, report)
	s.reviewWords(shot, report, shot.Light, shot.Camera, shot.Layout)
	seats := map[string]string{}
	for _, at := range shot.Places {
		if _, acts, _ := s.part(shot, at.Who); acts && unseen(at.Place) {
			report("acts_out_of_view", false, "Say where in the picture they are, or from where they come into it.", "%s does something and is %q", s.name(at.Who), at.Place)
		}
		if in := seat.FindString(at.Place); in != "" && !strings.Contains(at.Place, " lap") {
			chair := strings.TrimPrefix(strings.TrimPrefix(plainWords(in), "in "), "the ")
			if other := seats[chair]; other != "" {
				report("one_seat", false, "Give each a seat of their own.", "%s and %s are both in the %s", s.name(other), s.name(at.Who), chair)
			}
			seats[chair] = at.Who
		}
	}
	return found
}

// reviewWriting checks what was written for a shot.
func (s *Script) reviewWriting(sc *Scene, n int) []Finding {
	shot := &sc.Shots[n]
	var found []Finding
	report := shot.reporter(&found)
	brief, err := s.Brief(sc, n)
	if err != nil {
		report("cannot_be_drawn", true, "Use what the script describes, or describe it.", "%v", err)
	}
	now := limitsNow()
	if len(brief.Pictures) > now.Pictures.count() || len(brief.Voices) > now.Voices.count() {
		report("too_much_to_send", true, "Divide it into two shots.", "It shows %d people, places and props and has %d speakers, and H3 takes %d pictures and %d voices", len(brief.Pictures), len(brief.Voices), now.Pictures.count(), now.Voices.count())
	}
	s.reviewLines(sc, n, report)
	for _, member := range shot.Cast {
		if find(shot.Places, func(at *Position) bool { return at.Who == member.Who && at.Place != "" }) == nil {
			report("nobody_says_where", false, "Say where they are at the first frame, also when they only watch.", "%s has no place, and H3 leaves out or doubles whoever it is not told about", s.name(member.Who))
		}
		s.reviewClothes(shot, member, report)
	}
	texts := []string{shot.Action, shot.Sound, shot.Closes}
	for _, beat := range shot.Beats {
		texts = append(texts, beat.Does, beat.Feels)
	}
	s.reviewWords(shot, report, texts...)
	for _, beat := range shot.Beats {
		if shot.Prompt != "" && beat.spoken() && !strings.Contains(plainWords(shot.Prompt), plainWords(beat.Line)) {
			report("prompt_without_the_line", false, "Write the line into the prompt, or clear the prompt.", "The prompt written by hand does not have the line %q", beat.Line)
		}
	}
	return found
}

// Compare each saved stage with the stored book, independent of the
// editable source excerpts and assignments. A quotation may span shots,
// and one beat may join several quotations. Keep the first difference
// advisory, since a director can deliberately adapt the dialogue.
func (s *Script) reviewBook(book Book) []Finding {
	const fix = "Compare the dialogue with the original paragraph and keep any intentional changes."
	type word struct {
		chapter, paragraph int
		text, quote        string
		speaker            string
	}
	// The writer may leave a title or a quoted term unsaid. Surface every
	// such decision, even when another line differs earlier in the book.
	var found []Finding
	unspoken := make(map[UnspokenQuote]bool, len(s.Unspoken))
	for _, q := range s.Unspoken {
		unspoken[q] = true
		found = append(found, Finding{Code: "unspoken_quote",
			Detail: fmt.Sprintf("The writer marked quotation %d in paragraph %d as unspoken: %s", q.Number, q.Paragraph, q.Text),
			Fix:    "Check the original paragraph and restore the line if someone says it aloud."})
	}
	names := s.speakerNames()
	next, stop := iter.Pull(func(yield func(word) bool) {
		for i, ch := range book.Chapters {
			for j, p := range ch.Paragraphs {
				for n, at := range p.quotes() {
					q := p.Text[at[0]:at[1]]
					name := speakerTag(ch.Paragraphs, j, at)
					if name == "" && unspoken[UnspokenQuote{p.Number, n + 1, q}] {
						continue
					}
					named := resolveSpeaker(name, names)
					for w := range strings.FieldsSeq(plainWords(spokenLine(q))) {
						if !yield(word{i + 1, p.Number, w, q, named}) {
							return
						}
					}
				}
			}
		}
	})
	defer stop()
	compare := func(chapter int, id string, lines ...Talk) bool {
		for _, line := range lines {
			who := line.speaker()
			if line.Voice != "" {
				if v := s.voice(line.Voice); v != nil {
					if v.Tells {
						continue
					}
					who = cmp.Or(v.Of, v.ID)
				}
			}
			for w := range strings.FieldsSeq(plainWords(line.Line)) {
				want, ok := next()
				f := Finding{Shot: id, Code: "book_dialogue", Fix: fix}
				switch {
				case !ok:
					f.Detail = fmt.Sprintf("The book's dialogue has ended before %q", line.Line)
				case want.chapter != chapter || want.text != w:
					f.Detail = fmt.Sprintf("At %q in chapter %d, the book has %s in chapter %d, paragraph %d", line.Line, chapter, want.quote, want.chapter, want.paragraph)
				case want.speaker != "" && want.speaker != who:
					f.Detail = fmt.Sprintf("In paragraph %d %s says %s, given to %s in the film", want.paragraph, s.name(want.speaker), want.quote, s.name(who))
				}
				if f.Detail != "" {
					found = append(found, f)
					return false
				}
			}
		}
		return true
	}
	if len(s.Scenes) == 0 {
		for _, sc := range s.Raw {
			for _, p := range sc.Paragraphs {
				if !compare(sc.Chapter, "", p.Talk...) {
					return found
				}
			}
		}
	}
	for _, sc := range s.Scenes {
		for _, shot := range sc.Shots {
			// A plan stops being the record of what is said as soon
			// as the shot is written, even if its lines were dropped.
			if shot.Action == "" && len(shot.Beats) == 0 {
				if !compare(sc.Chapter, shot.ID, shot.Talk...) {
					return found
				}
				continue
			}
			for _, beat := range shot.Beats {
				if beat.Line != "" && !compare(sc.Chapter, shot.ID, Talk{beat.Who, beat.Voice, beat.Line}) {
					return found
				}
			}
		}
	}
	if want, ok := next(); ok {
		return append(found, Finding{Code: "book_dialogue", Fix: fix, Detail: fmt.Sprintf("The film's dialogue ends before %s in paragraph %d", want.quote, want.paragraph)})
	}
	return found
}

// Report the first difference only. One missing line can shift all later beats.
func (s *Script) reviewDialogue(shot *Shot, report reporter) {
	const fix = "Compare the lines and speakers with the book and keep any intentional changes."
	next := 0
	for _, beat := range shot.Beats {
		if beat.Line == "" {
			continue
		}
		got := Talk{Who: beat.Who, Voice: beat.Voice, Line: beat.Line}
		if beat.narrated() {
			got.Who = "" // an actor can move under a voice-over
		}
		if next == len(shot.Talk) {
			report("dialogue_changed", false, fix, "Line %d adds %q by %s", next+1, got.Line, got.speaker())
			return
		}
		if want := shot.Talk[next]; got != want {
			report("dialogue_changed", false, fix, "Line %d was assigned as %q to %s and is now %q by %s", next+1, want.Line, want.speaker(), got.Line, got.speaker())
			return
		}
		// A faithful performance can repeat a bad assignment. Check it
		// here, since another writing attempt cannot change the plan.
		if beat.spoken() {
			s.reviewSpeaker(shot, beat, report)
		}
		next++
	}
	if next < len(shot.Talk) {
		want := shot.Talk[next]
		report("dialogue_changed", false, fix, "Line %d is missing %q by %s", next+1, want.Line, want.speaker())
	}
}

// reviewLines checks who says what, and whether there is time for it.
func (s *Script) reviewLines(sc *Scene, n int, report reporter) {
	shot := &sc.Shots[n]
	now := limitsNow()
	var heard []string
	for _, id := range shot.Points {
		if point := find(s.Points, func(p *StoryPoint) bool { return p.ID == id }); point != nil && tellings[point.Told] {
			heard = append(heard, point.Summary)
		}
	}
	lines := 0
	for _, beat := range shot.Beats {
		// What the book has in this shot is not the writer's to change.
		given := slices.Contains(shot.Talk, Talk{beat.Who, beat.Voice, beat.Line})
		if beat.Line != "" {
			lines++
		}
		if beat.Line != "" && !given {
			s.reviewSpeaker(shot, beat, report)
		}
		if !given && shot.Source != "" && strings.Count(plainWords(beat.Line), " ") >= 3 && wordsHeard(beat.Line, shot.Source) < now.WordsOfTheBook.Value {
			report("not_of_the_book", false, "Take a line from the paragraphs. What nobody says aloud in them, the voice that tells the story can tell.", "The paragraphs do not have the line %q", beat.Line)
		}
		if said := plainWords(beat.Line); !given && strings.Count(said, " ") >= 3 && slices.ContainsFunc(heard, func(summary string) bool { return strings.Contains(plainWords(summary), said) }) {
			report("point_recited", false, "Tell it in the words of the paragraphs.", "The line %q is the point itself, and not of the book", beat.Line)
		}
		switch {
		case beat.Who != "" && !shot.has(beat.Who):
			report("not_in_the_shot", true, "Add them to its cast, or let someone in it do this.", "%s acts and is not in its cast", s.name(beat.Who))
		case beat.spoken() && beat.Who == "":
			report("nobody_says_it", true, "Name who says it on screen, or whose voice is heard.", "Nobody says %q", beat.Line)
		case beat.narrated() && s.voice(beat.Voice) == nil:
			report("no_such_voice", true, "Choose one of the script's voices.", "%q is said by the voice %q, which the script does not have", beat.Line, beat.Voice)
		}
		// Narration may tell who said something.
		if words := saidInside.FindString(beat.Line); words != "" && beat.spoken() && !given {
			report("book_in_the_line", false, "Leave out who said it and how.", "The line %q has the book's %q", beat.Line, strings.Trim(words, ", "))
		}
		if earlier := s.saidBefore(shot, beat.Line); earlier != "" && !given {
			report("said_before", false, "Say something new, or say nothing.", "%q was said in %s", beat.Line, earlier)
		}
	}
	if len(heard) > lines && len(shot.Talk) == 0 {
		report("point_not_heard", false, "Give each a line, in the words of the paragraphs.", "%d points have to be heard, and %d beats have a line: %s", len(heard), lines, strings.Join(heard, " "))
	}
	runs, spoken, narrated := s.timeLines(shot)
	room := now.room(sc.continues(n))
	if runs > room {
		report("longer_than_a_clip", true, "Shorten the lines, or divide the shot.", "It runs %.1f seconds with its %d words, and H3 draws %.1f at most", runs, spoken+narrated, room)
	}
	if runs*now.FramesPerSecond.Value < now.ShortestClipFrames.Value {
		report("shorter_than_a_clip", false, "Make it longer, or join it to the next.", "It runs %.1f seconds, and H3 was not trained on clips under %.1f", runs, now.ShortestClipFrames.Value/now.FramesPerSecond.Value)
	}
	if spoken > 0 && narrated > 0 {
		report("spoken_and_narrated", false, "Let the shot be either spoken on screen or narrated.", "H3 decides when its line is said, and the narration can fall on top of it")
	}
}

// reviewSpeaker checks a line against who says it in the book, where the book says so beside its quotation.
func (s *Script) reviewSpeaker(shot *Shot, beat Beat, report reporter) {
	line := " " + plainWords(beat.Line) + " "
	var named string
	var names map[string]string
	for _, at := range quoted.FindAllStringIndex(shot.Source, -1) {
		quote := " " + plainWords(shot.Source[at[0]:at[1]]) + " "
		if !strings.Contains(quote, line) && (strings.Count(quote, " ") < 4 || !strings.Contains(line, quote)) {
			continue
		}
		if voice := s.voice(beat.Voice); voice != nil && voice.Tells && voice.Of == "" {
			report("said_in_the_book", false, "Let whoever says it in the book say it on screen.", "%s tells %q, and in the book somebody says it", voice.Name, beat.Line)
		}
		if !beat.spoken() {
			return
		}
		// A repeated line only identifies its speaker if every matching
		// quotation names the same person.
		name := (Paragraph{Text: shot.Source}).saidAs(at)
		if name == "" {
			return
		}
		if names == nil {
			names = s.speakerNames()
		}
		who := resolveSpeaker(name, names)
		if who == "" || named != "" && named != who {
			return
		}
		named = who
	}
	if named != "" && named != beat.Who {
		report("said_by_another", false, "Give it to "+s.name(named)+".", "%s says %q, and in the book %s does", s.name(beat.Who), beat.Line, s.name(named))
	}
}

// saidBefore is the shot before this one that has the same line, empty without one. A word or two may come back.
func (s *Script) saidBefore(shot *Shot, line string) string {
	said := plainWords(line)
	if strings.Count(said, " ") < 3 {
		return ""
	}
	for i := range s.Scenes {
		for _, earlier := range s.Scenes[i].Shots {
			if earlier.ID == shot.ID {
				return ""
			}
			for _, beat := range earlier.Beats {
				if plainWords(beat.Line) == said {
					return earlier.ID
				}
			}
		}
	}
	return ""
}

// movesCloser reports whether a camera instruction asks to push/move closer, ignoring explicit negations like "never moves closer".
func movesCloser(camera string) bool {
	for _, loc := range closer.FindAllStringIndex(camera, -1) {
		if !negatedCloser.MatchString(camera[:loc[0]]) {
			return true
		}
	}
	return false
}

// reviewTake checks a shot against the shot before it that it continues, and the one that continues it.
func (s *Script) reviewTake(sc *Scene, n int, report reporter) {
	shot := &sc.Shots[n]
	opening := sc.opening(n)
	if sc.continues(n+1) && (movesCloser(shot.Camera) || opening.known() && nearness[shot.Closing.Size] > nearness[opening.Size]) {
		report("moves_in_before_a_continuation", false, "Hold the camera or follow someone at one distance, and go closer with a cut.", "The camera moves in, which ends closer than planned, and the next shot continues from there")
	}
	if !sc.continues(n) {
		return
	}
	before := &sc.Shots[n-1]
	for _, member := range before.Cast {
		here := find(shot.Cast, func(c *Cast) bool { return c.Who == member.Who })
		switch {
		case here == nil && !slices.Contains(before.Leaves, member.Who) && !leaves.MatchString(before.Action+" "+before.Closes):
			report("someone_is_gone", false, "Keep them in the shot, let them leave in the one before, or open it with a cut.", "%s is in the shot before it and not in this one, in one take", s.name(member.Who))
		case here != nil && here.Outfit != member.Outfit:
			report("clothes_change_in_a_take", true, "Open it with a cut.", "%s wears %q in the shot before it and %q in this one, in one take", s.name(member.Who), member.Outfit, here.Outfit)
		}
	}
}

// reviewClothes checks that a shot dresses someone in the outfit they have in it, and not in another of theirs.
func (s *Script) reviewClothes(shot *Shot, member Cast, report reporter) {
	who := s.character(member.Who)
	if who == nil || len(who.Outfits) == 0 || dressing.MatchString(shot.Action) {
		return
	}
	worn := who.garments(member.Outfit)
	if member.Outfit == "" {
		worn = []string{who.Look}
	}
	var text strings.Builder
	text.WriteString(shot.Action)
	for _, at := range shot.Places {
		if at.Who == member.Who {
			text.WriteString(". " + at.Place + ", " + at.Posture)
		}
	}
	// What someone else in the shot wears may be named in the same sentence.
	allowed := slices.Clone(worn)
	for _, other := range shot.Cast {
		if c := s.character(other.Who); c != nil && other.Who != member.Who {
			allowed = append(append(allowed, c.garments(other.Outfit)...), c.Look)
		}
	}
	for _, outfit := range who.Outfits {
		for _, described := range outfit.Garments {
			if noun := garment(described); wears(text.String(), noun) && !strings.Contains(strings.ToLower(strings.Join(allowed, " ")), noun) {
				report("wrong_clothes", false, "Name only what they wear: "+strings.Join(worn, ", ")+".", "%s wears a %s in the text, and the outfit %q has none", who.Name, noun, member.Outfit)
				return
			}
		}
	}
	if len(shot.Cast) == 1 && bareFeet.MatchString(text.String()) && footwear.MatchString(strings.Join(worn, " ")) {
		report("wrong_clothes", false, "Name only what they wear: "+strings.Join(worn, ", ")+".", "%s is barefoot in the text, and the outfit %q has %s", who.Name, member.Outfit, strings.ToLower(footwear.FindString(strings.Join(worn, " "))))
	}
}
