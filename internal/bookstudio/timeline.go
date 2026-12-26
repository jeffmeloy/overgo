package bookstudio

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/artifact"
)

// placed is a take where the film shows it. Its times are in frames.
type placed struct {
	take     *Take // the selected take, even if a narration line is still pending
	pictures []PictureCut
	shot     *Shot
	clip     artifact.ID
	picture  artifact.ID // alternate video only, clip always supplies the original sound
	from     int         // the first frame of the clip that is shown
	runs     int
	at       int      // in its chapter
	over     int      // how long it is on screen together with the shot before it
	says     []string // on screen
	lines    []placedLine
}

// placedLine is a recorded line where it is heard, in seconds of its chapter.
type placedLine struct {
	recording artifact.ID
	at, runs  float64
	line      string
	effect    string
}

// part is a chapter of the film, which is put together by itself: a change of one shot leaves the others as they are.
type part struct {
	titles []string // shown before its first shot, the largest first
	shots  []placed
	runs   int
}

// transition is the signed gap between pictures, including title cards at
// chapter boundaries and the shared frames of dissolves inside a chapter.
func (now limits) transition(previous, runs int, opens string, titles bool) int {
	inFrames := func(seconds limit) int { return int(math.Round(seconds.Value * now.FramesPerSecond.Value)) }
	if previous == 0 {
		if titles {
			return inFrames(now.TitleSeconds)
		}
		return 0
	}
	var overlap int
	switch opens {
	case ByDissolve:
		overlap = inFrames(now.DissolveSeconds)
	case ByFade:
		overlap = inFrames(now.FadeSeconds)
	}
	return -min(overlap, int(now.LongestOverlap.Value*float64(min(previous, runs))))
}

// timeline places every shot of the film and every recorded line. An error is what it waits for.
func (f *Film) timeline() ([]part, error) {
	defer f.listing()()
	now := limitsNow()
	var parts []part
	byUse := f.Production.picturesByUse()
	inserts := make(map[string][]PictureCut)
	for _, c := range f.Production.Cuts {
		if id, ok := byUse[pictureUse{c.Shot, c.Picture}]; ok {
			c.Picture = id
		}
		inserts[c.Shot] = append(inserts[c.Shot], c)
	}
	chapter := 0
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		if len(parts) == 0 || scene.Chapter != chapter {
			chapter = scene.Chapter
			next := part{}
			if f.Titles {
				next.titles = f.Script.titles(chapter, len(parts) == 0)
			}
			parts = append(parts, next)
		}
		in := &parts[len(parts)-1]
		for n := range scene.Shots {
			next, err := f.placed(scene, n)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", scene.Shots[n].ID, err)
			}
			var previous int
			if last := len(in.shots) - 1; last >= 0 {
				previous = in.shots[last].runs
			}
			gap := now.transition(previous, next.runs, next.shot.Opens, f.Titles)
			next.at, next.over = in.runs+gap, max(0, -gap)
			if id, ok := byUse[pictureUse{next.shot.ID, next.clip}]; ok {
				next.picture = id
			}
			next.pictures = inserts[next.shot.ID]
			for l := range next.lines {
				next.lines[l].at += float64(next.at) / now.FramesPerSecond.Value
			}
			in.shots = append(in.shots, next)
			in.runs = next.at + next.runs
		}
	}
	parts = slices.DeleteFunc(parts, func(p part) bool { return len(p.shots) == 0 })
	if len(parts) == 0 {
		return nil, errors.New("the script has no shots")
	}
	return parts, nil
}

// titles are what is shown before a chapter: its title, and that of the film before the first.
func (s *Script) titles(chapter int, first bool) []string {
	var titles []string
	if first {
		titles = append(titles, s.Title)
	}
	if n := chapter - 1; n >= 0 && n < len(s.Chapters) && len(s.Chapters) > 1 {
		titles = append(titles, s.Chapters[n])
	}
	return titles
}

var errNotDrawn = errors.New("it is not drawn yet")

// shows is the take that the film shows of shot n of a scene, or why it has none.
func (f *Film) shows(scene *Scene, n int) (*Take, error) {
	asked, waits := f.asked(scene, n)
	if take := f.take(&scene.Shots[n], asked); take != nil {
		return take, nil
	}
	return nil, cmp.Or(waits, errNotDrawn)
}

// placed is the take that the film shows of shot n of a scene, with its lines from its own start.
func (f *Film) placed(scene *Scene, n int) (placed, error) {
	shot := &scene.Shots[n]
	now := limitsNow()
	next := placed{shot: shot}
	take, err := f.shows(scene, n)
	if err != nil {
		return next, err
	}
	next.take, next.clip, next.says = take, take.Clip, take.Says
	if take.Asked == "" {
		next.says = shot.says() // nobody knows what is said in a person's own clip
	}
	next.from, next.runs = take.shown()
	lines, err := f.narration(shot)
	if err != nil {
		return next, err
	}
	at := 0.0
	for _, line := range lines {
		made, err := f.line(line)
		if err != nil {
			return next, err
		}
		at += now.SecondsBeforeLine.Value
		next.lines = append(next.lines, placedLine{recording: made.File, at: at, runs: made.Seconds, line: line.beat.Line, effect: line.voice.effect()})
		at += made.Seconds
	}
	return next, nil
}

// review finds recorded lines that go on after the end of their take.
func (p placed) review() []Finding {
	var found []Finding
	if last := len(p.lines) - 1; last >= 0 {
		if late := p.lines[last].at + p.lines[last].runs - float64(p.runs)/limitsNow().FramesPerSecond.Value; late > 0 {
			p.shot.reporter(&found)("lines_outlast_the_take", false, "Show more of the take, have the shot drawn again, or shorten the lines.",
				"The recorded lines end %.1f seconds after the picture does: they go on over the next shot, and end with the chapter", late)
		}
	}
	return found
}

// cue is a subtitle, in seconds of the film.
type cue struct {
	from, to float64
	text     string
}

// sentences shares a time among the sentences of a text by their length, so that the last words are not shown long before
// they are heard.
func sentences(from, to float64, text string) []cue {
	text = strings.Join(strings.Fields(text), " ")
	perLetter := (to - from) / float64(max(1, len(text)))
	shortest := limitsNow().SubtitleSeconds.Value
	var cues []cue
	start := 0
	for i, r := range text {
		if r != ' ' || float64(i-start)*perLetter < shortest || float64(len(text)-i)*perLetter < shortest {
			continue
		}
		if !sentenceEnd.MatchString(text[start:i]) || titleEnd.MatchString(text[start:i]) {
			continue
		}
		cues = append(cues, cue{from + float64(start)*perLetter, from + float64(i+1)*perLetter, text[start:i]})
		start = i + 1
	}
	return append(cues, cue{from + float64(start)*perLetter, to, text[start:]})
}

// cues are the film's subtitles. A recorded line is shown while it is heard; nothing tells when a line is said on screen,
// so those of a shot share its time, each long enough to be read.
func cues(parts []part) []cue {
	rate := limitsNow().FramesPerSecond.Value
	var all []cue
	start := 0
	for _, each := range parts {
		for _, shot := range each.shots {
			from, runs := float64(start+shot.at)/rate, float64(shot.runs)/rate
			least := min(limitsNow().SubtitleSeconds.Value, runs/float64(max(1, len(shot.says))))
			perLetter := (runs - least*float64(len(shot.says))) / float64(max(1, len(strings.Join(shot.says, ""))))
			for _, line := range shot.says {
				to := from + least + perLetter*float64(len(line))
				all = append(all, sentences(from, to, line)...)
				from = to
			}
			for _, line := range shot.lines {
				from := float64(start)/rate + line.at
				all = append(all, sentences(from, from+line.runs, line.line)...)
			}
		}
		start += each.runs
	}
	slices.SortStableFunc(all, func(a, b cue) int { return int(math.Copysign(1, a.from-b.from)) })
	for i := range all[:max(0, len(all)-1)] {
		all[i].to = min(all[i].to, all[i+1].from) // while one shot dissolves into another, both could be shown
	}
	return all
}

// subtitles writes cues in the SubRip format.
func subtitles(cues []cue) string {
	var out strings.Builder
	at := func(seconds float64) string {
		ms := int64(math.Round(seconds * 1000))
		return fmt.Sprintf("%02d:%02d:%02d,%03d", ms/3600000, ms/60000%60, ms/1000%60, ms%1000)
	}
	for i, c := range cues {
		fmt.Fprintf(&out, "%d\n%s --> %s\n%s\n\n", i+1, at(c.from), at(c.to), c.text)
	}
	return out.String()
}
