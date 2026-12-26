package bookstudio

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"
)

// LineDirection edits a sentence without rewriting the imported script. An
// empty presenter follows the scene, an empty voice follows the presenter.
type LineDirection struct {
	Performance Performance `json:"performance,omitzero"`
	ID          string      `json:"id"`
	Text        string      `json:"text,omitzero"`
	Kind        string      `json:"kind,omitzero" says:"On camera by default, narration for voice only, stage for silence."`
	Presenter   string      `json:"presenter,omitzero"`
	Voice       string      `json:"voice,omitzero" says:"Presenter whose voice to use."`
	Pause       int         `json:"pause,omitzero" says:"Milliseconds of silence following this line."`
	Pace        string      `json:"pace,omitzero"`
	Expression  string      `json:"expression,omitzero"`
}

func (p Production) checkReading() error {
	switch p.Split {
	case "", "paragraph", "chapter", "speaker":
	default:
		return errors.New("split the reading by chapter, paragraph or speaker")
	}
	seen := map[string]bool{}
	for _, d := range p.Directions {
		if d.ID == "" || seen[d.ID] {
			return errors.New("give each line one direction")
		}
		seen[d.ID] = true
		if err := p.checkPerformance(d.Performance, d.Presenter, -1); err != nil {
			return err
		}
		if d.Kind != "" && d.Kind != "camera" && d.Kind != "narration" && d.Kind != "stage" {
			return errors.New("choose on camera, offscreen narration or stage direction")
		}
		if d.Pause < 0 || d.Pause > math.MaxInt32 {
			return errors.New("enter a nonnegative pause in milliseconds within the 32-bit range")
		}
		if d.Text != "" && strings.TrimSpace(d.Text) == "" || strings.ContainsAny(d.Pace+d.Expression, "[]\r\n") {
			return errors.New("enter words to read and give the delivery without brackets or line breaks")
		}
	}
	return nil
}

// ReadingLine is a sentence in source order. Its identity excludes its
// position and delivery so edits and regrouping leave other takes alone.
type ReadingLine struct {
	chapter string
	LineDirection
	PresenterPreview
	Group     string `json:"group"`
	Speaker   string `json:"speaker,omitzero"`
	Source    string `json:"source"`
	AudioKey  string `json:"audio_key,omitzero"`
	TakeKey   string `json:"take_key,omitzero"`
	Accepted  bool   `json:"accepted"`
	Approved  bool   `json:"approved"`
	Start     *int64 `json:"start,omitzero"` // samples on the cut's 48 kHz clock, unknown beyond a missing reading
	Samples   int64  `json:"samples"`
	presenter *Presenter
}

// Keep the exact words, including punctuation, spaces and the preamble
// ReadBook skips for adaptation. Only speaker mode treats a label as metadata.
func (p Production) scriptLines() []ReadingLine {
	edits := map[string]LineDirection{}
	for _, d := range p.Directions {
		edits[d.ID] = d
	}
	count := map[string]int{}
	var lines []ReadingLine
	chapter := "Opening"
	text, everyLine := sourceRows(p.Reading)
	paragraph, newParagraph := 0, true
	for _, row := range text {
		row = strings.TrimSpace(row)
		if row == "" {
			newParagraph = true
			continue
		}
		title := heading.MatchString(row)
		if title {
			chapter = strings.TrimLeft(row, "# ")
		}
		if title || newParagraph || everyLine {
			paragraph++
		}
		newParagraph = title
		group, speaker := fmt.Sprintf("Paragraph %d", paragraph), ""
		// Keep the identity of a labelled line across grouping changes.
		// A colon within a word, such as a time of day, isn't a label.
		label := ""
		if name, rest, ok := strings.Cut(row, ":"); ok && !title && name != "" && !strings.ContainsAny(name, ".!?…") && strings.TrimSpace(rest) != "" {
			if first, _ := utf8.DecodeRuneInString(rest); unicode.IsSpace(first) {
				speaker = strings.TrimSpace(name)
				words := strings.TrimSpace(rest)
				label, row = row[:len(row)-len(words)], words
			}
		}
		switch p.Split {
		case "chapter":
			group = chapter
		case "speaker":
			group = cmp.Or(speaker, "Unlabelled")
			label = ""
		}
		add := func(words string) {
			key, _ := digest(speaker, words)
			count[key]++
			id := fmt.Sprintf("reading/%s/%d", key, count[key])
			d := edits[id]
			d.ID = id
			if d.Kind == "" && p.Split == "speaker" && strings.EqualFold(speaker, "Narrator") {
				d.Kind = "narration"
			}
			lines = append(lines, ReadingLine{chapter: chapter, LineDirection: d, Group: group, Speaker: speaker, Source: label + words})
			label = ""
		}
		start, word := 0, 0
		for i, r := range row {
			if !unicode.IsSpace(r) {
				continue
			}
			if i > start && sentenceEnd.MatchString(row[word:i]) && !titleEnd.MatchString(row[word:i]) {
				add(row[start:i])
				start = len(row) - len(strings.TrimLeftFunc(row[i:], unicode.IsSpace))
			}
			word = i + utf8.RuneLen(r)
		}
		add(row[start:])
	}
	return lines
}

func (f *Film) readingLines() ([]ReadingLine, error) {
	lines := f.Production.scriptLines()
	var at int64
	known := true
	for i := range lines {
		line := &lines[i]
		if err := f.prepareLine(line); err != nil {
			return nil, err
		}
		if known {
			start := at
			line.Start = &start
			at += line.Samples + int64(line.Pause)*48
			known = line.Kind == "stage" || line.Accepted
		}
	}
	return lines, nil
}

func (f *Film) prepareLine(line *ReadingLine) error {
	if line.Kind == "stage" {
		return nil
	}
	prod := f.Production
	p := prod.PresenterFor(line.Group)
	if line.Presenter != "" {
		p = prod.presenter(line.Presenter)
	}
	voice := p
	if line.Voice != "" {
		voice = prod.presenter(line.Voice)
	}
	if voice == nil || prod.Speech == "" {
		line.Waits = "Choose a presenter voice and a speech recipe."
		return nil
	}
	line.presenter = cmp.Or(p, voice)
	words := cmp.Or(line.Text, line.Source)
	if how := phrase(", ", line.Pace, line.Expression); how != "" {
		words = "[" + how + "] " + words
	}
	line.speech = f.presenterSpeech(voice, words)
	line.speech.Seed += f.Again[line.ID]
	hash, err := digest(line.speech)
	if err != nil {
		return err
	}
	line.audioKey = "audition/" + hash
	line.AudioKey = line.ID + "/" + hash
	made := f.Made[line.audioKey]
	line.Audio = made.File
	line.Accepted = line.Audio.Valid() && f.Keep[line.AudioKey] == line.Audio.String()
	if !line.Accepted {
		line.Waits = "Audition and accept the line first."
		return nil
	}
	line.Samples = int64(math.Round(made.Seconds * mixRate))
	if line.Kind == "narration" {
		return nil
	}
	if p == nil {
		line.Waits = "Choose an on-camera presenter."
		return nil
	}
	if err := prod.checkPerformance(line.Performance, p.ID, int(line.Samples)); err != nil {
		line.Waits = err.Error()
		return nil
	}
	line.Portrait, _, _, err = f.presenterPicture(p)
	if err != nil {
		line.Waits = err.Error()
		return nil
	}
	if err = f.planTake(p, &line.PresenterPreview, made, line.ID, line.Performance); err != nil {
		return err
	}
	if line.asked != "" {
		line.TakeKey = line.AudioKey + "/" + line.asked
		line.Approved = line.Clip.Valid() && f.Keep[line.TakeKey] == line.Clip.String()
	}
	return nil
}
