package bookstudio

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
)

// The talk of a film is the book's. Each line is said once, word for word, by the one who says it there, and a place has
// as many shots as its lines need. While a model chose the lines for a number of shots, half of the talk was lost, and a
// son in his grave spoke his father's words.

// Talk is a line of the book, and who says it.
type Talk struct {
	Who   string `json:"who,omitzero"`   // the character who says it on screen
	Voice string `json:"voice,omitzero"` // whose voice is heard, when nobody on screen says it
	Line  string `json:"line"`
}

func (t Talk) speaker() string { return cmp.Or(t.Who, t.Voice) }

// UnspokenQuote records a writer's decision that a quotation was not said
// aloud. Both numbers count from one, with paragraphs numbered book-wide.
type UnspokenQuote struct {
	Paragraph int    `json:"paragraph"`
	Number    int    `json:"number"`
	Text      string `json:"text"`
}

// Keep the numbered questions short enough to follow a single exchange.
const quotesPerQuestion = 8

type talkAnswer struct {
	Quotes []struct {
		Quote int    `json:"quote" in:"quotes"`
		Who   string `json:"who" one:"speakers"`
	} `json:"quotes" in:"entries"`
}

// quotes are where a paragraph has words that are said: its quotations, or all of a notice that has none.
func (p Paragraph) quotes() [][]int {
	if illustration.MatchString(p.Text) {
		return nil
	}
	found := quoted.FindAllStringIndex(p.Text, -1)
	if found == nil && isNotice(p.Text) {
		return [][]int{{0, len(p.Text)}}
	}
	return found
}

// Read explicit attributions on either side. In "Wait!" Ines said,
// "Go!" the comma can also introduce a new line. A name introducing
// the next quotation must not override the preceding speaker.
func (p Paragraph) saidAs(at []int) string {
	before, after := p.Text[:at[0]], p.Text[at[1]:]
	if match := saysNext.FindStringSubmatch(before); match != nil {
		return plainWords(match[1])
	}
	if match := saidBy.FindStringSubmatch(after); match != nil {
		line := strings.TrimRight(p.Text[at[0]:at[1]], "\"” ")
		if match[3] != "" && !strings.HasSuffix(line, ",") && introducesQuote.MatchString(after[len(match[0]):]) {
			return ""
		}
		return plainWords(match[1] + match[2] + match[3])
	}
	// An attribution inside a sentence applies to its second half too.
	if strings.HasSuffix(strings.TrimSpace(before), ",") || strings.HasSuffix(strings.TrimSpace(before), ";") {
		if n := strings.LastIndexAny(before, "\"”"); n >= 0 {
			bridge := strings.TrimLeft(before[n:], "\"”")
			if match := saidBy.FindStringSubmatch(bridge); match != nil && !strings.ContainsAny(bridge[len(match[0]):], ".!?\n") {
				return plainWords(match[1] + match[2] + match[3])
			}
		}
	}
	return ""
}

// speakerNames resolves an attribution the same way in the planner and
// reviewer. A shared name stays undecided, regardless of casting order.
func (s *Script) speakerNames() map[string]string {
	named := map[string]string{}
	add := func(name, id string) {
		key := plainWords(name)
		if key == "" {
			return
		}
		if other, ok := named[key]; ok && other != id {
			id = ""
		}
		named[key] = id
	}
	for i := range s.Characters {
		c := &s.Characters[i]
		first, last := c.shortNames()
		add(c.Name, c.ID)
		add(first, c.ID)
		add(last, c.ID)
	}
	for _, v := range s.Voices {
		if v.Of == "" && !v.Tells {
			add(v.Name, v.ID)
		}
	}
	return named
}

// hear finds out who says each quotation of a part of the book. The book often names them beside it; the model is asked
// about the others.
func (o *outliner) hear(ctx context.Context, part []Paragraph) error {
	s := o.script
	var list []string
	speakers, named := []string{""}, s.speakerNames()
	for _, v := range s.Voices {
		if c := s.character(v.Of); c != nil {
			speakers = append(speakers, c.ID)
			// The book can refer to the same person by relationship
			// ("his father") and age ("the old man").
			age, _, _ := strings.Cut(v.Profile, ",")
			details := []string{c.Name}
			for _, detail := range []string{c.Description, age} {
				if detail != "" && !slices.Contains(details, detail) {
					details = append(details, detail)
				}
			}
			list = append(list, fmt.Sprintf("- %s: %s", c.ID, strings.Join(details, ", ")))
		} else if !v.Tells {
			speakers = append(speakers, v.ID)
			list = append(list, fmt.Sprintf("- %s: %s, who is not seen: %s", v.ID, v.Name, v.Profile))
		}
	}
	slices.Sort(list)
	cast := strings.Join(list, "\n")
	type quote struct{ in, n int } // a paragraph of the part, and a quotation of it
	who := map[quote]string{}
	firstNamed := len(part)
	var open []quote
	for i, p := range part {
		for n, at := range p.quotes() {
			name := p.saidAs(at)
			line := p.Text[at[0]:at[1]]
			if name == "" && termStart.MatchString(line) && termPrefix.MatchString(p.Text[:at[0]]) && !strings.ContainsAny(line, "!?") {
				continue // Keep this decision in Unspoken for review below.
			}
			if id := named[name]; id != "" && slices.Contains(speakers, id) {
				firstNamed = min(firstNamed, i)
				who[quote{i, n}] = id
			} else {
				open = append(open, quote{i, n})
			}
		}
	}
	for asked := range slices.Chunk(open, quotesPerQuestion) {
		// Whoever takes turns with somebody is told by the lines around theirs.
		var text strings.Builder
		start := max(0, asked[0].in-6)
		// A long exchange can outlast the context window. Keep the
		// paragraph introducing it, even after many short replies.
		for start > 0 && part[start].Text != "" && quoted.FindString(part[start].Text) == part[start].Text {
			start--
		}
		end := min(len(part), asked[len(asked)-1].in+2)
		// At the opening there may be no known speaker yet. Include
		// the next exchange for context without asking for more labels.
		if asked[0] == open[0] && firstNamed >= end && len(open) > len(asked) {
			end = min(len(part), open[min(len(open), 2*quotesPerQuestion)-1].in+2)
		}
		for i := start; i < end; i++ {
			p, from := part[i], 0
			fmt.Fprintf(&text, "[%d] ", p.Number)
			for n, at := range p.quotes() {
				mark := who[quote{i, n}]
				if number := slices.Index(asked, quote{i, n}); number >= 0 {
					mark = fmt.Sprint(number + 1)
				}
				if text.WriteString(p.Text[from:at[0]]); mark != "" {
					text.WriteString("(" + mark + ") ")
				}
				from = at[0]
			}
			text.WriteString(p.Text[from:] + "\n")
		}
		// Short interruptions within a turn can look like a single line.
		// Repeat the numbered requests separately from the surrounding prose.
		text.WriteString("\nQUOTATIONS TO ASSIGN:\n")
		for i, q := range asked {
			p := part[q.in]
			at := p.quotes()[q.n]
			fmt.Fprintf(&text, "(%d) in paragraph [%d] %s\n", i+1, p.Number, p.Text[at[0]:at[1]])
		}
		// Remind the reader how a continuing exchange was divided. Cast
		// changes and explicit speaker attributions still take precedence.
		first := asked[0].in
		if first >= 2 && quoted.FindString(part[first].Text) == part[first].Text {
			a, b := who[quote{first - 2, 0}], who[quote{first - 1, 0}]
			if a != "" && b != "" && a != b {
				fmt.Fprintf(&text, "\n%s and %s are taking turns. %s just spoke. The next turn is usually %s's. Check each reply against the preceding one.\n", a, b, b, a)
			}
		}
		_, err := put(ctx, o, question[talkAnswer]{
			rules:   talkRules,
			about:   "CAST:\n" + cast + "\n\nPARAGRAPHS:\n" + text.String(),
			choices: map[string][]string{"speakers": speakers},
			spans:   map[string][2]int{"quotes": {1, len(asked)}, "entries": {len(asked), len(asked)}},
			check: func(a *talkAnswer) error {
				told := map[int]bool{}
				for _, q := range a.Quotes {
					if q.Quote < 1 || q.Quote > len(asked) || !slices.Contains(speakers, q.Who) {
						return fmt.Errorf("the quotations are 1 to %d, and %q is said to say %d", len(asked), q.Who, q.Quote)
					}
					if told[q.Quote] {
						return fmt.Errorf("quotation %d has two entries", q.Quote)
					}
					told[q.Quote] = true
				}
				for n := range asked {
					if !told[n+1] {
						return fmt.Errorf("quotation %d has no entry", n+1)
					}
				}
				for _, q := range a.Quotes {
					who[asked[q.Quote-1]] = q.Who
				}
				return nil
			},
		})
		if err != nil {
			return err
		}
	}
	for i, p := range part {
		var said []Talk
		for n, at := range p.quotes() {
			id := who[quote{i, n}]
			text := strings.ReplaceAll(p.Text[at[0]:at[1]], "[*]", "")
			line := strings.Trim(text, "\"“”[]<>* ")
			switch last := len(said) - 1; {
			case id == "":
				s.Unspoken = append(s.Unspoken, UnspokenQuote{p.Number, n + 1, p.Text[at[0]:at[1]]})
			case last >= 0 && said[last].speaker() == id:
				said[last].Line += " " + line
			case s.character(id) == nil:
				said = append(said, Talk{Voice: id, Line: line})
			default:
				said = append(said, Talk{Who: id, Line: line})
			}
		}
		for n := range said {
			said[n].Line = spokenLine(said[n].Line)
		}
		o.talk[p.Number] = slices.DeleteFunc(said, func(t Talk) bool { return t.Line == "" })
	}
	return nil
}

// sentencesUpTo cuts a text into its sentences, and one of more words than that after a comma.
func sentencesUpTo(most int, text string, speech bool) []string {
	var found []string
	words := strings.Fields(text)
	for len(words) > 0 {
		to, used, pause := 0, 0, 0
		for to < len(words) {
			cost, width := 1, 1
			if speech {
				cost, width = wordCost(words[to:])
			}
			if used+cost > most && to > 0 {
				if pause > 0 {
					to = pause
				}
				break
			}
			to, used = to+width, used+cost
			word := words[to-1]
			if sentenceEnd.MatchString(word) && !titleEnd.MatchString(word) {
				break
			}
			if used > most/3 && strings.ContainsAny(word[len(word)-1:], ",;:") {
				pause = to
			}
		}
		found, words = append(found, strings.Join(words[:to], " ")), words[to:]
	}
	return found
}

// piece is the least that a shot can tell of the book: a paragraph, or a sentence of a long one or of a long speech.
type piece struct {
	Paragraph
	talk    Talk    // without a line where nobody says anything
	seconds float64 // how long the line takes
	weight  float64 // how much film the piece needs, in words of prose
	worn    string  // what everybody has on
	joined  bool    // whether it belongs with the one before it: the same speech, or a question and its answer
}

// pieces are what the shots of a stretch are made of.
func (o *outliner) pieces(each stretch) []piece {
	now := limitsNow()
	var all []piece
	asked := false
	for _, p := range each.paragraphs {
		var worn strings.Builder
		for _, who := range each.people {
			worn.WriteString(o.wears(who, max(each.ahead, p.Number)) + "\n")
		}
		first, told := len(all), float64(len(strings.Fields(p.Text)))
		for i, t := range o.talk[p.Number] {
			perSecond := o.script.speakingRate(t.Voice)
			lines := []string{t.Line}
			if most := int(now.talkSeconds() * perSecond); spokenWords(strings.Fields(t.Line)) > most {
				lines = sentencesUpTo(most, t.Line, true)
			}
			for n, line := range lines {
				fields := strings.Fields(line)
				words := float64(spokenWords(fields))
				all = append(all, piece{Paragraph: p, talk: Talk{t.Who, t.Voice, line}, seconds: words / perSecond, weight: words * now.WordsPerSpokenWord.Value, worn: worn.String(), joined: i > 0 || n > 0 || asked})
				told -= float64(len(fields))
			}
			asked = strings.HasSuffix(t.Line, "?")
		}
		if len(all) > first {
			all[first].weight += max(0, told)
			continue
		}
		texts := []string{p.Text}
		if told > now.WordsPerShot.Value {
			texts = sentencesUpTo(now.WordsPerShot.count(), p.Text, false)
		}
		for n, text := range texts {
			all = append(all, piece{Paragraph: Paragraph{p.Number, text}, weight: float64(len(strings.Fields(text))), worn: worn.String(), joined: n > 0})
		}
		asked = false
	}
	return all
}

// share is what one shot tells of the book: its paragraphs, and the lines that are said in it.
type share struct {
	paragraphs []Paragraph
	talk       []Talk
}

// speechAlone identifies dialogue without a physical action to stage.
// An unquoted paragraph, a notice or a line from off screen needs its
// own treatment. Check each gap so that an action cannot hide in a tag.
func speechAlone(source string, talk []Talk) bool {
	if len(talk) == 0 || slices.ContainsFunc(talk, func(t Talk) bool { return t.Who == "" }) {
		return false
	}
	for paragraph := range strings.SplitSeq(source, "\n\n") {
		if !quoted.MatchString(paragraph) {
			return false
		}
		for _, gap := range quoted.Split(paragraph, -1) {
			if words := strings.Trim(gap, " \t\n,;:.!?—"); words != "" && !speechTag.MatchString(words) {
				return false
			}
		}
	}
	return true
}

// last is the number of the last paragraph a shot tells.
func (s share) last() int { return s.paragraphs[len(s.paragraphs)-1].Number }

// shotsFor cuts each stretch into its shots: as many as its talk and its prose need, or about as many as a person asks
// for in all, where the book has the most to tell in each. Its talk is never cut short for that.
func (o *outliner) shotsFor(stretches []stretch, wanted int) {
	now := limitsNow()
	least := now.WordsPerShot.Value
	if wanted > 0 {
		least = 0
	}
	pieces, needs, counts, total := make([][]piece, len(stretches)), make([]float64, len(stretches)), make([]int, len(stretches)), 0
	for i, each := range stretches {
		pieces[i] = o.pieces(each)
		seconds := 0.0
		for _, p := range pieces[i] {
			needs[i], seconds = needs[i]+p.weight, seconds+p.seconds
		}
		counts[i] = min(max(1, int(math.Ceil(seconds/(now.talkSeconds()*now.WordsAskedFor.Value)))), len(pieces[i]))
		total += counts[i]
	}
	if wanted > 0 && total > wanted {
		o.say(fmt.Sprintf("%d shots are asked for, and the talk of the book needs %d", wanted, total))
	}
	for ; wanted == 0 || total < wanted; total++ {
		neediest, most := -1, least
		for i := range stretches {
			if words := needs[i] / float64(counts[i]); words > most && counts[i] < len(pieces[i]) {
				neediest, most = i, words
			}
		}
		if neediest < 0 {
			break
		}
		counts[neediest]++
	}
	for i := range stretches {
		stretches[i].shots = cut(pieces[i], counts[i])
	}
}

// cut divides pieces into that many shots with about as much to tell in each, and into more where one would have more talk
// than it has time for, more speakers than H3 takes, lips that move under a voice from elsewhere, or a change of clothes.
func cut(pieces []piece, shots int) []share {
	now, n := limitsNow(), len(pieces)
	// reach is where the longest shot ends that begins with a piece.
	reach, before := make([]int, n), make([]float64, n+1)
	for i, first := range pieces {
		before[i+1] = before[i] + first.weight
		var speak []string
		seconds, heard := 0.0, false
		for reach[i] = i; reach[i] < n; reach[i]++ {
			p := pieces[reach[i]]
			if seconds += p.seconds; p.talk.Voice != "" {
				if heard {
					seconds += now.SecondsBeforeLine.Value
				}
				heard = true
			} else if p.talk.Who != "" && !slices.Contains(speak, p.talk.Who) {
				speak = append(speak, p.talk.Who)
			}
			if reach[i] > i && (seconds > now.talkSeconds() || len(speak) > now.Voices.count() || heard && len(speak) > 0 || p.worn != first.worn) {
				break
			}
		}
	}
	fewest := 0
	for at := 0; at < n; at = reach[at] {
		fewest++
	}
	shots = max(shots, fewest)
	// least[k][j] is what the first j pieces cost as k shots, and from[k][j] where the last of these begins.
	least, from := make([][]float64, shots+1), make([][]int, shots+1)
	for k := range least {
		least[k], from[k] = slices.Repeat([]float64{math.Inf(1)}, n+1), make([]int, n+1)
	}
	least[0][0] = 0
	for k := 1; k <= shots; k++ {
		for j := k; j <= n; j++ {
			for i := j - 1; i >= k-1 && reach[i] >= j; i-- {
				tells := before[j] - before[i]
				cost := least[k-1][i] + tells*tells
				if pieces[i].joined {
					cost += now.PriceOfACut.Value * now.PriceOfACut.Value
				}
				if cost < least[k][j] {
					least[k][j], from[k][j] = cost, i
				}
			}
		}
	}
	found := make([]share, shots)
	for k, to := shots, n; k > 0; k-- {
		at := from[k][to]
		found[k-1], to = shareOf(pieces[at:to]), at
	}
	return found
}

// shareOf puts the pieces of one shot together again.
func shareOf(pieces []piece) share {
	var whole share
	for i, p := range pieces {
		same := i > 0 && pieces[i-1].Number == p.Number
		if last := len(whole.paragraphs) - 1; !same {
			whole.paragraphs = append(whole.paragraphs, p.Paragraph)
		} else if p.talk.Line == "" {
			whole.paragraphs[last].Text += " " + p.Text
		}
		if last := len(whole.talk) - 1; same && last >= 0 && whole.talk[last].speaker() == p.talk.speaker() {
			whole.talk[last].Line += " " + p.talk.Line
		} else if p.talk.Line != "" {
			whole.talk = append(whole.talk, p.talk)
		}
	}
	return whole
}

// scenes divides a stretch into pieces of a few shots each, which one question can ask about.
func (each stretch) scenes() []stretch {
	most, shots := limitsNow().ShotsPerScene.count(), len(each.shots)
	found := make([]stretch, (shots+most-1)/most)
	for n := range found {
		found[n] = each
		found[n].shots, found[n].goesOn = each.shots[n*shots/len(found):(n+1)*shots/len(found)], n > 0
	}
	return found
}

// told are lines as a question has them, each with who says it.
func (s *Script) told(talk []Talk) []string {
	var lines []string
	for _, t := range talk {
		if t.Voice != "" {
			lines = append(lines, fmt.Sprintf("- %s, who is heard and not seen: %s", t.Voice, t.Line))
		} else {
			lines = append(lines, fmt.Sprintf("- %s: %s", t.Who, t.Line))
		}
	}
	return lines
}

// speak puts the lines of a shot into the beats that were written for it: each once, in their order, by the one who says
// it in the book. What somebody else does in the beat of a line is a beat of its own.
func (shot *Shot) speak(written []Beat) []Beat {
	var beats []Beat
	next := 0
	say := func(beat Beat) {
		line := shot.Talk[next]
		beat.Who, beat.Voice, beat.Line = line.Who, line.Voice, line.Line
		beats, next = append(beats, beat), next+1
	}
	for _, beat := range written {
		at := next + slices.IndexFunc(shot.Talk[next:], func(t Talk) bool { return plainWords(t.Line) == plainWords(beat.Line) })
		silent := Beat{Who: beat.Who, Does: beat.Does, Feels: beat.Feels}
		if at < next {
			if beat.Does != "" {
				beats = append(beats, silent)
			}
			continue
		}
		for next < at {
			say(Beat{})
		}
		if beat.Who != shot.Talk[at].Who {
			if beat.Who != "" && beat.Does != "" {
				beats = append(beats, silent)
			}
			beat = Beat{Tone: beat.Tone}
		}
		say(beat)
	}
	for next < len(shot.Talk) {
		say(Beat{})
	}
	return beats
}
