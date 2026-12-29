package bookstudio

import (
	"cmp"
	"context"
	"fmt"
	"maps"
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

// A name introducing direct speech can end the preceding paragraph.
// Only the opening quote can inherit it. A local attribution takes priority.
func introduction(part []Paragraph, i int) string {
	if i == 0 || !(strings.HasPrefix(part[i].Text, "“") || strings.HasPrefix(part[i].Text, "\"")) {
		return ""
	}
	if match := saysNext.FindStringSubmatch(part[i-1].Text); match != nil {
		return plainWords(match[1])
	}
	return ""
}

func speakerTag(part []Paragraph, i int, at []int) string {
	if tag := part[i].saidAs(at); tag != "" || at[0] != 0 {
		return tag
	}
	return introduction(part, i)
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
		if match[4] != "" && !strings.HasSuffix(line, ",") && introducesQuote.MatchString(after[len(match[0]):]) {
			return ""
		}
		return plainWords(match[1] + match[2] + match[3] + match[4])
	}
	// An attribution inside a paragraph applies to its continuation too,
	// whether the bridge ends with a comma/semicolon or closes a single
	// attribution clause ("We can do that," the boy said. "But what..."),
	// unless the continuation carries its own pronoun speech tag ("he repeated").
	if trimmed := strings.TrimSpace(before); strings.HasSuffix(trimmed, ",") || strings.HasSuffix(trimmed, ";") || (strings.HasSuffix(trimmed, ".") && !saidByPronoun.MatchString(after)) {
		if n := strings.LastIndexAny(before, "\"”"); n >= 0 {
			bridge := strings.TrimLeft(before[n:], "\"”")
			if match := saidBy.FindStringSubmatch(bridge); match != nil {
				rest := strings.TrimRight(strings.TrimSpace(bridge[len(match[0]):]), ".,;:")
				if !strings.ContainsAny(rest, ".!?\n") {
					return plainWords(match[1] + match[2] + match[3] + match[4])
				}
			}
		}
	}
	return ""
}

// resolveSpeaker looks up a candidate attribution from saidAs in named.
// When a verb-first epithet captured trailing modifiers ("the boy softly"),
// it checks progressively shorter prefixes starting with "the ".
func resolveSpeaker(name string, named map[string]string) string {
	for name != "" && name != "the" {
		if id, ok := named[name]; ok {
			return id
		}
		if !strings.HasPrefix(name, "the ") {
			break
		}
		name = name[:strings.LastIndexByte(name, ' ')]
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
		for _, alias := range c.Aliases {
			key := plainWords(alias)
			add(key, c.ID)
			if trimmed, ok := strings.CutPrefix(key, "the "); ok {
				add(trimmed, c.ID)
			}
		}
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
			details := append([]string{c.Name}, c.Aliases...)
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
	var open []quote
	for i, p := range part {
		for n, at := range p.quotes() {
			name := speakerTag(part, i, at)
			line := p.Text[at[0]:at[1]]
			if name == "" && termStart.MatchString(line) && termPrefix.MatchString(p.Text[:at[0]]) && !strings.ContainsAny(line, "!?") {
				continue // Keep this decision in Unspoken for review below.
			}
			if id := resolveSpeaker(name, named); id != "" && slices.Contains(speakers, id) {
				who[quote{i, n}] = id
			} else {
				open = append(open, quote{i, n})
			}
		}
	}
	tagged := maps.Clone(who)
	var disputed map[quote]bool
	last := func(i int) quote { return quote{i, len(part[i].quotes()) - 1} }
	assign := func(asked []quote, reread bool) error {
		labels, choices := who, speakers
		if reread {
			// Only mark source tags in the prose. Keep every line already judged spoken.
			labels, choices = tagged, speakers[1:]
		}
		// Read the same passage as casting. A later exchange can refer to
		// someone introduced at the start, even after several other speakers.
		var text strings.Builder
		for i, p := range part {
			from := 0
			fmt.Fprintf(&text, "[%d] ", p.Number)
			for n, at := range p.quotes() {
				mark := labels[quote{i, n}]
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
		if reread {
			text.WriteString("\nRead these spoken turns afresh. Check the exchange from both ends. A question and its answer usually have different speakers. The same speaker can continue across paragraphs.\n")
			// Keep the undisputed turns next to the question, distinguishing
			// the script's earlier reading from an attribution in the book.
			neighbor := func(q quote) {
				if who[q] == "" || disputed[q] {
					return
				}
				source := "inferred"
				if tagged[q] != "" {
					source = "explicit"
				}
				p := part[q.in]
				at := p.quotes()[q.n]
				fmt.Fprintf(&text, "Neighbor [%d] %s (%s) %s\n", p.Number, who[q], source, p.Text[at[0]:at[1]])
			}
			for _, q := range asked {
				if q.n == 0 && q.in > 0 {
					neighbor(last(q.in - 1))
				}
				if q == last(q.in) && q.in+1 < len(part) {
					neighbor(quote{q.in + 1, 0})
				}
			}
		}
		if first >= 2 && quoted.FindString(part[first].Text) == part[first].Text {
			prev, recent := last(first-2), last(first-1)
			a, b := who[prev], who[recent]
			if a != "" && b != "" && a != b && !disputed[prev] && !disputed[recent] {
				fmt.Fprintf(&text, "\n%s and %s are taking turns. %s just spoke. The next turn is usually %s's. Check each reply against the preceding one.\n", a, b, b, a)
			}
		}
		answer, err := put(ctx, o, question[talkAnswer]{
			rules:   talkRules,
			about:   "CAST:\n" + cast + "\n\nPARAGRAPHS:\n" + text.String(),
			choices: map[string][]string{"speakers": choices},
			spans:   map[string][2]int{"quotes": {1, len(asked)}, "entries": {len(asked), len(asked)}},
			check: func(a *talkAnswer) error {
				told := map[int]bool{}
				for _, q := range a.Quotes {
					if q.Quote < 1 || q.Quote > len(asked) || !slices.Contains(choices, q.Who) {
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
				return nil
			},
		})
		if err != nil {
			return err
		}
		for _, q := range answer.Quotes {
			who[asked[q.Quote-1]] = q.Who
		}
		return nil
	}
	for asked := range slices.Chunk(open, quotesPerQuestion) {
		if err := assign(asked, false); err != nil {
			return err
		}
	}
	// Check a line beside a named speaker first. One mistaken assignment
	// can make three lines look like one speaker. Replacing both guesses
	// at once moved the mistake one paragraph earlier.
	var pairs [][2]quote
	for i := 1; i < len(part); i++ {
		prev, next := strings.TrimSpace(part[i-1].Text), strings.TrimSpace(part[i].Text)
		if !(strings.HasSuffix(prev, "”") || strings.HasSuffix(prev, "\"")) || !(strings.HasPrefix(next, "“") || strings.HasPrefix(next, "\"")) {
			continue
		}
		a, b := last(i-1), quote{i, 0}
		if who[a] != "" && who[a] == who[b] {
			pairs = append(pairs, [2]quote{a, b})
		}
	}
	var reviewed map[quote]bool
	for _, anchored := range []bool{true, false} {
		disputed = map[quote]bool{}
		for _, pair := range pairs {
			a, b := pair[0], pair[1]
			if (tagged[a] != "" || tagged[b] != "") != anchored || who[a] != who[b] {
				continue
			}
			for _, q := range pair {
				if tagged[q] == "" && !reviewed[q] {
					disputed[q] = true
				}
			}
		}
		var revisit []quote
		for _, q := range open {
			if disputed[q] {
				revisit = append(revisit, q)
			}
		}
		for asked := range slices.Chunk(revisit, quotesPerQuestion) {
			if err := assign(asked, true); err != nil {
				return err
			}
		}
		reviewed = disputed
	}
	for i, p := range part {
		var said []Talk
		prevEnd := 0
		for n, at := range p.quotes() {
			id := who[quote{i, n}]
			text := strings.ReplaceAll(p.Text[at[0]:at[1]], "[*]", "")
			line := strings.Trim(text, "\"“”[]<>* ")
			switch last := len(said) - 1; {
			case id == "":
				s.Unspoken = append(s.Unspoken, UnspokenQuote{p.Number, n + 1, p.Text[at[0]:at[1]]})
			case last >= 0 && said[last].speaker() == id:
				// When the attribution bridge closed a sentence ("No," he said. "You're..."),
				// turn the trailing dialogue comma into a period instead of "No, You're...".
				if bridge := strings.TrimSpace(p.Text[prevEnd:at[0]]); strings.HasSuffix(said[last].Line, ",") && (strings.HasSuffix(bridge, ".") || strings.HasSuffix(bridge, "!") || strings.HasSuffix(bridge, "?")) {
					said[last].Line = strings.TrimSuffix(said[last].Line, ",") + "."
				}
				said[last].Line += " " + line
			case s.character(id) == nil:
				said = append(said, Talk{Voice: id, Line: line})
			default:
				said = append(said, Talk{Who: id, Line: line})
			}
			prevEnd = at[1]
		}
		for n := range said {
			said[n].Line = spokenLine(said[n].Line)
		}
		o.talk[p.Number] = slices.DeleteFunc(said, func(t Talk) bool { return t.Line == "" })
	}
	return nil
}

// sentencesUpTo splits at sentence boundaries. Only speech has a playback budget. When it overflows, prefer a pause.
func sentencesUpTo(most int, text string) []string {
	var found []string
	words := strings.Fields(text)
	for len(words) > 0 {
		to, used, pause := 0, 0, 0
		for to < len(words) {
			cost, width := 1, 1
			if most > 0 {
				cost, width = wordCost(words[to:])
			}
			if most > 0 && used+cost > most && to > 0 {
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
			if most > 0 && used > most/3 && strings.ContainsAny(word[len(word)-1:], ",;:") {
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
func (o *outliner) pieces(each stretch, divideProse bool) []piece {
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
				lines = sentencesUpTo(most, t.Line)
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
		// Sentence boundaries let a requested cut divide prose without a
		// target word count. In automatic layout, keep paragraphs intact.
		texts := []string{p.Text}
		if divideProse {
			texts = sentencesUpTo(0, p.Text)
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

// speechParts recognizes a cast alias in either order, as in "the old
// sailor said" or "said the old sailor softly". Only replace the known
// subject. The whole remainder must still be a speech tag, so a second
// action cannot disappear into a longer description of the speaker.
func (s *Script) speechParts(tag string) []string {
	if parts := speechTag.FindStringSubmatch(tag); parts != nil {
		return parts
	}
	tag = strings.ToLower(tag)
	for i := range s.Characters {
		for _, alias := range s.Characters[i].Aliases {
			if !strings.Contains(alias, " ") {
				continue
			}
			before, after, ok := strings.Cut(tag, strings.ToLower(alias))
			if ok && (before == "" || strings.HasSuffix(before, " ")) {
				if parts := speechTag.FindStringSubmatch(before + "they" + after); parts != nil {
					return parts
				}
			}
		}
	}
	return nil
}

// speechAlone identifies dialogue without a physical action to stage.
// An unquoted paragraph, a notice or a line from off screen needs its
// own treatment. Check each gap so that an action cannot hide in a tag.
func (s *Script) speechAlone(source string, talk []Talk) bool {
	if len(talk) == 0 || slices.ContainsFunc(talk, func(t Talk) bool { return t.Who == "" }) {
		return false
	}
	for paragraph := range strings.SplitSeq(source, "\n\n") {
		if !quoted.MatchString(paragraph) {
			return false
		}
		for _, gap := range quoted.Split(paragraph, -1) {
			if words := strings.Trim(gap, " \t\n,;:.!?—"); words != "" && s.speechParts(words) == nil {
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
	pieces, needs, counts, total := make([][]piece, len(stretches)), make([]float64, len(stretches)), make([]int, len(stretches)), 0
	for i, each := range stretches {
		pieces[i] = o.pieces(each, wanted > 0)
		seconds := 0.0
		for _, p := range pieces[i] {
			needs[i], seconds = needs[i]+p.weight, seconds+p.seconds
		}
		counts[i] = min(max(1, int(math.Ceil(seconds/now.talkSeconds()))), len(pieces[i]))
		total += counts[i]
	}
	if wanted > 0 && total > wanted {
		o.say(fmt.Sprintf("%d shots are asked for, and the talk of the book needs %d", wanted, total))
	}
	for ; total < wanted; total++ {
		neediest, most := -1, 0.0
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
		stretches[i].shots = cut(pieces[i], counts[i], wanted == 0)
	}
}

// cut divides pieces into that many shots with about as much to tell in each, and into more where one would have more talk
// than it has time for, more speakers than H3 takes, lips that move under a voice
// from elsewhere, or a change of clothes.
func cut(pieces []piece, shots int, automatic bool) []share {
	now, n := limitsNow(), len(pieces)
	// reach is where the longest shot ends that begins with a piece.
	reach, before := make([]int, n), make([]float64, n+1)
	for i, first := range pieces {
		before[i+1] = before[i] + first.weight
		var speak []string
		seconds, heard := 0.0, false
		for reach[i] = i; reach[i] < n; reach[i]++ {
			p := pieces[reach[i]]
			// Give unspoken paragraphs their own shots, including after a long exchange.
			proseBreak := automatic && p.Number != first.Number && (first.talk.Line == "" || p.talk.Line == "")
			if seconds += p.seconds; p.talk.Voice != "" {
				if heard {
					seconds += now.SecondsBeforeLine.Value
				}
				heard = true
			} else if p.talk.Who != "" && !slices.Contains(speak, p.talk.Who) {
				speak = append(speak, p.talk.Who)
			}
			if reach[i] > i && (seconds > now.talkSeconds() || proseBreak || len(speak) > now.Voices.count() || heard && len(speak) > 0 || p.worn != first.worn) {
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
		found[n].continuesAfter = n+1 < len(found)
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
