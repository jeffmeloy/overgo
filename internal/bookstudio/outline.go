package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/bookstudio/director"
)

// A raw scene has the book's whole paragraphs and turns in reading order.
// There is no clip length, shot count or prose budget at this stage.
type rawScene struct {
	Chapter    int            `json:"chapter"`
	Place      string         `json:"place"`
	People     []string       `json:"people,omitzero"`
	Ahead      int            `json:"ahead,omitzero"`
	Paragraphs []rawParagraph `json:"paragraphs"`
}

type rawParagraph struct {
	Number  int      `json:"number"`
	Source  string   `json:"source"`
	Talk    []Talk   `json:"talk,omitzero"`
	Points  []string `json:"points,omitzero"`
	Changes []Cast   `json:"changes,omitzero"`
}

// stretch is the paragraphs that play in one place.
type stretch struct {
	chapter        int
	place          string
	people         []string // who is there in person
	paragraphs     []Paragraph
	ahead          int     // the last paragraph of the part it opens, when it is told ahead of what follows
	shots          []share // what each of its shots tells
	goesOn         bool    // whether it goes on where the scene before it stops
	continuesAfter bool    // whether the next batch of the same scene continues from this one's last shot
	follows        bool    // whether it plays right after the scene before it, also in another place
}

// carry is somebody whom another one has in their arms, or an animal that goes out of a place with them.
type carry struct {
	who, by string
	with    bool // beside them, in nobody's arms
}

// comes is what the plan of the next place is told of a carry.
func (c carry) comes() string {
	if c.with {
		return c.who + " comes with " + c.by
	}
	return c.who + " comes carried by " + c.by
}

// change is a character putting on another outfit.
type change struct {
	paragraph int
	outfit    string
}

// outliner turns a book into a script whose shots are planned and not written yet.
type outliner struct {
	ask     Ask
	say     func(string)
	script  *Script
	changes map[string][]change // by character, in the order of the book
	talk    map[int][]Talk      // the lines that are said in each paragraph
	carried []carry             // whom somebody holds or has with them at the end of the scene before
	anew    map[string]bool     // the scenes that do not play right after the one before them
}

// outlineBook records the source decisions before asking about individual shots.
func outlineBook(ctx context.Context, book Book, initial Script, ask Ask, say func(string)) (*Script, error) {
	o := outliner{ask: ask, say: say, changes: map[string][]change{}, talk: map[int][]Talk{}, script: &Script{Title: initial.Title, Look: initial.Look, Notes: initial.Notes}}
	var stretches []stretch
	points := map[int][]string{}
	for i, chapter := range book.Chapters {
		o.script.Chapters = append(o.script.Chapters, chapter.Title)
		for _, part := range chapter.parts(limitsNow().WordsReadAtOnce.count()) {
			where := fmt.Sprintf("%s, paragraphs %d to %d", chapter.Title, part[0].Number, part[len(part)-1].Number)
			say(where + ": people")
			if err := o.cast(ctx, part); err != nil {
				return nil, fmt.Errorf("the people of %s: %w", where, err)
			}
			say(where + ": who says what")
			if err := o.hear(ctx, part); err != nil {
				return nil, fmt.Errorf("the talk of %s: %w", where, err)
			}
			say(where + ": clothes")
			if err := o.dress(ctx, part); err != nil {
				return nil, fmt.Errorf("the clothes in %s: %w", where, err)
			}
			say(where + ": places")
			found, err := o.places(ctx, i+1, part)
			if err != nil {
				return nil, fmt.Errorf("the places of %s: %w", where, err)
			}
			stretches = append(stretches, found...)
			say(where + ": what the film has to tell")
			if err := o.points(ctx, part, points); err != nil {
				return nil, fmt.Errorf("the points of %s: %w", where, err)
			}
		}
	}
	if o.script.teller() == nil {
		return nil, errors.New("nobody tells the story")
	}
	changes := map[int][]Cast{}
	for _, c := range o.script.Characters {
		for _, ch := range o.changes[c.ID] {
			changes[ch.paragraph] = append(changes[ch.paragraph], Cast{Who: c.ID, Outfit: ch.outfit})
		}
	}
	for _, each := range stretches {
		scene := rawScene{Chapter: each.chapter, Place: each.place, People: each.people, Ahead: each.ahead}
		for _, p := range each.paragraphs {
			scene.Paragraphs = append(scene.Paragraphs, rawParagraph{p.Number, p.Text, o.talk[p.Number], points[p.Number], changes[p.Number]})
		}
		o.script.Raw = append(o.script.Raw, scene)
	}
	return o.script, nil
}

// layout plans shots from the saved script without casting or assigning lines again.
func (s *Script) layout(ctx context.Context, shots int, ask Ask, say func(string)) error {
	o := outliner{ask: ask, say: say, script: s, changes: map[string][]change{}, talk: map[int][]Talk{}, anew: map[string]bool{}}
	points := map[int][]string{}
	var stretches []stretch
	number := 0
	for _, scene := range s.Raw {
		if len(scene.Paragraphs) == 0 || s.place(scene.Place) == nil {
			return fmt.Errorf("incomplete raw scene at %q", scene.Place)
		}
		each := stretch{chapter: scene.Chapter, place: scene.Place, people: slices.Clone(scene.People), ahead: scene.Ahead}
		for _, p := range scene.Paragraphs {
			// A title page may precede the first chapter.
			if number == 0 {
				number = p.Number - 1
			}
			number++
			if p.Number != number || strings.TrimSpace(p.Source) == "" {
				return fmt.Errorf("missing source for paragraph %d", number)
			}
			each.paragraphs = append(each.paragraphs, Paragraph{p.Number, p.Source})
			o.talk[p.Number], points[p.Number] = p.Talk, p.Points
			for _, c := range p.Changes {
				o.changes[c.Who] = append(o.changes[c.Who], change{p.Number, c.Outfit})
			}
		}
		parts, err := o.layoutPlaces(ctx, each)
		if err != nil {
			return err
		}
		stretches = append(stretches, parts...)
	}
	o.shotsFor(stretches, shots)
	for i, whole := range stretches {
		for _, each := range whole.scenes() {
			// What is told ahead does not go on in the scene after it, which plays earlier.
			if each.follows = each.goesOn || i > 0 && stretches[i-1].ahead == whole.ahead; each.follows {
				each.people = o.held(each)
			}
			scene, err := o.divide(ctx, each, points)
			if err != nil {
				return err
			}
			o.script.Scenes = append(o.script.Scenes, *scene)
			o.anew[scene.ID] = !each.follows
			if err := o.stage(ctx, &o.script.Scenes[len(o.script.Scenes)-1], each); err != nil {
				return err
			}
			if each.goesOn {
				o.script.rejoin()
			}
		}
	}
	return nil
}

// The raw place list can only name whole paragraphs. Let the same
// planner distinguish a dream from waking or a room from the outdoors
// inside an unspoken paragraph. It can keep the setting unchanged.
func (o *outliner) layoutPlaces(ctx context.Context, each stretch) ([]stretch, error) {
	var result []stretch
	start := 0
	for i, p := range each.paragraphs {
		if len(o.talk[p.Number]) != 0 || !goesOut.MatchString(p.Text) && !wakes.MatchString(p.Text) {
			continue
		}
		var parts []Paragraph
		sentences := sentencesUpTo(0, p.Text)
		from := 0
		for j := 1; j <= len(sentences); j++ {
			if j == len(sentences) || goesOut.MatchString(sentences[j]) || wakes.MatchString(sentences[j]) {
				parts = append(parts, Paragraph{len(parts) + 1, strings.Join(sentences[from:j], " ")})
				from = j
			}
		}
		if len(parts) < 2 {
			continue
		}
		// Local section numbers must never pick up another paragraph's
		// dialogue or costume changes. Restore the book number for staging.
		script := *o.script
		script.Places = slices.Clip(script.Places)
		local := outliner{script: &script, ask: o.ask, say: o.say}
		found, err := local.places(ctx, each.chapter, parts)
		if err != nil {
			return nil, fmt.Errorf("places within paragraph %d: %w", p.Number, err)
		}
		if len(found) == 1 {
			continue
		}
		o.script.Places = script.Places
		if start < i {
			before := each
			before.paragraphs = each.paragraphs[start:i]
			result = append(result, before)
		}
		for _, place := range found {
			var text []string
			for _, part := range place.paragraphs {
				text = append(text, part.Text)
			}
			place.ahead = each.ahead
			place.paragraphs = []Paragraph{{p.Number, strings.Join(text, " ")}}
			result = append(result, place)
		}
		start = i + 1
	}
	if start < len(each.paragraphs) {
		each.paragraphs = each.paragraphs[start:]
		result = append(result, each)
	}
	return result, nil
}

// rejoin puts the last scene back into the one before it, which it goes on from: a place is planned in pieces to keep each
// question short, and a take goes on over them.
func (s *Script) rejoin() {
	n := len(s.Scenes) - 1
	whole, piece := &s.Scenes[n-1], s.Scenes[n].Shots
	for _, shot := range piece {
		shot.ID = whole.shotID()
		whole.Shots = append(whole.Shots, shot)
	}
	s.Scenes = s.Scenes[:n]
}

// shotID names the next shot of a scene.
func (sc *Scene) shotID() string { return fmt.Sprintf("%s-sh%02d", sc.ID, len(sc.Shots)+1) }

func put[T any](ctx context.Context, o *outliner, q question[T]) (T, error) {
	q.about, q.say = o.script.notes()+q.about, o.say
	return q.put(ctx, o.ask)
}

// notes are the director's, as a question begins with them.
func (s *Script) notes() string {
	if s.Notes == "" {
		return ""
	}
	return "THE DIRECTOR'S NOTES, WHICH COME BEFORE ANY RULE:\n" + s.Notes + "\n\n"
}

// teller is the voice that tells the story.
func (s *Script) teller() *Voice { return find(s.Voices, func(v *Voice) bool { return v.Tells }) }

// free is an ID for a name that nothing in the script has yet.
func (s *Script) free(name string) string {
	id := cmp.Or(slug(name), "unnamed")
	for n, base := 2, id; s.character(id) != nil || s.voice(id) != nil || s.place(id) != nil || s.prop(id) != nil; n++ {
		id = fmt.Sprintf("%s-%d", base, n)
	}
	return id
}

type person struct {
	Name        string   `json:"name" max:"60"`
	Aliases     []string `json:"aliases" max:"4" each:"40"`
	Description string   `json:"description" max:"200"`
	Seen        bool     `json:"seen"`
	Speaks      bool     `json:"speaks"`
	Animal      bool     `json:"animal"`
	Tells       bool     `json:"tells"`
	Look        string   `json:"look" max:"1000"`
	Voice       string   `json:"voice" max:"240"`
	Tone        string   `json:"tone" max:"120"`
	Sample      string   `json:"sample" max:"400"`
}

type peopleAnswer struct {
	Title  string   `json:"title" max:"80"`
	People []person `json:"people" max:"12"`
}

// Quoted speech and a character's unquoted thoughts can both use "I"
// inside third-person prose. "I thought" itself is first-person evidence.
func namedInThirdPerson(part []Paragraph, p person) bool {
	mentioned := false
	for _, para := range part {
		text := quoted.ReplaceAllString(para.Text, " ")
		if firstPerson.MatchString(text) && !innerThought.MatchString(text) {
			return false
		}
		mentioned = mentioned || named(text, p.Name) || slices.ContainsFunc(p.Aliases, func(alias string) bool {
			return alias != "" && nameAt(text, onlyWords(alias)) >= 0
		})
	}
	return mentioned
}

// cast adds the people of a part of the book who are new in it.
func (o *outliner) cast(ctx context.Context, part []Paragraph) error {
	s, teller := o.script, o.script.teller()
	var known strings.Builder
	for _, c := range s.Characters {
		fmt.Fprintf(&known, "- %s: %s\n", c.Name, c.Description)
	}
	for _, v := range s.Voices {
		if v.Of == "" {
			fmt.Fprintf(&known, "- %s, who is not seen: %s\n", v.Name, v.Profile)
		}
	}
	if teller != nil {
		fmt.Fprintf(&known, "%s tells the story.\n", teller.Name)
	}
	listed := func(p person) bool { return s.character(slug(p.Name)) != nil || s.voice(slug(p.Name)) != nil }
	// Count each speech tag once per paragraph, even across a split line.
	tags := map[string]int{}
	for i, para := range part {
		seen := map[string]bool{}
		for _, at := range para.quotes() {
			if tag := speakerTag(part, i, at); tag != "" && !seen[tag] {
				tags[tag]++
				seen[tag] = true
			}
		}
	}
	asked := false
	answer, err := put(ctx, o, question[peopleAnswer]{
		rules: peopleRules,
		about: "KNOWN:\n" + known.String() + "\nPARAGRAPHS:\n" + numbered(part) +
			"\n\nUse the names in the book. Include whoever tells the story unless already known. Give each visible person a complete look with clothing and every speaker a voice, tone and sample.",
		check: func(a *peopleAnswer) error {
			// A cast entry can append an invented full name in parentheses.
			// Prefer the name in the text, preserving an actual alias.
			appears := func(name string) bool {
				words := onlyWords(name)
				return words != "" && slices.ContainsFunc(part, func(p Paragraph) bool { return nameAt(p.Text, words) >= 0 })
			}
			for i := range a.People {
				name := a.People[i].Name
				base := bracketed.ReplaceAllString(name, "")
				if base != name && appears(base) && !appears(name[len(base):]) {
					a.People[i].Name = base
				}
			}
			a.People = slices.DeleteFunc(a.People, listed)
			tell := 0
			var required, looks []error
			for i := range a.People {
				p := &a.People[i]
				// Repeating the short role field as the portrait carried
				// unfinished clothing details into every shot of the actor.
				if p.Seen && p.Look != "" && p.Look == p.Description {
					required = append(required, fmt.Errorf("%s has the same description and look. Give their role in description and a complete portrait ending in whole words in look", p.Name))
				}
				p.Look = director.Steady(p.Look)
				p.Speaks = p.Speaks || tags[plainWords(p.Name)] > 0 || slices.ContainsFunc(p.Aliases, func(alias string) bool {
					return tags[plainWords(alias)] > 0
				})
				if slug(p.Name) == "" {
					required = append(required, errors.New("a person has no name"))
				}
				if p.Seen && p.Look == "" {
					required = append(required, fmt.Errorf("%s is seen. Fill in look with their physical features and clothing. Design any unstated details for their role and period", p.Name))
				}
				if (p.Speaks || p.Tells || !p.Seen) && (p.Voice == "" || p.Sample == "") {
					required = append(required, fmt.Errorf("%s speaks, tells the story or is not seen: give them a voice and a sample", p.Name))
				}
				if p.Tells {
					// Dialogue alone cannot establish first-person narration.
					if teller == nil && p.Seen && namedInThirdPerson(part, *p) {
						required = append(required, fmt.Errorf("%s speaks inside the story. The prose has no first-person narrator. Keep the cast and add a separate unseen narrator with voice, tone and sample", p.Name))
					}
					tell++
				}
				for _, f := range s.reviewLook(p.Name, p.Look) {
					looks = append(looks, errors.New(f.String()))
				}
			}
			if teller == nil && tell != 1 {
				required = append(required, fmt.Errorf("%d people tell the story. Set tells=true on exactly one entry. For first-person prose use its speaker. For third-person prose include a separate narrator with seen=false, voice, tone and sample", tell))
			}
			if len(required) > 0 {
				return errors.Join(required...)
			}
			// Ask for a missing role just as for a missing proper name. A role
			// can be shared, so do not force an answer on every retry.
			if !asked {
				claimed := s.speakerNames()
				for _, p := range a.People {
					claimed[plainWords(p.Name)] = p.Name
					for _, alias := range p.Aliases {
						claimed[plainWords(alias)] = p.Name
					}
				}
				var unclaimed []string
				for tag, n := range tags {
					if n >= limitsNow().NamedOften.count() && strings.HasPrefix(tag, "the ") && resolveSpeaker(tag, claimed) == "" {
						unclaimed = append(unclaimed, tag)
					}
				}
				if len(unclaimed) > 0 {
					slices.Sort(unclaimed)
					looks = append(looks, fmt.Errorf("the dialogue repeatedly names %s: put each role in the matching character's aliases if unambiguous", strings.Join(unclaimed, ", ")))
				}
			}
			var names strings.Builder
			names.WriteString(known.String())
			for _, p := range a.People {
				names.WriteString(p.Name + "\n")
			}
			if often := namedOften(part, names.String()); len(often) > 0 && !asked {
				looks = append(looks, fmt.Errorf("the paragraphs often name %s: whoever of them is a person or an animal, and is there, has an entry", strings.Join(often, ", ")))
			}
			asked = true
			if len(looks) > 0 {
				return better{errors.Join(looks...)}
			}
			return nil
		},
	})
	if err != nil {
		return err
	}
	s.Title = cmp.Or(s.Title, answer.Title)
	for _, p := range answer.People {
		if listed(p) {
			continue
		}
		id := s.free(p.Name)
		voice := Voice{ID: id, Name: p.Name, Profile: described(p.Voice), Tone: p.Tone, Sample: p.Sample, Tells: p.Tells && teller == nil}
		if p.Seen {
			voice.Of = id
			if at := castFields.FindStringIndex(p.Description); at != nil {
				p.Description = strings.TrimSpace(p.Description[:at[0]])
			}
			s.Characters = append(s.Characters, Character{ID: id, Name: p.Name, Aliases: p.Aliases, Description: p.Description, Look: p.Look, Animal: p.Animal})
		}
		if p.Speaks || p.Tells || !p.Seen {
			s.Voices = append(s.Voices, voice)
		}
	}
	return nil
}

type outfitAnswer struct {
	Outfits []worn `json:"outfits" max:"4"`
}

// worn is what one person puts on, from a paragraph on.
type worn struct {
	Name      string   `json:"name" max:"40"`
	Paragraph int      `json:"paragraph" in:"paragraphs"`
	Garments  []string `json:"garments" max:"12" each:"60"`
	PutOn     []string `json:"put_on" max:"12" each:"60"`
	Look      string   `json:"look" max:"600"`
}

// dress records when the characters of a part change clothes. It asks about each by themselves: asked about all at once,
// a small model gives one person's coat to another.
func (o *outliner) dress(ctx context.Context, part []Paragraph) error {
	s := o.script
	for i := range s.Characters {
		c := &s.Characters[i]
		teller := s.teller()
		tells := teller != nil && teller.Of == c.ID
		mentioned := slices.ContainsFunc(part, func(p Paragraph) bool {
			return clothes.MatchString(p.Text) && (tells || named(p.Text, c.Name))
		})
		if c.Animal || !mentioned {
			continue
		}
		wore := ""
		if n := len(o.changes[c.ID]); n > 0 {
			wore = o.changes[c.ID][n-1].outfit
		}
		answer, err := put(ctx, o, question[outfitAnswer]{
			rules: outfitRules,
			about: fmt.Sprintf("THE PERSON: %s: %s\nBEFORE THESE PARAGRAPHS THEY WORE: %s\n\nPARAGRAPHS:\n%s", c.Name, c.Description, cmp.Or(wore, "not known"), numbered(part)),
			spans: map[string][2]int{"paragraphs": {part[0].Number, part[len(part)-1].Number}},
			check: func(a *outfitAnswer) error {
				// An entry without garments tells of no clothes. A book that has none for a guest had the model name his face,
				// six times, and the outline of the whole story stopped there.
				a.Outfits = slices.DeleteFunc(a.Outfits, func(each worn) bool { return len(each.Garments) == 0 })
				var looks []error
				for i := range a.Outfits {
					each := &a.Outfits[i]
					each.Look = director.Steady(each.Look)
					if each.Paragraph < part[0].Number || each.Paragraph > part[len(part)-1].Number || i > 0 && each.Paragraph <= a.Outfits[i-1].Paragraph {
						return fmt.Errorf("%q starts at paragraph %d: outfits are in the order of the paragraphs, %d to %d", each.Name, each.Paragraph, part[0].Number, part[len(part)-1].Number)
					}
					if slug(each.Name) == "" || each.Look == "" {
						return fmt.Errorf("the outfit at paragraph %d needs a name and a look", each.Paragraph)
					}
					for _, later := range a.Outfits[i+1:] {
						for _, new := range later.PutOn {
							if noun := garment(new); noun != "" && slices.ContainsFunc(each.Garments, func(g string) bool { return garment(g) == noun }) {
								looks = append(looks, fmt.Errorf("%q has the %s, which is put on later, in paragraph %d: leave it out of its garments and its look", each.Name, noun, later.Paragraph))
							}
						}
					}
					for _, f := range s.reviewLook(c.Name, each.Look) {
						looks = append(looks, errors.New(f.String()))
					}
				}
				if wore == "" && len(a.Outfits) == 1 && len(a.Outfits[0].PutOn) > 0 {
					looks = append(looks, fmt.Errorf("they put on %s in paragraph %d: begin the list with an entry for what they wore until then", strings.Join(a.Outfits[0].PutOn, ", "), a.Outfits[0].Paragraph))
				}
				if len(looks) > 0 {
					return better{errors.Join(looks...)}
				}
				return nil
			},
		})
		if err != nil {
			return fmt.Errorf("%s: %w", c.Name, err)
		}
		if len(answer.Outfits) == 0 || wore == "" && len(answer.Outfits) == 1 {
			continue
		}
		// The first is what they wear when the part begins.
		answer.Outfits[0].Paragraph = part[0].Number
		for _, each := range answer.Outfits {
			name := slug(each.Name)
			if worn := c.outfit(name); worn == nil {
				c.Outfits = append(c.Outfits, Outfit{Name: name, Garments: each.Garments, Look: each.Look})
			}
			o.changes[c.ID] = append(o.changes[c.ID], change{each.Paragraph, name})
		}
	}
	return nil
}

// namedOften are the names that paragraphs have in the middle of their sentences at least so many times, the most frequent
// first, without those that share a word with a text.
func namedOften(part []Paragraph, without string) []string {
	times := map[string]int{}
	for _, p := range part {
		for _, match := range midSentence.FindAllStringSubmatch(p.Text, -1) {
			if name := strings.TrimSpace(possessive.ReplaceAllString(match[1], "")); !strings.HasPrefix(name, "I'") && !strings.HasPrefix(name, "I’") {
				times[name]++
			}
		}
	}
	now := limitsNow()
	maps.DeleteFunc(times, func(name string, n int) bool { return n < now.NamedOften.count() || named(without, name) })
	often := slices.SortedFunc(maps.Keys(times), func(a, b string) int { return cmp.Or(times[b]-times[a], strings.Compare(a, b)) })
	return often[:min(len(often), now.NamesAtOnce.count())]
}

// named reports whether a text calls someone by a word of their name.
func named(text, name string) bool {
	text, name = " "+plainWords(text)+" ", plainWords(name)
	return strings.Contains(text, " "+name+" ") || slices.ContainsFunc(strings.Fields(name), func(word string) bool {
		return len(word) > len("mrs") && strings.Contains(text, " "+word+" ")
	})
}

func (c *Character) shortNames() (first, last string) {
	first, rest, _ := strings.Cut(c.Name, " ")
	first, last = onlyWords(first), onlyWords(rest[strings.LastIndex(rest, " ")+1:])
	if title.MatchString(first) || describes.MatchString(first) {
		first = ""
	}
	return first, last
}

// alone are the first word of a name and the last one where nobody else has them, and "" where somebody does or the first
// is a title or says what they are like. With Captain Stone and Captain Reis in a cast, "Captain Reis nods" named them
// both, and "Old newspapers lie on the table" named Old Tomas.
func (s *Script) alone(c *Character) (first, last string) {
	first, last = c.shortNames()
	for _, other := range s.Characters {
		if other.ID == c.ID {
			continue
		}
		if strings.HasPrefix(plainWords(other.Name)+" ", strings.ToLower(first)+" ") {
			first = ""
		}
		if nameAt(other.Name, last) >= 0 {
			last = ""
		}
	}
	return first, last
}

// calls are what a character is called by: the whole name, the first word and the last when nobody else has them, and any aliases.
func (s *Script) calls(c *Character) []string {
	first, last := s.alone(c)
	all := slices.DeleteFunc([]string{onlyWords(c.Name), first, last}, func(name string) bool { return name == "" })
	for _, alias := range c.Aliases {
		if a := onlyWords(alias); a != "" && !slices.Contains(all, a) {
			all = append(all, a)
		}
	}
	return all
}

// nameAt is where a text has a name, given as onlyWords gives it, and -1 where it has none. A name of one word has its
// capital: "gray walls" are not Mr. Gray's. One of several words is read in small letters, so that the first place is
// found whatever its capitals: in "The Harbour-Master comes back in and Mr. Gray looks at the Harbour-Master" the name was
// found where it is written like the cast's, and the event did not begin with it.
func nameAt(text, name string) int {
	if strings.Contains(name, " ") {
		return strings.Index(" "+plainWords(text)+" ", " "+strings.ToLower(name)+" ")
	}
	return strings.Index(" "+onlyWords(text)+" ", " "+name+" ")
}

// part is what someone has to do with what happens in a shot: whether it names them, as "Tomas pulls Ines's sleeve" does
// both, and whether they do some of it, as Tomas does. Who says a line of it does. article is that somebody of a one-word name does it only as "The
// visitor": "The rose wilts on the sill" begins like that with a Rose in the cast.
func (s *Script) part(shot *Shot, who string) (named, acts, article bool) {
	c := s.character(who)
	if c == nil {
		return false, false, false
	}
	if slices.ContainsFunc(shot.Talk, func(t Talk) bool { return t.Who == who }) {
		return true, true, false
	}
	whole, names := onlyWords(c.Name), s.calls(c)
	// Somebody else's name that holds one of theirs is not theirs: "Visitor from the Harbour nods" named a cast of the one
	// word "Visitor". It is read as a figure, which is nobody's name and keeps what follows it from beginning the event.
	var theirs []string
	for _, other := range s.Characters {
		holds := func(name string) bool { return name != onlyWords(other.Name) && nameAt(other.Name, name) >= 0 }
		if other.ID != c.ID && slices.ContainsFunc(names, holds) {
			theirs = append(theirs, other.Name, "0")
		}
	}
	others := strings.NewReplacer(theirs...)
	// "The visitor takes the cup" is what Visitor from the Harbour does, as every event of a plan called him, and a cast
	// of the one word "Visitor" too; "The captain nods" is Captain Stone's. Later in an event it is them where an event of
	// the script's scenes begins with it: "Tomas asks the visitor if he has brought bad news" is said to the man whom the
	// plan calls "The visitor", and "Ines puts the rose in a vase" named a Rose Gray whom no event called so.
	the := ""
	if first, _ := s.alone(c); first != "" {
		the = "the " + first
	}
	begins := func(event string) bool { return nameAt(possessive.ReplaceAllString(event, " "), the) == 0 }
	calledSo := func() bool {
		for _, scene := range s.Scenes {
			for _, told := range scene.Shots {
				if slices.ContainsFunc(told.Events, begins) {
					return true
				}
			}
		}
		return false
	}
	for _, event := range shot.Events {
		event = others.Replace(event)
		// A name that has a possessive in it is in the event as it is written: "Tomas's mother calls him" named Tomas alone.
		owned := possessive.ReplaceAllString(event, " ")
		for _, name := range names {
			named = named || nameAt(owned, name) >= 0 || nameAt(event, name) >= 0
			acts = acts || nameAt(event, name) == 0
		}
		// "The old man comes back in" is what a cast "Old Man" does.
		if strings.Contains(whole, " ") {
			acts = acts || nameAt(event, "the "+whole) == 0
		}
		if the != "" {
			at := nameAt(owned, the)
			named = named || at == 0 || at > 0 && calledSo()
			begun, several := nameAt(event, the) == 0, strings.Contains(whole, " ")
			acts, article = acts || begun && several, article || begun && !several
		}
	}
	return named, acts || article, article && !acts
}

// wears is the outfit someone has on at a paragraph: the last one they put on by then. Empty when the book
// has said nothing of it yet, and they look as they were cast.
func (o *outliner) wears(who string, paragraph int) string {
	worn := ""
	for _, each := range o.changes[who] {
		if each.paragraph <= paragraph {
			worn = each.outfit
		}
	}
	return worn
}

type placeAnswer struct {
	Places []struct {
		Name     string   `json:"name" max:"80"`
		First    int      `json:"first" in:"paragraphs"`
		Outdoors bool     `json:"outdoors"`
		Ahead    bool     `json:"ahead"`
		People   []string `json:"people" max:"12" one:"cast"`
		Look     string   `json:"look" max:"1000"`
	} `json:"places" max:"16"`
}

// placeNamed is the place a model means by a name.
func (s *Script) placeNamed(name string) *Place {
	return find(s.Places, func(p *Place) bool { return slug(p.Name) == slug(name) })
}

// samePlace is the name of a place without a remark on what happens there, when that is one of the others: "The Parlour by
// Night (After the Wish)" would be drawn as another room than "The Parlour by Night". After a collapse it is another.
func samePlace(name string, others []string) string {
	plain := bracketed.ReplaceAllString(name, "")
	if inALight.MatchString(name) || wrecked.MatchString(name) || !slices.ContainsFunc(others, func(other string) bool { return slug(other) == slug(plain) }) {
		return name
	}
	return plain
}

// places divides a part of the book by where it plays.
func (o *outliner) places(ctx context.Context, chapter int, part []Paragraph) ([]stretch, error) {
	s := o.script
	first, last := part[0].Number, part[len(part)-1].Number
	var hints strings.Builder
	for _, p := range part {
		if words := jumpsBack.FindString(p.Text); words != "" {
			fmt.Fprintf(&hints, "- Paragraph %d says %q. When the story jumps back there, a place starts there, and the one before it is ahead.\n", p.Number, words)
		}
	}
	for _, p := range part[1:] {
		if words := goesOut.FindString(p.Text); words != "" {
			fmt.Fprintf(&hints, "- Paragraph %d says %q. When somebody of CAST goes out there, a place outdoors starts there.\n", p.Number, words)
		}
		if words := lightShift.FindString(p.Text); words != "" {
			fmt.Fprintf(&hints, "- Paragraph %d says %q. When the light, time of day, or setting shifts there, start a new place there.\n", p.Number, words)
		}
	}
	for _, c := range s.Characters {
		for _, each := range o.changes[c.ID] {
			if each.paragraph > first && each.paragraph <= last {
				fmt.Fprintf(&hints, "- In paragraph %d %s puts on other clothes (%s). When that is to go out, the next place starts after it.\n", each.paragraph, c.Name, each.outfit)
			}
		}
	}
	var known strings.Builder
	for _, p := range s.Places {
		fmt.Fprintf(&known, "- %s: %s\n", p.Name, p.Look)
	}
	cast, ids := s.castList(nil)
	answer, err := put(ctx, o, question[placeAnswer]{
		rules:   placeRules,
		about:   fmt.Sprintf("KNOWN:\n%s\nCAST:\n%s\n%s\nPARAGRAPHS:\n%s", known.String(), cast, hints.String(), numbered(part)),
		choices: map[string][]string{"cast": ids},
		spans:   map[string][2]int{"paragraphs": {first, last}},
		check: func(a *placeAnswer) error {
			if len(a.Places) == 0 {
				return errors.New("there are no places")
			}
			// What comes before the first place the model names plays there too.
			a.Places[0].First = first
			// Before places are joined: of two entries of the jetty, the second at an earlier paragraph than the place before
			// it, one was left, and that place had no paragraph.
			for i, each := range a.Places {
				if i > 0 && each.First < a.Places[i-1].First || each.First > last {
					return fmt.Errorf("%q starts at paragraph %d: places are in the order of the paragraphs, %d to %d", each.Name, each.First, first, last)
				}
			}
			var names []string
			for _, each := range a.Places {
				names = append(names, each.Name)
			}
			for _, p := range s.Places {
				names = append(names, p.Name)
			}
			for i := range a.Places {
				a.Places[i].Name = samePlace(a.Places[i].Name, names)
			}
			for i := len(a.Places) - 1; i > 0; i-- {
				before := &a.Places[i-1]
				if before.First == a.Places[i].First {
					// Someone who goes down the stairs to the parlour in one paragraph is in the parlour. Asked again, a model
					// gave the stairs that paragraph three times, and the film had no script.
					a.Places = slices.Delete(a.Places, i-1, i)
				} else if slug(before.Name) == slug(a.Places[i].Name) && before.Ahead == a.Places[i].Ahead {
					for _, who := range a.Places[i].People {
						if !slices.Contains(before.People, who) {
							before.People = append(before.People, who)
						}
					}
					a.Places = slices.Delete(a.Places, i, i+1)
				}
			}
			var looks []error
			for i := range a.Places {
				each := &a.Places[i]
				each.Look = director.Steady(each.Look)
				if slug(each.Name) == "" || each.Look == "" {
					return fmt.Errorf("the place at paragraph %d needs a name and a look", each.First)
				}
				// The look of a place that the answer has already is not used, and may say "as before".
				again := false
				for _, before := range a.Places[:i] {
					again = again || slug(before.Name) == slug(each.Name)
				}
				if s.placeNamed(each.Name) == nil && !again {
					for _, f := range s.reviewPlace(each.Name, each.Look) {
						looks = append(looks, errors.New(f.String()))
					}
				}
			}
			if len(looks) > 0 {
				return better{errors.Join(looks...)}
			}
			for i, each := range a.Places {
				to := last
				if i+1 < len(a.Places) {
					to = a.Places[i+1].First - 1
				}
				for _, c := range s.Characters {
					if len(each.People) == 0 && slices.ContainsFunc(part[each.First-first:to-first+1], func(p Paragraph) bool { return named(p.Text, c.Name) }) {
						return better{fmt.Errorf("nobody is at %q, and its paragraphs name %s: say who is there, or leave it empty when they are only talked about", each.Name, c.Name)}
					}
				}
			}
			return nil
		},
	})
	if err != nil {
		return nil, err
	}
	var found []stretch
	for i, each := range answer.Places {
		place := s.placeNamed(each.Name)
		if place == nil {
			s.Places = append(s.Places, Place{ID: s.free(each.Name), Name: each.Name, Look: each.Look, Outdoors: each.Outdoors})
			place = &s.Places[len(s.Places)-1]
		}
		to := last + 1
		if i+1 < len(answer.Places) {
			to = answer.Places[i+1].First
		}
		here := stretch{chapter: chapter, place: place.ID, people: each.People, paragraphs: part[each.First-first : to-first]}
		for _, p := range here.paragraphs {
			for _, t := range o.talk[p.Number] {
				if t.Who != "" && !slices.Contains(here.people, t.Who) {
					here.people = append(here.people, t.Who)
				}
			}
		}
		if each.Ahead {
			here.ahead = last
		}
		found = append(found, here)
	}
	return found, nil
}

type pointAnswer struct {
	Points []struct {
		Paragraph int    `json:"paragraph" in:"paragraphs"`
		Told      string `json:"told" one:"tellings"`
		Summary   string `json:"summary" max:"400"`
	} `json:"points" max:"16"`
}

// points lists what the film has to tell of a part, and adds each to the paragraph that has it.
func (o *outliner) points(ctx context.Context, part []Paragraph, at map[int][]string) error {
	first, last := part[0].Number, part[len(part)-1].Number
	answer, err := put(ctx, o, question[pointAnswer]{
		rules:   pointRules,
		about:   "PARAGRAPHS:\n" + numbered(part),
		choices: map[string][]string{"tellings": keys(tellings)},
		spans:   map[string][2]int{"paragraphs": {first, last}},
		check: func(a *pointAnswer) error {
			if len(a.Points) == 0 {
				return errors.New("there are no points")
			}
			for _, p := range a.Points {
				if p.Paragraph < first || p.Paragraph > last {
					return fmt.Errorf("paragraph %d is not one of these, %d to %d", p.Paragraph, first, last)
				}
			}
			if n, most := len(a.Points), limitsNow().PointsAtOnce.count(); n >= most {
				return better{fmt.Errorf("the list was full after %d points, the last of paragraph %d: list the six to twelve that matter most of all paragraphs up to %d", n, a.Points[n-1].Paragraph, last)}
			}
			return nil
		},
	})
	if err != nil {
		return err
	}
	for _, p := range answer.Points {
		id := fmt.Sprintf("point-%d", len(o.script.Points)+1)
		o.script.Points = append(o.script.Points, StoryPoint{ID: id, Told: p.Told, Summary: p.Summary})
		at[p.Paragraph] = append(at[p.Paragraph], id)
	}
	return nil
}

type shotAnswer struct {
	Title string `json:"title" max:"100"`
	Shots []struct {
		Events []string `json:"events" in:"events" each:"300"`
		Cast   []string `json:"cast" max:"6" one:"cast"`
		Later  bool     `json:"later"`
		Leaves []string `json:"leaves" max:"6" one:"cast"`
	} `json:"shots" in:"shots"`
}

// castList is the characters a question may name, a line and an ID for each: those of "only", or all when it is nil.
func (s *Script) castList(only []string) (list string, ids []string) {
	var lines strings.Builder
	for _, c := range s.Characters {
		if only == nil || slices.Contains(only, c.ID) {
			ids = append(ids, c.ID)
			fmt.Fprintf(&lines, "- %s: %s, %s\n", c.ID, c.Name, c.Description)
		}
	}
	return lines.String(), ids
}

// held are the people of a stretch, and whom one of them has in their arms or with them at the end of the scene before it:
// the next paragraphs need not name a cat that is carried through them.
func (o *outliner) held(each stretch) []string {
	people := slices.Clip(each.people)
	if n := len(o.script.Scenes); n > 0 && o.script.Scenes[n-1].Chapter == each.chapter {
		for _, c := range o.carried {
			if slices.Contains(each.people, c.by) && !slices.Contains(people, c.who) {
				people = append(people, c.who)
			}
		}
	}
	return people
}

// passes is what a shot changes in who is away from its place: who is in it is there, and who leaves in it is gone after it.
func (shot *Shot) passes(away map[string]bool) {
	for _, member := range shot.Cast {
		delete(away, member.Who)
	}
	for _, who := range shot.Leaves {
		away[who] = true
	}
}

// shows puts into a shot who is in it by an answer of the division: whom it lists, who does something, and whom it is done
// to when they are in the scene and have not left it. A cat was carried through a chapter without its picture, and a guest
// who has gone is talked about. unsure are those it lists who have left and begin none of its events: a room's people are
// offered to every scene of it, and such a guest stood by the door through two more.
func (s *Script) shows(shot *Shot, listed, people []string, away map[string]bool) (unsure []string) {
	ids := slices.Clone(listed)
	for _, c := range s.Characters {
		ids = append(ids, c.ID)
	}
	for _, who := range ids {
		named, acts, article := s.part(shot, who)
		// A Rose who has left and is not listed does not come back by "The rose wilts on the sill": it brought her into that
		// shot and the next, without a question. "The captain comes back in" is Captain Stone's, listed or not.
		acts = acts && !(article && away[who] && !slices.Contains(listed, who))
		if shot.has(who) || !acts && !slices.Contains(listed, who) && !(named && !away[who] && slices.Contains(people, who)) {
			continue
		}
		if shot.Cast = append(shot.Cast, Cast{Who: who}); away[who] && !acts {
			unsure = append(unsure, who)
		}
	}
	shot.passes(away)
	return unsure
}

// oneRoom reports whether the second place goes on from the first: it is the same place, or the same room after its light
// went out. The rules of the places make a second place of a room in another light, and a model named "The Parlour by
// Night" and, when the lamp went out, "The Parlour in Darkness". The room by day is another time than the room by night:
// who went to bed there had left the room of the morning, and was in none of its shots.
func (s *Script) oneRoom(a, b string) bool {
	one, other := s.place(a), s.place(b)
	return a == b || one != nil && other != nil && one.unlit() == other.unlit() && wentDark.MatchString(other.Name)
}

// gone replays the scenes that play in a stretch's place right before it, also those before its light went out: where each
// of its people was last, and who has left. Without such a scene nobody was anywhere. A guest who had left stood by the
// door through the two scenes after it, with all of the room's people in the cast of each, and again in every shot after
// the lamp went out.
func (o *outliner) gone(before []Scene, each stretch) (last map[string]string, away map[string]bool) {
	away = map[string]bool{}
	n := len(before) - 1
	if !each.follows || n < 0 || before[n].Chapter != each.chapter || !o.script.oneRoom(before[n].Place, each.place) {
		return nil, away
	}
	from := n
	for from > 0 && !o.anew[before[from].ID] && before[from-1].Chapter == each.chapter && o.script.oneRoom(before[from-1].Place, each.place) {
		from--
	}
	last = map[string]string{}
	for _, scene := range before[from:] {
		for _, shot := range scene.Shots {
			for _, at := range shot.Places {
				last[at.Who] = at.Who + ": " + at.Place
			}
			shot.passes(away)
			for _, who := range shot.Leaves {
				last[who] = who + ": has left"
			}
		}
	}
	maps.DeleteFunc(away, func(who string, _ bool) bool { return !slices.Contains(each.people, who) })
	return last, away
}

// divide makes a scene of a stretch of the book, which is cut into shots already: who is in them and what happens. The
// script does not have it yet.
func (o *outliner) divide(ctx context.Context, each stretch, points map[int][]string) (*Scene, error) {
	s := o.script
	place := s.place(each.place)
	number := 1
	for _, earlier := range s.Scenes {
		if earlier.Chapter == each.chapter {
			number++
		}
	}
	scene := &Scene{ID: fmt.Sprintf("ch%d-sc%d", each.chapter, number), Chapter: each.chapter, Place: each.place}
	before := "the film starts here"
	if n := len(s.Scenes); n > 0 {
		last := s.Scenes[n-1].Shots[len(s.Scenes[n-1].Shots)-1]
		before = strings.Join(last.Events, "; ")
		if !each.follows && each.ahead == 0 {
			before = "(told ahead of its time) " + before
		}
		// A scene that began with "said he, colouring slightly" gave the words to a guest who had gone: the husband is named
		// in the paragraph before it.
		if told := strings.Split(last.Source, "\n\n"); s.Scenes[n-1].Chapter == each.chapter && last.Source != "" {
			before += ". Its last paragraph: " + told[len(told)-1]
		}
	}
	cast, ids := s.castList(each.people)
	_, away := o.gone(s.Scenes, each)
	o.say(fmt.Sprintf("%s, %s: %d shots", scene.ID, place.Name, len(each.shots)))
	var shots strings.Builder
	speech := make([]bool, len(each.shots))
	for i, shot := range each.shots {
		speech[i] = len(shot.paragraphs) > 0 && !slices.ContainsFunc(shot.paragraphs, func(p Paragraph) bool {
			return !s.speechAlone(p.Text, shot.talk)
		})
		fmt.Fprintf(&shots, "SHOT %d\nLINES:\n%s\n%s\n", i+1, cmp.Or(strings.Join(s.told(shot.talk), "\n"), "none"), numbered(shot.paragraphs))
	}
	// Each of them is asked about once, and an answer that stays as it is after that says how it is. Asked once for the whole
	// scene, a later answer that listed somebody else who had left was taken without a question. spoken are those in the
	// leaves of a shot whom an event of a later one names while they are not in it: shot 2 had Tomas in its leaves though he
	// stayed, shot 3 had "Ines hands Tomas the lamp", and he was in no shot from there on. Who left before these paragraphs
	// is not among them: a guest who has gone is talked about in every scene after.
	asked, spoken := map[string]bool{}, map[string]bool{}
	// with is the script with an answer's shots as its last scene: "Ines turns to the visitor" is about him where another
	// shot of the answer begins with "The visitor", as it is once the answer is in the script.
	with := func(a *shotAnswer) *Script {
		read, told := *s, Scene{}
		for _, shot := range a.Shots {
			told.Shots = append(told.Shots, Shot{Events: shot.Events})
		}
		read.Scenes = append(slices.Clip(s.Scenes), told)
		return &read
	}
	now := limitsNow()
	eventLimit := int(now.room(true) / now.SecondsPerEvent.Value)
	answer, err := put(ctx, o, question[shotAnswer]{
		rules:   shotRules,
		about:   fmt.Sprintf("PLACE: %s: %s\nBEFORE: %s\nGONE: %s\nCAST:\n%s\n%s", place.Name, place.Look, before, cmp.Or(strings.Join(slices.Sorted(maps.Keys(away)), ", "), "nobody"), cast, shots.String()),
		choices: map[string][]string{"cast": ids},
		spans:   map[string][2]int{"shots": {len(each.shots), len(each.shots)}, "events": {0, eventLimit}},
		check: func(a *shotAnswer) error {
			if len(a.Shots) != len(each.shots) {
				return fmt.Errorf("there are %d entries for %d shots", len(a.Shots), len(each.shots))
			}
			// Do this before deriving presence or the staging request.
			// A model turned a raised voice into a hand gesture here.
			for i, onlySpeech := range speech {
				if onlySpeech {
					a.Shots[i].Events = nil
					a.Shots[i].Leaves = nil
					a.Shots[i].Later = false
				}
			}
			var crowded []error
			// Whom this answer is asked about has been asked when the question is put. They stay away through the rest of it, so that every shot that only lists them
			// has its line: asked about the first alone, an answer with Tomas out of that one cast was taken with him in the
			// four after it. was is who was away before a shot: a guest who had gone, in the leaves of a shot without them,
			// has not left in it.
			var unsure []error
			read := with(a)
			listed, talked := map[string]bool{}, map[string]bool{}
			still, since := maps.Clone(away), map[string]int{}
			for i, shot := range a.Shots {
				told := Shot{Events: shot.Events, Leaves: shot.Leaves, Talk: each.shots[i].talk}
				was := maps.Clone(still)
				for _, who := range read.shows(&told, shot.Cast, each.people, still) {
					name, n := s.name(who), since[who]
					switch listed[who] = true; {
					case asked[who]:
						continue
					case n > 0:
						unsure = append(unsure, fmt.Errorf("shot %d has %s in its cast, and shot %d has them in its leaves. When they come back, begin an entry of the events of shot %d with %q; when they have gone, leave them out of its cast; when they stayed, take them out of those leaves", i+1, name, n, i+1, name))
					default:
						unsure = append(unsure, fmt.Errorf("shot %d has %s in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with %q; when they are not, leave them out of its cast", i+1, name, name))
					}
					still[who] = true
				}
				for _, who := range ids {
					name, n := s.name(who), since[who]
					if in, _, _ := read.part(&told, who); n > 0 && in && !told.has(who) && !spoken[who] && !talked[who] {
						talked[who] = true
						unsure = append(unsure, fmt.Errorf("shot %d has %s in its leaves, and an event of shot %d names them. When they have gone and are only talked about, leave both as they are; when they are still there, take them out of the leaves of shot %d; when they come back, begin an entry of the events of shot %d with %q; when they go out in shot %d, list them in its cast and its leaves, and take them out of the leaves of shot %d", n, name, i+1, n, i+1, name, i+1, n))
					}
				}
				for _, who := range shot.Leaves {
					if told.has(who) || !was[who] {
						since[who] = i + 1
					}
				}
				if len(shot.Events) > eventLimit {
					crowded = append(crowded, fmt.Errorf("shot %d shows %d events, and a clip has time for %d: list those that matter most", i+1, len(shot.Events), eventLimit))
				}
			}
			maps.Copy(asked, listed)
			maps.Copy(spoken, talked)
			if crowded = append(crowded, unsure...); len(crowded) > 0 {
				return better{errors.Join(crowded...)}
			}
			return nil
		},
	})
	if err != nil {
		return nil, fmt.Errorf("the shots of %s: %w", scene.ID, err)
	}
	scene.Title = cmp.Or(answer.Title, place.Name)
	still, read := maps.Clone(away), with(&answer)
	var ended *Shot // the shot before, where the next goes on from it
	if each.goesOn {
		ended = s.lastShot()
	}
	for i, planned := range answer.Shots {
		tells := each.shots[i]
		shot := Shot{ID: scene.shotID(), Events: planned.Events, Leaves: planned.Leaves, Talk: tells.talk}
		var source []string
		for _, p := range tells.paragraphs {
			source = append(source, p.Text)
			shot.Points = append(shot.Points, points[p.Number]...)
			delete(points, p.Number)
		}
		shot.Source = strings.Join(source, "\n\n")
		read.shows(&shot, planned.Cast, each.people, still)
		later := planned.Later && i > 0
		// The take shows whoever was in it until they leave, also when the answer has only who does something in the shot.
		if ended != nil && !later {
			for _, member := range ended.Cast {
				if !shot.has(member.Who) && !slices.Contains(ended.Leaves, member.Who) {
					shot.Cast = append(shot.Cast, member)
				}
			}
		}
		for n := range shot.Cast {
			shot.Cast[n].Outfit = o.wears(shot.Cast[n].Who, max(each.ahead, tells.last()))
		}
		shot.Opens = shot.opens(ended, later, number == 1)
		scene.Shots, ended = append(scene.Shots, shot), &shot
	}
	return scene, nil
}

// opens decides how a new shot follows the one it goes on from, which one in a new place has none of. A stay in one place
// is one take, however many shots it has. It ends when time has passed, and when someone in it changes clothes.
func (shot *Shot) opens(before *Shot, later, chapter bool) string {
	switch {
	case before == nil && chapter:
		return ByFade
	case before == nil:
		return ByDissolve
	case later || slices.ContainsFunc(before.Cast, func(member Cast) bool {
		return shot.has(member.Who) && !slices.Contains(shot.Cast, member)
	}):
		return ByCut
	}
	return InTake
}

// lastShot is the last shot of a script that has one.
func (s *Script) lastShot() *Shot {
	scene := &s.Scenes[len(s.Scenes)-1]
	return &scene.Shots[len(scene.Shots)-1]
}

type framingAnswer struct {
	Size    string `json:"size" one:"sizes"`
	Side    string `json:"side" one:"sides"`
	Subject string `json:"subject" one:"subjects"`
}

type whereAnswer struct {
	Who    string `json:"who" one:"cast"`
	Place  string `json:"place" max:"300"`
	HeldBy string `json:"held_by" one:"cast"`
}

type stageAnswer struct {
	Landmarks []Landmark  `json:"landmarks" max:"10"`
	Light     string      `json:"light" max:"400"`
	UpAndDown string      `json:"up_and_down" max:"300"`
	Shots     []rowAnswer `json:"shots" in:"shots"`
}

type rowAnswer struct {
	Camera   string        `json:"camera" max:"400"`
	Light    string        `json:"light" max:"400"`
	InView   []string      `json:"in_view" max:"10" each:"60"`
	Things   []string      `json:"things" max:"4" each:"240"`
	Opening  framingAnswer `json:"opening"`
	Closing  framingAnswer `json:"closing"`
	At       []whereAnswer `json:"at" max:"8"`
	Readable []string      `json:"readable" max:"4" each:"200"`
}

// where is what a row says of where someone is, empty when it says nothing.
func (row rowAnswer) where(who string) string {
	if at := find(row.At, func(at *whereAnswer) bool { return at.Who == who && at.Place != "" }); at != nil {
		return at.Place
	}
	return ""
}

// stage plans what the shots of a scene share, before any of them is written. Each is written and drawn without sight of
// the others, so what only one of them says is free to change in the next: also who is in the room while others speak.
func (o *outliner) stage(ctx context.Context, scene *Scene, each stretch) error {
	s := o.script
	place := s.place(scene.Place)
	here := make([][]Cast, len(scene.Shots)) // for each shot, everyone of the scene in what they wear in it
	for i := range here {
		at := each.paragraphs[len(each.paragraphs)-1].Number
		if i < len(each.shots) {
			at = each.shots[i].last()
		}
		for _, who := range each.people {
			here[i] = append(here[i], Cast{Who: who, Outfit: o.wears(who, max(each.ahead, at))})
		}
	}
	// A couple struggled at the door in the last shot of one scene, and at the grate in the first of the next.
	were := "the scene starts with these shots"
	was, away := o.gone(s.Scenes[:len(s.Scenes)-1], each)
	if was != nil {
		before := s.Scenes[len(s.Scenes)-2]
		ended := before.Shots[len(before.Shots)-1]
		were = cmp.Or(strings.Join(slices.Sorted(maps.Values(was)), "; "), "nobody") + ". Then: " + strings.Join(ended.Events, "; ")
		if view := s.framing(ended.Closing, before.Place); scene.Shots[0].Opens == InTake && view != "" {
			were += ". The camera ended on " + view + ", and shot 1 goes on from there"
		}
	}
	// A cat that was carried out of a room was given no row in the street, and was in none of its shots. One that went out
	// with two people who are both here is told to come with the first of them, and its place is asked for when either has
	// a row in shot 1: asked for with the first alone, it was in no shot of a jetty whose first row had the second. In the
	// room it was in, also after its light went out, it does not come when the last shot gives it a place: where it was is
	// told already. In arms out of view it has none there, and the plan was told nothing of it, or where it was picked up.
	var comes []carry
	if n := len(s.Scenes) - 2; each.follows && n >= 0 && s.Scenes[n].Chapter == scene.Chapter {
		end := s.Scenes[n].Shots[len(s.Scenes[n].Shots)-1]
		for _, c := range o.carried {
			if slices.Contains(each.people, c.by) && slices.Contains(each.people, c.who) && !away[c.who] {
				again := slices.ContainsFunc(comes, func(told carry) bool { return told.who == c.who })
				if comes = append(comes, c); !again && (was == nil || find(end.Places, func(at *Position) bool { return at.Who == c.who }) == nil) {
					were += "; " + c.comes()
				}
			}
		}
	}
	cast, subjects := append([]string{""}, each.people...), []string{place.ID}
	var rows strings.Builder
	var absent []map[string]bool // for each shot, who has left when it begins
	for i, shot := range scene.Shots {
		var seen, also []string
		for _, member := range shot.Cast {
			seen = append(seen, member.Who)
		}
		for _, who := range each.people {
			if !slices.Contains(seen, who) && !away[who] {
				also = append(also, who)
			}
		}
		cast, subjects = append(cast, seen...), append(subjects, seen...)
		fmt.Fprintf(&rows, "SHOT %d. cast: %s. also in this scene: %s. continues: %t.", i+1, strings.Join(seen, ", "), cmp.Or(strings.Join(also, ", "), "nobody"), shot.Opens == InTake)
		if scene.continues(i+1) || i+1 == len(scene.Shots) && each.continuesAfter {
			rows.WriteString(" The next shot continues this take. Keep this framing size.")
		}
		fmt.Fprintf(&rows, " events: %s\n%s\n\n", strings.Join(shot.Events, "; "), shot.Source)
		absent = append(absent, maps.Clone(away))
		shot.passes(away)
	}
	earlier := "no scene has played here yet"
	known := o.laidOut(place)
	if len(known) > 0 {
		var landmarks []string
		for _, l := range known {
			landmarks = append(landmarks, l.ID+": "+l.Place)
		}
		earlier = strings.Join(landmarks, "; ")
	}
	// A room that needs several scenes was lit anew by each, though one follows the other by a cut. The same room as
	// another place is lit anew: its other light is why it is one.
	light := ""
	for _, before := range s.Scenes[:len(s.Scenes)-1] {
		if before.Chapter == scene.Chapter && before.Place == scene.Place {
			light = before.Shots[len(before.Shots)-1].Light
		}
	}
	// Keep the preceding shot in view for both staging and review, but
	// never ask the model to plan it again or renumber its answers.
	divided := *scene
	first := 0
	if each.goesOn && scene.Shots[0].Opens == InTake {
		previous := s.Scenes[len(s.Scenes)-2].Shots
		divided.Shots = slices.Concat(previous[len(previous)-1:], scene.Shots)
		first = 1
	}
	o.say(scene.ID + ": layout and camera")
	answer, err := put(ctx, o, question[stageAnswer]{
		rules:   stageRules,
		about:   fmt.Sprintf("PLACE: %s (%s): %s\nLANDMARKS SO FAR: %s\nLIGHT SO FAR: %s\nPEOPLE SO FAR: %s\n\n%s", place.Name, place.ID, place.Look, earlier, cmp.Or(light, "none yet"), were, rows.String()),
		choices: map[string][]string{"cast": cast, "subjects": subjects, "sizes": keys(framingSizes), "sides": keys(framingSides)},
		spans:   map[string][2]int{"shots": {len(scene.Shots), len(scene.Shots)}},
		check: func(a *stageAnswer) error {
			if len(a.Shots) != len(scene.Shots) {
				return fmt.Errorf("there are %d rows for %d shots", len(a.Shots), len(scene.Shots))
			}
			var wrong []error
			for i, l := range a.Landmarks {
				l = s.fixed(l)
				same := find(known, func(was *Landmark) bool { return sameLandmark(was.ID, l.ID) })
				if same != nil {
					l = *same
				} else if who := s.sitter(l.ID); who != "" {
					wrong = append(wrong, fmt.Errorf("the landmark %q is named after %s, who is not always there: name it by what and where it is, like \"chair by the window\"", l.ID, who))
				}
				if a.Landmarks[i] = l; !isName.MatchString(l.ID) {
					wrong = append(wrong, fmt.Errorf("the landmark %q has no name: its id is what it is, like \"front door\"", l.ID))
				}
				if l.Place == "" {
					wrong = append(wrong, fmt.Errorf("say where the landmark %s is by the things around it, not by who sits there", l.ID))
				}
			}
			for i, row := range a.Shots {
				for _, member := range scene.Shots[i].Cast {
					if named, _, _ := s.part(&scene.Shots[i], member.Who); named && row.where(member.Who) == "" {
						wrong = append(wrong, fmt.Errorf("shot %d does not say where %s is", i+1, member.Who))
					}
				}
			}
			missed := map[string]bool{}
			for _, c := range comes {
				if a.Shots[0].where(c.by) != "" && a.Shots[0].where(c.who) == "" && !missed[c.who] {
					missed[c.who] = true
					wrong = append(wrong, fmt.Errorf("shot 1 does not say where %s is: %s from the scene before", c.who, c.comes()))
				}
			}
			planned := a.apply(s, &divided, here, light, absent)
			// The next batch is planned separately. Let the same review used
			// inside a batch check the camera at this boundary as well.
			if each.continuesAfter {
				planned.Shots = append(planned.Shots, Shot{Opens: InTake})
			}
			missingLight := false
			for i := range a.Shots {
				if planned.Shots[first+i].Light == "" {
					missingLight = true
					wrong = append(wrong, fmt.Errorf("shot %d has no light to inherit. Describe the actual light or darkness in the passage", i+1))
				}
				for _, f := range s.reviewPlan(planned, first+i) {
					wrong = append(wrong, fmt.Errorf("shot %d: %s", i+1, f))
				}
			}
			if missingLight {
				return errors.Join(wrong...)
			}
			if len(wrong) > 0 {
				return better{errors.Join(wrong...)}
			}
			return nil
		},
	})
	if err != nil {
		return fmt.Errorf("the plan of %s: %w", scene.ID, err)
	}
	scene.Shots = answer.apply(s, &divided, here, light, absent).Shots[first:]
	// A row has who is in arms at the first frame of a shot, and its leaves have who goes out in it. A cat that was picked up
	// later in the last shot and carried out was missing from the next place, and one that was set down before its holder
	// went out alone had to be given a place there. Who is in arms out of view is not in the shot's cast, and is carried on;
	// who had left when the shot began and is not back in it is not. A row without a who carries nobody: the plan of the next
	// place was asked where nobody is, which no answer says. Who went out together in an earlier shot goes on together when
	// both are still away as the scene ends, which away has: a cat that was carried out a shot before the last was in no
	// shot of the next place.
	o.carried = nil
	n := len(scene.Shots) - 1
	animal := func(who string) bool {
		c := s.character(who)
		return c != nil && c.Animal
	}
	for i := range scene.Shots {
		end := &scene.Shots[i]
		held := map[string]bool{}
		for _, at := range answer.Shots[i].At {
			out := slices.Contains(end.Leaves, at.Who)
			if at.Who != "" && at.HeldBy != "" && at.HeldBy != at.Who && (end.has(at.Who) || !absent[i][at.Who]) && out == slices.Contains(end.Leaves, at.HeldBy) && (out && away[at.Who] && away[at.HeldBy] || !out && i == n) {
				o.carried, held[at.Who] = append(o.carried, carry{who: at.Who, by: at.HeldBy}), true
			}
		}
		// An animal that goes out in nobody's arms goes with the people who go out in the shot.
		for _, who := range end.Leaves {
			for _, by := range end.Leaves {
				if animal(who) && !held[who] && !animal(by) && away[who] && away[by] {
					o.carried = append(o.carried, carry{who: who, by: by, with: true})
				}
			}
		}
	}
	for _, l := range known {
		if !slices.ContainsFunc(answer.Landmarks, func(now Landmark) bool { return sameLandmark(now.ID, l.ID) }) {
			answer.Landmarks = append(answer.Landmarks, l)
		}
	}
	// One that was given no place in three answers gets another chance in the next scene.
	place.Landmarks = slices.DeleteFunc(answer.Landmarks, func(l Landmark) bool { return l.Place == "" })
	return nil
}

// sitter is whoever a landmark is named after. Three chairs were "chair-mr-gray", "chair-mrs-gray" and "chair-tomas",
// and every shot of the room was told so.
func (s *Script) sitter(id string) string {
	for _, c := range s.Characters {
		// A name of one word is a person's where the thing is theirs or named before them: "stone-steps" are no captain's,
		// and neither is "the-stone".
		if slices.ContainsFunc(s.calls(&c), func(name string) bool {
			name = slug(name)
			owned := slug(possessive.ReplaceAllString(id, " "))
			if strings.Contains(name, "-") {
				return strings.Contains("-"+slug(id)+"-", "-"+name+"-") || strings.Contains("-"+owned+"-", "-"+name+"-")
			}
			sl := slug(id)
			if rest, ok := strings.CutPrefix(sl, name+"-"); ok {
				tail := rest[strings.LastIndex(rest, "-")+1:]
				if slices.Contains([]string{"chair", "armchair", "seat", "stool", "bench", "table", "desk", "bed", "spot", "corner"}, tail) {
					return true
				}
			}
			return possessive.MatchString(id) && strings.Contains("-"+owned+"-", "-"+name+"-") ||
				strings.HasSuffix(sl, "-"+name) && !strings.HasSuffix("-"+sl, "-the-"+name)
		}) {
			return c.Name
		}
	}
	return ""
}

// fixed is a landmark without what is said of who sits there and how it is just now. The picture of the place is drawn
// from it with nobody there, and the same room by day has it too: a chair was "occupied by Mr. Gray" in both.
func (s *Script) fixed(l Landmark) Landmark {
	words := func(text string) string { return " " + strings.TrimSpace(notLetter.ReplaceAllString(text, " ")) + " " }
	// Someone is called by the whole name or the first one. The last one alone can be a word, as in "Gray marble", and is
	// the person where a clause ends with it: "beside Stone".
	calls := func(clause string, c Character) bool {
		first, _, _ := strings.Cut(c.Name, " ")
		last := strings.ToLower(words(c.Name[strings.LastIndex(c.Name, " ")+1:]))
		low := strings.ToLower(words(clause))
		if strings.Contains(low, strings.ToLower(words(c.Name))) ||
			!title.MatchString(first) && strings.Contains(low, strings.ToLower(words(first))) ||
			isName.MatchString(last) && low != last && strings.HasSuffix(low, last) {
			return true
		}
		for _, alias := range c.Aliases {
			if alias != "" && strings.Contains(low, strings.ToLower(words(alias))) {
				return true
			}
		}
		return false
	}
	clauses := strings.FieldsFunc(l.Place, func(r rune) bool { return r == ',' || r == ';' })
	stays := slices.DeleteFunc(clauses, func(clause string) bool {
		return passing.MatchString(clause) && !position.MatchString(clause) || slices.ContainsFunc(s.Characters, func(c Character) bool { return calls(clause, c) })
	})
	l.Place = strings.TrimSpace(strings.Join(stays, ","))
	return l
}

// laidOut are the landmarks of a place, or of the same one in another light: "The Jetty by Day" is where "The Jetty" is.
func (o *outliner) laidOut(place *Place) []Landmark {
	if place.Landmarks != nil {
		return place.Landmarks
	}
	for _, p := range slices.Backward(o.script.Places) {
		if p.Landmarks != nil && p.unlit() == place.unlit() {
			return p.Landmarks
		}
	}
	return nil
}

// apply puts a plan into a scene that was divided into shots. Who is given a place in a shot is seen in it, also when only
// the others do something: someone who sits by the fire was gone in the next shot and back in the one after it. Who is out of
// view is not in the shot: H3 is sent the picture of everyone who is, and told to show them. Neither is who has left when
// it begins, whatever place the plan gives them: absent has them for each shot.
func (a *stageAnswer) apply(s *Script, divided *Scene, here [][]Cast, light string, absent []map[string]bool) *Scene {
	scene := *divided
	scene.Shots = slices.Clone(scene.Shots)
	light = stageLight(a.Light, light)
	for i, row := range a.Shots {
		n := len(scene.Shots) - len(a.Shots) + i
		shot := &scene.Shots[n]
		shot.Cast = slices.DeleteFunc(slices.Clone(shot.Cast), func(member Cast) bool {
			at := row.where(member.Who)
			named, acts, _ := s.part(shot, member.Who)
			stays := scene.continues(n) && scene.Shots[n-1].has(member.Who)
			return at == "" && !named && !stays || unseen(at) && !acts
		})
		shot.Camera, shot.Readable = s.steady(row.Camera), row.Readable
		// Told anew for each shot, one firelight was dark in the first and bright in the next. A lamp that went out stays out.
		light = stageLight(row.Light, light)
		shot.Light = light
		shot.Closing = Framing(row.Closing)
		// A static shot held at a different size from the preceding
		// frame needs a cut. Otherwise the inherited opening silently
		// turns it into a camera move and triggers another staging pass.
		if scene.continues(n) && fixedCamera.MatchString(shot.Camera) && !movesCloser(shot.Camera) {
			before, opening := scene.opening(n), Framing(row.Opening)
			if before.known() && opening.known() && opening.Size == shot.Closing.Size && opening.Size != before.Size {
				shot.Opens = ByCut
			}
		}
		if !scene.continues(n) {
			shot.Opening = Framing(row.Opening)
		}
		for _, at := range row.At {
			if member := find(here[i], func(c *Cast) bool { return c.Who == at.Who }); member != nil && at.Place != "" && !unseen(at.Place) && !shot.has(at.Who) && !(i < len(absent) && absent[i][at.Who]) {
				shot.Cast = append(shot.Cast, *member)
			}
			if shot.has(at.Who) && at.Place != "" {
				shot.Places = append(shot.Places, Position{Who: at.Who, Place: s.steady(at.Place)})
			}
		}
		if scene.continues(n) {
			// Someone the preceding events leave alone starts where they
			// were. An event involving them can move them to a new place.
			before := &scene.Shots[n-1]
			for _, at := range before.Places {
				if !shot.has(at.Who) || slices.Contains(before.Leaves, at.Who) {
					continue
				}
				now := find(shot.Places, func(p *Position) bool { return p.Who == at.Who })
				if now == nil {
					shot.Places = append(shot.Places, at)
				} else if len(before.Events) > 0 && now.Place != at.Place && !unseen(now.Place) {
					if named, _, _ := s.part(before, at.Who); !named {
						now.Place = at.Place
					}
				}
			}
		}
		shot.Layout = s.steady(a.layout(row.InView, row.Things, shot))
	}
	return &scene
}

// layout is what a shot shows of its scene, in words: the landmarks in view and the things it uses, and what is up and
// down. What is in view and no landmark, such as the floor, is named without a place, and who is
// in the shot is told elsewhere.
func (a *stageAnswer) layout(inView, things []string, shot *Shot) string {
	var said []string
	for _, l := range a.Landmarks {
		if slices.ContainsFunc(inView, func(id string) bool { return sameLandmark(l.ID, id) }) {
			said = append(said, l.says())
		}
	}
	for _, id := range inView {
		if !shot.has(slug(id)) && !slices.ContainsFunc(a.Landmarks, func(l Landmark) bool { return sameLandmark(l.ID, id) }) {
			said = append(said, strings.NewReplacer("_", " ", "-", " ").Replace(id))
		}
	}
	said = append(append(said, things...), answered(a.UpAndDown))
	for i := range said {
		if said[i] = strings.TrimSuffix(strings.TrimSpace(said[i]), "."); said[i] != "" {
			said[i] += "."
		}
	}
	return strings.Join(slices.DeleteFunc(said, func(s string) bool { return s == "" || noAnswer.MatchString(s) }), " ")
}

// Each shot is rendered independently. Its prompt needs the actual light.
func stageLight(text, previous string) string {
	if sameLight.MatchString(text) {
		return previous
	}
	return cmp.Or(answered(text), previous)
}

// answered is a light or a slope as the shots are told of it, nothing when the answer is "none".
func answered(text string) string {
	if text = director.SteadyLight(text); noAnswer.MatchString(text) {
		return ""
	}
	return text
}

// sameLandmark reports whether two ids are one, without what a model varies when it repeats one: "the neon sign" is
// "neon-signs".
func sameLandmark(a, b string) bool {
	plain := func(id string) string {
		return strings.TrimSuffix(strings.TrimPrefix(strings.ReplaceAll(slug(id), "_", "-"), "the-"), "s")
	}
	return plain(a) == plain(b)
}

func keys[V any](set map[string]V) []string { return slices.Sorted(maps.Keys(set)) }
